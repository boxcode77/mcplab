"""Configurazione: variabili d'ambiente, costanti, lettura di servers.json, del system
prompt (prompts/) e dei limiti di contesto dei modelli (engine/models.yaml)."""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parents[2]  # hosts/python

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
MODEL = os.getenv("LLM_MODEL", "mlx-community/Qwen3-4B-4bit")
SERVERS_FILE = Path(os.getenv("HOST_SERVERS", PROJECT_DIR / "servers.json"))
PROMPTS_DIR = Path(os.getenv("HOST_PROMPTS_DIR", PROJECT_DIR / "prompts"))
SHOW_REASONING = os.getenv("HOST_SHOW_REASONING") == "1"  # terminale: ragionamento attivo e a video
GUARD_ENABLED = os.getenv("HOST_GUARD", "1") != "0"  # controllo sull'input (guard.py); 0 = spento ovunque
WEB_HOST = os.getenv("HOST_WEB_HOST", "127.0.0.1")
WEB_PORT = int(os.getenv("HOST_WEB_PORT", "8001"))
# Contesto massimo dei modelli: l'engine non lo espone, si legge dal suo models.yaml
# (unica fonte). Serve solo a mostrare quanto è pieno il contesto.
MODELS_FILE = Path(os.getenv("LLM_MODELS_FILE", PROJECT_DIR.parents[1] / "engine" / "models.yaml"))
DEFAULT_CONTEXT_TOKENS = 16384  # se il file manca o non elenca il modello
CONTEXT_WARN = 0.7  # oltre questa frazione l'indicatore avvisa
CONTEXT_ALERT = 0.9  # oltre questa frazione l'indicatore è in allarme e parte il riassunto
COMPACT_KEEP_TURNS = 2  # richieste dell'utente (con tool e risposte) che il riassunto lascia intere
COMPACT_MAX_TOKENS = 1024  # limite alla lunghezza del riassunto generato

MAX_STEPS = 5  # limite di sicurezza al loop
CHARS_PER_TOKEN = 3.0  # misurato con il tokenizer di Qwen3 sulle definizioni dei tool
PREVIEW_CHARS = 600  # quanto mostrare a video dei risultati in modo "modello"
EXTRACT_CHARS = 1500  # quanto passare al modello in modo "estratto" (~500 token)
TOOLS_ALL = "*"  # in servers.json ("output") e nei comandi: tutti i tool

# Il system prompt è in prompts/ (uno per modello, default.md altrimenti). In coda l'host
# aggiunge queste istruzioni, legate al codice (modi di uscita, clock.py): non stanno nei file.
DEFAULT_PROMPT_FILE = "default.md"
PROMPT_SUFFIX = ".md"
# In inglese come i file dei prompt (i modelli piccoli seguono meglio le istruzioni in
# inglese); il timbro resta in italiano ed è citato com'è (clock.NOW_LABEL).
SERVICE_INSTRUCTIONS = (
    "If a tool result has already been shown to the user (in full or as an excerpt), "
    "do not repeat it: at most add a short comment. "
    "Each user message ends with [Data e ora attuali: …], added by the system: "
    "treat it as the current date and time for relative dates (today, tomorrow, in 3 days, "
    "last month); do not mention it unless needed."
)


class OutputMode(str, Enum):
    """Dove va il risultato di un tool."""

    MODELLO = "modello"  # al modello, che scrive la risposta (a video un'anteprima)
    VIDEO = "video"  # solo a video, al modello un segnaposto; il turno finisce
    ESTRATTO = "estratto"  # a video per intero, al modello solo l'inizio


@dataclass(frozen=True)
class ServerConfig:
    name: str
    command: str
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)  # aggiunte all'ambiente di default
    cwd: str | None = None
    tools: frozenset[str] | None = None  # tool da passare al modello; None = tutti
    output: dict[str, OutputMode] = field(default_factory=dict)  # per tool; "*" = default
    descriptions: dict[str, str] = field(default_factory=dict)  # per tool: al posto di quella del server

    def output_for(self, tool: str) -> OutputMode:
        return self.output.get(tool, self.output.get(TOOLS_ALL, OutputMode.MODELLO))


def _resolve(value: str, base: Path) -> str:
    """I percorsi relativi ("./", "../") valgono rispetto al file di configurazione.

    Niente Path.resolve(): seguirebbe il symlink .venv/bin/python fino all'interprete
    di sistema, e il server partirebbe fuori dal suo venv.
    """
    return os.path.normpath(base / value) if value.startswith(("./", "../")) else value


class ConfigError(Exception):
    """servers.json mancante, non valido o con valori sconosciuti."""


def load_servers(path: Path = SERVERS_FILE) -> list[ServerConfig]:
    """Legge servers.json e restituisce i server abilitati."""
    try:
        return _parse_servers(json.loads(path.read_text(encoding="utf-8")), path.resolve().parent)
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path.name}: {e}") from e
    except (KeyError, TypeError, AttributeError) as e:
        raise ConfigError(f"{path.name}: struttura non valida ({type(e).__name__}: {e})") from e


def _parse_servers(raw: dict, base: Path) -> list[ServerConfig]:
    return [
        ServerConfig(
            name=name,
            command=_resolve(cfg["command"], base),
            args=[_resolve(a, base) for a in cfg.get("args", [])],
            env=cfg.get("env", {}),
            cwd=_resolve(cfg["cwd"], base) if "cwd" in cfg else None,
            tools=frozenset(cfg["tools"]) if "tools" in cfg else None,
            output=_parse_output(name, cfg.get("output", {})),
            descriptions=_parse_descriptions(name, cfg.get("descriptions", {})),
        )
        for name, cfg in raw["servers"].items()
        if cfg.get("enabled", True)
    ]


# --------------------------------------------------------------------------- azioni


class ActionField(str, Enum):
    """Dati che l'host sa fornire a un'azione, oltre al testo."""

    SOURCE = "source"  # da dove viene il testo: tool e argomenti, «risposta», «nota», ...
    TITLE = "title"  # scritto dall'utente
    TAGS = "tags"  # scritte dall'utente, separate da virgole
    QUESTION = "question"  # la domanda da cui è nato il testo


class ActionName(str, Enum):
    """Azioni che l'host sa offrire (pulsanti e comandi)."""

    MEMORIZE = "memorizza"
    SEARCH = "cerca"


@dataclass(frozen=True)
class ActionConfig:
    """Collegamento fra un'azione dell'host e un tool MCP ("actions" in servers.json)."""

    name: ActionName
    server: str
    tool: str
    text: str  # parametro del tool che riceve il testo
    extra: dict[str, ActionField] = field(default_factory=dict)  # parametro del tool -> dato dell'host

    @property
    def qualified(self) -> str:
        return f"{self.server}/{self.tool}"


def load_actions(path: Path = SERVERS_FILE) -> list[ActionConfig]:
    """Legge la sezione facoltativa "actions" di servers.json."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8")).get("actions", {})
        return [_parse_action(name, cfg) for name, cfg in raw.items()]
    except (OSError, json.JSONDecodeError) as e:
        raise ConfigError(f"{path.name}: {e}") from e
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        names = ", ".join(a.value for a in ActionName)
        fields = ", ".join(f.value for f in ActionField)
        raise ConfigError(
            f"{path.name}, sezione actions: {type(e).__name__}: {e} (azioni: {names}; campi: {fields})"
        ) from e


def _parse_action(name: str, cfg: dict) -> ActionConfig:
    return ActionConfig(
        name=ActionName(name),
        server=cfg["server"],
        tool=cfg["tool"],
        text=cfg["text"],
        extra={param: ActionField(value) for param, value in cfg.get("extra", {}).items()},
    )


def _parse_output(server: str, raw: dict[str, str]) -> dict[str, OutputMode]:
    try:
        return {tool: OutputMode(mode) for tool, mode in raw.items()}
    except ValueError as e:
        modes = ", ".join(m.value for m in OutputMode)
        raise ConfigError(f"server '{server}': {e} (modi: {modes})") from e


def _parse_descriptions(server: str, raw: dict[str, str]) -> dict[str, str]:
    for tool, text in raw.items():
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"server '{server}': la descrizione di '{tool}' deve essere un testo non vuoto")
    return {tool: text.strip() for tool, text in raw.items()}


# --------------------------------------------------------------------------- contesto


@dataclass(frozen=True)
class ContextLimits:
    """context_length per modello, come in models.yaml; `problem` spiega un fallback."""

    by_model: dict[str, int] = field(default_factory=dict)
    problem: str | None = None

    def limit_for(self, model: str) -> int:
        return self.by_model.get(model, DEFAULT_CONTEXT_TOKENS)

    def missing_note(self, model: str) -> str | None:
        """Avviso da mostrare se per `model` si usa il default."""
        if model in self.by_model:
            return None
        reason = self.problem or f"{model} non è in {MODELS_FILE.name}"
        return f"contesto massimo sconosciuto ({reason}): uso {DEFAULT_CONTEXT_TOKENS} token"


def load_context_limits(path: Path = MODELS_FILE) -> ContextLimits:
    """Legge models[].context_length; il nome del modello è served_model_name o model_path."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return ContextLimits(_parse_limits(raw))
    except (OSError, yaml.YAMLError) as e:
        return ContextLimits(problem=f"{path.name}: {type(e).__name__}: {e}")
    except (AttributeError, TypeError, ValueError) as e:
        return ContextLimits(problem=f"{path.name}: struttura non valida ({e})")


def _parse_limits(raw: dict) -> dict[str, int]:
    return {
        m.get("served_model_name", m["model_path"]): int(m["context_length"])
        for m in raw.get("models", [])
        if "model_path" in m and "context_length" in m
    }


# --------------------------------------------------------------------------- system prompt


@dataclass(frozen=True)
class SystemPrompt:
    """System prompt di una conversazione: file usato e testo completo per il modello."""

    file: str  # nome del file in PROMPTS_DIR
    text: str  # contenuto del file + SERVICE_INSTRUCTIONS


def prompt_file_for(model: str, prompts_dir: Path = PROMPTS_DIR) -> Path:
    """prompts/<nome-modello>.md (senza "mlx-community/"), se c'è; altrimenti default.md."""
    specific = prompts_dir / f"{model.rsplit('/', 1)[-1]}{PROMPT_SUFFIX}"
    return specific if specific.is_file() else prompts_dir / DEFAULT_PROMPT_FILE


def load_system_prompt(model: str, prompts_dir: Path = PROMPTS_DIR) -> SystemPrompt:
    """Riletto a ogni nuova conversazione: le modifiche al file valgono dalla successiva."""
    path = prompt_file_for(model, prompts_dir)
    try:
        body = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise ConfigError(f"system prompt: {e}") from e
    if not body:
        raise ConfigError(f"system prompt: {path} è vuoto")
    return SystemPrompt(path.name, f"{body}\n\n{SERVICE_INSTRUCTIONS}")
