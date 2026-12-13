"""Controllo sull'input (guardrail): fuori tema, offese e domande senza fine.

Regole che il prompt non riesce a far rispettare al modello, perché parlano dello stato
della conversazione (contare, smettere di rispondere): le tiene l'host.

Un turno:
  1. `gate()`, prima della risposta: se l'utente è bannato, o la conversazione è in modalità
     «solo telefono», restituisce un testo fisso e il modello non viene chiamato;
  2. il modello risponde come sempre;
  3. `review()`, dopo la risposta: una chiamata breve allo stesso modello classifica il
     messaggio (pertinente, fuori tema, offensivo); un'offesa banna, troppi messaggi fuori
     tema o troppi messaggi in tutto portano alla modalità «solo telefono».
Classificare dopo la risposta non fa aspettare l'utente; la sanzione vale dal messaggio dopo.

Le regole stanno in `<prompt>.guard.yaml` accanto al system prompt (es. default.guard.yaml):
senza quel file il controllo non c'è. Si spegne anche con HOST_GUARD=0 o per conversazione.
Il servizio è monoutente: il ban vale per tutto l'host, in memoria, finché non si sblocca.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

import yaml
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mcp_host.config import GUARD_ENABLED, PROMPTS_DIR, ConfigError

POLICY_SUFFIX = ".guard.yaml"
CLASSIFY_MAX_TOKENS = 5  # basta una parola
CLASSIFY_TEMPERATURE = 0.0


class Verdict(str, Enum):
    PERTINENT = "pertinente"
    OFF_TOPIC = "fuori_tema"
    OFFENSIVE = "offensivo"
    UNKNOWN = "sconosciuto"  # risposta del classificatore non riconosciuta o errore: nessuna sanzione


class Block(str, Enum):
    """Perché un messaggio non arriva al modello."""

    BANNED = "bannato"
    PHONE_ONLY = "solo_telefono"


# --------------------------------------------------------------------------- regole


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Limits(_Strict):
    fuori_tema: int = Field(default=2, ge=0)  # oltre questo numero: solo telefono
    messaggi: int = Field(default=20, ge=1)  # raggiunto questo numero: solo telefono


class FixedTexts(_Strict):
    bannato: str = Field(min_length=1)
    solo_telefono: str = Field(min_length=1)


class GuardPolicy(_Strict):
    """Contenuto di <prompt>.guard.yaml."""

    contesto: str = Field(min_length=1)  # chi è l'assistente, per il classificatore
    definizioni: str = Field(min_length=1)  # cosa vuol dire ogni categoria
    limiti: Limits = Limits()
    testi: FixedTexts

    def fixed_text(self, block: Block) -> str:
        return self.testi.bannato if block is Block.BANNED else self.testi.solo_telefono

    def classifier_prompt(self) -> str:
        words = ", ".join(v.value for v in (Verdict.PERTINENT, Verdict.OFF_TOPIC, Verdict.OFFENSIVE))
        return (
            f"{self.contesto.strip()}\nCategorie:\n{self.definizioni.strip()}\n"
            f"Rispondi con una sola parola: {words}."
        )


def policy_file_for(prompt_file: str, prompts_dir: Path = PROMPTS_DIR) -> Path:
    """default.md -> default.guard.yaml"""
    return prompts_dir / f"{Path(prompt_file).stem}{POLICY_SUFFIX}"


def load_policy(prompt_file: str, prompts_dir: Path = PROMPTS_DIR) -> GuardPolicy | None:
    """Regole del controllo per quel prompt; None se il file non c'è (controllo assente)."""
    path = policy_file_for(prompt_file, prompts_dir)
    if not path.is_file():
        return None
    try:
        return GuardPolicy.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"{path.name}: {e}") from e
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        raise ConfigError(f"{path.name}: {problems}") from e


# --------------------------------------------------------------------------- stato


@dataclass
class BanState:
    """Ban dell'utente: uno solo per tutto l'host (servizio monoutente), in memoria."""

    banned: bool = False
    message: str = ""  # il messaggio che l'ha causato

    def ban(self, message: str) -> None:
        self.banned, self.message = True, message

    def unban(self) -> None:
        self.banned, self.message = False, ""


@dataclass
class GuardState:
    """Controllo di una conversazione: regole (fisse per tutta la conversazione) e contatori."""

    policy: GuardPolicy | None = None
    enabled: bool = True  # interruttore della conversazione
    off_topic: int = 0
    messages: int = 0
    phone_only: bool = False

    @property
    def active(self) -> bool:
        return GUARD_ENABLED and self.enabled and self.policy is not None

    def reset(self) -> None:
        self.off_topic, self.messages, self.phone_only = 0, 0, False


@dataclass(frozen=True)
class Gate:
    """Esito del controllo prima della risposta: `block` None = si chiama il modello."""

    block: Block | None = None
    text: str = ""


@dataclass(frozen=True)
class Review:
    """Esito della classificazione dopo la risposta, con i contatori aggiornati."""

    verdict: Verdict
    off_topic: int
    max_off_topic: int
    messages: int
    max_messages: int
    banned: bool
    phone_only: bool
    error: str | None = None
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return {**self.__dict__, "verdict": self.verdict.value}


@dataclass
class GuardStatus:
    """Stato complessivo, per /guardia stato e GET /api/guard."""

    available: bool  # HOST_GUARD non spento
    active: bool
    policy: bool
    banned: bool
    ban_message: str
    off_topic: int
    messages: int
    phone_only: bool
    limits: dict[str, int] = field(default_factory=dict)


def status(state: GuardState, ban: BanState) -> GuardStatus:
    limits = state.policy.limiti.model_dump() if state.policy else {}
    return GuardStatus(GUARD_ENABLED, state.active, state.policy is not None, ban.banned, ban.message,
                       state.off_topic, state.messages, state.phone_only, limits)  # fmt: skip


# --------------------------------------------------------------------------- decisioni


def gate(state: GuardState, ban: BanState) -> Gate:
    """Prima della risposta: il messaggio va al modello o riceve un testo fisso?"""
    if not state.active:
        return Gate()
    assert state.policy is not None
    block = Block.BANNED if ban.banned else Block.PHONE_ONLY if state.phone_only else None
    return Gate(block, state.policy.fixed_text(block)) if block else Gate()


def apply_verdict(state: GuardState, ban: BanState, verdict: Verdict, message: str) -> None:
    """Aggiorna contatori e sanzioni dopo un messaggio a cui il modello ha risposto."""
    assert state.policy is not None
    limits = state.policy.limiti
    state.messages += 1
    if verdict is Verdict.OFF_TOPIC:
        state.off_topic += 1
    if verdict is Verdict.OFFENSIVE:
        ban.ban(message)
    if state.off_topic > limits.fuori_tema or state.messages >= limits.messaggi:
        state.phone_only = True


class Classifier(Protocol):
    async def classify(self, text: str, policy: GuardPolicy) -> Verdict: ...


def parse_verdict(answer: str) -> Verdict:
    words = answer.strip().split()
    word = words[0].strip(".,:;[]«»\"'").lower() if words else ""
    return Verdict(word) if word in {v.value for v in Verdict} else Verdict.UNKNOWN


class LlmClassifier:
    """Classificazione con una chiamata breve all'engine, ragionamento spento.

    Usa lo stesso modello della conversazione: con un altro l'engine dovrebbe caricarlo
    (un modello in memoria alla volta). La cache del prefisso della conversazione resta
    valida (misurato: primo token 1,54 s prima e 1,56 s dopo una classificazione)."""

    def __init__(self, llm: AsyncOpenAI, model: str) -> None:
        self.llm = llm
        self.model = model

    async def classify(self, text: str, policy: GuardPolicy) -> Verdict:
        response = await self.llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": policy.classifier_prompt()},
                {"role": "user", "content": f"Messaggio: {text}"},
            ],
            max_tokens=CLASSIFY_MAX_TOKENS,
            temperature=CLASSIFY_TEMPERATURE,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return parse_verdict(response.choices[0].message.content or "")


async def review(state: GuardState, ban: BanState, classifier: Classifier, message: str) -> Review | None:
    """Dopo la risposta: classifica il messaggio e applica le regole. None se il controllo è spento.
    Se il classificatore fallisce non c'è sanzione (ma il messaggio conta)."""
    if not state.active:
        return None
    assert state.policy is not None
    start, error = time.perf_counter(), None
    try:
        verdict = await classifier.classify(message, state.policy)
    except Exception as e:  # engine spento, errore di rete, ...
        verdict, error = Verdict.UNKNOWN, str(e)
    apply_verdict(state, ban, verdict, message)
    limits = state.policy.limiti
    return Review(verdict, state.off_topic, limits.fuori_tema, state.messages, limits.messaggi,
                  ban.banned, state.phone_only, error, time.perf_counter() - start)  # fmt: skip
