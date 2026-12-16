"""
Server MCP "filescan": legge i file senza modificarli.

Tool:
  - leggi_documento: il contenuto di un documento (testo, PDF, Word), a pezzi;
  - grep: righe che contengono un testo, in un file o in una cartella (anche nelle
    sottocartelle), con numero di riga e righe di contorno;
  - regex: corrispondenze di un'espressione regolare in un file, con i gruppi;
  - token_info: righe, parole, caratteri e token di un file (tokenizer del modello) e
    quanta parte del contesto occuperebbe.

Lavora solo dentro le cartelle permesse (FILE_ROOTS, separate da «:»): senza, ogni tool
risponde con un errore. Altre variabili: TOKENIZER_MODEL (id Hugging Face, il tokenizer
si cerca nella cache locale, senza rete), CONTEXT_TOKENS (contesto del modello).

Trasporto: stdio. Con stdio, stdout è riservato al protocollo: niente print(),
i log vanno su stderr.
"""

__version__ = "0.2.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import fnmatch
import inspect
import logging
import os
import re
import sys
import zipfile
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Annotated, NotRequired, TypedDict
from xml.etree import ElementTree

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [filescan-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("filescan")

ROOTS_VAR = "FILE_ROOTS"
TOKENIZER_VAR = "TOKENIZER_MODEL"
CONTEXT_VAR = "CONTEXT_TOKENS"
DEFAULT_TOKENIZER = "mlx-community/Qwen3-4B-4bit"
DEFAULT_CONTEXT = 16384
CHARS_PER_TOKEN = 4  # stima quando il tokenizer non c'è (come l'host)

MAX_FILE_BYTES = 20 * 1024 * 1024  # oltre, il file si salta (grep) o si rifiuta
MAX_FILES = 5000  # file letti al massimo da un grep su una cartella
MAX_LINE_CHARS = 300  # righe più lunghe si tagliano nel risultato
MAX_MATCH_CHARS = 200
PIECE_CHARS = 12_000  # testo di leggi_documento per volta: ~3.500 token su 16.384 di contesto
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SNIFF_BYTES = 8192  # un byte nullo qui dentro: file binario
RESULTS_DEFAULT = 30
RESULTS_MAX = 200
CONTEXT_LINES_MAX = 5
ELLIPSIS = "…"
# Cartelle che non contengono testo dell'utente: si saltano nelle ricerche ricorsive.
SKIPPED_DIRS = frozenset({"node_modules", "__pycache__", ".venv", "venv", ".git"})
ENCODINGS = ("utf-8-sig", "cp1252")  # cp1252: i vecchi file di testo di Windows

mcp = MCPServer("filescan", version=__version__)


# --------------------------------------------------------------------------- tipi


class Line(TypedDict):
    file: str
    riga: int
    testo: str
    prima: NotRequired[list[str]]
    dopo: NotRequired[list[str]]


class GrepResult(TypedDict):
    cercato: str
    percorso: str
    file_letti: int
    file_con_risultati: int
    righe_trovate: int
    risultati: list[Line]
    troncato: bool  # True: ci sono altre righe (o altri file) oltre a quelle mostrate
    file_saltati: NotRequired[int]  # binari, troppo grandi o illeggibili


class Match(TypedDict):
    riga: int
    testo: str
    gruppi: NotRequired[list[str | None] | dict[str, str | None]]


class RegexResult(TypedDict):
    espressione: str
    file: str
    corrispondenze: int
    distinte: int
    risultati: list[Match]
    troncato: bool


class DocumentPiece(TypedDict):
    file: str
    testo: str
    da: int
    a: int
    caratteri_totali: int
    completo: bool  # False: c'è altro testo prima o dopo questo pezzo
    nota: NotRequired[str]  # come leggere il resto


class TokenInfo(TypedDict):
    file: str
    byte: int
    righe: int
    parole: int
    caratteri: int
    token: int
    metodo: str  # "tokenizer <modello>" oppure "stima"
    contesto_modello: int
    quota_contesto: str  # "23%"
    entra_nel_contesto: bool


# --------------------------------------------------------------------------- percorsi


class FileScanError(ValueError):
    pass


def allowed_roots() -> list[Path]:
    """Cartelle permesse da FILE_ROOTS (lette a ogni chiamata: la config può cambiare)."""
    raw = os.environ.get(ROOTS_VAR, "")
    roots = [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    if not roots:
        raise FileScanError(f"nessuna cartella permessa: imposta {ROOTS_VAR} nella configurazione del server.")
    return roots


def resolve_path(value: str) -> Path:
    """Percorso assoluto (o relativo alla prima cartella permessa), solo dentro FILE_ROOTS."""
    roots = allowed_roots()
    path = Path(value.strip()).expanduser()
    path = (path if path.is_absolute() else roots[0] / path).resolve()
    if not any(path.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise FileScanError(f"{path} è fuori dalle cartelle permesse ({allowed}).")
    if not path.exists():
        raise FileScanError(f"{path} non esiste.")
    return path


def is_hidden(name: str) -> bool:
    return name.startswith(".")


def walk_files(folder: Path, pattern: str) -> Iterator[Path]:
    """File sotto ``folder`` (nascosti e cartelle tecniche esclusi) il cui nome rispetta
    ``pattern``, in ordine. I collegamenti simbolici non si seguono."""
    for current, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not is_hidden(d) and d not in SKIPPED_DIRS)
        for name in sorted(files):
            if not is_hidden(name) and fnmatch.fnmatch(name.lower(), pattern.lower()):
                path = Path(current) / name
                if path.is_file() and not path.is_symlink():
                    yield path


# --------------------------------------------------------------------------- lettura


def read_text(path: Path) -> str:
    """Testo del file; FileScanError se binario, troppo grande o illeggibile."""
    if not path.is_file():
        raise FileScanError(f"{path} non è un file.")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise FileScanError(f"{path.name} è troppo grande ({size // 1_048_576} MB, massimo {MAX_FILE_BYTES // 1_048_576}).")
    data = path.read_bytes()
    if b"\x00" in data[:SNIFF_BYTES]:
        raise FileScanError(f"{path.name} non è un file di testo (per PDF e Office convertilo prima in testo).")
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + ELLIPSIS


def relative(path: Path, base: Path) -> str:
    return path.name if path == base else path.relative_to(base).as_posix()


def limit_results(value: int) -> int:
    return max(1, min(value, RESULTS_MAX))


# --------------------------------------------------------------------------- documento intero


def read_pdf(path: Path) -> str:
    import pypdfium2 as pdfium  # import lento: solo al primo PDF

    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as e:
        raise FileScanError(f"{path.name}: PDF illeggibile o protetto da password.") from e
    try:
        text = "\n\n".join(page.get_textpage().get_text_bounded().strip() for page in document).strip()
    finally:
        document.close()
    if not text:
        raise FileScanError(f"{path.name} non contiene testo: probabilmente è una scansione.")
    return text.replace("\r\n", "\n")


def read_docx(path: Path) -> str:
    """Testo dei paragrafi, tabelle comprese, nell'ordine del documento."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_FILE_BYTES:
                raise FileScanError(f"{path.name} è troppo grande.")
            root = ElementTree.fromstring(archive.read(info))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
        raise FileScanError(f"{path.name} non è un documento Word valido.") from e
    breaks = {f"{WORD_NS}tab": "\t", f"{WORD_NS}br": "\n"}
    return "\n".join(
        "".join(node.text or "" if node.tag == f"{WORD_NS}t" else breaks.get(node.tag, "") for node in p.iter())
        for p in root.iter(f"{WORD_NS}p")
    ).strip()


READERS = {".pdf": read_pdf, ".docx": read_docx}


def read_document(path: Path) -> str:
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        return read_text(path)
    if not path.is_file():
        raise FileScanError(f"{path} non è un file.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise FileScanError(f"{path.name} è troppo grande (massimo {MAX_FILE_BYTES // 1_048_576} MB).")
    return reader(path)


def _piece(path: Path, start: int) -> DocumentPiece:
    text = read_document(path)
    if start and start >= len(text):
        raise FileScanError(f"il documento ha {len(text)} caratteri: non c'è niente da {start} in poi.")
    end = min(start + PIECE_CHARS, len(text))
    if end < len(text):  # si taglia a fine riga, se ce n'è una non troppo indietro
        newline = text.rfind("\n", start + PIECE_CHARS // 2, end)
        end = newline + 1 if newline > 0 else end
    piece = DocumentPiece(
        file=str(path), testo=text[start:end], da=start, a=end,
        caratteri_totali=len(text), completo=start == 0 and end == len(text),
    )  # fmt: skip
    if end < len(text):
        piece["nota"] = f"È solo una parte: di' all'utente che il testo continua (da={end} per il seguito)."
    return piece


DocumentParam = Annotated[str, Field(description="Documento, scritto come lo dà l'utente (~ ammesso).")]
StartParam = Annotated[int, Field(ge=0, description="Carattere da cui partire: 0 dall'inizio; per il seguito, `a`.")]


def leggi_documento(file: DocumentParam, da: StartParam = 0) -> DocumentPiece:
    """LEGGE il contenuto di un documento: testo, markdown, PDF, Word (docx). Usalo quando
    l'utente vuole leggere, riassumere, spiegare un documento, conoscerne i punti principali o
    sapere di cosa parla. Se è lungo ne restituisce una parte per volta. Per trovare dove
    compare una parola usa grep; per elencare date, importi o altri dati usa regex."""
    try:
        path = resolve_path(file)
        log.info("leggi_documento(%s, da=%d)", path, da)
        return _piece(path, da)
    except (FileScanError, OSError) as e:
        raise ToolError(str(e)) from e


# --------------------------------------------------------------------------- grep


def grep_file(path: Path, needle: str, case_sensitive: bool, around: int) -> list[tuple[int, str, list[str], list[str]]]:
    """(numero di riga, riga, righe prima, righe dopo) per ogni riga che contiene ``needle``."""
    lines = read_text(path).splitlines()
    wanted = needle if case_sensitive else needle.casefold()
    found = []
    for index, line in enumerate(lines):
        if wanted in (line if case_sensitive else line.casefold()):
            before = lines[max(0, index - around) : index]
            after = lines[index + 1 : index + 1 + around]
            found.append((index + 1, line, before, after))
    return found


def _grep(needle: str, target: Path, pattern: str, case_sensitive: bool, around: int, limit: int) -> GrepResult:
    if not needle:
        raise FileScanError("il testo da cercare è vuoto.")
    base = target if target.is_dir() else target.parent
    files = walk_files(target, pattern) if target.is_dir() else iter([target])
    results: list[Line] = []
    read = skipped = with_hits = total = 0
    truncated = False
    for path in files:
        if read >= MAX_FILES:
            truncated = True
            break
        try:
            hits = grep_file(path, needle, case_sensitive, around)
        except (FileScanError, OSError) as e:
            if target.is_file():
                raise FileScanError(str(e)) from e
            skipped += 1
            continue
        read += 1
        with_hits += bool(hits)
        total += len(hits)
        for number, line, before, after in hits:
            if len(results) >= limit:
                truncated = True
                break
            item = Line(file=relative(path, base), riga=number, testo=clip(line, MAX_LINE_CHARS))
            if around:
                item["prima"] = [clip(x, MAX_LINE_CHARS) for x in before]
                item["dopo"] = [clip(x, MAX_LINE_CHARS) for x in after]
            results.append(item)
    result = GrepResult(
        cercato=needle, percorso=str(target), file_letti=read, file_con_risultati=with_hits,
        righe_trovate=total, risultati=results, troncato=truncated,
    )  # fmt: skip
    if skipped:
        result["file_saltati"] = skipped
    return result


TextParam = Annotated[str, Field(description="Testo esatto: una sola parola distintiva; per una persona solo il cognome.")]
PathParam = Annotated[str, Field(description="File o cartella, scritto come lo dà l'utente (~ ammesso).")]
FileParam = Annotated[str, Field(description="File di testo, scritto come lo dà l'utente (~ ammesso).")]
FilterParam = Annotated[
    str, Field(description="Solo i file con questo nome, con * e ?: es. '*.md', '*.txt', 'note*'.")
]
CaseParam = Annotated[bool, Field(description="true per distinguere maiuscole e minuscole.")]
AroundParam = Annotated[
    int, Field(ge=0, le=CONTEXT_LINES_MAX, description="Righe da mostrare prima e dopo ogni riga trovata.")
]
LimitParam = Annotated[int, Field(ge=1, le=RESULTS_MAX, description="Numero massimo di risultati restituiti.")]


def grep(
    cerca: TextParam,
    percorso: PathParam,
    filtro: FilterParam = "*",
    maiuscole: CaseParam = False,
    contorno: AroundParam = 0,
    max_risultati: LimitParam = RESULTS_DEFAULT,
) -> GrepResult:
    """Trova DOVE compare una parola nei file di testo: restituisce solo le righe che la
    contengono, con file e numero di riga, non il documento. Usalo per "dove si parla di...",
    "in quali file compare...", "c'è il nome...". Per una persona cerca solo il cognome: nome e
    cognome possono essere invertiti. Con contorno=3 si vede il paragrafo. Una cartella si
    cerca con le sottocartelle. Per leggere o riassumere usa leggi_documento.
    Per elencare date, importi o altri dati usa regex. PDF e Office non sono testo."""
    try:
        target = resolve_path(percorso)
        log.info("grep(%r, %s, filtro=%s)", cerca, target, filtro)
        return _grep(cerca, target, filtro, maiuscole, contorno, limit_results(max_risultati))
    except (FileScanError, OSError) as e:
        raise ToolError(str(e)) from e


# --------------------------------------------------------------------------- regex


def compile_regex(expression: str, ignore_case: bool, multiline: bool) -> re.Pattern[str]:
    flags = (re.IGNORECASE if ignore_case else 0) | (re.MULTILINE | re.DOTALL if multiline else 0)
    try:
        return re.compile(expression, flags)
    except re.error as e:
        raise FileScanError(f"espressione regolare non valida: {e}.") from e


def groups_of(match: re.Match[str]) -> list[str | None] | dict[str, str | None] | None:
    """Gruppi con nome se ci sono, altrimenti quelli numerati; None se l'espressione non ne ha."""
    if match.re.groupindex:
        return {name: _clip_opt(value) for name, value in match.groupdict().items()}
    if match.re.groups:
        return [_clip_opt(value) for value in match.groups()]
    return None


def _clip_opt(value: str | None) -> str | None:
    return None if value is None else clip(value, MAX_MATCH_CHARS)


def _regex(expression: str, path: Path, ignore_case: bool, multiline: bool, limit: int) -> RegexResult:
    if not expression:
        raise FileScanError("l'espressione regolare è vuota.")
    pattern = compile_regex(expression, ignore_case, multiline)
    text = read_text(path)
    results: list[Match] = []
    distinct: set[str] = set()
    count = 0
    for match in pattern.finditer(text):
        if not match.group(0) and not pattern.groups:
            continue  # corrispondenze vuote (es. 'x*'): non dicono niente
        count += 1
        distinct.add(match.group(0))
        if len(results) < limit:
            item = Match(riga=text.count("\n", 0, match.start()) + 1, testo=clip(match.group(0), MAX_MATCH_CHARS))
            groups = groups_of(match)
            if groups is not None:
                item["gruppi"] = groups
            results.append(item)
    return RegexResult(
        espressione=expression, file=str(path), corrispondenze=count, distinte=len(distinct),
        risultati=results, troncato=count > len(results),
    )  # fmt: skip


# Niente barre rovesciate nell'esempio: i modelli piccoli non le raddoppiano nel JSON, e
# l'engine scarta senza dirlo le chiamate con JSON non valido.
ExpressionParam = Annotated[
    str,
    Field(
        description="Regex Python SENZA barre rovesciate: [0-9] per una cifra, [.] per un punto; "
        "es. [0-9]{2}/[0-9]{2}/[0-9]{4}. Con (?P<nome>...) i gruppi hanno un nome."
    ),
]
IgnoreCaseParam = Annotated[bool, Field(description="true per ignorare maiuscole e minuscole.")]
MultilineParam = Annotated[
    bool, Field(description="true se l'espressione deve attraversare più righe (^ e $ valgono per ogni riga).")
]


def regex(
    espressione: ExpressionParam,
    file: FileParam,
    ignora_maiuscole: IgnoreCaseParam = False,
    multiriga: MultilineParam = False,
    max_risultati: LimitParam = RESULTS_DEFAULT,
) -> RegexResult:
    """ELENCA tutti i dati di un certo tipo contenuti in un file di testo: date, importi, email,
    telefoni, codici, articoli e leggi citati, con riga, gruppi e conteggio. Usalo per "elenca
    tutte le...", "quali ... ci sono", "estrai...": quando si conosce la forma del dato ma non
    il suo valore. Per cercare una parola precisa usa grep."""
    try:
        path = resolve_path(file)
        log.info("regex(%r, %s)", espressione, path)
        return _regex(espressione, path, ignora_maiuscole, multiriga, limit_results(max_risultati))
    except (FileScanError, OSError) as e:
        raise ToolError(str(e)) from e


# --------------------------------------------------------------------------- token


def hf_cache_dir() -> Path:
    """Cache di Hugging Face, come la cerca huggingface_hub (HF_HUB_CACHE, HF_HOME)."""
    if hub := os.environ.get("HF_HUB_CACHE"):
        return Path(hub).expanduser()
    home = os.environ.get("HF_HOME") or Path("~/.cache/huggingface")
    return Path(home).expanduser() / "hub"


def find_tokenizer_file(model: str, cache_dir: Path) -> Path | None:
    """tokenizer.json del modello nella cache locale (snapshot più recente), se c'è."""
    snapshots = cache_dir / f"models--{model.replace('/', '--')}" / "snapshots"
    found = sorted(snapshots.glob("*/tokenizer.json"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


@cache
def load_tokenizer(model: str, cache_dir: Path):  # -> tokenizers.Tokenizer | None
    path = find_tokenizer_file(model, cache_dir)
    if path is None:
        log.warning("tokenizer di %s non trovato in %s: uso la stima", model, cache_dir)
        return None
    from tokenizers import Tokenizer  # import lento: solo al primo uso

    log.info("tokenizer caricato da %s", path)
    return Tokenizer.from_file(str(path))


def count_tokens(text: str) -> tuple[int, str]:
    """(token, metodo): esatti con il tokenizer del modello, altrimenti stimati."""
    model = os.environ.get(TOKENIZER_VAR) or DEFAULT_TOKENIZER
    tokenizer = load_tokenizer(model, hf_cache_dir())
    if tokenizer is None:
        return round(len(text) / CHARS_PER_TOKEN), f"stima ({CHARS_PER_TOKEN} caratteri per token)"
    return len(tokenizer.encode(text, add_special_tokens=False).ids), f"tokenizer {model}"


def context_size() -> int:
    try:
        return int(os.environ.get(CONTEXT_VAR) or DEFAULT_CONTEXT)
    except ValueError as e:
        raise FileScanError(f"{CONTEXT_VAR} deve essere un numero intero.") from e


def _token_info(path: Path) -> TokenInfo:
    text = read_text(path)
    tokens, method = count_tokens(text)
    context = context_size()
    return TokenInfo(
        file=str(path), byte=path.stat().st_size, righe=len(text.splitlines()), parole=len(text.split()),
        caratteri=len(text), token=tokens, metodo=method, contesto_modello=context,
        quota_contesto=f"{tokens / context:.0%}", entra_nel_contesto=tokens < context,
    )  # fmt: skip


def token_info(file: FileParam) -> TokenInfo:
    """Misura un file di testo: righe, parole, caratteri e token (contati con il tokenizer
    del modello), e quanta parte del contesto del modello occuperebbe. Usalo solo se l'utente
    chiede quanto è lungo o quanti token occupa; per leggerlo usa leggi_documento."""
    try:
        path = resolve_path(file)
        log.info("token_info(%s)", path)
        return _token_info(path)
    except (FileScanError, OSError) as e:
        raise ToolError(str(e)) from e


# Descrizioni senza l'indentazione delle docstring: sono token in meno nel prompt.
for _tool in (leggi_documento, grep, regex, token_info):
    mcp.tool(description=inspect.cleandoc(_tool.__doc__ or ""))(_tool)


if __name__ == "__main__":
    mcp.run(transport="stdio")
