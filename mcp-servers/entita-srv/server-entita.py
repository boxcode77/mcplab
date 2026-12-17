"""
Server MCP "entita": estrae le entità da un documento, senza modificarlo.

Tool:
  - estrai_entita: persone, società, enti, indirizzi, luoghi, date, importi, norme, numeri di
    atti, telefoni (modello GLiNER2, in locale con MLX), codici fiscali, partite IVA, IBAN ed
    email (espressioni regolari, con la verifica delle cifre di controllo).

Lavora solo dentro le cartelle permesse (FILE_ROOTS, separate da «:»): senza, il tool
risponde con un errore. Altre variabili: GLINER_MODEL (id Hugging Face) e GLINER_DIR
(cartella dei modelli convertiti, vedi modello.py).

Trasporto: stdio. Con stdio, stdout è riservato al protocollo: niente print(),
i log vanno su stderr.
"""

__version__ = "0.1.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import inspect
import logging
import os
import re
import sys
import time
import zipfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, NotRequired, TypedDict, get_args
from xml.etree import ElementTree

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [entita-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("entita")

ROOTS_VAR = "FILE_ROOTS"
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_CHARS = 300_000  # ~100 pagine: oltre, si legge solo l'inizio e lo si dice
MAX_PER_TYPE = 40  # valori diversi per tipo nel risultato
MAX_VALUE_CHARS = 200
SNIFF_BYTES = 8192  # un byte nullo qui dentro: file binario
ENCODINGS = ("utf-8-sig", "cp1252")  # cp1252: i vecchi file di testo di Windows
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Il modello regge 512 token, etichette comprese: 900 caratteri sono ~300 token e sono anche
# la misura che ha dato i risultati migliori (più di 400 e del documento intero).
WINDOW_CHARS = 900
OVERLAP_CHARS = 200  # più lunga di quasi ogni entità: una tagliata qui è intera nella finestra accanto
BATCH_SIZE = 4
THRESHOLD = 0.5

EntityType = Literal[
    "persona", "societa", "ente", "indirizzo", "luogo", "data", "importo", "norma",
    "numero_atto", "codice_fiscale", "partita_iva", "iban", "email", "telefono",
]  # fmt: skip
ALL_TYPES: tuple[EntityType, ...] = get_args(EntityType)

# Come si chiede ogni tipo al modello: la formulazione cambia i risultati.
# Più etichette per lo stesso tipo si sommano.
LABELS: dict[EntityType, tuple[str, ...]] = {
    "persona": ("nome e cognome di persona",),
    "societa": ("società",),
    "ente": ("ente pubblico", "tribunale o corte"),
    "indirizzo": ("indirizzo",),
    "luogo": ("comune o città",),
    "data": ("data",),
    "importo": ("importo",),
    "norma": ("riferimento normativo",),
    "numero_atto": ("numero atto",),
    "telefono": ("numero di telefono",),
}

mcp = MCPServer("entita", version=__version__)


# --------------------------------------------------------------------------- tipi


@dataclass(frozen=True)
class Span:
    """Un'entità in un punto del documento."""

    type: EntityType
    text: str
    start: int
    end: int
    valid: bool | None = None  # cifre di controllo; None se il tipo non le ha

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end


class Entity(TypedDict):
    valore: str
    volte: int
    valido: NotRequired[bool]  # solo per i codici con cifre di controllo


class EntitiesResult(TypedDict):
    file: str
    entita: dict[str, list[Entity]]  # per tipo, in ordine di comparsa; solo i tipi trovati
    non_trovati: list[str]  # tipi cercati e assenti
    troncato: bool
    nota: NotRequired[str]


# --------------------------------------------------------------------------- lettura
# Come in filescan-srv (ogni server ha il suo venv): se cambia là, va riportato qui.


class EntityError(ValueError):
    pass


def allowed_roots() -> list[Path]:
    """Cartelle permesse da FILE_ROOTS (lette a ogni chiamata: la config può cambiare)."""
    raw = os.environ.get(ROOTS_VAR, "")
    roots = [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    if not roots:
        raise EntityError(f"nessuna cartella permessa: imposta {ROOTS_VAR} nella configurazione del server.")
    return roots


def resolve_file(value: str) -> Path:
    """Percorso assoluto (o relativo alla prima cartella permessa), solo dentro FILE_ROOTS."""
    roots = allowed_roots()
    path = Path(value.strip()).expanduser()
    path = (path if path.is_absolute() else roots[0] / path).resolve()
    if not any(path.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(r) for r in roots)
        raise EntityError(f"{path} è fuori dalle cartelle permesse ({allowed}).")
    if not path.exists():
        raise EntityError(f"{path} non esiste.")
    if not path.is_file():
        raise EntityError(f"{path} non è un file: serve un documento per volta.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise EntityError(f"{path.name} è troppo grande (massimo {MAX_FILE_BYTES // 1_048_576} MB).")
    return path


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:SNIFF_BYTES]:
        raise EntityError(f"{path.name}: formato non supportato (solo testo, PDF e Word docx).")
    for encoding in ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def read_pdf(path: Path) -> str:
    import pypdfium2 as pdfium  # import lento: solo al primo PDF

    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as e:
        raise EntityError(f"{path.name}: PDF illeggibile o protetto da password.") from e
    try:
        return "\n\n".join(page.get_textpage().get_text_bounded().strip() for page in document)
    finally:
        document.close()


def read_docx(path: Path) -> str:
    """Testo dei paragrafi, tabelle comprese, nell'ordine del documento."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_FILE_BYTES:
                raise EntityError(f"{path.name} è troppo grande.")
            root = ElementTree.fromstring(archive.read(info))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as e:
        raise EntityError(f"{path.name} non è un documento Word valido.") from e
    breaks = {f"{WORD_NS}tab": "\t", f"{WORD_NS}br": "\n"}
    return "\n".join(
        "".join(node.text or "" if node.tag == f"{WORD_NS}t" else breaks.get(node.tag, "") for node in p.iter())
        for p in root.iter(f"{WORD_NS}p")
    )


READERS: dict[str, Callable[[Path], str]] = {".pdf": read_pdf, ".docx": read_docx}


def read_document(path: Path) -> str:
    text = READERS.get(path.suffix.lower(), read_text)(path).replace("\r\n", "\n").strip()
    if not text:
        reason = "probabilmente è una scansione" if path.suffix.lower() == ".pdf" else "è vuoto"
        raise EntityError(f"{path.name} non contiene testo: {reason}.")
    return text


# --------------------------------------------------------------------------- codici (regex)

CF_PATTERN = re.compile(
    r"\b[A-Z]{6}[0-9LMNPQRSTUV]{2}[ABCDEHLMPRST][0-9LMNPQRSTUV]{2}[A-Z][0-9LMNPQRSTUV]{3}[A-Z]\b", re.IGNORECASE
)
IBAN_PATTERN = re.compile(r"\b(?:IT|SM) ?[0-9]{2} ?[A-Z](?: ?[0-9]){10}(?: ?[0-9A-Z]){12}\b", re.IGNORECASE)
VAT_PATTERN = re.compile(r"(?<![0-9A-Z])(?:IT ?)?([0-9]{11})(?![0-9])", re.IGNORECASE)
VAT_CONTEXT = re.compile(r"(?:p(?:art(?:ita)?)?\.? ?iva)\W*(?:n(?:umero|\.)?\W*)?$", re.IGNORECASE)
VAT_CONTEXT_CHARS = 30
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9][A-Z0-9._%+-]*@[A-Z0-9-]+(?:\.[A-Z0-9-]+)*\.[A-Z]{2,}\b", re.IGNORECASE)

# Codice fiscale: valore dei caratteri in posizione dispari (D.M. 23/12/1976).
CF_ODD = dict(zip("0123456789", (1, 0, 5, 7, 9, 13, 15, 17, 19, 21), strict=True)) | dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        (1, 0, 5, 7, 9, 13, 15, 17, 19, 21, 2, 4, 18, 20, 11, 3, 6, 8, 12, 14, 16, 10, 22, 25, 24, 23),
        strict=True,
    )
)


def valid_tax_code(code: str) -> bool:
    total = sum(
        CF_ODD[char] if index % 2 == 0 else (int(char) if char.isdigit() else ord(char) - ord("A"))
        for index, char in enumerate(code[:15])
    )
    return chr(ord("A") + total % 26) == code[15]


def valid_vat(code: str) -> bool:
    total = sum(
        digit if index % 2 == 0 else sum(divmod(digit * 2, 10)) for index, digit in enumerate(map(int, code))
    )
    return total % 10 == 0 and code != "0" * 11


def valid_iban(code: str) -> bool:
    return int("".join(str(int(char, 36)) for char in code[4:] + code[:4])) % 97 == 1


def find_tax_codes(text: str) -> Iterator[Span]:
    for match in CF_PATTERN.finditer(text):
        code = match.group().upper()
        yield Span("codice_fiscale", code, match.start(), match.end(), valid_tax_code(code))


def find_ibans(text: str) -> Iterator[Span]:
    for match in IBAN_PATTERN.finditer(text):
        code = match.group().replace(" ", "").upper()
        yield Span("iban", code, match.start(), match.end(), valid_iban(code))


def find_vat_numbers(text: str) -> Iterator[Span]:
    """11 cifre sono poche per riconoscerla: senza «P.IVA» davanti servono le cifre di controllo."""
    for match in VAT_PATTERN.finditer(text):
        valid = valid_vat(match.group(1))
        before = text[max(0, match.start() - VAT_CONTEXT_CHARS) : match.start()]
        if valid or VAT_CONTEXT.search(before):
            yield Span("partita_iva", match.group(1), match.start(), match.end(), valid)


def find_emails(text: str) -> Iterator[Span]:
    for match in EMAIL_PATTERN.finditer(text):
        yield Span("email", match.group(), match.start(), match.end())


CODE_FINDERS: dict[EntityType, Callable[[str], Iterable[Span]]] = {
    "codice_fiscale": find_tax_codes,
    "iban": find_ibans,
    "partita_iva": find_vat_numbers,
    "email": find_emails,
}

# Date e importi li trova il modello, anche scritti a parole; queste espressioni recuperano
# quelli di forma regolare che gli sfuggono.
DATE_PATTERN = re.compile(
    r"(?<![0-9./-])(?:0?[1-9]|[12][0-9]|3[01])([./-])(?:0?[1-9]|1[0-2])\1(?:[0-9]{4}|[0-9]{2})(?![0-9/-]|\.[0-9])"
)
_AMOUNT = r"[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]{1,2})?|[0-9]+(?:,[0-9]{1,2})?"
AMOUNT_PATTERN = re.compile(
    rf"(?:€|\beuro\b|\beur\b)\s?(?:{_AMOUNT})(?![0-9])|(?<![0-9.,])(?:{_AMOUNT})\s?(?:€|euro\b|eur\b)", re.IGNORECASE
)
SUPPORT_PATTERNS: dict[EntityType, re.Pattern[str]] = {"data": DATE_PATTERN, "importo": AMOUNT_PATTERN}


def find_support(text: str, kind: EntityType) -> list[Span]:
    pattern = SUPPORT_PATTERNS.get(kind)
    return [Span(kind, m.group(), m.start(), m.end()) for m in pattern.finditer(text)] if pattern else []


# --------------------------------------------------------------------------- modello


@dataclass(frozen=True)
class Window:
    """Pezzo di testo dato al modello. Valgono solo le entità con il centro in [own_start, own_end):
    ai bordi il modello vede parole tagliate, e quelle le legge intere la finestra accanto."""

    start: int
    text: str
    own_start: int
    own_end: int


def _word_start(text: str, position: int) -> int:
    """Inizio della parola che contiene ``position``."""
    while 0 < position < len(text) and not text[position - 1].isspace():
        position -= 1
    return position


def split_windows(text: str, size: int = WINDOW_CHARS, overlap: int = OVERLAP_CHARS) -> list[Window]:
    bounds: list[tuple[int, int]] = []
    start = 0
    while True:
        end = start + size
        if end >= len(text):
            bounds.append((start, len(text)))
            break
        cut = _word_start(text, end)
        end = cut if cut > start + size // 2 else end  # una «parola» lunghissima si taglia
        bounds.append((start, end))
        following = _word_start(text, end - overlap)
        start = following if following > start else end - overlap
    middles = [(nxt[0] + cur[1]) // 2 for cur, nxt in zip(bounds, bounds[1:], strict=False)]
    owned = zip([0, *middles], [*middles, len(text)], strict=True)
    return [Window(s, text[s:e], a, b) for (s, e), (a, b) in zip(bounds, owned, strict=True)]


# Un solo thread per il modello: MLX lega gli array al thread che li crea, e due documenti
# insieme non andrebbero più veloci.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gliner")


@cache
def load_model():  # -> GLiNER2
    import modello  # import lento (mlx, transformers): solo al primo uso

    started = time.monotonic()
    folder = modello.model_dir(modello.model_name())
    try:
        model = modello.load(folder)
    except modello.ModelError as e:
        raise EntityError(str(e)) from e
    log.info("modello caricato da %s in %.1f s", folder, time.monotonic() - started)
    return model


def _predict(texts: list[str], labels: list[str]) -> list[dict[str, list[dict]]]:
    return load_model().batch_extract_entities(
        texts, labels, threshold=THRESHOLD, batch_size=BATCH_SIZE, include_confidence=True, include_spans=True
    )


def predict(texts: list[str], labels: list[str]) -> list[dict[str, list[dict]]]:
    """Per ogni testo: etichetta → [{text, confidence, start, end}]."""
    try:
        return _worker.submit(_predict, texts, labels).result()
    except RuntimeError as e:  # errori di modello.py e di MLX (es. memoria)
        raise EntityError(f"estrazione non riuscita: {e}") from e


def find_with_model(text: str, types: Iterable[EntityType]) -> list[Span]:
    label_types = {label: kind for kind in types for label in LABELS.get(kind, ())}
    if not label_types:
        return []
    windows = split_windows(text)
    spans = []
    for window, found in zip(windows, predict([w.text for w in windows], list(label_types)), strict=True):
        for label, items in found.items():
            for item in items:
                # Il modello aggiunge un punto in fondo al testo: la fine può cadere oltre.
                start, end = window.start + item["start"], min(window.start + item["end"], len(text))
                if window.own_start <= (start + end) // 2 < window.own_end:
                    spans.append(Span(label_types[label], text[start:end], start, end))
    return spans


# --------------------------------------------------------------------------- insieme


def drop_overlaps(spans: Iterable[Span]) -> list[Span]:
    """Fra entità dello stesso tipo che si sovrappongono tiene la più lunga; in ordine di posizione."""
    kept: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if kept and kept[-1].overlaps(span):
            if span.end - span.start > kept[-1].end - kept[-1].start:
                kept[-1] = span
        else:
            kept.append(span)
    return kept


def find_spans(text: str, types: Iterable[EntityType]) -> dict[EntityType, list[Span]]:
    """Entità per tipo, in ordine di posizione. I codici vincono sul modello: un IBAN non è un telefono."""
    wanted = [kind for kind in ALL_TYPES if kind in set(types)]
    # I codici si cercano comunque tutti: servono a scartare gli sbagli del modello.
    codes = {kind: drop_overlaps(finder(text)) for kind, finder in CODE_FINDERS.items()}
    taken = [span for spans in codes.values() for span in spans]
    found = find_with_model(text, wanted) + [s for kind in wanted for s in find_support(text, kind)]
    found = [s for s in found if not any(s.overlaps(code) for code in taken)]
    return {kind: codes[kind] if kind in codes else drop_overlaps(s for s in found if s.type == kind) for kind in wanted}


def _key(value: str) -> str:
    """Stesso valore scritto in modi diversi: maiuscole, spazi e punteggiatura non contano."""
    return re.sub(r"[\W_]+", "", value).casefold()


def merge_values(spans: Iterable[Span]) -> list[Entity]:
    """Valori diversi in ordine di comparsa, con quante volte compaiono."""
    merged: dict[str, Entity] = {}
    for span in spans:
        value = " ".join(span.text.split())  # nei PDF un'entità può andare a capo
        key = _key(value)
        if not key:
            continue
        if key in merged:
            merged[key]["volte"] += 1
            continue
        entity = Entity(valore=value[:MAX_VALUE_CHARS], volte=1)
        if span.valid is not None:
            entity["valido"] = span.valid
        merged[key] = entity
    return list(merged.values())


def _extract(path: Path, types: Iterable[EntityType]) -> EntitiesResult:
    text = read_document(path)
    notes = []
    if len(text) > MAX_CHARS:
        notes.append(f"letti solo i primi {MAX_CHARS} caratteri su {len(text)}")
    values = {kind: merge_values(spans) for kind, spans in find_spans(text[:MAX_CHARS], types).items()}
    for kind, entities in values.items():
        if len(entities) > MAX_PER_TYPE:
            notes.append(f"{kind}: mostrati {MAX_PER_TYPE} valori su {len(entities)}")
    result = EntitiesResult(
        file=str(path),
        entita={kind: entities[:MAX_PER_TYPE] for kind, entities in values.items() if entities},
        non_trovati=[kind for kind, entities in values.items() if not entities],
        troncato=bool(notes),
    )
    if notes:
        result["nota"] = "Risultato parziale: " + "; ".join(notes) + "."
    return result


FileParam = Annotated[str, Field(description="Documento, scritto come lo dà l'utente (~ ammesso).")]
TypesParam = Annotated[
    list[EntityType] | None, Field(description="Solo questi tipi; senza, li cerca tutti.")
]


def estrai_entita(file: FileParam, tipi: TypesParam = None) -> EntitiesResult:
    """ESTRAE da un documento (testo, PDF, Word) le entità che contiene: persone, società, enti e
    tribunali, indirizzi, luoghi, date, importi, norme citate, numeri di atti e sentenze, codici
    fiscali, partite IVA, IBAN, email, telefoni. Usalo per "elenca tutte le date, gli importi, i
    telefoni...", "quali persone, società, leggi... ci sono", "chi è citato in...", "estrai i dati
    da...". Legge da sé tutto il documento: non serve leggerlo prima. Non dice a chi appartiene
    un dato."""
    try:
        path = resolve_file(file)
        log.info("estrai_entita(%s, tipi=%s)", path, tipi)
        return _extract(path, tipi or ALL_TYPES)
    except (EntityError, OSError) as e:
        raise ToolError(str(e)) from e


# Descrizione senza l'indentazione della docstring: sono token in meno nel prompt.
mcp.tool(description=inspect.cleandoc(estrai_entita.__doc__ or ""))(estrai_entita)


if __name__ == "__main__":
    mcp.run(transport="stdio")
