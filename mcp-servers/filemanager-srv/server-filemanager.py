"""
Server MCP "filemanager": cartelle e file sul disco (l'unico server che può scrivere).

Tool:
  - inventario_per_tipo: legge una cartella con tutte le sottocartelle e conta i file per
    tipo (estensione) con le dimensioni; a richiesta li elenca;
  - copia_per_tipo: copia i file di uno o più tipi, cercati anche nelle sottocartelle,
    direttamente nella cartella di destinazione (senza sottocartelle). Senza esegui=true
    mostra solo cosa farebbe.

Regole della copia (prese da Privilex, 0-preparation): un nome usato una volta resta com'è;
nomi uguali prendono davanti il nome della loro cartella (``Causa Rossi/ricorso.pdf`` →
``causa_rossi_ricorso.pdf``) e, se serve ancora, tutto il percorso o un contatore (``_2``).
Non si sovrascrive mai: un file identico già nella destinazione si lascia ("già presente"),
uno diverso con lo stesso nome fa prendere un contatore al nuovo. L'elenco di ciò che è
stato fatto va in un registro accanto alla destinazione.

Lavora solo dentro le cartelle permesse (FILE_ROOTS, separate da «:»): senza, ogni tool
risponde con un errore. File e cartelle nascosti, file di sistema (.DS_Store, Thumbs.db,
``._*``, ``~$*``) e collegamenti simbolici si saltano.

Trasporto: stdio. Con stdio, stdout è riservato al protocollo: niente print(),
i log vanno su stderr.
"""

__version__ = "0.1.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import filecmp
import inspect
import logging
import os
import re
import shutil
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, NotRequired, TypedDict

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [filemanager-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("filemanager")

ROOTS_VAR = "FILE_ROOTS"
SYSTEM_FILES = frozenset({".ds_store", "thumbs.db", "desktop.ini"})
SYSTEM_PREFIXES = ("._", "~$")
NO_EXTENSION = "(senza estensione)"
LIST_DEFAULT = 50  # file elencati al massimo nei risultati
LIST_MAX = 500
MAX_COPY = 10_000  # oltre, quasi certamente la cartella sbagliata
LOG_PREFIX = "copia"
SEPARATOR = "_"
NOT_WORD = re.compile(r"[^a-z0-9]+")
FALLBACK_PREFIX = "cartella"
SIZE_UNITS = ("byte", "KB", "MB", "GB", "TB")

mcp = MCPServer("filemanager", version=__version__)


# --------------------------------------------------------------------------- tipi


class TypeCount(TypedDict):
    tipo: str
    file: int
    dimensione: str
    byte: int


class InventoryResult(TypedDict):
    cartella: str
    file_totali: int
    dimensione_totale: str
    sottocartelle: int
    per_tipo: list[TypeCount]  # dal tipo più numeroso
    file: NotRequired[dict[str, list[str]]]  # per tipo, percorsi relativi alla cartella
    troncato: NotRequired[bool]  # True: l'elenco dei file non è completo


class Outcome(StrEnum):
    PLANNED = "da copiare"
    COPIED = "copiato"
    PRESENT = "già presente"
    FAILED = "non riuscito"


class CopiedFile(TypedDict):
    origine: str  # relativo alla sorgente
    nome: str  # nella destinazione
    esito: str


class CopyResult(TypedDict):
    sorgente: str
    destinazione: str
    tipi: list[str]
    eseguita: bool
    file_trovati: int
    per_tipo: dict[str, int]
    rinominati: int  # file che nella destinazione hanno un nome diverso dall'originale
    file: list[CopiedFile]
    troncato: bool  # True: l'elenco dei file non è completo (i conteggi sì)
    esiti: NotRequired[dict[str, int]]
    registro: NotRequired[str]
    nota: NotRequired[str]


class FileManagerError(ValueError):
    pass


# --------------------------------------------------------------------------- percorsi


def allowed_roots() -> list[Path]:
    """Cartelle permesse da FILE_ROOTS (lette a ogni chiamata: la config può cambiare)."""
    raw = os.environ.get(ROOTS_VAR, "")
    roots = [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    if not roots:
        raise FileManagerError(f"nessuna cartella permessa: imposta {ROOTS_VAR} nella configurazione del server.")
    return roots


def is_allowed(path: Path) -> bool:
    return any(path.is_relative_to(root) for root in allowed_roots())


def resolve_path(value: str, *, must_exist: bool = True) -> Path:
    """Percorso assoluto (o relativo alla prima cartella permessa), solo dentro FILE_ROOTS."""
    roots = allowed_roots()
    path = Path(value.strip()).expanduser()
    path = (path if path.is_absolute() else roots[0] / path).resolve()
    if not is_allowed(path):
        allowed = ", ".join(str(r) for r in roots)
        raise FileManagerError(f"{path} è fuori dalle cartelle permesse ({allowed}).")
    if must_exist and not path.exists():
        raise FileManagerError(f"{path} non esiste.")
    return path


def folder(value: str) -> Path:
    path = resolve_path(value)
    if not path.is_dir():
        raise FileManagerError(f"{path} non è una cartella.")
    return path


def is_skipped(name: str) -> bool:
    """Nascosti e file di sistema (.DS_Store, Thumbs.db, compagni ``._`` di macOS, ``~$`` di Office)."""
    return name.startswith(".") or name.lower() in SYSTEM_FILES or name.startswith(SYSTEM_PREFIXES)


def walk(source: Path, exclude: Path | None = None) -> Iterator[tuple[Path, list[str]]]:
    """(cartella, nomi dei file) sotto ``source``, in ordine, senza ``exclude`` e senza
    nascosti; i collegamenti simbolici non si seguono."""
    for current, dirs, files in os.walk(source):
        here = Path(current)
        dirs[:] = sorted(d for d in dirs if not is_skipped(d) and here / d != exclude)
        names = sorted(f for f in files if not is_skipped(f) and not (here / f).is_symlink())
        yield here, names


def file_type(name: str) -> str:
    """``Ricorso.PDF`` → ``pdf``; senza estensione → NO_EXTENSION."""
    suffix = PurePosixPath(name).suffix.lower().lstrip(".")
    return suffix or NO_EXTENSION


def wanted_types(types: Iterable[str]) -> frozenset[str]:
    """``pdf``, ``.PDF``, ``*.pdf`` → ``pdf``."""
    cleaned = {t.strip().lstrip("*").lstrip(".").lower() for t in types}
    cleaned.discard("")
    if not cleaned:
        raise FileManagerError("indica almeno un tipo di file, es. ['pdf'].")
    return frozenset(cleaned)


def human_size(size: int) -> str:
    """1234567 → ``1,2 MB`` (virgola decimale italiana)."""
    value, unit = float(size), 0
    while value >= 1024 and unit < len(SIZE_UNITS) - 1:
        value, unit = value / 1024, unit + 1
    text = f"{value:.0f}" if unit == 0 else f"{value:.1f}".replace(".", ",")
    return f"{text} {SIZE_UNITS[unit]}"


def limit_list(value: int) -> int:
    return max(1, min(value, LIST_MAX))


# --------------------------------------------------------------------------- inventario


def _inventory(source: Path, types: frozenset[str] | None, list_files: bool, limit: int) -> InventoryResult:
    counts: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    listed: dict[str, list[str]] = defaultdict(list)
    folders = shown = 0
    truncated = False
    for current, names in walk(source):
        folders += current != source
        for name in names:
            kind = file_type(name)
            if types is not None and kind not in types:
                continue
            counts[kind] += 1
            sizes[kind] += _size(current / name)
            if list_files and shown < limit:
                listed[kind].append((current / name).relative_to(source).as_posix())
                shown += 1
            elif list_files:
                truncated = True
    total = sum(sizes.values())
    result = InventoryResult(
        cartella=str(source), file_totali=sum(counts.values()), dimensione_totale=human_size(total),
        sottocartelle=folders,
        per_tipo=[TypeCount(tipo=k, file=n, dimensione=human_size(sizes[k]), byte=sizes[k])
                  for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))],
    )  # fmt: skip
    if list_files:
        result["file"] = dict(listed)
        result["troncato"] = truncated
    return result


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


FolderParam = Annotated[str, Field(description="Cartella da esaminare, percorso assoluto.")]
TypesFilterParam = Annotated[
    list[str] | None, Field(description="Solo questi tipi (estensioni senza punto), es. ['pdf', 'md']. Assente: tutti.")
]
ListParam = Annotated[bool, Field(description="true per avere anche l'elenco dei file, divisi per tipo.")]
LimitParam = Annotated[int, Field(ge=1, le=LIST_MAX, description="Numero massimo di file elencati.")]


def inventario_per_tipo(
    cartella: FolderParam,
    tipi: TypesFilterParam = None,
    elenca_file: ListParam = False,
    max_file: LimitParam = LIST_DEFAULT,
) -> InventoryResult:
    """Esamina una cartella e tutte le sue sottocartelle e conta i file per tipo
    (estensione: pdf, md, txt, docx...), con numero e dimensione per tipo e in totale.
    Con `elenca_file` restituisce anche i percorsi dei file, divisi per tipo; con `tipi`
    considera solo quei tipi. Non modifica niente."""
    try:
        source = folder(cartella)
        log.info("inventario_per_tipo(%s, tipi=%s)", source, tipi)
        types = wanted_types(tipi) if tipi else None
        return _inventory(source, types, elenca_file, limit_list(max_file))
    except (FileManagerError, OSError) as e:
        raise ToolError(str(e)) from e


# --------------------------------------------------------------------------- nomi piatti


def slug(text: str) -> str:
    """``Causa Rossi – 2023`` → ``causa_rossi_2023``: niente accenti, minuscole, trattini bassi."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return NOT_WORD.sub(SEPARATOR, plain.lower()).strip(SEPARATOR) or FALLBACK_PREFIX


def flat_names(paths: Sequence[PurePosixPath], source_name: str) -> list[str]:
    """Un nome unico per ogni percorso (relativo alla sorgente), nello stesso ordine.

    Un nome usato una volta resta com'è. Se più file hanno lo stesso nome (anche solo
    maiuscole diverse: macOS non le distingue) **tutti** prendono davanti il nome della
    loro cartella; se anche le cartelle si chiamano uguali, tutto il percorso. I file in
    cima prendono il nome della sorgente. Un contatore risolve ciò che resta uguale."""
    clashing = _clashes(path.name for path in paths)
    names = [path.name for path in paths]
    by_folder = [_prefixed(path, (path.parent.name,), source_name) for path in paths]
    still = _clashes(by_folder[i] for i, n in enumerate(names) if n.casefold() in clashing)
    for i, path in enumerate(paths):
        if names[i].casefold() not in clashing:
            continue
        names[i] = by_folder[i]
        if by_folder[i].casefold() in still:
            names[i] = _prefixed(path, path.parent.parts, source_name)
    return _numbered(names)


def free_name(name: str, taken: Collection[str]) -> str:
    """``name`` o, se è preso (maiuscole ignorate), ``nome_2.ext``, ``nome_3.ext``…"""
    used = {t.casefold() for t in taken}
    candidate, counter = name, 1
    while candidate.casefold() in used:
        counter += 1
        path = PurePosixPath(name)
        candidate = f"{path.stem}{SEPARATOR}{counter}{path.suffix}"
    return candidate


def _clashes(names: Iterable[str]) -> set[str]:
    counts = Counter(name.casefold() for name in names)
    return {name for name, count in counts.items() if count > 1}


def _prefixed(path: PurePosixPath, folders: Sequence[str], source_name: str) -> str:
    words = [slug(f) for f in folders if f] or [slug(source_name)]
    return SEPARATOR.join([*words, path.name])


def _numbered(names: list[str]) -> list[str]:
    unique: list[str] = []
    for name in names:
        unique.append(free_name(name, unique))
    return unique


# --------------------------------------------------------------------------- copia


@dataclass(frozen=True)
class Planned:
    source: PurePosixPath  # relativo alla sorgente
    name: str  # nella destinazione


def plan_copy(source: Path, destination: Path, types: frozenset[str]) -> list[Planned]:
    """File di quei tipi sotto ``source`` (non sotto ``destination``) e il loro nome piatto."""
    if source == destination:
        raise FileManagerError("sorgente e destinazione sono la stessa cartella.")
    if destination.exists() and not destination.is_dir():
        raise FileManagerError(f"{destination} non è una cartella.")
    found = [
        PurePosixPath((current / name).relative_to(source).as_posix())
        for current, names in walk(source, exclude=destination)
        for name in names
        if file_type(name) in types
    ]
    if len(found) > MAX_COPY:
        raise FileManagerError(f"{len(found)} file da copiare: troppi (massimo {MAX_COPY}). Scegli una cartella più piccola.")
    return [Planned(p, n) for p, n in zip(found, flat_names(found, source.name), strict=True)]


def place(original: Path, destination: Path, name: str) -> tuple[Outcome, str]:
    """Copia senza mai sovrascrivere; un file identico già presente si lascia."""
    target = destination / name
    try:
        if target.exists() and filecmp.cmp(original, target, shallow=False):
            return Outcome.PRESENT, target.name
        if target.exists():
            target = destination / free_name(name, [p.name for p in destination.iterdir()])
        shutil.copy2(original, target)  # tiene le date dell'originale
        return Outcome.COPIED, target.name
    except OSError:  # un file che non si copia non ferma gli altri
        log.warning("copia non riuscita: %s", original, exc_info=True)
        return Outcome.FAILED, target.name


def log_path(destination: Path, now: datetime) -> Path:
    """Accanto alla destinazione (dentro finirebbe fra i file copiati), se è permesso."""
    name = f"{LOG_PREFIX}_{destination.name}_{now:%Y%m%d-%H%M%S}.md"
    return destination.parent / name if is_allowed(destination.parent) else destination / name


def write_log(source: Path, destination: Path, rows: list[CopiedFile]) -> Path:
    now = datetime.now()
    path = log_path(destination, now)
    lines = [
        f"# Copia in {destination.name}", "",
        f"- Sorgente: `{source}`", f"- Destinazione: `{destination}`", f"- Data: {now:%Y-%m-%d %H:%M}", "",
        "| Originale | Nome nella destinazione | Esito |", "|---|---|---|",
        *(f"| {r['origine']} | {r['nome']} | {r['esito']} |" for r in rows),
    ]  # fmt: skip
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _copy(source: Path, destination: Path, types: frozenset[str], execute: bool, limit: int) -> CopyResult:
    planned = plan_copy(source, destination, types)
    rows = [CopiedFile(origine=p.source.as_posix(), nome=p.name, esito=Outcome.PLANNED) for p in planned]
    if execute:
        destination.mkdir(parents=True, exist_ok=True)
        for row, item in zip(rows, planned, strict=True):
            outcome, row["nome"] = place(source / item.source, destination, item.name)
            row["esito"] = outcome
    result = CopyResult(
        sorgente=str(source), destinazione=str(destination), tipi=sorted(types), eseguita=execute,
        file_trovati=len(planned), per_tipo=dict(Counter(file_type(p.name) for p in planned)),
        rinominati=sum(r["nome"] != PurePosixPath(r["origine"]).name for r in rows),
        file=rows[:limit], troncato=len(rows) > limit,
    )  # fmt: skip
    if not execute:
        result["nota"] = (
            "Anteprima: niente è stato copiato. Mostra all'utente quanti file verrebbero copiati e "
            "con quali nomi, e chiedigli se procedere; se conferma, richiama il tool con esegui=true."
        )
    elif planned:
        result["esiti"] = dict(Counter(str(r["esito"]) for r in rows))
        result["registro"] = str(write_log(source, destination, rows))
    return result


SourceParam = Annotated[str, Field(description="Cartella in cui cercare i file (anche nelle sottocartelle), percorso assoluto.")]
TypesParam = Annotated[list[str], Field(description="Tipi da copiare (estensioni senza punto), es. ['pdf'] o ['md', 'txt'].")]
DestinationParam = Annotated[
    str, Field(description="Cartella in cui mettere tutti i file, senza sottocartelle; se non esiste viene creata.")
]
ExecuteParam = Annotated[
    bool, Field(description="false: mostra solo cosa verrebbe copiato. true: copia davvero (solo se l'utente lo ha chiesto).")
]


def copia_per_tipo(
    sorgente: SourceParam,
    tipi: TypesParam,
    destinazione: DestinationParam,
    esegui: ExecuteParam = False,
    max_file: LimitParam = LIST_DEFAULT,
) -> CopyResult:
    """Copia i file di uno o più tipi (es. tutti i pdf) da una cartella e da tutte le sue
    sottocartelle direttamente nella cartella di destinazione, senza ricreare le
    sottocartelle. Gli originali restano dove sono; niente viene sovrascritto: i nomi
    uguali prendono davanti il nome della cartella d'origine.
    Prima chiamalo con esegui=false e mostra all'utente cosa verrebbe copiato; usa
    esegui=true solo dopo che l'utente ha confermato."""
    try:
        source = folder(sorgente)
        target = resolve_path(destinazione, must_exist=False)
        log.info("copia_per_tipo(%s -> %s, tipi=%s, esegui=%s)", source, target, tipi, esegui)
        return _copy(source, target, wanted_types(tipi), esegui, limit_list(max_file))
    except (FileManagerError, OSError) as e:
        raise ToolError(str(e)) from e


# Descrizioni senza l'indentazione delle docstring: sono token in meno nel prompt.
for _tool in (inventario_per_tipo, copia_per_tipo):
    mcp.tool(description=inspect.cleandoc(_tool.__doc__ or ""))(_tool)


if __name__ == "__main__":
    mcp.run(transport="stdio")
