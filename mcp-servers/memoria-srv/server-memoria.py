"""
Server MCP "memoria": archivio di testi da ritrovare più avanti (leggi, risposte, note).

Ogni ricordo è salvato intero, con titolo, fonte, etichette e domanda d'origine, e diviso
in passaggi di qualche centinaio di parole indicizzati con SQLite FTS5 (ranking BM25):
la ricerca, quando ci sarà, restituirà il passaggio giusto invece del documento intero.
Lo stesso testo salvato due volte non si duplica (impronta SHA-256).

Tool:
  - memorizza: salva un testo con i suoi dati;
  - cerca: i passaggi più pertinenti a una frase (BM25, titolo ed etichette pesano di più);
  - dimentica: elimina un ricordo e i suoi passaggi.

Pensato per essere usato dall'utente tramite l'host (pulsante «Memorizza», /memorizza),
non necessariamente dal modello. Database: MEMORIA_DB (default data/memoria.db accanto
a questo file).

Trasporto: stdio. Con stdio, stdout è riservato al protocollo: niente print(),
i log vanno su stderr.
"""

__version__ = "0.1.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import hashlib
import logging
import os
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [memoria-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("memoria")

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "memoria.db"
PASSAGE_CHARS = 1200  # lunghezza indicativa di un passaggio
MAX_TEXT_CHARS = 2_000_000  # oltre, quasi certamente un errore (un file binario, un dump)
SEARCH_DEFAULT = 5  # passaggi restituiti da cerca
SEARCH_MAX = 20
# Pesi BM25 delle colonne di passaggi_fts (testo, titolo, etichette): titolo ed etichette
# sono scritti dall'utente apposta per ritrovare il ricordo.
BM25_WEIGHTS = (1.0, 4.0, 3.0)
WORD = re.compile(r"\w+")
VOWELS = "aeiou"
STEM_MIN_LEN = 5  # da qui in su si toglie la vocale finale: legge/leggi -> legg*
# Parole troppo comuni per aiutare la ricerca (articoli, preposizioni, congiunzioni, ...).
STOPWORDS = frozenset(
    "a ad agli ai al all alla alle allo anche avere che chi ci col come con cosa cui da dai dal dalla "
    "dalle dei del della delle dello di dove e ed è era essere fra gli ha hanno ho i il in io la le lo "
    "ma mi ne negli nei nel nella nelle non o per perché più quale quali quando quanto quella quelle "
    "quello quelli questa queste questo questi se si sia siamo sono su sui sul sulla sulle tra un una "
    "uno vi".split()
)
SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS ricordi (
    id INTEGER PRIMARY KEY AUTOINCREMENT,  -- un id eliminato non torna a un altro ricordo
    titolo TEXT NOT NULL DEFAULT '',
    fonte TEXT NOT NULL DEFAULT '',
    etichette TEXT NOT NULL DEFAULT '',
    domanda TEXT NOT NULL DEFAULT '',
    testo TEXT NOT NULL,
    impronta TEXT NOT NULL UNIQUE,
    creato TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS passaggi (
    id INTEGER PRIMARY KEY,
    ricordo_id INTEGER NOT NULL REFERENCES ricordi(id) ON DELETE CASCADE,
    ordine INTEGER NOT NULL,
    testo TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passaggi_ricordo ON passaggi(ricordo_id);
-- rowid = passaggi.id; titolo ed etichette ripetuti per pesarli nella ricerca
CREATE VIRTUAL TABLE IF NOT EXISTS passaggi_fts USING fts5(
    testo, titolo, etichette, tokenize = 'unicode61 remove_diacritics 2'
);
"""


class Saved(TypedDict):
    id: int
    passaggi: int
    caratteri: int
    gia_presente: bool  # lo stesso testo c'era già: nessun duplicato


class Hit(TypedDict):
    id: int  # ricordo
    passaggio: int  # posizione del passaggio nel ricordo (da 0)
    titolo: str
    fonte: str
    etichette: str
    creato: str
    testo: str  # il passaggio
    punteggio: float  # BM25: più alto = più pertinente


class Found(TypedDict):
    cercato: str  # la query FTS5 usata, per capire cosa è stato cercato
    risultati: list[Hit]


class Forgotten(TypedDict):
    id: int
    titolo: str
    passaggi: int


# --------------------------------------------------------------------------- passaggi


def split_passages(text: str, limit: int = PASSAGE_CHARS) -> list[str]:
    """Paragrafi raggruppati fino a `limit` caratteri; un paragrafo troppo lungo si
    divide per frasi, e una frase troppo lunga a pezzi fissi."""
    pieces: list[str] = []
    for paragraph in PARAGRAPH_BREAK.split(text.strip()):
        paragraph = paragraph.strip()
        if len(paragraph) <= limit:
            pieces.append(paragraph)
            continue
        for sentence in SENTENCE_END.split(paragraph):
            pieces += [sentence[i : i + limit] for i in range(0, len(sentence), limit)]
    return _pack([p for p in pieces if p], limit)


def _pack(pieces: list[str], limit: int) -> list[str]:
    passages: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > limit:
            passages.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    return passages + [current] if current else passages


def build_match(text: str) -> str | None:
    """Frase libera -> query FTS5 sicura: parole fra virgolette in OR, senza parole vuote,
    con radice leggera (vocale finale tolta) e ricerca per prefisso. None se non resta nulla."""
    terms: list[str] = []
    for word in WORD.findall(text.lower()):
        if word in STOPWORDS or len(word) < 2:
            continue
        stem = word[:-1] if len(word) >= STEM_MIN_LEN and word[-1] in VOWELS else word
        if (term := f'"{stem}"*') not in terms:
            terms.append(term)
    return " OR ".join(terms) or None


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- archivio


class Store:
    """Archivio SQLite: ricordi interi, passaggi e indice FTS5."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    def save(self, text: str, *, title: str = "", source: str = "", tags: str = "", question: str = "") -> Saved:
        text = text.strip()
        mark = fingerprint(text)
        if row := self.db.execute("SELECT id FROM ricordi WHERE impronta = ?", (mark,)).fetchone():
            count = self.db.execute("SELECT COUNT(*) FROM passaggi WHERE ricordo_id = ?", row).fetchone()[0]
            return Saved(id=row[0], passaggi=count, caratteri=len(text), gia_presente=True)
        passages = split_passages(text)
        with self.db:  # tutto o niente
            cur = self.db.execute(
                "INSERT INTO ricordi (titolo, fonte, etichette, domanda, testo, impronta, creato) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (title, source, tags, question, text, mark, datetime.now().astimezone().isoformat(timespec="seconds")),
            )
            memory_id = cur.lastrowid
            for order, passage in enumerate(passages):
                pid = self.db.execute(
                    "INSERT INTO passaggi (ricordo_id, ordine, testo) VALUES (?, ?, ?)", (memory_id, order, passage)
                ).lastrowid
                self.db.execute(
                    "INSERT INTO passaggi_fts (rowid, testo, titolo, etichette) VALUES (?, ?, ?, ?)",
                    (pid, passage, title, tags),
                )
        return Saved(id=memory_id, passaggi=len(passages), caratteri=len(text), gia_presente=False)

    def search(self, text: str, limit: int = SEARCH_DEFAULT) -> Found:
        match = build_match(text)
        if match is None:
            return Found(cercato="", risultati=[])
        rows = self.db.execute(
            "SELECT p.ricordo_id, p.ordine, r.titolo, r.fonte, r.etichette, r.creato, p.testo, "
            "bm25(passaggi_fts, ?, ?, ?) AS rank "
            "FROM passaggi_fts JOIN passaggi p ON p.id = passaggi_fts.rowid "
            "JOIN ricordi r ON r.id = p.ricordo_id "
            "WHERE passaggi_fts MATCH ? ORDER BY rank LIMIT ?",
            (*BM25_WEIGHTS, match, limit),
        ).fetchall()
        hits = [
            Hit(id=r[0], passaggio=r[1], titolo=r[2], fonte=r[3], etichette=r[4], creato=r[5], testo=r[6],
                punteggio=round(-r[7], 6))  # bm25() di SQLite: più basso = migliore; con pochi ricordi è ~0
            for r in rows
        ]  # fmt: skip
        return Found(cercato=match, risultati=hits)

    def forget(self, memory_id: int) -> Forgotten | None:
        row = self.db.execute("SELECT titolo FROM ricordi WHERE id = ?", (memory_id,)).fetchone()
        if row is None:
            return None
        ids = [r[0] for r in self.db.execute("SELECT id FROM passaggi WHERE ricordo_id = ?", (memory_id,))]
        with self.db:
            self.db.executemany("DELETE FROM passaggi_fts WHERE rowid = ?", [(i,) for i in ids])
            self.db.execute("DELETE FROM ricordi WHERE id = ?", (memory_id,))  # passaggi: ON DELETE CASCADE
        return Forgotten(id=memory_id, titolo=row[0], passaggi=len(ids))


_store: Store | None = None


def get_store() -> Store:
    """Aperto alla prima chiamata: l'avvio del server resta immediato."""
    global _store
    if _store is None:
        path = Path(os.environ.get("MEMORIA_DB", DEFAULT_DB))
        log.info("archivio: %s", path)
        _store = Store(path)
    return _store


# --------------------------------------------------------------------------- tool

mcp = MCPServer("memoria", version=__version__)


@mcp.tool()
def memorizza(
    testo: Annotated[str, Field(description="Il testo da ricordare, intero.")],
    titolo: Annotated[str, Field(description="Titolo breve (facoltativo).")] = "",
    fonte: Annotated[str, Field(description="Da dove viene: tool e argomenti, «risposta», «nota»…")] = "",
    etichette: Annotated[str, Field(description="Parole chiave separate da virgole (facoltative).")] = "",
    domanda: Annotated[str, Field(description="La domanda da cui è nato il testo (facoltativa).")] = "",
) -> Saved:
    """Salva un testo nella memoria per ritrovarlo più avanti. Lo stesso testo non si duplica."""
    if not testo.strip():
        raise ToolError("il testo da memorizzare è vuoto")
    if len(testo) > MAX_TEXT_CHARS:
        raise ToolError(f"testo troppo lungo ({len(testo)} caratteri, massimo {MAX_TEXT_CHARS})")
    saved = get_store().save(testo, title=titolo.strip(), source=fonte.strip(), tags=etichette.strip(),
                             question=domanda.strip())  # fmt: skip
    log.info("memorizza #%s (%s passaggi, già presente: %s)", saved["id"], saved["passaggi"], saved["gia_presente"])
    return saved


@mcp.tool()
def cerca(
    testo: Annotated[str, Field(description="Cosa cercare, in parole libere.")],
    limite: Annotated[int, Field(description="Quanti passaggi restituire al massimo.", ge=1, le=SEARCH_MAX)] = SEARCH_DEFAULT,
) -> Found:
    """Cerca nella memoria i passaggi più pertinenti (BM25). Ogni risultato indica il ricordo,
    la sua fonte e il passaggio trovato."""
    if not testo.strip():
        raise ToolError("il testo da cercare è vuoto")
    found = get_store().search(testo, limite)
    log.info("cerca %r -> %s risultati", found["cercato"], len(found["risultati"]))
    return found


@mcp.tool()
def dimentica(id: Annotated[int, Field(description="Numero del ricordo da eliminare.", ge=1)]) -> Forgotten:
    """Elimina un ricordo e tutti i suoi passaggi."""
    if (forgotten := get_store().forget(id)) is None:
        raise ToolError(f"nessun ricordo con id {id}")
    log.info("dimentica #%s", id)
    return forgotten


if __name__ == "__main__":
    mcp.run()
