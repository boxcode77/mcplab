"""
Server MCP "datetime": data e ora attuali del computer e calcolatore di date.

Il modello non sa che giorno è (conosce solo la data del suo addestramento) e
sbaglia facilmente i conti sul calendario. Due tool:
  - get_current_datetime: data e ora di adesso, giorno della settimana, fuso;
  - date_calculator: giorno della settimana di una data, distanza fra due date,
    data che si ottiene aggiungendo o togliendo giorni/settimane/mesi/anni.

Trasporto: stdio. Con stdio, stdout è riservato al protocollo: niente print(),
i log vanno su stderr.
"""

__version__ = "0.1.0"  # SemVer; l'host la legge all'avvio (serverInfo.version)

import calendar
import inspect
import logging
import sys
from datetime import date, datetime, timedelta
from typing import Annotated, NotRequired, TypedDict

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [datetime-mcp] %(levelname)s %(message)s",
)
log = logging.getLogger("datetime")

# Nomi italiani fissi: non dipendono dal locale del sistema.
WEEKDAYS = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
MONTHS = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
)  # fmt: skip


class CurrentDateTime(TypedDict):
    data: str
    ora: str
    giorno_settimana: str
    data_estesa: str
    ieri: str
    domani: str
    fuso_orario: str
    scarto_utc: str
    settimana_iso: int
    giorno_dell_anno: int
    iso: str


class DateInfo(TypedDict):
    data: str  # AAAA-MM-GG
    estesa: str  # "mercoledì 9 dicembre 2026"
    giorno_settimana: str


class Difference(TypedDict):
    giorni: int  # positivo se fino_a è dopo data
    settimane_e_giorni: str
    anni_mesi_giorni: str
    verso: str  # "futuro", "passato" o "stessa data"


class Calculation(TypedDict):
    oggi: str  # sempre presente: rende evidente una `data` sbagliata
    data: DateInfo
    risultato: NotRequired[DateInfo]  # data + spostamento
    differenza: NotRequired[Difference]  # da data a fino_a


ONE_DAY = timedelta(days=1)
DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y")

mcp = MCPServer("datetime", version=__version__)


def long_date(day: date) -> str:
    """Es. "mercoledì 9 dicembre 2026"."""
    return f"{WEEKDAYS[day.weekday()]} {day.day} {MONTHS[day.month - 1]} {day.year}"


def get_current_datetime() -> CurrentDateTime:
    """Restituisce la data e l'ora ATTUALI del computer dell'utente (ora locale), con
    giorno della settimana e fuso orario.

    Tu non conosci la data di oggi: quella che ricordi è vecchia. Chiama SEMPRE questo
    tool, prima di rispondere, quando la risposta dipende dal momento attuale, ad esempio:
    - "che giorno è?", "che ore sono?", "che anno è?";
    - date relative: oggi, ieri, domani, stamattina, questa settimana, il mese scorso,
      fra 10 giorni;
    - calcoli dal presente: quanti giorni mancano a una data, età, anni trascorsi,
      scadenze e termini;
    - eventi "recenti" o "attuali", per capire quanto tempo è passato.
    Per i calcoli fra date (giorno della settimana di una data, giorni fra due date,
    data fra N giorni/mesi) usa date_calculator. Non ha parametri.
    """
    now = datetime.now().astimezone()  # ora locale con il fuso del sistema
    log.info("get_current_datetime() -> %s", now.isoformat(timespec="seconds"))
    offset = now.strftime("%z")  # es. +0100
    return CurrentDateTime(
        data=now.strftime("%Y-%m-%d"),
        ora=now.strftime("%H:%M:%S"),
        giorno_settimana=WEEKDAYS[now.weekday()],
        data_estesa=long_date(now.date()),
        # I modelli piccoli sbagliano il giorno della settimana di ieri/domani: glielo diamo.
        ieri=long_date(now.date() - ONE_DAY),
        domani=long_date(now.date() + ONE_DAY),
        fuso_orario=now.tzname() or "",
        scarto_utc=f"{offset[:3]}:{offset[3:]}",
        settimana_iso=now.isocalendar().week,
        giorno_dell_anno=now.timetuple().tm_yday,
        iso=now.isoformat(timespec="seconds"),
    )


# --------------------------------------------------------------------------- calcolatore


def parse_date(value: str) -> date:
    """AAAA-MM-GG oppure GG/MM/AAAA (anche con - o . come separatore)."""
    text = value.strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"data non valida: {value!r}. Usa il formato AAAA-MM-GG, es. 2026-12-25.")


def date_info(day: date) -> DateInfo:
    return DateInfo(data=day.isoformat(), estesa=long_date(day), giorno_settimana=WEEKDAYS[day.weekday()])


def add_months(day: date, months: int) -> date:
    """Sposta di mesi interi; se il giorno non esiste (31 aprile) usa l'ultimo del mese."""
    index = day.year * 12 + day.month - 1 + months
    year, month = divmod(index, 12)
    if not 1 <= year <= 9999:
        raise ValueError("risultato fuori dall'intervallo di date gestibile (anni 1-9999).")
    last = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last))


def shift(day: date, *, days: int = 0, weeks: int = 0, months: int = 0, years: int = 0) -> date:
    """Prima anni e mesi (calendario), poi settimane e giorni."""
    try:
        return add_months(day, years * 12 + months) + timedelta(days=days, weeks=weeks)
    except OverflowError as e:
        raise ValueError("risultato fuori dall'intervallo di date gestibile (anni 1-9999).") from e


def years_months_days(start: date, end: date) -> tuple[int, int, int]:
    """Distanza di calendario fra due date con start <= end."""
    months = (end.year - start.year) * 12 + end.month - start.month
    if end.day < start.day:
        months -= 1
    days = (end - add_months(start, months)).days
    return months // 12, months % 12, days


def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def difference(start: date, end: date) -> Difference:
    total = (end - start).days
    low, high = sorted((start, end))
    years, months, days = years_months_days(low, high)
    weeks, rest = divmod(abs(total), 7)
    return Difference(
        giorni=total,
        settimane_e_giorni=f"{plural(weeks, 'settimana', 'settimane')} e {plural(rest, 'giorno', 'giorni')}",
        anni_mesi_giorni=(
            f"{plural(years, 'anno', 'anni')}, {plural(months, 'mese', 'mesi')} e {plural(days, 'giorno', 'giorni')}"
        ),
        verso="futuro" if total > 0 else "passato" if total < 0 else "stessa data",
    )


DateParam = Annotated[
    str | None,
    Field(description="Data di partenza, AAAA-MM-GG (anche GG/MM/AAAA). Per partire da oggi NON passarla."),
]
EndParam = Annotated[
    str | None, Field(description="Seconda data, AAAA-MM-GG: calcola quanto manca o quanto è passato da `data`.")
]
IntParam = Annotated[int, Field(description="Da aggiungere a `data`; negativo per tornare indietro.")]


def date_calculator(
    data: DateParam = None,
    fino_a: EndParam = None,
    giorni: IntParam = 0,
    settimane: IntParam = 0,
    mesi: IntParam = 0,
    anni: IntParam = 0,
) -> Calculation:
    """Calcolatore di date preciso: usalo invece di fare i conti a mente, che porta a errori.
    - Giorno della settimana di una data: passa solo `data`.
    - Quanto manca a / quanto è passato da una data (giorni, settimane, anni-mesi-giorni):
      passa `fino_a` (e `data`, se non si parte da oggi).
    - Data dopo o prima di un intervallo ("fra 90 giorni", "3 mesi fa", "scadenza a 6 mesi"):
      passa `giorni`, `settimane`, `mesi` o `anni` (negativi per tornare indietro).
    Per i calcoli a partire da oggi ("fra 3 giorni", "quanto manca a Natale") NON passare
    `data`: il tool usa la data di oggi del computer, che tu non conosci con certezza."""
    try:
        return _calculate(data, fino_a, giorni, settimane, mesi, anni)
    except ValueError as e:
        # Solo ToolError arriva al modello con il suo messaggio; ogni altra eccezione
        # diventa un generico "Error executing tool" e il modello non sa come correggersi.
        raise ToolError(str(e)) from e


def _calculate(data: str | None, fino_a: str | None, giorni: int, settimane: int, mesi: int, anni: int) -> Calculation:
    start = parse_date(data) if data else date.today()
    log.info("date_calculator(data=%s, fino_a=%s, g=%s, s=%s, m=%s, a=%s)", start, fino_a, giorni, settimane, mesi, anni)
    result = Calculation(oggi=long_date(date.today()), data=date_info(start))
    if giorni or settimane or mesi or anni:
        result["risultato"] = date_info(shift(start, days=giorni, weeks=settimane, months=mesi, years=anni))
    if fino_a:
        result["differenza"] = difference(start, parse_date(fino_a))
    return result


# Descrizioni senza l'indentazione delle docstring: sono token in meno nel prompt.
for _tool in (get_current_datetime, date_calculator):
    mcp.tool(description=inspect.cleandoc(_tool.__doc__ or ""))(_tool)


if __name__ == "__main__":
    mcp.run(transport="stdio")
