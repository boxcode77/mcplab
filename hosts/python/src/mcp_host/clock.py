"""Data e ora attuali da aggiungere in coda a ogni domanda dell'utente.

Il modello non sa che giorno è. Metterlo nel system prompt costerebbe caro: il system
prompt sta prima delle definizioni dei tool, e ogni sua modifica obbliga l'engine a
rielaborare tutto il prompt (30-60 s sul Mac M1). In coda all'ultimo messaggio invece
la cache del prefisso resta valida e costa una ventina di token.
"""

from datetime import datetime

# Nomi italiani fissi: non dipendono dal locale del sistema.
WEEKDAYS = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
MONTHS = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
)  # fmt: skip

NOW_LABEL = "Data e ora attuali"  # citato anche in config.SERVICE_INSTRUCTIONS


def now_stamp(now: datetime | None = None) -> str:
    """Es. "[Data e ora attuali: giovedì 10 dicembre 2026, 10:15 (CET)]"."""
    now = (now or datetime.now()).astimezone()
    day = f"{WEEKDAYS[now.weekday()]} {now.day} {MONTHS[now.month - 1]} {now.year}"
    zone = f" ({now.tzname()})" if now.tzname() else ""
    return f"[{NOW_LABEL}: {day}, {now:%H:%M}{zone}]"


def user_message(text: str, now: datetime | None = None, attachment: str | None = None) -> dict:
    """Messaggio utente con data e ora in coda. Resta così in cronologia: i messaggi
    vecchi tengono la loro data e il prefisso già elaborato non cambia.
    `attachment` (es. risultati di /ricerca) va fra la domanda e il timbro: vicino alla
    domanda, dove il modello lo nota di più."""
    parts = [text, attachment, now_stamp(now)]
    return {"role": "user", "content": "\n\n".join(p for p in parts if p)}
