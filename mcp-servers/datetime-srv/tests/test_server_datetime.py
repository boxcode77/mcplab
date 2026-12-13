"""Test del server datetime senza modello: funzioni pure e tool via MCPServer."""

from datetime import date, timedelta

import pytest
from mcp import Client

# ----------------------------------------------------------------- parse_date


@pytest.mark.parametrize("text", ["2026-12-25", "25/12/2026", "25-12-2026", "25.12.2026", " 2026-12-25 "])
def test_parse_date_formats(srv, text):
    assert srv.parse_date(text) == date(2026, 12, 25)


@pytest.mark.parametrize("text", ["2026-02-30", "domani", "12/25/2026", ""])
def test_parse_date_invalid(srv, text):
    with pytest.raises(ValueError, match="AAAA-MM-GG"):
        srv.parse_date(text)


# ----------------------------------------------------------------- mesi e spostamenti


@pytest.mark.parametrize(
    ("start", "months", "expected"),
    [
        (date(2026, 1, 31), 1, date(2026, 2, 28)),  # fine mese
        (date(2024, 1, 31), 1, date(2024, 2, 29)),  # bisestile
        (date(2026, 3, 31), -1, date(2026, 2, 28)),
        (date(2026, 12, 9), 1, date(2027, 1, 9)),  # cambio d'anno
        (date(2026, 1, 15), -13, date(2024, 12, 15)),
    ],
)
def test_add_months(srv, start, months, expected):
    assert srv.add_months(start, months) == expected


def test_shift_days_and_weeks(srv):
    assert srv.shift(date(2026, 12, 9), days=90) == date(2027, 3, 9)
    assert srv.shift(date(2026, 12, 9), weeks=-2, days=-1) == date(2026, 11, 24)
    assert srv.shift(date(2024, 2, 29), years=1) == date(2025, 2, 28)


def test_shift_out_of_range(srv):
    with pytest.raises(ValueError, match="intervallo"):
        srv.shift(date(9999, 12, 1), months=1)
    with pytest.raises(ValueError, match="intervallo"):
        srv.shift(date(9999, 12, 30), days=5)


# ----------------------------------------------------------------- differenze


def test_difference_future(srv):
    d = srv.difference(date(2026, 12, 9), date(2026, 12, 25))
    assert d == {
        "giorni": 16,
        "settimane_e_giorni": "2 settimane e 2 giorni",
        "anni_mesi_giorni": "0 anni, 0 mesi e 16 giorni",
        "verso": "futuro",
    }


def test_difference_past_and_singulars(srv):
    d = srv.difference(date(2026, 12, 9), date(2025, 11, 1))
    assert d["giorni"] == -403
    assert d["verso"] == "passato"
    assert d["anni_mesi_giorni"] == "1 anno, 1 mese e 8 giorni"
    assert d["settimane_e_giorni"] == "57 settimane e 4 giorni"


def test_difference_same_day(srv):
    assert srv.difference(date(2026, 1, 1), date(2026, 1, 1))["verso"] == "stessa data"


def test_years_months_days_from_leap_day(srv):
    assert srv.years_months_days(date(2000, 2, 29), date(2026, 12, 9)) == (26, 9, 10)


# ----------------------------------------------------------------- tool


def test_weekday_of_fixed_date(srv):
    out = srv.date_calculator(data="1946-06-02")
    assert out["data"] == {"data": "1946-06-02", "estesa": "domenica 2 giugno 1946", "giorno_settimana": "domenica"}
    assert set(out) == {"oggi", "data"}  # niente risultato né differenza se non richiesti


def test_calculator_defaults_to_today(srv):
    today = date.today()
    out = srv.date_calculator(giorni=1, fino_a=(today + timedelta(days=10)).isoformat())
    assert out["data"]["data"] == today.isoformat()
    assert out["oggi"] == srv.long_date(today)
    assert out["risultato"]["data"] == (today + timedelta(days=1)).isoformat()
    assert out["differenza"]["giorni"] == 10


def test_calculator_shift_and_difference(srv):
    out = srv.date_calculator(data="09/12/2026", mesi=6, fino_a="2026-12-25")
    assert out["risultato"]["estesa"] == "mercoledì 9 giugno 2027"
    assert out["differenza"]["giorni"] == 16


def test_current_datetime_is_consistent(srv):
    out = srv.get_current_datetime()
    today = date.fromisoformat(out["data"])
    assert out["domani"] == srv.long_date(today + timedelta(days=1))
    assert out["ieri"] == srv.long_date(today - timedelta(days=1))
    assert out["giorno_settimana"] == srv.WEEKDAYS[today.weekday()]


# ----------------------------------------------------------------- via MCPServer (come li vede l'host)


async def test_tools_are_registered_with_clean_descriptions(srv):
    tools = {t.name: t for t in await srv.mcp.list_tools()}
    assert set(tools) == {"get_current_datetime", "date_calculator"}
    calc = tools["date_calculator"]
    assert not calc.description.startswith(" ") and "\n    " not in calc.description
    props = calc.input_schema["properties"]
    assert set(props) == {"data", "fino_a", "giorni", "settimane", "mesi", "anni"}
    assert all(p.get("description") for p in props.values())
    assert "required" not in calc.input_schema or not calc.input_schema["required"]


async def test_call_tool_result_and_error(srv):
    """Con un client MCP in memoria: l'errore deve arrivare con il suo messaggio."""
    async with Client(srv.mcp) as client:
        ok = await client.call_tool("date_calculator", {"data": "2026-12-25"})
        assert not ok.is_error
        assert ok.structured_content["data"]["giorno_settimana"] == "venerdì"

        bad = await client.call_tool("date_calculator", {"data": "31/02/2026"})
        assert bad.is_error
        assert "AAAA-MM-GG" in bad.content[0].text
