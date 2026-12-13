"""Test del server memoria senza modello: passaggi, archivio e tool via MCPServer."""

import pytest
from mcp import Client


@pytest.fixture
def store(srv, tmp_path, monkeypatch):
    """Archivio su file temporaneo, usato anche dai tool."""
    s = srv.Store(tmp_path / "memoria.db")
    monkeypatch.setattr(srv, "_store", s)
    return s


def fts_count(store, query: str) -> int:
    return store.db.execute("SELECT COUNT(*) FROM passaggi_fts WHERE passaggi_fts MATCH ?", (query,)).fetchone()[0]


# ----------------------------------------------------------------- passaggi


def test_short_text_is_one_passage(srv):
    assert srv.split_passages("Una riga.\n\nUn'altra riga.") == ["Una riga.\n\nUn'altra riga."]


def test_paragraphs_are_packed_up_to_the_limit(srv):
    paragraphs = [f"Paragrafo {i} " + "parola " * 30 for i in range(10)]  # ~220 caratteri l'uno
    passages = srv.split_passages("\n\n".join(paragraphs), limit=500)
    assert all(len(p) <= 500 for p in passages)
    assert len(passages) == 5
    assert "".join(passages).replace("\n\n", "") == "".join(p.strip() for p in paragraphs)


def test_long_paragraph_is_split_by_sentences_then_hard(srv):
    sentence = "Frase " + "lunga " * 20 + "fine."
    passages = srv.split_passages(" ".join([sentence] * 10) + " " + "x" * 1300, limit=400)
    assert all(len(p) <= 400 for p in passages)
    assert sum(p.count("fine.") for p in passages) == 10


# ----------------------------------------------------------------- archivio


def test_save_indexes_passages_with_title_and_tags(srv, store):
    saved = store.save("L'art. 2043 c.c. disciplina il risarcimento per fatto illecito.",
                       title="Art. 2043", tags="responsabilità, danno")  # fmt: skip
    assert saved == {"id": 1, "passaggi": 1, "caratteri": 63, "gia_presente": False}
    assert fts_count(store, "risarcimento") == 1
    assert fts_count(store, "responsabilita") == 1  # accenti ignorati
    assert fts_count(store, "titolo:2043") == 1


def test_same_text_is_not_duplicated(srv, store):
    first = store.save("Testo da ricordare.")
    again = store.save("  Testo da ricordare.\n", title="altro titolo")
    assert again["id"] == first["id"] and again["gia_presente"]
    assert store.db.execute("SELECT COUNT(*) FROM ricordi").fetchone()[0] == 1


def test_forget_removes_memory_passages_and_index(srv, store):
    saved = store.save("\n\n".join(["blocco " + "testo " * 100] * 5))
    assert saved["passaggi"] > 1
    forgotten = store.forget(saved["id"])
    assert forgotten == {"id": saved["id"], "titolo": "", "passaggi": saved["passaggi"]}
    assert store.db.execute("SELECT COUNT(*) FROM passaggi").fetchone()[0] == 0
    assert fts_count(store, "blocco") == 0
    assert store.forget(saved["id"]) is None
    assert store.save("Un ricordo nuovo.")["id"] == saved["id"] + 1  # l'id eliminato non si riusa


# ----------------------------------------------------------------- ricerca


@pytest.mark.parametrize(
    "text, expected",
    [
        ("leggi", '"legg"*'),
        ("Il risarcimento del danno", '"risarciment"* OR "dann"*'),
        ("art. 2043 art", '"art"* OR "2043"*'),
        ("di il che è", None),
    ],
)
def test_build_match(srv, text, expected):
    assert srv.build_match(text) == expected


def test_search_finds_word_forms_and_skips_stopwords(srv, store):
    store.save("La legge sul risarcimento dei danni da fatto illecito.", title="Art. 2043")
    store.save("Ricetta: radicchio di Treviso alla griglia.", title="Cucina")
    found = store.search("Cosa dicono le leggi sul risarcimento?")
    assert [h["titolo"] for h in found["risultati"]] == ["Art. 2043"]
    assert found["risultati"][0]["punteggio"] >= 0  # con due soli ricordi l'IDF di BM25 è quasi zero


def test_title_and_tags_weigh_more_than_text(srv, store):
    store.save("Appunti vari: si parla anche di radicchio, tra le altre cose.", title="Varie")
    store.save("Piatto tipico trevigiano alla griglia.", title="Radicchio", tags="cucina, radicchio")
    hits = store.search("radicchio")["risultati"]
    assert [h["titolo"] for h in hits] == ["Radicchio", "Varie"]


def test_search_returns_the_matching_passage(srv, store):
    paragraphs = [f"Paragrafo {i}: " + "testo generico " * 60 for i in range(5)]
    paragraphs[3] += " Qui si parla di usucapione."
    saved = store.save("\n\n".join(paragraphs))
    hits = store.search("usucapione", limit=3)["risultati"]
    assert len(hits) == 1 and hits[0]["id"] == saved["id"] and "usucapione" in hits[0]["testo"]
    assert hits[0]["passaggio"] > 0


def test_search_with_only_stopwords_finds_nothing(srv, store):
    store.save("Qualcosa da ricordare.")
    assert store.search("di il che") == {"cercato": "", "risultati": []}


# ----------------------------------------------------------------- tool


async def test_tools_via_client(srv, store):
    async with Client(srv.mcp) as client:
        ok = await client.call_tool("memorizza", {"testo": "Nota di prova.", "fonte": "nota", "etichette": "prova"})
        assert not ok.is_error and ok.structured_content["id"] == 1

        empty = await client.call_tool("memorizza", {"testo": "   "})
        assert empty.is_error and "vuoto" in empty.content[0].text

        gone = await client.call_tool("dimentica", {"id": 1})
        assert not gone.is_error and gone.structured_content["passaggi"] == 1

        found = await client.call_tool("memorizza", {"testo": "Il radicchio rosso di Treviso.", "titolo": "Radicchio"})
        hits = await client.call_tool("cerca", {"testo": "radicchio", "limite": 1})
        assert not hits.is_error and hits.structured_content["risultati"][0]["titolo"] == "Radicchio"
        blank = await client.call_tool("cerca", {"testo": " "})
        assert blank.is_error and "vuoto" in blank.content[0].text
        assert not found.is_error

        missing = await client.call_tool("dimentica", {"id": 1})
        assert missing.is_error and "nessun ricordo" in missing.content[0].text


async def test_tool_schema_has_text_parameter(srv):
    async with Client(srv.mcp) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    schema = tools["memorizza"].input_schema
    assert schema["properties"]["testo"]["type"] == "string"
    assert schema["required"] == ["testo"]
