"""Test del server filescan senza modello: funzioni e tool via MCPServer in memoria."""

import json
from pathlib import Path

import pytest
from mcp import Client


@pytest.fixture
def root(tmp_path, monkeypatch, srv):
    """Cartella permessa con qualche file; un'altra cartella resta fuori."""
    base = tmp_path / "permessa"
    (base / "sotto").mkdir(parents=True)
    (base / "nota.md").write_text("Prima riga\nIl contratto Rossi\nterza\ncontratto bis\n", encoding="utf-8")
    (base / "sotto" / "atto.txt").write_text("Scadenza 12/03/2026, importo 1.200,50 €\nCONTRATTO firmato 01/04/2026\n")
    (base / "sotto" / "vecchio.txt").write_bytes("perché è così\n".encode("cp1252"))
    (base / "immagine.png").write_bytes(b"\x89PNG\x00\x00contratto")
    (base / ".nascosto.md").write_text("contratto nascosto\n")
    (base / "node_modules").mkdir()
    (base / "node_modules" / "x.md").write_text("contratto\n")
    (tmp_path / "fuori.txt").write_text("contratto fuori\n")
    monkeypatch.setenv(srv.ROOTS_VAR, str(base))
    return base


# ----------------------------------------------------------------- percorsi


def test_no_roots_configured(srv, monkeypatch):
    monkeypatch.delenv(srv.ROOTS_VAR, raising=False)
    with pytest.raises(srv.FileScanError, match="FILE_ROOTS"):
        srv.resolve_path("/tmp")


def test_path_outside_roots_refused(srv, root):
    with pytest.raises(srv.FileScanError, match="fuori dalle cartelle permesse"):
        srv.resolve_path(str(root.parent / "fuori.txt"))
    with pytest.raises(srv.FileScanError, match="fuori"):
        srv.resolve_path(str(root / ".." / "fuori.txt"))


def test_symlink_escape_refused(srv, root):
    (root / "link.txt").symlink_to(root.parent / "fuori.txt")
    with pytest.raises(srv.FileScanError, match="fuori"):
        srv.resolve_path(str(root / "link.txt"))


def test_relative_path_from_first_root(srv, root):
    assert srv.resolve_path("sotto/atto.txt") == root / "sotto" / "atto.txt"


def test_several_roots(srv, root, tmp_path, monkeypatch):
    other = tmp_path / "altra"
    other.mkdir()
    monkeypatch.setenv(srv.ROOTS_VAR, f"{root}:{other}")
    assert srv.resolve_path(str(other)) == other


# ----------------------------------------------------------------- lettura


def test_read_text_cp1252_fallback(srv, root):
    assert srv.read_text(root / "sotto" / "vecchio.txt") == "perché è così\n"


def test_read_text_binary_refused(srv, root):
    with pytest.raises(srv.FileScanError, match="non è un file di testo"):
        srv.read_text(root / "immagine.png")


# ----------------------------------------------------------------- grep


def test_grep_folder_recursive_case_insensitive(srv, root):
    result = srv._grep("contratto", root, "*", False, 0, 30)
    found = {(r["file"], r["riga"]) for r in result["risultati"]}
    assert found == {("nota.md", 2), ("nota.md", 4), ("sotto/atto.txt", 2)}
    assert result["file_con_risultati"] == 2
    assert result["file_saltati"] == 1  # l'immagine
    assert not result["troncato"]


def test_grep_case_sensitive_and_filter(srv, root):
    result = srv._grep("CONTRATTO", root, "*.txt", True, 0, 30)
    assert [(r["file"], r["riga"]) for r in result["risultati"]] == [("sotto/atto.txt", 2)]


def test_grep_context_lines(srv, root):
    result = srv._grep("Rossi", root / "nota.md", "*", False, 1, 30)
    (hit,) = result["risultati"]
    assert hit["file"] == "nota.md"
    assert hit["prima"] == ["Prima riga"] and hit["dopo"] == ["terza"]


def test_grep_truncates(srv, root):
    result = srv._grep("contratto", root, "*", False, 0, 1)
    assert len(result["risultati"]) == 1 and result["troncato"]
    assert result["righe_trovate"] == 3


def test_grep_single_binary_file_is_an_error(srv, root):
    with pytest.raises(srv.FileScanError, match="non è un file di testo"):
        srv._grep("x", root / "immagine.png", "*", False, 0, 30)


def test_grep_long_lines_clipped(srv, root):
    (root / "lunga.txt").write_text("x" * 1000 + " ago\n")
    (hit,) = srv._grep("ago", root / "lunga.txt", "*", False, 0, 30)["risultati"]
    assert len(hit["testo"]) == srv.MAX_LINE_CHARS and hit["testo"].endswith("…")


# ----------------------------------------------------------------- regex


def test_regex_dates_with_groups(srv, root):
    result = srv._regex(r"(\d{2})/(\d{2})/(\d{4})", root / "sotto" / "atto.txt", False, False, 30)
    assert result["corrispondenze"] == 2 and result["distinte"] == 2
    assert result["risultati"][0] == {"riga": 1, "testo": "12/03/2026", "gruppi": ["12", "03", "2026"]}
    assert result["risultati"][1]["riga"] == 2


def test_regex_named_groups(srv, root):
    result = srv._regex(r"(?P<euro>[\d.]+,\d{2}) €", root / "sotto" / "atto.txt", False, False, 30)
    assert result["risultati"][0]["gruppi"] == {"euro": "1.200,50"}


def test_regex_without_groups_and_distinct(srv, root):
    result = srv._regex("contratto", root / "nota.md", True, False, 1)
    assert result["corrispondenze"] == 2 and result["distinte"] == 1
    assert "gruppi" not in result["risultati"][0]
    assert result["troncato"]


def test_regex_multiline(srv, root):
    result = srv._regex(r"^terza$", root / "nota.md", False, True, 30)
    assert result["risultati"][0]["riga"] == 3


def test_regex_empty_matches_ignored(srv, root):
    assert srv._regex("q*", root / "nota.md", False, False, 30)["corrispondenze"] == 0


def test_regex_invalid(srv, root):
    with pytest.raises(srv.FileScanError, match="non valida"):
        srv._regex("(", root / "nota.md", False, False, 30)


# ----------------------------------------------------------------- token


def _fake_cache(srv, cache: Path, model: str) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "ciao": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    snapshot = cache / f"models--{model.replace('/', '--')}" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    tokenizer.save(str(snapshot / "tokenizer.json"))


def test_token_info_with_tokenizer(srv, root, tmp_path, monkeypatch):
    _fake_cache(srv, tmp_path / "hub", "prova/modello")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv(srv.TOKENIZER_VAR, "prova/modello")
    monkeypatch.setenv(srv.CONTEXT_VAR, "8")
    (root / "corto.txt").write_text("ciao ciao, mondo\nfine\n")
    info = srv._token_info(root / "corto.txt")
    assert info["token"] == 5  # ciao ciao , mondo fine
    assert info["metodo"] == "tokenizer prova/modello"
    assert (info["righe"], info["parole"], info["caratteri"]) == (2, 4, 22)
    assert info["quota_contesto"] == "62%" and info["entra_nel_contesto"]


def test_token_info_falls_back_to_estimate(srv, root, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "vuota"))
    monkeypatch.setenv(srv.TOKENIZER_VAR, "nessuno/modello")
    info = srv._token_info(root / "nota.md")
    assert info["metodo"].startswith("stima") and info["token"] == round(info["caratteri"] / 4)


def test_real_qwen_tokenizer_if_cached(srv, root, monkeypatch):
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv(srv.TOKENIZER_VAR, raising=False)
    if srv.find_tokenizer_file(srv.DEFAULT_TOKENIZER, srv.hf_cache_dir()) is None:
        pytest.skip("tokenizer di Qwen3 non in cache")
    info = srv._token_info(root / "nota.md")
    assert info["metodo"] == f"tokenizer {srv.DEFAULT_TOKENIZER}" and 5 < info["token"] < 30


# ----------------------------------------------------------------- MCP


async def test_tools_registered_with_clean_descriptions(srv):
    tools = {t.name: t for t in await srv.mcp.list_tools()}
    assert set(tools) == {"grep", "regex", "token_info"}
    for tool in tools.values():
        assert "\n    " not in tool.description
        assert all(p.get("description") for p in tool.input_schema["properties"].values())


async def test_call_tools_and_errors(srv, root):
    async with Client(srv.mcp) as client:
        ok = await client.call_tool("grep", {"cerca": "Rossi", "percorso": str(root)})
        assert not ok.is_error and ok.structured_content["righe_trovate"] == 1

        outside = await client.call_tool("regex", {"espressione": "x", "file": str(root.parent / "fuori.txt")})
        assert outside.is_error and "fuori dalle cartelle permesse" in outside.content[0].text

        bad = await client.call_tool("regex", {"espressione": "(", "file": str(root / "nota.md")})
        assert bad.is_error and "non valida" in bad.content[0].text

        info = await client.call_tool("token_info", {"file": str(root / "nota.md")})
        assert not info.is_error and json.loads(info.content[0].text)["righe"] == 4
