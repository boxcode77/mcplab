"""Test del server filemanager senza modello: funzioni e tool via MCPServer in memoria."""

from pathlib import Path, PurePosixPath

import pytest
from mcp import Client


def _write(path: Path, content: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


@pytest.fixture
def root(tmp_path, monkeypatch, srv):
    """Cartella permessa con una pratica finta; tmp_path stesso resta fuori."""
    base = tmp_path / "permessa"
    src = base / "Pratica"
    _write(src / "ricorso.pdf", "ricorso 2023")
    _write(src / "Causa Rossi" / "ricorso.PDF", "ricorso rossi")
    _write(src / "Causa Rossi" / "note.md", "note")
    _write(src / "2024" / "atto.pdf", "atto")
    _write(src / "README", "senza estensione")
    _write(src / ".DS_Store")
    _write(src / "Causa Rossi" / "._ricorso.PDF")
    _write(src / "~$bozza.docx")
    _write(src / ".nascosta" / "segreto.pdf")
    (src / "link.pdf").symlink_to(src / "ricorso.pdf")
    monkeypatch.setenv(srv.ROOTS_VAR, str(base))
    return base


# ----------------------------------------------------------------- utilità


@pytest.mark.parametrize(("types", "expected"), [(["pdf"], {"pdf"}), ([".PDF", "*.md", " "], {"pdf", "md"})])
def test_wanted_types(srv, types, expected):
    assert srv.wanted_types(types) == expected


def test_wanted_types_empty(srv):
    with pytest.raises(srv.FileManagerError, match="almeno un tipo"):
        srv.wanted_types(["", "."])


@pytest.mark.parametrize(("size", "text"), [(0, "0 byte"), (1023, "1023 byte"), (1536, "1,5 KB"), (5 * 1024**3, "5,0 GB")])
def test_human_size(srv, size, text):
    assert srv.human_size(size) == text


def test_path_outside_roots(srv, root):
    with pytest.raises(srv.FileManagerError, match="fuori dalle cartelle permesse"):
        srv.resolve_path(str(root.parent))


def test_no_roots(srv, monkeypatch):
    monkeypatch.delenv(srv.ROOTS_VAR, raising=False)
    with pytest.raises(srv.FileManagerError, match="FILE_ROOTS"):
        srv.folder("/tmp")


# ----------------------------------------------------------------- nomi piatti


def test_flat_names_clash_takes_folder(srv):
    paths = [PurePosixPath(p) for p in ("ricorso.pdf", "Causa Rossi/ricorso.PDF", "atto.pdf")]
    assert srv.flat_names(paths, "Pratica") == ["pratica_ricorso.pdf", "causa_rossi_ricorso.PDF", "atto.pdf"]


def test_flat_names_same_folder_names_take_path(srv):
    paths = [PurePosixPath(p) for p in ("2023/Atti/ricorso.pdf", "2024/Atti/ricorso.pdf")]
    assert srv.flat_names(paths, "x") == ["2023_atti_ricorso.pdf", "2024_atti_ricorso.pdf"]


def test_free_name(srv):
    assert srv.free_name("a.pdf", ["A.PDF", "a_2.pdf"]) == "a_3.pdf"


# ----------------------------------------------------------------- inventario


def test_inventory_by_type(srv, root):
    result = srv._inventory(root / "Pratica", None, False, 50)
    assert result["file_totali"] == 5
    assert result["sottocartelle"] == 2
    assert [(t["tipo"], t["file"]) for t in result["per_tipo"]] == [("pdf", 3), ("(senza estensione)", 1), ("md", 1)]
    assert "file" not in result


def test_inventory_filtered_and_listed(srv, root):
    result = srv._inventory(root / "Pratica", frozenset({"pdf"}), True, 2)
    assert result["file_totali"] == 3
    assert result["file"] == {"pdf": ["ricorso.pdf", "2024/atto.pdf"]}
    assert result["troncato"]


# ----------------------------------------------------------------- copia


def test_copy_preview_copies_nothing(srv, root):
    dest = root / "uscita"
    result = srv._copy(root / "Pratica", dest, frozenset({"pdf"}), False, 50)
    assert not dest.exists()
    assert result["file_trovati"] == 3 and not result["eseguita"]
    assert {f["nome"] for f in result["file"]} == {"pratica_ricorso.pdf", "causa_rossi_ricorso.PDF", "atto.pdf"}
    assert result["rinominati"] == 2
    assert "esegui=true" in result["nota"]


def test_copy_executes_and_logs(srv, root):
    src, dest = root / "Pratica", root / "uscita"
    result = srv._copy(src, dest, frozenset({"pdf", "md"}), True, 50)
    assert sorted(p.name for p in dest.iterdir()) == ["atto.pdf", "causa_rossi_ricorso.PDF", "note.md", "pratica_ricorso.pdf"]
    assert (dest / "causa_rossi_ricorso.PDF").read_text() == "ricorso rossi"
    assert result["esiti"] == {"copiato": 4}
    log = Path(result["registro"])
    assert log.parent == root and "| 2024/atto.pdf | atto.pdf | copiato |" in log.read_text()
    assert (src / "ricorso.pdf").exists()  # gli originali restano


def test_copy_never_overwrites(srv, root):
    src, dest = root / "Pratica", root / "uscita"
    _write(dest / "atto.pdf", "atto")  # identico
    _write(dest / "note.md", "altro testo")  # stesso nome, contenuto diverso
    result = srv._copy(src, dest, frozenset({"pdf", "md"}), True, 50)
    outcomes = {f["origine"]: (f["nome"], f["esito"]) for f in result["file"]}
    assert outcomes["2024/atto.pdf"] == ("atto.pdf", "già presente")
    assert outcomes["Causa Rossi/note.md"] == ("note_2.md", "copiato")
    assert (dest / "note.md").read_text() == "altro testo"


def test_copy_destination_inside_source_is_skipped(srv, root):
    src = root / "Pratica"
    srv._copy(src, src / "tutti", frozenset({"pdf"}), True, 50)
    again = srv._copy(src, src / "tutti", frozenset({"pdf"}), True, 50)
    assert again["file_trovati"] == 3  # non ritrova le copie fatte in tutti/
    assert again["esiti"] == {"già presente": 3}


def test_copy_log_inside_destination_when_parent_not_allowed(srv, root):
    result = srv._copy(root / "Pratica" / "2024", root, frozenset({"pdf"}), True, 50)
    assert Path(result["registro"]).parent == root


def test_copy_same_folder_refused(srv, root):
    with pytest.raises(srv.FileManagerError, match="stessa cartella"):
        srv._copy(root / "Pratica", root / "Pratica", frozenset({"pdf"}), False, 50)


# ----------------------------------------------------------------- MCP


async def test_tools_registered_with_clean_descriptions(srv):
    tools = {t.name: t for t in await srv.mcp.list_tools()}
    assert set(tools) == {"inventario_per_tipo", "copia_per_tipo"}
    for tool in tools.values():
        assert "\n    " not in tool.description
        assert all(p.get("description") for p in tool.input_schema["properties"].values())
    assert set(tools["copia_per_tipo"].input_schema["required"]) == {"sorgente", "tipi", "destinazione"}


async def test_call_tools_and_errors(srv, root):
    async with Client(srv.mcp) as client:
        inv = await client.call_tool("inventario_per_tipo", {"cartella": str(root / "Pratica")})
        assert not inv.is_error and inv.structured_content["file_totali"] == 5

        preview = await client.call_tool(
            "copia_per_tipo", {"sorgente": str(root / "Pratica"), "tipi": ["pdf"], "destinazione": str(root / "out")}
        )
        assert not preview.is_error and not (root / "out").exists()

        outside = await client.call_tool(
            "copia_per_tipo", {"sorgente": str(root / "Pratica"), "tipi": ["pdf"], "destinazione": str(root.parent / "out")}
        )
        assert outside.is_error and "fuori dalle cartelle permesse" in outside.content[0].text
