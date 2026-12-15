"""Descrizioni dei tool riscritte in servers.json ("descriptions")."""

import json
import sys
from pathlib import Path

import pytest

from mcp_host.config import ConfigError, load_servers
from mcp_host.persist import save_servers
from mcp_host.registry import ServerPool

SERVER = '''
from mcp.server import MCPServer

mcp = MCPServer("prova")


@mcp.tool()
def leggi(percorso: str) -> str:
    """Descrizione del server."""
    return percorso


@mcp.tool()
def altro() -> str:
    """Un altro tool."""
    return ""


mcp.run()
'''


def write_config(folder: Path, descriptions: dict) -> Path:
    (folder / "server.py").write_text(SERVER, encoding="utf-8")
    cfg = {"command": sys.executable, "args": ["./server.py"], "descriptions": descriptions}
    path = folder / "servers.json"
    path.write_text(json.dumps({"servers": {"prova": cfg}}), encoding="utf-8")
    return path


def test_load_descriptions(tmp_path):
    [server] = load_servers(write_config(tmp_path, {"leggi": "  Nuova.  "}))
    assert server.descriptions == {"leggi": "Nuova."}


@pytest.mark.parametrize("value", ["", "   ", 3, None])
def test_invalid_description(tmp_path, value):
    with pytest.raises(ConfigError, match="descrizione di 'leggi'"):
        load_servers(write_config(tmp_path, {"leggi": value}))


def test_description_replaces_the_server_one_and_survives_save(tmp_path):
    """Con un server vero via stdio: la riscrittura arriva al modello, gli altri tool restano com'erano."""
    import asyncio

    path = write_config(tmp_path, {"leggi": "Riscritta.\nSeconda riga.", "sparito": "x"})

    async def run():
        pool = ServerPool(path)
        statuses = await pool.start()
        try:
            save_servers(pool.registry, path)
            return statuses, {t.name: t for t in pool.registry.tools}
        finally:
            await pool.close()

    [status], tools = asyncio.run(run())
    assert tools["leggi"].description == "Riscritta.\nSeconda riga."
    assert tools["leggi"].summary == "Riscritta."
    assert tools["leggi"].parameters["required"] == ["percorso"]
    assert tools["altro"].description == "Un altro tool."
    assert any("sparito" in w for w in status.warnings)
    assert "descriptions" in json.loads(path.read_text(encoding="utf-8"))["servers"]["prova"]
