"""Salvataggio in servers.json dello stato dei tool (attivi e modo di uscita).

Si riscrivono solo le chiavi "tools" e "output" dei server collegati: comandi,
percorsi, env, cwd, enabled e i server disabilitati restano come sono.
"""

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from mcp_host.config import SERVERS_FILE, TOOLS_ALL, OutputMode
from mcp_host.registry import ToolInfo, ToolRegistry

BACKUP_SUFFIX = ".bak"


@dataclass(frozen=True)
class SaveReport:
    path: Path
    backup: Path
    changed: bool


def save_servers(registry: ToolRegistry, path: Path = SERVERS_FILE) -> SaveReport:
    raw = json.loads(path.read_text(encoding="utf-8"))
    before = json.dumps(raw, sort_keys=True)
    for server, cfg in raw["servers"].items():
        tools = [t for t in registry.tools if t.server == server]
        if tools:  # server disabilitato o non partito: non lo tocco
            _update_server(cfg, tools)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    changed = json.dumps(raw, sort_keys=True) != before
    if changed:
        shutil.copy2(path, backup)
        _write_atomic(path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
    return SaveReport(path, backup, changed)


def _update_server(cfg: dict, tools: list[ToolInfo]) -> None:
    active = [t.name for t in tools if t.active]
    # "tools" assente = tutti, anche quelli che il server aggiungerà: lo lascio così se nulla è spento
    if "tools" in cfg or len(active) < len(tools):
        cfg["tools"] = active
    default = OutputMode(cfg.get("output", {}).get(TOOLS_ALL, OutputMode.MODELLO))
    output = {TOOLS_ALL: default.value} if default is not OutputMode.MODELLO else {}
    output |= {t.name: t.output.value for t in tools if t.output is not default}
    if output:
        cfg["output"] = output
    else:
        cfg.pop("output", None)


def _write_atomic(path: Path, text: str) -> None:
    """Scrive su un file temporaneo e lo sostituisce: mai un servers.json a metà."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
