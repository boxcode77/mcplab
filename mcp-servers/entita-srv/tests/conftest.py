"""Carica server-entita.py come modulo (il nome con il trattino non è importabile)."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SERVER_FILE = Path(__file__).resolve().parents[1] / "server-entita.py"


def _load_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("server_entita", SERVER_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # serve a @dataclass
    sys.path.insert(0, str(SERVER_FILE.parent))  # per «import modello»
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def srv() -> ModuleType:
    return _load_server()
