"""Carica server-filescan.py come modulo (il nome con il trattino non è importabile)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SERVER_FILE = Path(__file__).resolve().parents[1] / "server-filescan.py"


def _load_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("server_filescan", SERVER_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def srv() -> ModuleType:
    return _load_server()
