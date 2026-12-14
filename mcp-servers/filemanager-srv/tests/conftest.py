"""Carica server-filemanager.py come modulo (il nome con il trattino non è importabile)."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SERVER_FILE = Path(__file__).resolve().parents[1] / "server-filemanager.py"


def _load_server() -> ModuleType:
    spec = importlib.util.spec_from_file_location("server_filemanager", SERVER_FILE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def srv() -> ModuleType:
    return _load_server()
