"""Versioni: dell'host e dei server (dichiarate nella stretta di mano MCP)."""

import re

from mcp_host import __version__
from mcp_host.registry import ServerStatus

SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def test_host_version_is_semver() -> None:
    assert SEMVER.match(__version__)


def test_server_label_with_version() -> None:
    assert ServerStatus("meteo", version="0.1.0").label == "meteo 0.1.0"


def test_server_label_without_version() -> None:
    assert ServerStatus("meteo").label == "meteo"
