"""Azioni collegate ai tool: lettura da servers.json, verifica dello schema, argomenti."""

import json

import pytest

from mcp_host.actions import build_arguments, check_action, looks_empty, schema_problem, search_attachment
from mcp_host.clock import user_message
from mcp_host.config import ActionConfig, ActionField, ActionName, ConfigError, load_actions
from mcp_host.registry import ToolInfo, ToolRegistry

CONFIG = ActionConfig(
    name=ActionName.MEMORIZE,
    server="memoria",
    tool="memorizza",
    text="testo",
    extra={"fonte": ActionField.SOURCE, "titolo": ActionField.TITLE},
)
SCHEMA = {
    "type": "object",
    "properties": {"testo": {"type": "string"}, "fonte": {"type": "string"}, "titolo": {"type": "string"}},
    "required": ["testo"],
}


def registry_with(schema: dict, server: str = "memoria", name: str = "memorizza") -> ToolRegistry:
    definition = {"type": "function", "function": {"name": name, "description": "", "parameters": schema}}
    return ToolRegistry([ToolInfo(server, name, "", definition, client=None)])  # type: ignore[arg-type]


def test_valid_action_is_ready() -> None:
    status = check_action(CONFIG, registry_with(SCHEMA))
    assert status.ready and status.problem is None


@pytest.mark.parametrize(
    "schema, expected",
    [
        ({"properties": {"fonte": {"type": "string"}, "titolo": {"type": "string"}}}, 'parametro "testo"'),
        ({**SCHEMA, "properties": {**SCHEMA["properties"], "testo": {"type": "integer"}}}, "non è una stringa"),
        ({**SCHEMA, "properties": {"testo": {"type": "string"}, "fonte": {"type": "string"}}}, "titolo"),
        ({**SCHEMA, "required": ["testo", "categoria"]}, "categoria"),
    ],
)
def test_schema_mismatch_is_explained(schema: dict, expected: str) -> None:
    problem = schema_problem(CONFIG, schema)
    assert problem is not None and expected in problem


@pytest.mark.parametrize("server, name", [("altro", "memorizza"), ("memoria", "salva")])
def test_missing_tool_is_not_ready(server: str, name: str) -> None:
    status = check_action(CONFIG, registry_with(SCHEMA, server, name))
    assert not status.ready and "memoria/memorizza" in (status.problem or "")


def test_arguments_skip_empty_fields() -> None:
    fields = {ActionField.SOURCE: " nota ", ActionField.TITLE: "  ", ActionField.QUESTION: "ignorata"}
    assert build_arguments(CONFIG, "ciao", fields) == {"testo": "ciao", "fonte": "nota"}


def test_load_actions_from_servers_json(tmp_path) -> None:
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"servers": {}, "actions": {"memorizza": {
        "server": "memoria", "tool": "memorizza", "text": "testo", "extra": {"fonte": "source"}}}}))  # fmt: skip
    assert load_actions(path) == [
        ActionConfig(ActionName.MEMORIZE, "memoria", "memorizza", "testo", {"fonte": ActionField.SOURCE})
    ]


@pytest.mark.parametrize(
    "actions",
    [
        {"sconosciuta": {"server": "s", "tool": "t", "text": "x"}},
        {"memorizza": {"server": "s", "tool": "t"}},
        {"memorizza": {"server": "s", "tool": "t", "text": "x", "extra": {"p": "campo-inventato"}}},
    ],
)
def test_invalid_actions_section_is_a_config_error(tmp_path, actions: dict) -> None:
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"servers": {}, "actions": actions}))
    with pytest.raises(ConfigError, match="actions"):
        load_actions(path)


def test_actions_section_is_optional(tmp_path) -> None:
    path = tmp_path / "servers.json"
    path.write_text(json.dumps({"servers": {}}))
    assert load_actions(path) == []


@pytest.mark.parametrize(
    "text, empty",
    [
        ('{"cercato": "x", "risultati": []}', True),
        ('{"cercato": "x", "risultati": [{"id": 1}]}', False),
        ('{"id": 1, "passaggi": 2}', False),  # nessuna lista: non è un elenco di risultati
        ("[]", True),
        ("testo libero", False),
        ("  ", True),
    ],
)
def test_looks_empty(text: str, empty: bool) -> None:
    assert looks_empty(text) is empty


def test_attachment_sits_between_question_and_timestamp() -> None:
    attachment = search_attachment(" radicchio ", '{"risultati": [1]}')
    content = user_message("Come lo cucino?", attachment=attachment)["content"]
    question, attached, stamp = content.split("\n\n")
    assert question == "Come lo cucino?"
    assert attached == '[Dalla memoria, ricerca «radicchio»]\n{"risultati": [1]}'
    assert stamp.startswith("[Data e ora attuali:")


def test_message_without_attachment_is_unchanged() -> None:
    assert user_message("ciao")["content"].split("\n\n")[0] == "ciao"
    assert len(user_message("ciao")["content"].split("\n\n")) == 2
