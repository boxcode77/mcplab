"""Azioni dell'host (pulsante «Memorizza», /memorizza) collegate a tool MCP.

Il collegamento sta in servers.json ("actions"), non nel codice: l'host sa solo che
esiste un'azione, a quale tool va e in quale parametro mettere il testo. Prima di
offrirla la verifica contro lo schema del tool (inputSchema da tools/list): se qualcosa
non torna l'azione resta disponibile solo come motivo dell'errore, e nessuna chiamata parte.
Le azioni passano da call_tool, che funziona anche sui tool non attivi per il modello.
"""

import json
from dataclasses import dataclass

from mcp_host.config import ActionConfig, ActionField, ActionName
from mcp_host.registry import CallResult, ToolInfo, ToolRegistry, call_tool

STRING_TYPE = "string"
SEARCH_ATTACHMENT_LABEL = "Dalla memoria, ricerca"


@dataclass(frozen=True)
class ActionStatus:
    config: ActionConfig
    tool: ToolInfo | None = None  # None se l'azione non è utilizzabile
    problem: str | None = None

    @property
    def ready(self) -> bool:
        return self.tool is not None


def check_action(config: ActionConfig, registry: ToolRegistry) -> ActionStatus:
    """Verifica che il tool esista e che i suoi parametri corrispondano al collegamento."""
    tools = registry.lookup(config.qualified)
    if not tools:
        return ActionStatus(config, problem=f"il tool {config.qualified} non c'è (server spento o tool rinominato?)")
    tool = tools[0]
    if problem := schema_problem(config, tool.parameters):
        return ActionStatus(config, problem=f"{config.qualified}: {problem}")
    return ActionStatus(config, tool)


def schema_problem(config: ActionConfig, schema: dict) -> str | None:
    properties: dict = schema.get("properties", {})
    if config.text not in properties:
        return f'non ha il parametro "{config.text}" per il testo'
    if properties[config.text].get("type") != STRING_TYPE:
        return f'il parametro "{config.text}" non è una stringa'
    if missing := [p for p in config.extra if p not in properties]:
        return f"non ha i parametri {', '.join(missing)} indicati in extra"
    covered = {config.text, *config.extra}
    if uncovered := [p for p in schema.get("required", []) if p not in covered]:
        return f"richiede parametri che l'host non sa riempire: {', '.join(uncovered)}"
    return None


def check_actions(configs: list[ActionConfig], registry: ToolRegistry) -> dict[ActionName, ActionStatus]:
    return {c.name: check_action(c, registry) for c in configs}


def build_arguments(config: ActionConfig, text: str, fields: dict[ActionField, str]) -> dict[str, str]:
    """Il testo nel suo parametro; i dati dell'host solo se presenti (gli altri restano al default del tool)."""
    args = {config.text: text}
    args |= {param: value for param, field in config.extra.items() if (value := fields.get(field, "").strip())}
    return args


async def run_action(status: ActionStatus, text: str, fields: dict[ActionField, str]) -> CallResult:
    if status.tool is None:
        raise ValueError(status.problem or "azione non disponibile")
    return await call_tool(status.tool, build_arguments(status.config, text, fields))


def search_attachment(query: str, result_text: str) -> str:
    """Risultati di /ricerca da allegare alla domanda successiva."""
    return f"[{SEARCH_ATTACHMENT_LABEL} «{query.strip()}»]\n{result_text}"


def looks_empty(result_text: str) -> bool:
    """True se il risultato è un oggetto JSON le cui liste sono tutte vuote (es. nessun
    risultato di ricerca): non c'è niente da allegare. Non conosce i campi del tool."""
    try:
        payload = json.loads(result_text)
    except json.JSONDecodeError:
        return not result_text.strip()
    if not isinstance(payload, dict):
        return payload in ([], None, "")
    lists = [v for v in payload.values() if isinstance(v, list)]
    return bool(lists) and not any(lists)
