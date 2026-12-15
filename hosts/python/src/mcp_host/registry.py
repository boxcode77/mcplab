"""Server MCP collegati e loro tool: avvio, stato (attivo, modo di uscita), chiamate."""

import asyncio
import json
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path

from mcp import Client, StdioServerParameters

from mcp_host.config import CHARS_PER_TOKEN, ActionConfig, OutputMode, ServerConfig, load_actions, load_servers


def estimate_tokens(obj) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return round(len(text) / CHARS_PER_TOKEN)


@dataclass
class ToolInfo:
    server: str
    name: str
    summary: str  # prima riga della descrizione
    definition: dict  # formato `tools` dell'API OpenAI
    client: Client = field(repr=False)  # sessione del server che espone il tool
    active: bool = False  # passato al modello?
    output: OutputMode = OutputMode.MODELLO

    @property
    def qualified(self) -> str:
        return f"{self.server}/{self.name}"

    @property
    def description(self) -> str:
        return self.definition["function"]["description"]

    @property
    def parameters(self) -> dict:
        return self.definition["function"]["parameters"] or {}

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.definition)


@dataclass
class ToolRegistry:
    tools: list[ToolInfo] = field(default_factory=list)

    def active_tools(self) -> list[ToolInfo]:
        return [t for t in self.tools if t.active]

    def active_definitions(self) -> list[dict]:
        return [t.definition for t in self.active_tools()]

    def active_tokens(self) -> int:
        return sum(t.tokens for t in self.active_tools())

    def find_active(self, name: str) -> ToolInfo | None:
        """Il tool a cui girare una tool call: solo fra quelli attivi."""
        return next((t for t in self.active_tools() if t.name == name), None)

    def lookup(self, ref: str) -> list[ToolInfo]:
        """Trova un tool per nome ("cite_law") o per nome qualificato ("legal-it/cite_law")."""
        return [t for t in self.tools if ref in (t.name, t.qualified)]

    def set_active(self, tool: ToolInfo, active: bool) -> str | None:
        """Attiva/disattiva un tool; restituisce un messaggio d'errore se non si può."""
        if active and (clash := self.find_active(tool.name)) and clash is not tool:
            return f"un altro server ha già attivo un tool di nome '{tool.name}'"
        tool.active = active
        return None


@dataclass(frozen=True)
class CallResult:
    text: str
    is_error: bool
    elapsed_s: float


def mcp_tool_to_openai(t, description: str | None = None) -> dict:
    """Traduce la definizione di un tool MCP nel formato `tools` dell'API OpenAI.
    `description` (da servers.json) prende il posto di quella del server."""
    return {
        "type": "function",
        "function": {
            "name": t.name,
            "description": description or t.description or "",
            "parameters": t.input_schema,
        },
    }


def tool_result_to_text(result) -> str:
    """Converte il CallToolResult MCP in testo da restituire al modello."""
    if result.structured_content is not None:
        payload = result.structured_content
        # FastMCP incapsula i tool che restituiscono testo in {"result": "..."}
        if isinstance(payload, dict) and list(payload) == ["result"]:
            payload = payload["result"]
    else:
        payload = "\n".join(getattr(b, "text", "") for b in result.content)
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"ERRORE: {text}" if result.is_error else text


async def call_tool(tool: ToolInfo, args: dict) -> CallResult:
    """Chiama un tool sul suo server; ogni errore diventa testo."""
    start = time.perf_counter()
    try:
        result = await tool.client.call_tool(tool.name, args)
        text, is_error = tool_result_to_text(result), bool(result.is_error)
    except Exception as e:  # server irraggiungibile, timeout, ...
        text, is_error = f"ERRORE: il tool non ha risposto ({e}).", True
    return CallResult(text, is_error, time.perf_counter() - start)


@dataclass(frozen=True)
class ServerStatus:
    name: str
    active: int = 0
    total: int = 0
    tokens: int = 0  # token dei tool attivi
    error: str | None = None  # server non partito
    warnings: tuple[str, ...] = ()
    version: str | None = None  # dichiarata dal server all'avvio (serverInfo); None se non la dice

    @property
    def label(self) -> str:
        return f"{self.name} {self.version}" if self.version else self.name


async def connect_servers(
    stack: AsyncExitStack, servers: list[ServerConfig]
) -> tuple[ToolRegistry, list[ServerStatus]]:
    """Avvia i server e raccoglie tutti i tool; solo quelli scelti in servers.json
    (chiave "tools") diventano attivi, cioè passati al modello.
    Un server che non parte viene saltato: gli altri restano utilizzabili."""
    registry = ToolRegistry()
    statuses = []
    for srv in servers:
        try:
            status = await _connect_one(stack, srv, registry)
        except Exception as e:  # comando sbagliato, server che va in errore all'avvio, ...
            status = ServerStatus(srv.name, error=describe_error(e))
        _print_status(status)
        statuses.append(status)
    return registry, statuses


async def _connect_one(stack: AsyncExitStack, srv: ServerConfig, registry: ToolRegistry) -> ServerStatus:
    params = StdioServerParameters(command=srv.command, args=srv.args, env=srv.env or None, cwd=srv.cwd)
    client = await stack.enter_async_context(Client(params))
    listed = (await client.list_tools()).tools
    warnings = []
    for t in listed:
        definition = mcp_tool_to_openai(t, srv.descriptions.get(t.name))
        summary = definition["function"]["description"].strip().split("\n")[0]
        info = ToolInfo(srv.name, t.name, summary, definition, client, output=srv.output_for(t.name))
        registry.tools.append(info)
        if srv.tools is None or t.name in srv.tools:
            if error := registry.set_active(info, True):
                warnings.append(f"{t.name} lasciato spento: {error}")
    if unknown := srv.descriptions.keys() - {t.name for t in listed}:
        warnings.append(f"descrizioni per tool inesistenti in servers.json: {sorted(unknown)}")
    if srv.tools and (missing := srv.tools - {t.name for t in listed}):
        warnings.append(f"tool inesistenti in servers.json: {sorted(missing)}")
    active = [t for t in registry.tools if t.server == srv.name and t.active]
    return ServerStatus(
        srv.name, len(active), len(listed), sum(t.tokens for t in active), warnings=tuple(warnings),
        version=server_version(client),
    )


def server_version(client: Client) -> str | None:
    """Versione che il server dichiara nella stretta di mano MCP (serverInfo.version)."""
    info = client.server_info
    return info.version if info and info.version else None


def describe_error(e: BaseException) -> str:
    """Messaggio breve: dai gruppi di eccezioni di anyio prende quelle interne."""
    if isinstance(e, BaseExceptionGroup):
        return "; ".join(dict.fromkeys(describe_error(x) for x in e.exceptions))
    return f"{type(e).__name__}: {e}" if str(e) else type(e).__name__


def _print_status(status: ServerStatus) -> None:
    if status.error:
        print(f"[host] {status.name}: NON PARTITO ({status.error})")
        return
    print(f"[host] {status.label}: {status.active}/{status.total} tool attivi (~{status.tokens} token)")
    for w in status.warnings:
        print(f"[host] {status.name}: {w}")


class ServerPool:
    """Possiede le connessioni ai server MCP e le ricarica su richiesta.

    Le connessioni (anyio) vanno chiuse nello stesso task in cui sono state aperte:
    per questo vivono in un task dedicato, che riceve "ricarica" e "chiudi" da una coda.
    Chi usa il pool legge sempre `pool.registry`, che cambia dopo ogni ricarica.
    """

    def __init__(self, servers_file: Path) -> None:
        self.servers_file = servers_file
        self.registry = ToolRegistry()
        self.statuses: list[ServerStatus] = []
        self.actions: list[ActionConfig] = []  # "actions" di servers.json, riletta con i server
        self._commands: asyncio.Queue[tuple[str, list[ServerConfig] | None, asyncio.Future]] = (
            asyncio.Queue()
        )
        self._task: asyncio.Task | None = None

    async def start(self) -> list[ServerStatus]:
        ready = asyncio.get_running_loop().create_future()
        configs, self.actions = load_servers(self.servers_file), load_actions(self.servers_file)
        self._task = asyncio.create_task(self._run(configs, ready))
        return await ready

    async def reload(self) -> list[ServerStatus]:
        """Rilegge servers.json e ricollega tutti i server. Se il file non è valido
        solleva l'errore prima di chiudere qualcosa: i server restano come sono."""
        configs, actions = load_servers(self.servers_file), load_actions(self.servers_file)
        statuses = await self._send(_RELOAD, configs)
        self.actions = actions
        return statuses

    async def close(self) -> None:
        if self._task and not self._task.done():
            await self._send(_CLOSE, None)

    async def _send(self, command: str, payload: list[ServerConfig] | None) -> list[ServerStatus]:
        if self._task is None or self._task.done():
            raise RuntimeError("i server MCP non sono attivi")
        done = asyncio.get_running_loop().create_future()
        await self._commands.put((command, payload, done))
        return await done

    async def _run(self, configs: list[ServerConfig] | None, ready: asyncio.Future) -> None:
        try:
            while True:
                async with AsyncExitStack() as stack:
                    self.registry, self.statuses = await connect_servers(stack, configs or [])
                    ready.set_result(self.statuses)
                    command, configs, ready = await self._commands.get()
                    self.registry = ToolRegistry()  # niente chiamate verso server che si stanno chiudendo
                if command == _CLOSE:
                    ready.set_result([])
                    return
        except BaseException as e:  # chi aspetta riceve l'errore invece di restare appeso
            if not ready.done():
                ready.set_exception(e if isinstance(e, Exception) else RuntimeError(describe_error(e)))
            raise


_RELOAD = "reload"
_CLOSE = "close"
