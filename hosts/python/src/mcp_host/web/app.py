"""Interfaccia web di debug: elenco dei tool, stato (attivo, uscita), chiamate dirette
e chat con il modello (vedi chat.py) per provarne comportamento e risposte.

I server MCP partono all'avvio e restano aperti finché gira la pagina.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

from mcp_host.__about__ import __version__
from mcp_host.config import BASE_URL, SERVERS_FILE, WEB_HOST, WEB_PORT, ConfigError, OutputMode
from mcp_host.guard import BanState
from mcp_host.persist import save_servers
from mcp_host.registry import ServerPool, ToolInfo, ToolRegistry, call_tool, estimate_tokens
from mcp_host.web.chat import ConversationStore
from mcp_host.web.actions import router as actions_router
from mcp_host.web.chat import router as chat_router

STATIC_DIR = Path(__file__).parent / "static"


class ToolView(BaseModel):
    server: str
    name: str
    qualified: str
    summary: str
    description: str
    parameters: dict[str, Any]
    active: bool
    output: OutputMode
    tokens: int


class ServerView(BaseModel):
    name: str
    active: int
    total: int
    tokens: int
    error: str | None
    warnings: list[str]
    version: str | None


class RegistryView(BaseModel):
    tools: list[ToolView]
    servers: list[ServerView]
    active_count: int
    active_tokens: int
    host_version: str = __version__


class ActiveRequest(BaseModel):
    active: bool


class OutputRequest(BaseModel):
    output: OutputMode


class CallRequest(BaseModel):
    arguments: dict[str, Any] = {}


class SaveResponse(BaseModel):
    path: str
    backup: str
    changed: bool


class CallResponse(BaseModel):
    text: str
    is_error: bool
    elapsed_s: float
    chars: int
    tokens: int


def to_view(tool: ToolInfo) -> ToolView:
    return ToolView(
        server=tool.server,
        name=tool.name,
        qualified=tool.qualified,
        summary=tool.summary,
        description=tool.description,
        parameters=tool.parameters,
        active=tool.active,
        output=tool.output,
        tokens=tool.tokens,
    )


def registry_view(pool: ServerPool) -> RegistryView:
    registry = pool.registry
    # lo stato "attivi" dei server segue le modifiche fatte dopo l'avvio
    servers = [
        ServerView(
            name=s.name,
            active=sum(1 for t in registry.tools if t.server == s.name and t.active),
            total=s.total,
            tokens=sum(t.tokens for t in registry.tools if t.server == s.name and t.active),
            error=s.error,
            warnings=list(s.warnings),
            version=s.version,
        )
        for s in pool.statuses
    ]
    return RegistryView(
        tools=[to_view(t) for t in registry.tools],
        servers=servers,
        active_count=len(registry.active_tools()),
        active_tokens=registry.active_tokens(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    pool = ServerPool(SERVERS_FILE)
    await pool.start()
    app.state.pool = pool
    app.state.llm = AsyncOpenAI(base_url=BASE_URL, api_key="local")  # la key non serve in locale
    app.state.conversations = ConversationStore()
    app.state.ban = BanState()  # controllo sull'input: un solo ban per l'host (servizio monoutente)
    print(f"[host] interfaccia web su http://{WEB_HOST}:{WEB_PORT}  (Ctrl+C per uscire)")
    try:
        yield
    finally:
        await app.state.llm.close()
        await pool.close()


app = FastAPI(title="MCP host — debug dei tool e del modello", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(actions_router)


def get_pool(request: Request) -> ServerPool:
    return request.app.state.pool


def get_registry(request: Request) -> ToolRegistry:
    return get_pool(request).registry


def get_tool(request: Request, server: str, name: str) -> ToolInfo:
    tool = next((t for t in get_registry(request).lookup(f"{server}/{name}")), None)
    if tool is None:
        raise HTTPException(404, f"tool inesistente: {server}/{name}")
    return tool


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/tools")
async def list_tools(request: Request) -> RegistryView:
    return registry_view(get_pool(request))


@app.post("/api/tools/{server}/{name}/active")
async def set_active(request: Request, server: str, name: str, body: ActiveRequest) -> RegistryView:
    registry = get_registry(request)
    if error := registry.set_active(get_tool(request, server, name), body.active):
        raise HTTPException(409, error)
    return registry_view(get_pool(request))


@app.post("/api/tools/{server}/{name}/output")
async def set_output(request: Request, server: str, name: str, body: OutputRequest) -> RegistryView:
    get_tool(request, server, name).output = body.output
    return registry_view(get_pool(request))


@app.post("/api/tools/{server}/{name}/call")
async def call(request: Request, server: str, name: str, body: CallRequest) -> CallResponse:
    result = await call_tool(get_tool(request, server, name), body.arguments)
    return CallResponse(
        text=result.text,
        is_error=result.is_error,
        elapsed_s=round(result.elapsed_s, 3),
        chars=len(result.text),
        tokens=estimate_tokens(result.text),
    )


@app.post("/api/save")
async def save(request: Request) -> SaveResponse:
    """Scrive in servers.json i tool attivi e i modi di uscita correnti."""
    report = save_servers(get_registry(request))
    return SaveResponse(path=str(report.path), backup=str(report.backup), changed=report.changed)


@app.post("/api/reload")
async def reload(request: Request) -> RegistryView:
    """Rilegge servers.json e ricollega i server (le modifiche non salvate si perdono).
    Se il file non è valido risponde 422 e i server restano come sono."""
    pool = get_pool(request)
    try:
        await pool.reload()
    except ConfigError as e:
        raise HTTPException(422, f"ricarica annullata, server invariati: {e}") from e
    return registry_view(pool)


def serve() -> None:
    uvicorn.run(app, host=WEB_HOST, port=WEB_PORT, log_level="warning")
