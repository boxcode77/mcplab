"""Azioni dell'host per l'interfaccia web: stato (per abilitare i pulsanti) ed esecuzione."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from mcp_host.actions import ActionStatus, check_actions, looks_empty, run_action
from mcp_host.config import ActionField, ActionName
from mcp_host.registry import ServerPool

router = APIRouter(prefix="/api/actions")


class ActionView(BaseModel):
    ready: bool
    tool: str  # server/tool collegato in servers.json
    problem: str | None = None


class ActionRequest(BaseModel):
    text: str
    source: str = ""
    title: str = ""
    tags: str = ""
    question: str = ""

    def fields(self) -> dict[ActionField, str]:
        return {
            ActionField.SOURCE: self.source,
            ActionField.TITLE: self.title,
            ActionField.TAGS: self.tags,
            ActionField.QUESTION: self.question,
        }


class ActionResult(BaseModel):
    text: str  # risposta del tool, così com'è
    is_error: bool
    elapsed_s: float
    empty: bool  # nessun risultato (es. ricerca senza esiti): niente da allegare


def statuses(request: Request) -> dict[ActionName, ActionStatus]:
    pool: ServerPool = request.app.state.pool
    return check_actions(pool.actions, pool.registry)  # dopo ogni /api/reload vale il nuovo stato


@router.get("")
async def list_actions(request: Request) -> dict[str, ActionView]:
    return {
        name.value: ActionView(ready=s.ready, tool=s.config.qualified, problem=s.problem)
        for name, s in statuses(request).items()
    }


@router.post("/{name}")
async def run(request: Request, name: ActionName, body: ActionRequest) -> ActionResult:
    if not body.text.strip():
        raise HTTPException(400, "testo vuoto: niente da inviare")
    status = statuses(request).get(name)
    if status is None:
        raise HTTPException(404, f'azione "{name.value}" non configurata in servers.json (sezione actions)')
    if not status.ready:
        raise HTTPException(409, status.problem)
    result = await run_action(status, body.text, body.fields())
    return ActionResult(text=result.text, is_error=result.is_error, elapsed_s=round(result.elapsed_s, 3),
                        empty=not result.is_error and looks_empty(result.text))  # fmt: skip
