"""Chat con il modello per l'interfaccia web: modelli disponibili e risposte in streaming.

Le conversazioni stanno in memoria (si perdono al riavvio). Il system prompt si legge da
prompts/ alla prima domanda, per il modello di quella domanda, e resta fisso per tutta la
conversazione. La risposta arriva come
flusso di eventi SSE (`data: {json}`), uno per ogni evento dell'agente; se il client
chiude la connessione (pulsante Stop) la generazione si interrompe.
"""

import asyncio
import json
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field

from mcp_host.agent import ChatOptions, UsageEvent, agent_loop, new_conversation
from mcp_host.actions import search_attachment
from mcp_host.clock import user_message
from mcp_host.compact import compact, needs_compaction
from mcp_host.guard import BanState, GuardState, LlmClassifier, gate, load_policy, review, status
from mcp_host.config import (
    CONTEXT_ALERT,
    CONTEXT_WARN,
    MODEL,
    ConfigError,
    load_context_limits,
    load_system_prompt,
)
from mcp_host.registry import estimate_tokens

MAX_CONVERSATIONS = 20  # le più vecchie vengono dimenticate
ERROR_KIND = "error"
PROMPT_KIND = "prompt"  # evento a inizio turno: file del system prompt della conversazione
COMPACT_START_KIND = "compact_start"  # riassunto automatico avviato (contesto quasi pieno)
COMPACT_KIND = "compact"  # riassunto fatto: testo e stima del nuovo contesto
COMPACT_ERROR_KIND = "compact_error"  # riassunto non riuscito o non possibile
GUARD_BLOCK_KIND = "guard_block"  # messaggio fermato dal controllo: testo fisso, modello non chiamato
GUARD_START_KIND = "guard_start"  # risposta finita, classificazione del messaggio in corso
GUARD_KIND = "guard"  # esito della classificazione e contatori (guard.Review)
SSE_MEDIA_TYPE = "text/event-stream"

router = APIRouter(prefix="/api")


class PromptView(BaseModel):
    """System prompt che userebbe una nuova conversazione con quel modello."""

    file: str | None = None
    tokens: int | None = None  # stima, per la barra del contesto prima della prima domanda
    error: str | None = None


class ModelsResponse(BaseModel):
    models: list[str]
    default: str
    context: dict[str, int]  # contesto massimo per modello (engine/models.yaml)
    context_notes: dict[str, str]  # modelli per cui si usa il default, e perché
    prompts: dict[str, PromptView]
    context_warn: float = CONTEXT_WARN
    context_alert: float = CONTEXT_ALERT


class SearchAttachment(BaseModel):
    """Risultati di /ricerca da allegare alla domanda (fra domanda e timbro data/ora)."""

    query: str
    text: str


class CompactRequest(BaseModel):
    model: str = MODEL
    temperature: float | None = Field(default=None, ge=0, le=2)

    def options(self) -> ChatOptions:
        return ChatOptions(self.model, thinking=False, temperature=self.temperature)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    model: str = MODEL
    thinking: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)
    attachment: SearchAttachment | None = None
    guard: bool = True  # interruttore del controllo sull'input per questa conversazione

    def options(self) -> ChatOptions:
        return ChatOptions(self.model, self.thinking, self.temperature, self.max_tokens)


@dataclass
class Conversation:
    messages: list[dict] = field(default_factory=list)  # vuota fino alla prima domanda
    prompt_file: str | None = None
    guard: GuardState = field(default_factory=GuardState)  # regole lette con il prompt
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def ensure_started(self, model: str) -> None:
        """Alla prima domanda mette in testa il system prompt del modello scelto e ne legge
        le regole del controllo (fisse anche loro per tutta la conversazione)."""
        if not self.messages:
            prompt = load_system_prompt(model)
            policy = load_policy(prompt.file)
            self.messages = new_conversation(prompt)
            self.prompt_file = prompt.file
            self.guard.policy = policy


class ConversationStore:
    """Conversazioni per id (scelto dal client), con un limite di numero."""

    def __init__(self, limit: int = MAX_CONVERSATIONS) -> None:
        self._items: OrderedDict[str, Conversation] = OrderedDict()
        self._limit = limit

    def get(self, conversation_id: str) -> Conversation:
        conversation = self._items.pop(conversation_id, None) or Conversation()
        self._items[conversation_id] = conversation  # in fondo = usata di recente
        while len(self._items) > self._limit:
            self._items.popitem(last=False)
        return conversation

    def drop(self, conversation_id: str) -> None:
        self._items.pop(conversation_id, None)


def get_llm(request: Request) -> AsyncOpenAI:
    return request.app.state.llm


def get_store(request: Request) -> ConversationStore:
    return request.app.state.conversations


def get_ban(request: Request) -> BanState:
    return request.app.state.ban


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.get("/models")
async def list_models(request: Request) -> ModelsResponse:
    """Modelli dichiarati dall'engine (models.yaml)."""
    try:
        page = await get_llm(request).models.list()
    except OpenAIError as e:
        raise HTTPException(502, f"engine non raggiungibile: {e}") from e
    models = [m.id for m in page.data]
    limits = load_context_limits()  # riletto a ogni richiesta: segue le modifiche a models.yaml
    notes = {m: note for m in models if (note := limits.missing_note(m))}
    return ModelsResponse(
        models=models,
        default=MODEL,
        context={m: limits.limit_for(m) for m in models},
        context_notes=notes,
        prompts={m: prompt_view(m) for m in models},
    )


def prompt_view(model: str) -> PromptView:
    try:
        prompt = load_system_prompt(model)
    except ConfigError as e:
        return PromptView(error=str(e))
    return PromptView(file=prompt.file, tokens=estimate_tokens(prompt.text))


async def stream_answer(
    llm: AsyncOpenAI, conversation: Conversation, body: ChatRequest, request: Request
) -> AsyncIterator[str]:
    """Esegue il turno e lo trasmette; se fallisce o viene interrotto la domanda
    esce dalla cronologia, così la conversazione resta coerente."""
    async with conversation.lock:
        try:
            conversation.ensure_started(body.model)
        except ConfigError as e:
            yield sse({"kind": ERROR_KIND, "message": str(e)})
            return
        yield sse({"kind": PROMPT_KIND, "file": conversation.prompt_file})
        conversation.guard.enabled = body.guard
        if (blocked := gate(conversation.guard, get_ban(request))).block:  # niente modello né cronologia
            yield sse({"kind": GUARD_BLOCK_KIND, "block": blocked.block.value, "text": blocked.text})
            return
        messages = conversation.messages
        checkpoint = len(messages)
        attached = body.attachment
        attachment = search_attachment(attached.query, attached.text) if attached else None
        messages.append(user_message(body.message, attachment=attachment))
        completed = False
        used: int | None = None
        try:
            async for event in agent_loop(llm, messages, request.app.state.pool.registry, body.options()):
                if isinstance(event, UsageEvent):
                    used = event.context_tokens
                yield sse(event.to_dict())
            completed = True
        except Exception as e:  # engine spento, modello inesistente, contesto pieno, ...
            yield sse({"kind": ERROR_KIND, "message": str(e)})
        finally:
            if not completed:
                del messages[checkpoint:]
        if completed and conversation.guard.active:
            yield sse({"kind": GUARD_START_KIND})
            classifier = LlmClassifier(llm, body.model)  # stesso modello: niente ricaricamenti
            if result := await review(conversation.guard, get_ban(request), classifier, body.message):
                yield sse({"kind": GUARD_KIND, **result.to_dict()})
        if completed and needs_compaction(used, load_context_limits().limit_for(body.model)):
            async for payload in auto_compact(llm, conversation, body, request):
                yield payload


async def auto_compact(
    llm: AsyncOpenAI, conversation: Conversation, body: ChatRequest, request: Request
) -> AsyncIterator[str]:
    """Riassunto automatico a fine turno; se fallisce il turno resta comunque valido."""
    yield sse({"kind": COMPACT_START_KIND})
    options = CompactRequest(model=body.model, temperature=body.temperature).options()
    try:
        result = await compact(llm, conversation.messages, request.app.state.pool.registry, options)
    except Exception as e:  # CompactError, engine spento, ...
        yield sse({"kind": COMPACT_ERROR_KIND, "message": f"riassunto non riuscito: {e}"})
        return
    if result is None:
        yield sse({"kind": COMPACT_ERROR_KIND, "message": "niente da riassumere oltre le ultime richieste"})
    else:
        yield sse({"kind": COMPACT_KIND, **result.to_dict()})


@router.post("/chat/{conversation_id}")
async def chat(request: Request, conversation_id: str, body: ChatRequest) -> StreamingResponse:
    conversation = get_store(request).get(conversation_id)
    if conversation.lock.locked():
        raise HTTPException(409, "c'è già una risposta in corso in questa conversazione")
    return StreamingResponse(
        stream_answer(get_llm(request), conversation, body, request),
        media_type=SSE_MEDIA_TYPE,
        headers={"Cache-Control": "no-cache"},
    )


@router.post("/chat/{conversation_id}/compact")
async def compact_conversation(request: Request, conversation_id: str, body: CompactRequest) -> dict:
    """Pulsante «Riassumi»: riassume tutto tranne le ultime richieste."""
    conversation = get_store(request).get(conversation_id)
    if conversation.lock.locked():
        raise HTTPException(409, "c'è una risposta in corso in questa conversazione")
    async with conversation.lock:
        try:
            result = await compact(get_llm(request), conversation.messages, request.app.state.pool.registry,
                                   body.options())  # fmt: skip
        except Exception as e:  # CompactError, engine spento, ...
            raise HTTPException(502, f"riassunto non riuscito: {e}") from e
    if result is None:
        raise HTTPException(400, "niente da riassumere: servono più richieste di quelle tenute intere")
    return result.to_dict()


class UnbanRequest(BaseModel):
    conversation: str | None = None  # se c'è, se ne azzerano anche contatori e limiti


@router.get("/guard")
async def guard_status(request: Request, conversation: str | None = None) -> dict:
    """Stato del controllo: ban (globale) e, se indicata, contatori della conversazione."""
    state = get_store(request).get(conversation).guard if conversation else GuardState()
    return asdict(status(state, get_ban(request)))


@router.post("/guard/unban")
async def guard_unban(request: Request, body: UnbanRequest) -> dict:
    """Pulsante «Sblocca» (per le prove): toglie il ban e azzera i limiti della conversazione."""
    get_ban(request).unban()
    state = GuardState()
    if body.conversation:
        state = get_store(request).get(body.conversation).guard
        state.reset()
    return asdict(status(state, get_ban(request)))


@router.delete("/chat/{conversation_id}")
async def reset(request: Request, conversation_id: str) -> dict[str, bool]:
    get_store(request).drop(conversation_id)
    return {"ok": True}
