"""Agent loop: modello -> tool_calls -> tools/call -> modello -> risposta finale.

Il loop non stampa nulla: produce eventi (ragionamento, testo, tool, statistiche)
che il terminale e l'interfaccia web mostrano ciascuno a modo suo.
Il modo di uscita di ciascun tool decide che cosa del risultato arriva al modello
(vedi OutputMode).
"""

import json
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from openai import AsyncOpenAI

from mcp_host.config import EXTRACT_CHARS, MAX_STEPS, MODEL, OutputMode, SystemPrompt
from mcp_host.registry import ToolInfo, ToolRegistry, call_tool, estimate_tokens


# --------------------------------------------------------------------------- opzioni


@dataclass(frozen=True)
class ChatOptions:
    """Parametri della richiesta al modello; None = default del server/modello."""

    model: str = MODEL
    # enable_thinking del chat template (Qwen3). Sempre esplicito: se manca,
    # mlx-openai-server lo considera attivo.
    thinking: bool = False
    temperature: float | None = None
    max_tokens: int | None = None

    def request_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self.model}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        return kwargs


# --------------------------------------------------------------------------- eventi


class EventKind(str, Enum):
    STEP = "step"  # inizia una richiesta al modello
    REASONING = "reasoning"  # pezzo di ragionamento (thinking)
    CONTENT = "content"  # pezzo di risposta
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    USAGE = "usage"  # fine richiesta: token e tempi
    DONE = "done"


class DoneReason(str, Enum):
    ANSWER = "risposta"  # il modello ha risposto
    ON_SCREEN = "video"  # risultati già mostrati per intero, il modello non serve
    STEP_LIMIT = "limite"  # MAX_STEPS raggiunto


@dataclass(frozen=True)
class Event:
    kind: EventKind
    step: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TextEvent(Event):
    text: str


@dataclass(frozen=True)
class ToolStartEvent(Event):
    call_id: str
    name: str
    arguments: dict[str, Any] | str  # stringa se il JSON del modello non è valido


@dataclass(frozen=True)
class ToolEndEvent(Event):
    call_id: str
    name: str
    text: str  # risultato completo, da mostrare
    mode: OutputMode
    is_error: bool
    elapsed_s: float
    sent_chars: int  # quanto ne arriva al modello


@dataclass(frozen=True)
class UsageEvent(Event):
    prompt_tokens: int | None
    completion_tokens: int | None
    first_token_s: float | None  # dall'invio al primo token (ragionamento o testo)
    elapsed_s: float

    @property
    def tokens_per_s(self) -> float | None:
        if not self.completion_tokens or self.first_token_s is None:
            return None
        generating = self.elapsed_s - self.first_token_s
        return self.completion_tokens / generating if generating > 0 else None

    @property
    def context_tokens(self) -> int | None:
        """Contesto occupato dopo questo passo: la risposta generata entra nel prompt successivo."""
        if self.prompt_tokens is None:
            return None
        return self.prompt_tokens + (self.completion_tokens or 0)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "tokens_per_s": self.tokens_per_s, "context_tokens": self.context_tokens}


@dataclass(frozen=True)
class DoneEvent(Event):
    reason: DoneReason


# --------------------------------------------------------------------------- conversazione


def new_conversation(prompt: SystemPrompt) -> list[dict]:
    """Il system prompt resta quello per tutta la conversazione (anche se cambia il modello):
    cambiarlo a metà invaliderebbe la cache del prefisso e le regole delle risposte già date."""
    return [{"role": "system", "content": prompt.text}]


def baseline_tokens(registry: ToolRegistry, prompt: SystemPrompt) -> int:
    """Stima del contesto prima della prima domanda: system prompt + definizioni dei tool
    attivi. Il conteggio vero arriva dall'engine con la prima risposta."""
    return estimate_tokens(prompt.text) + registry.active_tokens()


@dataclass
class ToolCallDraft:
    """Tool call ricostruita dai pezzi dello stream."""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def as_message_part(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass
class StepResult:
    content: str = ""
    tool_calls: dict[int, ToolCallDraft] = field(default_factory=dict)
    usage: UsageEvent | None = None


def _reasoning_of(delta) -> str | None:
    """Il server mette il ragionamento in reasoning_content (campo non standard)."""
    value = getattr(delta, "reasoning_content", None)
    return value if value is not None else (delta.model_extra or {}).get("reasoning_content")


def _merge_tool_calls(drafts: dict[int, ToolCallDraft], parts) -> None:
    for part in parts:
        draft = drafts.setdefault(part.index, ToolCallDraft())
        draft.id = part.id or draft.id
        if part.function:
            draft.name += part.function.name or ""
            draft.arguments += part.function.arguments or ""


async def stream_step(
    llm: AsyncOpenAI, messages: list[dict], tools: list[dict], options: ChatOptions, step: int, result: StepResult
) -> AsyncIterator[Event]:
    """Una richiesta in streaming: emette i pezzi e riempie `result`."""
    started = time.perf_counter()
    first: float | None = None
    usage = None
    stream = await llm.chat.completions.create(
        messages=messages,
        tools=tools or None,
        stream=True,
        stream_options={"include_usage": True},
        **options.request_kwargs(),
    )
    async for chunk in stream:
        usage = chunk.usage or usage
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if (reasoning := _reasoning_of(delta)) or delta.content:
            first = first or time.perf_counter() - started
        if reasoning:
            yield TextEvent(EventKind.REASONING, step, reasoning)
        if delta.content:
            result.content += delta.content
            yield TextEvent(EventKind.CONTENT, step, delta.content)
        if delta.tool_calls:
            first = first or time.perf_counter() - started
            _merge_tool_calls(result.tool_calls, delta.tool_calls)
    result.usage = UsageEvent(
        EventKind.USAGE,
        step,
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        first_token_s=first,
        elapsed_s=time.perf_counter() - started,
    )


# --------------------------------------------------------------------------- tool


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    tool: ToolInfo | None = None  # None se la chiamata non è arrivata a un tool
    is_error: bool = False
    elapsed_s: float = 0.0


def parse_arguments(raw: str) -> dict[str, Any] | str:
    """Argomenti come dict; la stringa originale se non sono un oggetto JSON."""
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return raw
    return args if isinstance(args, dict) else raw


async def execute_tool_call(name: str, args: dict[str, Any] | str, registry: ToolRegistry) -> ToolOutcome:
    """Esegue una tool call sul server giusto; ogni errore diventa testo per il modello."""
    if isinstance(args, str):
        return ToolOutcome("ERRORE: argomenti non validi, serve un oggetto JSON. Rigenera la chiamata.", is_error=True)
    tool = registry.find_active(name)
    if tool is None:
        return ToolOutcome(f"ERRORE: il tool '{name}' non esiste.", is_error=True)
    result = await call_tool(tool, args)
    return ToolOutcome(result.text, tool, result.is_error, result.elapsed_s)


def size_label(text: str) -> str:
    return f"{len(text)} caratteri, ~{estimate_tokens(text)} token"


def effective_mode(outcome: ToolOutcome) -> OutputMode:
    """Gli errori vanno sempre al modello, che può correggere la chiamata."""
    if outcome.tool is None or outcome.is_error:
        return OutputMode.MODELLO
    return outcome.tool.output


def text_for_model(outcome: ToolOutcome, mode: OutputMode) -> str:
    text = outcome.text
    if mode is OutputMode.VIDEO:
        return f"[Risultato mostrato per intero all'utente ({size_label(text)}); non è disponibile qui.]"
    if mode is OutputMode.ESTRATTO and len(text) > EXTRACT_CHARS:
        note = f"\n[… estratto: primi {EXTRACT_CHARS} di {len(text)} caratteri; testo completo mostrato all'utente]"
        return text[:EXTRACT_CHARS] + note
    return text


async def run_tool_calls(
    result: StepResult, messages: list[dict], registry: ToolRegistry, step: int, on_screen: list[bool]
) -> AsyncIterator[Event]:
    """Esegue le tool call e ne aggiunge i risultati alla cronologia.
    In `on_screen` mette True se tutti i risultati sono andati solo a video."""
    drafts = [result.tool_calls[i] for i in sorted(result.tool_calls)]
    messages.append(
        {"role": "assistant", "content": result.content, "tool_calls": [d.as_message_part() for d in drafts]}
    )
    all_on_screen = True
    for draft in drafts:
        args = parse_arguments(draft.arguments)
        yield ToolStartEvent(EventKind.TOOL_START, step, draft.id, draft.name, args)
        outcome = await execute_tool_call(draft.name, args, registry)
        mode = effective_mode(outcome)
        content = text_for_model(outcome, mode)
        all_on_screen &= mode is OutputMode.VIDEO
        messages.append({"role": "tool", "tool_call_id": draft.id, "content": content})
        yield ToolEndEvent(
            EventKind.TOOL_END, step, draft.id, draft.name, outcome.text, mode,
            outcome.is_error, outcome.elapsed_s, len(content),
        )  # fmt: skip
    on_screen.append(all_on_screen)


# --------------------------------------------------------------------------- loop


async def agent_loop(
    llm: AsyncOpenAI, messages: list[dict], registry: ToolRegistry, options: ChatOptions | None = None
) -> AsyncIterator[Event]:
    """Risponde all'ultima domanda in `messages`, aggiungendo alla cronologia le tool
    call, i loro risultati e la risposta finale (il ragionamento non ci va)."""
    options = options or ChatOptions()
    tools = registry.active_definitions()
    for step in range(1, MAX_STEPS + 1):
        yield Event(EventKind.STEP, step)
        result = StepResult()
        async for event in stream_step(llm, messages, tools, options, step, result):
            yield event
        assert result.usage is not None
        yield result.usage

        if not result.tool_calls:  # risposta finale
            messages.append({"role": "assistant", "content": result.content.strip()})
            yield DoneEvent(EventKind.DONE, step, DoneReason.ANSWER)
            return

        on_screen: list[bool] = []
        async for event in run_tool_calls(result, messages, registry, step, on_screen):
            yield event
        if on_screen[0]:
            yield DoneEvent(EventKind.DONE, step, DoneReason.ON_SCREEN)
            return

    yield DoneEvent(EventKind.DONE, MAX_STEPS, DoneReason.STEP_LIMIT)
