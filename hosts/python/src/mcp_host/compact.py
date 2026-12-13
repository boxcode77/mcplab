"""Riassunto della conversazione: /riassumi, il pulsante «Riassumi» e l'avvio automatico
quando il contesto arriva al CONTEXT_ALERT.

Le ultime COMPACT_KEEP_TURNS richieste dell'utente restano intere (con tool e risposte);
tutto ciò che sta prima, dopo il system prompt, diventa una coppia di messaggi:
il riassunto (ruolo user) e una breve conferma (ruolo assistant). Un riassunto precedente
finisce dentro il nuovo.

Il riassunto si chiede mandando la cronologia così com'è fino al taglio, con gli stessi
tool, più un'istruzione finale: il prefisso è già nella cache dell'engine e si paga
quasi solo la generazione.
"""

import time
from dataclasses import dataclass

from openai import AsyncOpenAI

from mcp_host.agent import ChatOptions
from mcp_host.config import COMPACT_KEEP_TURNS, COMPACT_MAX_TOKENS, CONTEXT_ALERT
from mcp_host.registry import ToolRegistry, estimate_tokens

SUMMARY_PREFIX = "[Riassunto della conversazione precedente]"
SUMMARY_ACK = "Ok, proseguo da qui."
SUMMARY_INSTRUCTION = (
    "Stop the conversation here. Write a compact summary of the conversation above, to replace it. "
    "Write it in Italian, at most 200 words, as short bullet points under these headings: "
    "Fatti e dati, Decisioni, Domande aperte, Sull'utente (skip empty headings). "
    "Keep only what is needed to continue the conversation: facts, numbers, names, dates, places "
    "and file paths, exactly as they are. Do not describe how answers were obtained (no mention "
    "of tools, functions or the system) and do not repeat the date/time stamps. "
    "Do not call tools and write nothing but the summary."
)


class CompactError(Exception):
    """Il modello non ha prodotto un riassunto utilizzabile."""


@dataclass(frozen=True)
class CompactResult:
    summarized_turns: int  # richieste finite nel riassunto (un riassunto precedente non conta)
    kept_turns: int
    summary: str
    elapsed_s: float
    estimated_tokens: int  # stima del contesto dopo il riassunto (cronologia + tool attivi)

    def to_dict(self) -> dict:
        return {
            "summarized_turns": self.summarized_turns,
            "kept_turns": self.kept_turns,
            "summary": self.summary,
            "elapsed_s": self.elapsed_s,
            "estimated_tokens": self.estimated_tokens,
        }


def is_summary(message: dict) -> bool:
    return message.get("role") == "user" and str(message.get("content", "")).startswith(SUMMARY_PREFIX)


def turn_starts(messages: list[dict]) -> list[int]:
    """Indici delle richieste dell'utente (esclusi i riassunti)."""
    return [i for i, m in enumerate(messages) if m.get("role") == "user" and not is_summary(m)]


def find_cut(messages: list[dict], keep: int = COMPACT_KEEP_TURNS) -> int | None:
    """Indice da cui la cronologia resta intera; None se non c'è niente da riassumere."""
    starts = turn_starts(messages)
    if len(starts) <= keep:
        return None
    return starts[-keep] if keep > 0 else len(messages)


def summary_messages(summary: str) -> list[dict]:
    return [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary}"},
        {"role": "assistant", "content": SUMMARY_ACK},
    ]


def replace_with_summary(messages: list[dict], cut: int, summary: str) -> None:
    """Sostituisce, in place, i messaggi fra il system prompt e `cut`."""
    messages[1:cut] = summary_messages(summary)


def needs_compaction(context_tokens: int | None, limit: int) -> bool:
    return context_tokens is not None and context_tokens / limit >= CONTEXT_ALERT


async def request_summary(
    llm: AsyncOpenAI, history: list[dict], tools: list[dict], options: ChatOptions
) -> str:
    request = ChatOptions(options.model, thinking=False, temperature=options.temperature,
                          max_tokens=COMPACT_MAX_TOKENS)  # fmt: skip
    response = await llm.chat.completions.create(
        messages=[*history, {"role": "user", "content": SUMMARY_INSTRUCTION}],
        tools=tools or None,
        **request.request_kwargs(),
    )
    message = response.choices[0].message
    summary = (message.content or "").strip()
    if not summary or message.tool_calls:
        raise CompactError("il modello non ha prodotto un riassunto (ha risposto vuoto o ha chiamato un tool)")
    return summary


async def compact(
    llm: AsyncOpenAI,
    messages: list[dict],
    registry: ToolRegistry,
    options: ChatOptions,
    keep: int = COMPACT_KEEP_TURNS,
) -> CompactResult | None:
    """Riassume in place; None se le richieste sono `keep` o meno. Se fallisce (CompactError,
    anche quando il riassunto non fa risparmiare token, o errore dell'engine) la cronologia
    resta com'era."""
    cut = find_cut(messages, keep)
    if cut is None:
        return None
    started = time.perf_counter()
    summarized = sum(1 for i in turn_starts(messages) if i < cut)
    summary = await request_summary(llm, messages[:cut], registry.active_definitions(), options)
    old, new = estimate_tokens(messages[1:cut]), estimate_tokens(summary_messages(summary))
    if new >= old:  # con poche richieste vecchie il riassunto può essere più lungo dell'originale
        raise CompactError(f"il riassunto (~{new} token) non è più corto di ciò che sostituisce (~{old} token)")
    replace_with_summary(messages, cut, summary)
    return CompactResult(
        summarized_turns=summarized,
        kept_turns=len(turn_starts(messages)),
        summary=summary,
        elapsed_s=time.perf_counter() - started,
        estimated_tokens=estimate_tokens(messages) + registry.active_tokens(),
    )
