"""Misura se il modello sceglie il tool giusto, con gli argomenti giusti, per un insieme di domande.

Uso (dalla cartella hosts/python, engine acceso):
    .venv/bin/python scripts/misura_scelta_tool.py scripts/prova-scelta-tool.yaml [gruppo]

Guarda solo la prima mossa del modello (il formato delle domande è descritto in
prova-scelta-tool.yaml): i tool non vengono eseguiti e i file citati non devono esistere.
Definizioni, system prompt e richiesta sono quelli veri dell'host.
Variabili: LLM_MODEL, HOST_SERVERS (servers.json da provare), LLM_BASE_URL, RIPETIZIONI (1),
HOST_SHOW_REASONING=1 (ragionamento acceso).
"""

import asyncio
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from openai import AsyncOpenAI

from mcp_host.agent import ChatOptions, StepResult, new_conversation, parse_arguments, stream_step
from mcp_host.clock import user_message
from mcp_host.config import BASE_URL, MODEL, SERVERS_FILE, SHOW_REASONING, SystemPrompt, load_system_prompt
from mcp_host.registry import ServerPool

NO_TOOL = "nessuno"
REPEAT = int(os.environ.get("RIPETIZIONI", "1"))
# Senza tetto un modello che si ripete negli argomenti blocca l'engine fino al timeout.
MAX_TOKENS = 2000


@dataclass(frozen=True)
class Case:
    question: str
    tools: tuple[str, ...]  # vuoto = nessun tool
    arguments: dict[str, str] = field(default_factory=dict)
    before: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return self.tools[0] if self.tools else NO_TOOL


@dataclass(frozen=True)
class Outcome:
    case: Case
    calls: list[tuple[str, dict[str, Any] | str]]

    @property
    def right_tool(self) -> bool:
        """Una sola chiamata al tool atteso; due insieme sono un errore (la seconda è alla cieca)."""
        if not self.case.tools:
            return not self.calls
        return len(self.calls) == 1 and self.calls[0][0] in self.case.tools

    @property
    def right_arguments(self) -> bool:
        if not self.right_tool or not self.case.arguments:
            return self.right_tool
        args = self.calls[0][1]
        return isinstance(args, dict) and all(
            re.search(pattern, str(args.get(name, ""))) for name, pattern in self.case.arguments.items()
        )


def parse_case(raw: dict[str, Any]) -> Case:
    tools = raw["tool"]
    return Case(raw["chiedi"], (tools,) if isinstance(tools, str) else tuple(tools),
                raw.get("argomenti", {}), tuple(raw.get("prima", [])))  # fmt: skip


def conversation(case: Case, prompt: SystemPrompt) -> list[dict]:
    messages = new_conversation(prompt)
    for i, text in enumerate(case.before):
        messages.append(user_message(text) if i % 2 == 0 else {"role": "assistant", "content": text})
    return [*messages, user_message(case.question)]


async def ask(llm: AsyncOpenAI, case: Case, tools: list[dict], prompt: SystemPrompt) -> Outcome:
    result = StepResult()
    options = ChatOptions(model=MODEL, thinking=SHOW_REASONING, max_tokens=MAX_TOKENS)
    async for _ in stream_step(llm, conversation(case, prompt), tools, options, 1, result):
        pass
    return Outcome(case, [(d.name, parse_arguments(d.arguments)) for d in result.tool_calls.values()])


def report(group: str, outcomes: list[Outcome]) -> None:
    total = len(outcomes)
    print(f"\n{group}: tool giusto {sum(o.right_tool for o in outcomes)}/{total}"
          f" · anche gli argomenti {sum(o.right_arguments for o in outcomes)}/{total}")
    by_label: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_label[outcome.case.label].append(outcome)
    for label, items in by_label.items():
        print(f"  {label:<22} tool {sum(o.right_tool for o in items)}/{len(items)}"
              f" · argomenti {sum(o.right_arguments for o in items)}/{len(items)}")
    for o in outcomes:
        if not o.right_arguments:
            calls = " + ".join(f"{name} {args}" for name, args in o.calls) or NO_TOOL
            print(f"  ✗ [{o.case.label}] «{o.case.question}» → {calls}", flush=True)


async def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    groups = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if len(sys.argv) == 3:
        groups = {sys.argv[2]: groups[sys.argv[2]]}
    pool = ServerPool(SERVERS_FILE)
    await pool.start()
    try:
        registry, prompt = pool.registry, load_system_prompt(MODEL)
        print(f"modello {MODEL} · {SERVERS_FILE.name} · tool attivi ~{registry.active_tokens()} token"
              f" · ragionamento {'acceso' if SHOW_REASONING else 'spento'}")
        llm = AsyncOpenAI(base_url=BASE_URL, api_key="local")
        for group, raw in groups.items():
            cases = [parse_case(r) for r in raw] * REPEAT
            report(group, [await ask(llm, c, registry.active_definitions(), prompt) for c in cases])
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
