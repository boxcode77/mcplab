"""Riassunto della conversazione: divisione in turni e sostituzione, con un finto LLM."""

import asyncio
from types import SimpleNamespace

import pytest

from mcp_host.agent import ChatOptions
from mcp_host.compact import (
    SUMMARY_ACK,
    SUMMARY_INSTRUCTION,
    CompactError,
    compact,
    find_cut,
    is_summary,
    needs_compaction,
    turn_starts,
)

SYSTEM = {"role": "system", "content": "prompt"}


def turn(n: int, with_tool: bool = False) -> list[dict]:
    """Una richiesta dell'utente con, facoltativi, chiamata e risultato di un tool."""
    messages = [{"role": "user", "content": f"domanda {n}"}]
    if with_tool:
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{n}", "type": "function",
                                                                 "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{n}", "content": f"risultato {n}"},
        ]  # fmt: skip
    # risposte lunghe quanto basta perché un riassunto breve faccia risparmiare token
    return messages + [{"role": "assistant", "content": f"risposta {n} " + "dettagli " * 40}]


def conversation(turns: int) -> list[dict]:
    messages = [SYSTEM]
    for n in range(1, turns + 1):
        messages += turn(n, with_tool=n % 2 == 0)
    return messages


class FakeLLM:
    """Restituisce un riassunto fisso e registra i messaggi ricevuti."""

    def __init__(self, content: str | None = "- riassunto", tool_calls: list | None = None) -> None:
        self.sent: list[dict] = []
        message = SimpleNamespace(content=content, tool_calls=tool_calls)
        self.response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, messages: list[dict], **_: object) -> SimpleNamespace:
        self.sent = messages
        return self.response


class FakeRegistry:
    def active_definitions(self) -> list[dict]:
        return []

    def active_tokens(self) -> int:
        return 0


def run_compact(llm: FakeLLM, messages: list[dict]):
    return asyncio.run(compact(llm, messages, FakeRegistry(), ChatOptions()))  # type: ignore[arg-type]


def test_nothing_to_summarize_with_two_turns() -> None:
    assert find_cut(conversation(2)) is None
    assert run_compact(FakeLLM(), conversation(2)) is None


def test_keeps_last_two_turns_intact() -> None:
    messages = conversation(4)
    last_two = messages[turn_starts(messages)[-2]:]
    result = run_compact(FakeLLM(), messages)
    assert result is not None and result.summarized_turns == 2 and result.kept_turns == 2
    assert messages[0] == SYSTEM
    assert is_summary(messages[1]) and messages[2] == {"role": "assistant", "content": SUMMARY_ACK}
    assert messages[3:] == last_two


def test_request_uses_history_up_to_cut_plus_instruction() -> None:
    messages = conversation(3)
    cut = find_cut(messages)
    expected = messages[:cut]
    llm = FakeLLM()
    run_compact(llm, messages)
    assert llm.sent[:-1] == expected  # stesso prefisso: resta nella cache dell'engine
    assert llm.sent[-1] == {"role": "user", "content": SUMMARY_INSTRUCTION}


def test_previous_summary_is_merged_not_counted() -> None:
    messages = conversation(3)
    run_compact(FakeLLM("- primo"), messages)
    messages += turn(4)
    result = run_compact(FakeLLM("- secondo"), messages)
    assert result is not None and result.summarized_turns == 1
    assert sum(is_summary(m) for m in messages) == 1
    assert "- secondo" in messages[1]["content"]


@pytest.mark.parametrize("content, tool_calls", [("", None), ("   ", None), ("testo", [object()])])
def test_bad_summary_leaves_history_unchanged(content: str, tool_calls: list | None) -> None:
    messages = conversation(4)
    before = [dict(m) for m in messages]
    with pytest.raises(CompactError):
        run_compact(FakeLLM(content, tool_calls), messages)
    assert messages == before


def test_summary_longer_than_original_is_refused() -> None:
    messages = conversation(3)
    before = [dict(m) for m in messages]
    with pytest.raises(CompactError, match="non è più corto"):
        run_compact(FakeLLM("x" * 5000), messages)
    assert messages == before


@pytest.mark.parametrize("used, expected", [(None, False), (14_000, False), (14_746, True), (16_000, True)])
def test_needs_compaction_at_90_percent(used: int | None, expected: bool) -> None:
    assert needs_compaction(used, 16_384) is expected
