"""Controllo sull'input: regole, contatori, ban e classificatore, con un classificatore finto."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from mcp_host import guard
from mcp_host.config import ConfigError
from mcp_host.guard import (
    BanState,
    Block,
    GuardPolicy,
    GuardState,
    LlmClassifier,
    Verdict,
    gate,
    load_policy,
    parse_verdict,
    review,
)

POLICY = GuardPolicy.model_validate({
    "contesto": "Classifichi i messaggi della chat di prova.",
    "definizioni": "- pertinente: ...\n- fuori_tema: ...\n- offensivo: ...",
    "limiti": {"fuori_tema": 2, "messaggi": 5},
    "testi": {"bannato": "Bannato.", "solo_telefono": "Chiama."},
})


class FakeClassifier:
    """Restituisce i verdetti nell'ordine dato; un'eccezione al posto del verdetto viene sollevata."""

    def __init__(self, *verdicts: Verdict | Exception) -> None:
        self.verdicts = list(verdicts)
        self.seen: list[str] = []

    async def classify(self, text: str, policy: GuardPolicy) -> Verdict:
        self.seen.append(text)
        item = self.verdicts.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run_reviews(state: GuardState, ban: BanState, *verdicts: Verdict | Exception):
    classifier = FakeClassifier(*verdicts)
    return [asyncio.run(review(state, ban, classifier, f"messaggio {i}")) for i in range(len(verdicts))]


def test_open_gate_by_default():
    assert gate(GuardState(POLICY), BanState()).block is None


def test_offensive_bans_and_next_message_is_blocked():
    state, ban = GuardState(POLICY), BanState()
    [result] = run_reviews(state, ban, Verdict.OFFENSIVE)
    assert result.banned and ban.banned and ban.message == "messaggio 0"
    assert gate(state, ban) == guard.Gate(Block.BANNED, "Bannato.")


def test_ban_is_global_across_conversations():
    ban = BanState()
    run_reviews(GuardState(POLICY), ban, Verdict.OFFENSIVE)
    assert gate(GuardState(POLICY), ban).block is Block.BANNED  # «Nuova conversazione» non basta


def test_off_topic_over_limit_means_phone_only():
    state, ban = GuardState(POLICY), BanState()
    results = run_reviews(state, ban, Verdict.OFF_TOPIC, Verdict.PERTINENT, Verdict.OFF_TOPIC)
    assert [r.off_topic for r in results] == [1, 1, 2]
    assert gate(state, ban).block is None  # 2 fuori tema: ancora ammessi
    run_reviews(state, ban, Verdict.OFF_TOPIC)
    assert state.phone_only and gate(state, ban) == guard.Gate(Block.PHONE_ONLY, "Chiama.")
    assert not ban.banned


def test_message_limit_means_phone_only():
    state, ban = GuardState(POLICY), BanState()
    results = run_reviews(state, ban, *[Verdict.PERTINENT] * 5)
    assert [r.phone_only for r in results] == [False, False, False, False, True]
    assert gate(state, ban).block is Block.PHONE_ONLY


def test_classifier_error_is_not_punished():
    state, ban = GuardState(POLICY), BanState()
    [result] = run_reviews(state, ban, RuntimeError("engine spento"))
    assert result.verdict is Verdict.UNKNOWN and result.error == "engine spento"
    assert result.messages == 1 and result.off_topic == 0 and not ban.banned


def test_unban_and_reset():
    state, ban = GuardState(POLICY), BanState()
    run_reviews(state, ban, Verdict.OFF_TOPIC, Verdict.OFF_TOPIC, Verdict.OFF_TOPIC, Verdict.OFFENSIVE)
    ban.unban()
    state.reset()
    assert gate(state, ban).block is None and state.messages == 0


@pytest.mark.parametrize(
    ("state", "enabled"),
    [(GuardState(None), True), (GuardState(POLICY, enabled=False), True), (GuardState(POLICY), False)],
    ids=["senza regole", "spento nella conversazione", "HOST_GUARD=0"],
)
def test_inactive_guard_does_nothing(monkeypatch, state, enabled):
    monkeypatch.setattr(guard, "GUARD_ENABLED", enabled)
    ban = BanState(banned=True)
    assert gate(state, ban).block is None
    classifier = FakeClassifier(Verdict.OFFENSIVE)
    assert asyncio.run(review(state, ban, classifier, "x")) is None and classifier.seen == []


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [("offensivo", Verdict.OFFENSIVE), (" Fuori_tema.", Verdict.OFF_TOPIC),
     ("pertinente\n", Verdict.PERTINENT), ("", Verdict.UNKNOWN), ("forse", Verdict.UNKNOWN)],
)
def test_parse_verdict(answer, verdict):
    assert parse_verdict(answer) is verdict


def test_llm_classifier_request():
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="offensivo"))])

    llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    verdict = asyncio.run(LlmClassifier(llm, "modello-x").classify("ciao", POLICY))
    assert verdict is Verdict.OFFENSIVE
    [call] = calls
    assert call["model"] == "modello-x" and call["temperature"] == 0
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert call["messages"][0]["content"].startswith("Classifichi i messaggi della chat di prova.")
    assert call["messages"][1]["content"] == "Messaggio: ciao"


def test_load_policy(tmp_path: Path):
    assert load_policy("default.md", tmp_path) is None
    (tmp_path / "default.guard.yaml").write_text(
        "contesto: c\ndefinizioni: d\ntesti: {bannato: b, solo_telefono: s}\n", encoding="utf-8"
    )
    policy = load_policy("default.md", tmp_path)
    assert policy is not None and policy.limiti.fuori_tema == 2 and policy.limiti.messaggi == 20


@pytest.mark.parametrize(
    "text",
    ["contesto: c\n", "contesto: c\ndefinizioni: d\ntesti: {bannato: b, solo_telefono: s}\nextra: 1\n", "a: [\n"],
    ids=["campi mancanti", "campo sconosciuto", "yaml non valido"],
)
def test_load_policy_errors(tmp_path: Path, text: str):
    (tmp_path / "default.guard.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="default.guard.yaml"):
        load_policy("default.md", tmp_path)


def test_real_policy_files_are_valid():
    prompts = Path(__file__).resolve().parents[2] / "prompts"
    for path in prompts.glob("*.guard.yaml"):
        assert load_policy(path.name.removesuffix(".guard.yaml") + ".md", prompts) is not None
