"""The dedup judge on the decision slot (LSBN-F-12, release 3.2.0; arch §6.3/§7.3/§13.6).

The judge returns the SAME external contract (`JudgeResult.verdict: bool`), but the decision
may come from the decision slot: the state — the live user template `judge_user`, one
`noul` question of the registry, `label == "true"` → the verdict «DUPLICATE». The switch to
the generative path — for three reasons (`unavailable`/`unsupported`/
`low_confidence`) with a `decision_fallback` record in the journal; with
`DECISION_FALLBACK=false` the generative verdict is NOT taken (the contract #39 —
the task waits). A disabled decision (`decider=None`) — exactly the previous behaviour.

A unit without a network: the decision client and the generative slot — on httpx.MockTransport.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from app.config import get_settings
from app.services.decision import DecisionService
from app.services.judge import JudgeError, JudgeResult, JudgeService
from app.services.llm_client import LLMClient, SlotSpec
from app.services.operations import OPERATION_REGISTRY
from app.services.prompts import PromptRegistry
from app.services.slot_outcome import SlotOutcome
from app.services.validators import ValidationContext, validate_judge

TEXT_NEW = "По дороге домой зашёл в магазин: взял молоко и хлеб."
TEXT_CANDIDATE = "Купил молоко и хлеб по дороге домой."
JUDGE_QUESTION = "is_text_duplicate"


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def decision_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """The settings with the decision slot enabled (the generative judge — from conftest)."""
    return make_settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://127.0.0.1:11434",
        DECISION_MODEL="decision-test",
        **env,
    )


class Recorder:
    """The transport log: it counts the requests and hands out the scripted answers in order."""

    def __init__(self, actions: list) -> None:
        self.actions = actions
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        action = self.actions.pop(0) if len(self.actions) > 1 else self.actions[0]
        if isinstance(action, Exception):
            raise action
        return action

    @property
    def calls(self) -> int:
        return len(self.requests)


def systemone(answers: dict) -> httpx.Response:
    """The answer of `/v1/systemone` (the actual form of the server, verified 2026-10-10)."""
    return httpx.Response(200, json={"answers": answers})


def noul(probability: float) -> httpx.Response:
    return systemone({JUDGE_QUESTION: {"type": "noul", "noul": probability}})


def chat_body(content: str = "**DUPLICATE**") -> httpx.Response:
    """The answer of the generative judge slot (`/api/chat`).

    Release 3.10.0 (P-19): exactly one marker — the judge validator rejects
    any text outside it (spec 6.2).
    """
    return httpx.Response(
        200,
        json={
            "model": "test-judge-model",
            "message": {"role": "assistant", "content": content},
            "done": True,
        },
    )


def make_judge(
    settings,
    decision_actions: list,
    generative_actions: list,
    registry: PromptRegistry | None = None,
):
    """A judge with the decision slot on MockTransport and a generative duplicate path."""
    registry = registry if registry is not None else PromptRegistry(None)
    decision_recorder = Recorder(decision_actions)
    decider = DecisionService(
        settings,
        llm=LLMClient(
            SlotSpec.for_decision(settings), transport=decision_recorder.handler
        ),
        registry=registry,
    )
    generative = Recorder(generative_actions)
    judge = JudgeService(
        settings,
        httpx.MockTransport(generative.handler),
        registry=registry,
        decider=decider,
    )
    return judge, decider, decision_recorder, generative


def payloads(recorder: Recorder) -> list[dict]:
    return [json.loads(request.read().decode()) for request in recorder.requests]


def events(caplog, name: str) -> list:
    return [record for record in caplog.records if getattr(record, "event", None) == name]


# --- the verdict from the decision -------------------------------------------------------


def test_verdict_from_noul_true(monkeypatch, caplog) -> None:
    """`noul=0.95` → a duplicate; `noul=0.02` → not a duplicate; the generative path is not called."""
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [noul(0.95)], [chat_body()]
        )
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
        assert isinstance(result, JudgeResult)
        assert result.verdict is True
        assert result.meta.model_type == "decision"
        assert generative.calls == 0

        judge, decider, decision, generative = make_judge(
            settings, [noul(0.02)], [chat_body()]
        )
        assert judge.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is False
    assert decision.calls == 1
    assert events(caplog, "decision_fallback") == []


def test_decision_call_uses_pilot_state(monkeypatch, caplog) -> None:
    """The `state` — the live `judge_user`; the question — the registry `noul`, the wording in `instructions`."""
    settings = decision_settings(monkeypatch)
    registry = PromptRegistry(None)
    judge, decider, decision, generative = make_judge(
        settings, [noul(0.95)], [chat_body()], registry
    )
    judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert decision.calls == 1
    request = decision.requests[0]
    assert request.url.path == "/v1/systemone"
    body = json.loads(request.read().decode())
    assert body["model"] == "decision-test"
    assert body["state"] == registry.judge_user.format(
        text_new=TEXT_NEW, text_candidate=TEXT_CANDIDATE
    )
    assert len(body["questions"]) == 1
    assert list(body["questions"]) == [JUDGE_QUESTION]
    question = body["questions"][JUDGE_QUESTION]
    assert question["type"] == "noul"
    assert question["instructions"] == registry.decision_questions["judge"][0].text
    assert question["criteria"] == {
        "true": "both texts carry the same fact with matching details",
        "false": "the texts differ in facts, details or intent",
    }


# --- the switch to the generative slot ----------------------------------------


def test_fallback_on_low_confidence(monkeypatch, caplog) -> None:
    """A probability in the zone → the generative path; `low_confidence` in the journal."""
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [noul(0.5)], [chat_body("**DUPLICATE**")]
        )
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert result.verdict is True  # the verdict was given by the generative slot
    assert generative.calls == 1
    records = events(caplog, "decision_fallback")
    assert records, "ожидалось событие decision_fallback"
    assert records[0].slot == "decision"
    assert records[0].operation == "judge"
    assert records[0].reason == "low_confidence"
    assert records[0].probability == 0.5


def test_fallback_on_unavailable(monkeypatch, caplog) -> None:
    """The decision slot is unavailable → the generative path; with an open break — without HTTP."""
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [httpx.Response(401, json={"error": "unauthorized"})], [chat_body()]
        )
        assert judge.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
        assert generative.calls == 1
        assert decision.calls == 1
        # The break is open (auth) — the decisions wait, they do not hit the slot again.
        assert judge.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
    assert decision.calls == 1
    records = [
        record for record in events(caplog, "decision_fallback")
        if record.reason == "unavailable"
    ]
    assert len(records) >= 1
    assert records[-1].operation == "judge"


def test_fallback_on_unsupported(monkeypatch, caplog) -> None:
    """A refusal by the contract (the answer has no decision of the question) → the generative path, `unsupported`."""
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [systemone({})], [chat_body()]
        )
        assert judge.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
    assert generative.calls == 1
    assert decision.calls == 1
    records = events(caplog, "decision_fallback")
    assert records and records[0].reason == "unsupported"


def test_slot_disabled_by_check_is_unavailable(monkeypatch, caplog) -> None:
    """The slot is switched off by the startup check (`can_decide()` is false) → `unavailable`, NOT `unsupported` (f12-04).

    «There is no slot now» and «the model cannot» are different things: the operator must see
    an honest picture; there is still no call, the switch counter grows.
    """
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [noul(0.95)], [chat_body()]
        )
        decider.disable()
        assert decider.can_decide() is False
        assert judge.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
    assert generative.calls == 1
    assert decision.calls == 0
    records = events(caplog, "decision_fallback")
    assert records and records[0].reason == "unavailable"
    snapshot = decider.snapshot()
    assert snapshot["by_reason"]["unavailable"] == 1
    assert snapshot["by_reason"]["unsupported"] == 0


def test_fallback_disabled_waits(monkeypatch, caplog) -> None:
    """`DECISION_FALLBACK=false` and the slot is unavailable → JudgeError UNAVAILABLE, without generation."""
    settings = decision_settings(monkeypatch, DECISION_FALLBACK="false")
    with caplog.at_level(logging.INFO, logger="app"):
        judge, decider, decision, generative = make_judge(
            settings, [httpx.Response(401, json={"error": "unauthorized"})], [chat_body()]
        )
        with pytest.raises(JudgeError) as excinfo:
            judge.judge(TEXT_NEW, TEXT_CANDIDATE)
        # There were no switches — they refused once: the counter and the event are exactly one.
        fallbacks = [
            record
            for record in events(caplog, "decision_fallback")
            if record.reason == "unavailable"
        ]
        assert len(fallbacks) == 1
        assert decider.snapshot()["fallbacks"] == 1
    assert excinfo.value.outcome is SlotOutcome.UNAVAILABLE
    assert generative.calls == 0  # the verdict of the generative path is not taken — the task waits


# --- a regression ------------------------------------------------------------------


def test_contract_unchanged() -> None:
    """`JudgeResult.verdict` — a bool; the marker parser is the LIVE validator.

    Release 3.10.0 (P-19, M-2): the dead `JudgeService._verdict` is gone — the
    live parser is `validators.validate_judge`.
    """
    ctx = ValidationContext(
        operation="judge", contract=OPERATION_REGISTRY["judge"].contract
    )
    assert validate_judge("**DUPLICATE**", ctx).value is True
    assert validate_judge("**NOT DUPLICATE**", ctx).value is False
    # an answer without a marker — a violation, never a silent "not duplicate"
    assert validate_judge("I am not sure", ctx).violations


def test_decision_disabled_same_as_before(monkeypatch, caplog) -> None:
    """`decider=None` → exactly the previous generative call, the journal fields are the previous ones."""
    settings = decision_settings(monkeypatch)
    generative = Recorder([chat_body("**NOT DUPLICATE**")])
    judge = JudgeService(
        settings, httpx.MockTransport(generative.handler), registry=PromptRegistry(None)
    )
    with caplog.at_level(logging.INFO, logger="app"):
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert result.verdict is False
    assert generative.calls == 1
    body = payloads(generative)[0]
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["content"] == f"TEXT 1:\n{TEXT_NEW}\n\nTEXT 2:\n{TEXT_CANDIDATE}"
    assert events(caplog, "decision_answer") == []
    assert events(caplog, "decision_fallback") == []


# --- LSBN-F-31 (P-6): the multilabel fallback ---------------------------------


from app.services.decision import THRESHOLD_MODE_LOG  # noqa: E402
from app.services.dedup_actions import (  # noqa: E402
    JUDGE_ACTIONS_GROUP,
    QUESTION_NAMES,
)


def four_noul(probabilities: dict[str, float]) -> httpx.Response:
    """The four answers of the judge_actions group (one call)."""
    return systemone(
        {
            name: {"type": "noul", "noul": probability}
            for name, probability in probabilities.items()
        }
    )


MERGE_PROBS = {
    "same_entity": 0.95,
    "facts_match": 0.9,
    "contradicts": 0.1,
    "complements": 0.2,
}


def multilabel_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    return decision_settings(monkeypatch, DEDUP_ACTION_MODE="multilabel", **env)


def test_multilabel_success_no_fallback(monkeypatch, caplog) -> None:
    """The four log-mode answers: one call, the derived action, no fallback."""
    settings = multilabel_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, _decider, decision, generative = make_judge(
            settings, [four_noul(MERGE_PROBS)], [chat_body()]
        )
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert result.verdict is True
    assert result.action == "merge"
    assert result.fallback is False
    assert generative.calls == 0
    assert decision.calls == 1
    # The request carried the four questions of the group.
    body = json.loads(decision.requests[0].read().decode())
    # The server contract: `questions` is an OBJECT name -> question.
    assert list(body["questions"].keys()) == list(QUESTION_NAMES)
    assert events(caplog, "decision_fallback") == []


def test_multilabel_low_confidence_unreachable_with_log(monkeypatch) -> None:
    """The AC: in multilabel with threshold_mode="log" low_confidence never
    fires - an "uncertain" answer (~0.02 / ~0.5) still passes decide()."""
    registry = PromptRegistry(None)
    for question in registry.decision_questions[JUDGE_ACTIONS_GROUP]:
        assert question.threshold_mode == THRESHOLD_MODE_LOG
    settings = multilabel_settings(monkeypatch)
    uncertain = {name: probability for name, probability in MERGE_PROBS.items()}
    uncertain["same_entity"] = 0.02  # would be low_confidence under `gate`
    uncertain["facts_match"] = 0.5  # exactly on the transport cut -> "true"
    judge, _decider, decision, generative = make_judge(
        settings, [four_noul(uncertain)], [chat_body()]
    )
    result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    # a=F with b=T: the inconsistent set - nothing + uncertain (FR-31.9),
    # NOT a switch to the generative path.
    assert result.action == "nothing"
    assert result.uncertain is True
    assert result.fallback is False
    assert generative.calls == 0


def test_multilabel_fallback_unavailable_gives_merge(monkeypatch, caplog) -> None:
    """The decision slot is down: `unavailable` -> the generative path; the
    duplicate verdict becomes a `merge` action, `fallback=True`."""
    settings = multilabel_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        judge, _decider, decision, generative = make_judge(
            settings, [httpx.Response(500, text="boom")], [chat_body()]
        )
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert decision.calls == 1
    assert generative.calls == 1
    assert result.verdict is True
    assert result.action == "merge"
    assert result.link_kind is None  # no `link` in the fallback
    assert result.fallback is True
    reasons = [record.reason for record in events(caplog, "decision_fallback")]
    assert reasons == ["unavailable"]


def test_multilabel_fallback_unsupported_gives_nothing(monkeypatch, caplog) -> None:
    """An incomplete decision answer (`unsupported`) -> the generative path;
    NOT DUPLICATE - `nothing`."""
    settings = multilabel_settings(monkeypatch)
    incomplete = {name: probability for name, probability in MERGE_PROBS.items()}
    del incomplete["complements"]  # the server omitted the fourth answer
    with caplog.at_level(logging.INFO, logger="app"):
        judge, _decider, decision, generative = make_judge(
            settings, [four_noul(incomplete)], [chat_body("**NOT DUPLICATE**")]
        )
        result = judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert result.verdict is False
    assert result.action == "nothing"
    assert result.fallback is True
    reasons = [record.reason for record in events(caplog, "decision_fallback")]
    assert reasons == ["unsupported"]


def test_multilabel_fallback_false_waits(monkeypatch, caplog) -> None:
    """DECISION_FALLBACK=false: no generative verdict - JudgeError, the pair
    waits (back-off); NO dedup-action fields were produced at all."""
    settings = multilabel_settings(monkeypatch, DECISION_FALLBACK="false")
    judge, _decider, decision, generative = make_judge(
        settings, [httpx.Response(500, text="boom")], [chat_body()]
    )
    with pytest.raises(JudgeError) as excinfo:
        judge.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert excinfo.value.outcome == SlotOutcome.UNAVAILABLE
    assert generative.calls == 0
