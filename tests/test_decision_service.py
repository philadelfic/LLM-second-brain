"""The decision slot: the decisions service (LSBN-F-12, release 3.2.0; arch §6.4/§13.6).

A unit without a network: the client on httpx.MockTransport. What is covered: a disabled slot —
a noop without the calls (and without the counters — it is not a switch, f12-04); the threshold and the zone
give three reasons of the switch (`low_confidence`/accepted); its own slot outage
saves the calls and recovers with a probe knock; the ceiling of the labels —
`unsupported` without a call; the dictionary of the reasons is closed (exactly three keys of `by_reason`,
`fallbacks == sum`, a foreign name — `ValueError`).
"""

from __future__ import annotations

import logging
from dataclasses import replace

import httpx
import pytest

from app.config import get_settings
from app.services import build_services
from app.services.decision import (
    DECISION_SCALES,
    SCALE_CONFIDENCE,
    SCALE_PROBABILITY,
    DecisionQuestion,
    DecisionService,
    DecisionUnavailable,
)
from app.services.llm_client import (
    DECISION_CHECK_AUTH_FAILED,
    DECISION_CHECK_UNREACHABLE,
    DECISION_CHECK_UNSUPPORTED,
    LLMClient,
    SlotSpec,
)
from app.services.prompts import PromptRegistry
from app.services.slot_outcome import SlotOutcome

STATE = "state text"


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def decision_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    return make_settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
        **env,
    )


class Recorder:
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


def make_service(settings, actions: list) -> tuple[DecisionService, Recorder]:
    recorder = Recorder(actions)
    llm = LLMClient(SlotSpec.for_decision(settings), transport=recorder.handler)
    service = DecisionService(settings, llm=llm, registry=PromptRegistry(None))
    return service, recorder


def noul_question(**kwargs) -> DecisionQuestion:
    return DecisionQuestion(name="q", text="Is Q true?", kind="noul", **kwargs)


def answers(payload: dict) -> httpx.Response:
    return httpx.Response(200, json={"answers": payload})


def events_of(caplog, name: str) -> list:
    """The log records with the field `event` = name (the events of the application)."""
    return [
        record for record in caplog.records if getattr(record, "event", None) == name
    ]


# --- the disabled slot --------------------------------------------------------


def test_disabled_is_noop(monkeypatch) -> None:
    settings = make_settings(
        monkeypatch,
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
    )
    services = build_services(settings)
    assert services.decision is None
    assert services.llm_decision is None

    service, recorder = make_service(settings, [answers({"q": {"noul": 0.9}})])
    assert service.can_decide() is False
    with pytest.raises(DecisionUnavailable):
        service.decide(STATE, [noul_question()], operation="judge")
    assert recorder.calls == 0


# --- the threshold and the zone ------------------------------------------------------------


def test_threshold_zone_low_confidence(monkeypatch) -> None:
    service, _ = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.52}})]
    )
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "low_confidence"
    assert excinfo.value.answer is not None
    assert excinfo.value.answer.probability == pytest.approx(0.52)


def test_threshold_decision_above_zone(monkeypatch) -> None:
    service, _ = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.9}})]
    )
    result = service.decide(STATE, [noul_question()], operation="judge")
    assert result.answers["q"].label == "true"
    assert result.meta.slot == "decision"
    assert result.meta.model == "decision-test"


def test_choice_below_threshold_low_confidence(monkeypatch) -> None:
    service, _ = make_service(
        decision_settings(monkeypatch),
        [answers({"q": {"choice": "task", "probabilities": {"task": 0.52, "generic": 0.1}}})],
    )
    question = DecisionQuestion(
        name="q", text="Where?", kind="choice", labels=("task", "generic"), criteria={"task": "x", "generic": "y"}
    )
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [question], operation="classify")
    assert excinfo.value.reason == "low_confidence"
    assert excinfo.value.answer.label == "task"


# --- LSBN-F-37: the choice by confidence, its own threshold -------------------------------


def choice_question() -> DecisionQuestion:
    """A `choice` question with two variants (as in the marking of a node)."""
    return DecisionQuestion(
        name="q",
        text="Where?",
        kind="choice",
        labels=("task", "generic"),
        criteria={"task": "x", "generic": "y"},
    )


def test_choice_accepted_by_confidence(monkeypatch) -> None:
    """A `choice` is decided by the confidence: there is no probability of a label, but there is a decision.

    The confidence 0.8 is above DECISION_CHOICE_THRESHOLD (0.6) plus the zone 0.05 — the answer
    is accepted, although the `probability` of the label did not come at all.
    """
    service, _ = make_service(
        decision_settings(monkeypatch),
        [answers({"q": {"choice": "task", "confidence": 0.8}})],
    )
    result = service.decide(STATE, [choice_question()], operation="classify")
    assert result.answers["q"].label == "task"
    assert result.answers["q"].probability is None
    assert result.answers["q"].confidence == pytest.approx(0.8)


def test_choice_high_probability_low_confidence_is_rejected(monkeypatch) -> None:
    """A high probability of a label does not save it: the confidence decides (LSBN-F-37)."""
    service, _ = make_service(
        decision_settings(monkeypatch),
        [
            answers(
                {
                    "q": {
                        "choice": "task",
                        "probabilities": {"task": 0.9, "generic": 0.1},
                        "confidence": 0.1,
                    }
                }
            )
        ],
    )
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [choice_question()], operation="classify")
    assert excinfo.value.reason == "low_confidence"
    assert excinfo.value.answer is not None
    assert excinfo.value.answer.probability == pytest.approx(0.9)
    assert excinfo.value.answer.confidence == pytest.approx(0.1)


def test_choice_threshold_is_independent_of_general_threshold(monkeypatch) -> None:
    """The choice threshold comes from DECISION_CHOICE_THRESHOLD, and not from DECISION_THRESHOLD."""
    service, _ = make_service(
        decision_settings(monkeypatch, DECISION_THRESHOLD="0.95"),
        [answers({"q": {"choice": "task", "confidence": 0.7}})],
    )
    result = service.decide(STATE, [choice_question()], operation="classify")
    assert result.answers["q"].label == "task"


def test_noul_ignores_confidence(monkeypatch) -> None:
    """For noul/score — the previous logic: the threshold by probability, the confidence does not take part."""
    service, _ = make_service(
        decision_settings(monkeypatch),
        [answers({"q": {"noul": 0.9, "confidence": 0.05}})],
    )
    result = service.decide(STATE, [noul_question()], operation="judge")
    assert result.answers["q"].label == "true"


def test_scales_are_a_closed_vocabulary() -> None:
    """The scale of the threshold — a closed dictionary: the log writes exactly these two names."""
    assert set(DECISION_SCALES) == {SCALE_CONFIDENCE, SCALE_PROBABILITY}


def test_choice_without_confidence_falls_back_to_general_threshold(
    monkeypatch, caplog
) -> None:
    """A choice without a confidence: the bare probability and DECISION_THRESHOLD, not the choice threshold.

    The scales are not mixed (the review of LSBN-F-37): we compare the bare probability with the common
    threshold, and the fallback itself is visible in the log as a warning — one line per service.
    """
    settings = decision_settings(
        monkeypatch, DECISION_THRESHOLD="0.5", DECISION_CHOICE_THRESHOLD="0.6"
    )
    service, _ = make_service(
        settings,
        [
            answers(
                {"q": {"choice": "task", "probabilities": {"task": 0.7, "generic": 0.3}}}
            )
        ],
    )
    with caplog.at_level(logging.INFO, logger="app"):
        result = service.decide(STATE, [choice_question()], operation="classify")
    assert result.answers["q"].label == "task"
    (warning,) = events_of(caplog, "decision_scale_fallback")
    assert warning.scale == SCALE_PROBABILITY
    assert warning.threshold == pytest.approx(0.5)
    answer = events_of(caplog, "decision_answer")[0].answers["q"]
    assert answer["applied_scale"] == SCALE_PROBABILITY
    assert answer["applied_threshold"] == pytest.approx(0.5)
    # A second such answer in the same service is silent: one line per process.
    with caplog.at_level(logging.INFO, logger="app"):
        service.decide(STATE, [choice_question()], operation="classify")
    assert len(events_of(caplog, "decision_scale_fallback")) == 1


def test_question_threshold_wins_over_knobs(monkeypatch, caplog) -> None:
    """The threshold of the question from the registry is stronger than the knob — it also goes into the log (LSBN-F-37)."""
    service, _ = make_service(
        decision_settings(monkeypatch, DECISION_CHOICE_THRESHOLD="0.95"),
        [answers({"q": {"choice": "task", "confidence": 0.8}})],
    )
    question = replace(choice_question(), threshold=0.7)
    with caplog.at_level(logging.INFO, logger="app"):
        result = service.decide(STATE, [question], operation="classify")
    assert result.answers["q"].label == "task"
    answer = events_of(caplog, "decision_answer")[0].answers["q"]
    assert answer["applied_threshold"] == pytest.approx(0.7)
    assert answer["applied_scale"] == SCALE_CONFIDENCE


# --- its own outage -------------------------------------------------------------


def test_breaker_skips_call_when_paused(monkeypatch) -> None:
    service, recorder = make_service(
        decision_settings(monkeypatch), [httpx.Response(401, text="nope")]
    )
    with pytest.raises(DecisionUnavailable) as first:
        service.decide(STATE, [noul_question()], operation="judge")
    assert first.value.reason == "unavailable"
    assert recorder.calls == 1
    # The outage is open (401 = auth): the second call without an HTTP request.
    with pytest.raises(DecisionUnavailable) as second:
        service.decide(STATE, [noul_question()], operation="judge")
    assert second.value.reason == "unavailable"
    assert recorder.calls == 1


def test_breaker_auth_opens_and_probe_recovers(monkeypatch) -> None:
    service, _ = make_service(
        decision_settings(monkeypatch),
        [httpx.Response(401, text="nope"), answers({"probe": {"noul": 0.9}})],
    )
    with pytest.raises(DecisionUnavailable):
        service.decide(STATE, [noul_question()], operation="judge")
    assert service.snapshot()["breaker"]["state"] == "paused"
    assert service.probe() == "ok"
    assert service.snapshot()["breaker"]["state"] == "closed"


# --- the ceiling of the labels -----------------------------------------------------------


def test_too_many_labels_unsupported(monkeypatch) -> None:
    service, recorder = make_service(
        decision_settings(monkeypatch, DECISION_MAX_LABELS="2"), [httpx.Response(500, text="x")]
    )
    question = DecisionQuestion(
        name="q",
        text="Where?",
        kind="choice",
        labels=("a", "b", "c"),
        criteria={"a": "1", "b": "2", "c": "3"},
    )
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [question], operation="classify")
    assert excinfo.value.reason == "unsupported"
    assert recorder.calls == 0


# --- the counters and the registry -------------------------------------------------------


def test_questions_for_reads_registry(monkeypatch) -> None:
    service, _ = make_service(decision_settings(monkeypatch), [answers({})])
    judge = service.questions_for("judge")
    assert [question.name for question in judge] == ["is_text_duplicate"]
    assert judge[0].kind == "noul"
    assert service.questions_for("missing") == []


def test_snapshot_counts_fallbacks(monkeypatch) -> None:
    service, _ = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.52}})]
    )
    with pytest.raises(DecisionUnavailable):
        service.decide(STATE, [noul_question()], operation="judge")
    snapshot = service.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["ok"] is True
    assert snapshot["fallbacks"] == 1
    assert snapshot["by_reason"]["low_confidence"] == 1
    assert snapshot["answers"] == 0


# --- the dictionary of the reasons (f12-04): what is a switch and what is not --------------------

ZERO_REASONS = {"unavailable": 0, "unsupported": 0, "low_confidence": 0}


def test_disabled_by_flag_moves_no_counters(monkeypatch, caplog) -> None:
    """`DECISION_ENABLED=false` — not a switch: the counters, the outage and the log are intact (FR-4.4).

    The reason of the refusal stays `unavailable` ("there is no slot right now"), but exactly
    the slot disabled by the flag is NOT counted as a switch: neither `fallbacks`, nor
    `by_reason`, nor the event `decision_fallback` move, there is no HTTP call.
    """
    settings = make_settings(
        monkeypatch,
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
    )
    service, recorder = make_service(settings, [answers({"q": {"noul": 0.9}})])
    assert service.can_decide() is False
    with caplog.at_level(logging.INFO, logger="app"):
        with pytest.raises(DecisionUnavailable) as excinfo:
            service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "unavailable"
    snapshot = service.snapshot()
    assert snapshot["enabled"] is False
    assert snapshot["fallbacks"] == 0
    assert snapshot["by_reason"] == dict(ZERO_REASONS)
    assert snapshot["breaker"]["state"] == "closed"
    assert recorder.calls == 0
    assert not events_of(caplog, "decision_fallback")


def test_disabled_by_startup_check_is_unavailable(monkeypatch) -> None:
    """The slot is ENABLED, but it is suppressed by the startup check → `unavailable`, and not `unsupported` (§13.6).

    A defect of the acceptance 12.10.2026: a live unavailable slot was read by the operator as
    "the model cannot do it" — and that is "there is no slot right now". There is still no call,
    the counter of the switch grows.
    """
    settings = decision_settings(monkeypatch)
    service, recorder = make_service(settings, [answers({"q": {"noul": 0.9}})])
    service.disable()
    assert service.can_decide() is False
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "unavailable"
    snapshot = service.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["ok"] is False
    assert snapshot["by_reason"]["unavailable"] == 1
    assert snapshot["by_reason"]["unsupported"] == 0
    assert recorder.calls == 0


def test_disabled_by_unsupported_check_is_unsupported(monkeypatch) -> None:
    """Suppressed by a check with the outcome `unsupported` → the reason of the switch `unsupported` (§13.6).

    "The model cannot do decision" — about the contract of the server, and the operator must see
    it separately from "there is no slot right now" (a defect of the acceptance 12.10.2026). There is
    still no call, exactly the counter `unsupported` grows, the dictionary — the same three
    keys.
    """
    service, recorder = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.9}})]
    )
    service.disable(outcome=DECISION_CHECK_UNSUPPORTED)
    assert service.can_decide() is False
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "unsupported"
    snapshot = service.snapshot()
    assert snapshot["enabled"] is True
    assert snapshot["ok"] is False
    assert set(snapshot["by_reason"]) == {
        "unavailable",
        "unsupported",
        "low_confidence",
    }
    assert snapshot["by_reason"]["unsupported"] == 1
    assert snapshot["by_reason"]["unavailable"] == 0
    assert snapshot["fallbacks"] == 1
    assert recorder.calls == 0


@pytest.mark.parametrize(
    "outcome", (DECISION_CHECK_UNREACHABLE, DECISION_CHECK_AUTH_FAILED)
)
def test_disabled_by_transport_check_is_unavailable(monkeypatch, outcome) -> None:
    """Suppressed by an unavailability (`unreachable`/`auth_failed`) → `unavailable` ("there is no slot right now").

    The network/a timeout/a 5xx and a refusal of the authorization say nothing about the contract: the reason
    of the switch is the availability, and not "the model cannot do decision" (f12-04).
    """
    service, recorder = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.9}})]
    )
    service.disable(outcome=outcome)
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "unavailable"
    snapshot = service.snapshot()
    assert snapshot["by_reason"]["unavailable"] == 1
    assert snapshot["by_reason"]["unsupported"] == 0
    assert recorder.calls == 0


def test_paused_alive_slot_is_unavailable(monkeypatch) -> None:
    """The outage of a LIVE slot → `unavailable`: the pause is not a contract and not "cannot do" (§13.6).

    The slot is enabled and not suppressed (`ok is True`), only the outage is open: the reason
    of the switch stays `unavailable`, the counter `unsupported` is not touched.
    """
    service, recorder = make_service(
        decision_settings(monkeypatch), [answers({"q": {"noul": 0.9}})]
    )
    service._breaker.note_failure(SlotOutcome.AUTH)  # the outage is open, the slot is alive
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(STATE, [noul_question()], operation="judge")
    assert excinfo.value.reason == "unavailable"
    snapshot = service.snapshot()
    assert snapshot["ok"] is True
    assert snapshot["by_reason"]["unavailable"] == 1
    assert snapshot["by_reason"]["unsupported"] == 0
    assert recorder.calls == 0


def test_unsupported_is_contract_only(monkeypatch) -> None:
    """`unsupported` — strictly a contract: the route, the type of the question, the ceiling of the labels, no decision (§13.6).

    Nothing of the "availability" gets here: neither the network, nor the slot outage, nor
    the pause — all that is `unavailable`.
    """
    settings = decision_settings(monkeypatch)
    contract_cases = (
        ("не знает маршрут /v1/systemone", httpx.Response(404, text="unknown route")),
        ("не принимает тип вопроса", httpx.Response(400, text="unsupported type")),
    )
    for title, action in contract_cases:
        service, recorder = make_service(settings, [action])
        with pytest.raises(DecisionUnavailable) as excinfo:
            service.decide(STATE, [noul_question()], operation="judge")
        assert excinfo.value.reason == "unsupported", title
        assert service.snapshot()["by_reason"]["unsupported"] == 1, title
        assert recorder.calls == 1, title
    # More variants in a choice question than the ceiling — a refusal without a call.
    labels_settings = decision_settings(monkeypatch, DECISION_MAX_LABELS="2")
    service, recorder = make_service(labels_settings, [httpx.Response(500, text="x")])
    question = DecisionQuestion(
        name="q",
        text="Where?",
        kind="choice",
        labels=("a", "b", "c"),
        criteria={"a": "1", "b": "2", "c": "3"},
    )
    with pytest.raises(DecisionUnavailable) as too_many:
        service.decide(STATE, [question], operation="classify")
    assert too_many.value.reason == "unsupported"
    assert service.snapshot()["by_reason"]["unsupported"] == 1
    assert recorder.calls == 0
    # The answer has no decision for this question.
    service, recorder = make_service(settings, [answers({})])
    with pytest.raises(DecisionUnavailable) as no_answer:
        service.decide(STATE, [noul_question()], operation="judge")
    assert no_answer.value.reason == "unsupported"
    assert service.snapshot()["by_reason"]["unsupported"] == 1


def test_unavailable_for_transport_and_pause(monkeypatch) -> None:
    """The availability — only `unavailable`: the network/a 5xx/a timeout/the slot outage (§13.6)."""
    settings = decision_settings(monkeypatch)
    transport_cases = (
        ("сеть", httpx.ConnectError("refused")),
        ("5xx", httpx.Response(503, text="bad gateway")),
        ("таймаут", httpx.ReadTimeout("медленно", request=None)),
    )
    for title, action in transport_cases:
        service, recorder = make_service(settings, [action])
        with pytest.raises(DecisionUnavailable) as excinfo:
            service.decide(STATE, [noul_question()], operation="judge")
        assert excinfo.value.reason == "unavailable", title
        snapshot = service.snapshot()
        assert snapshot["by_reason"]["unavailable"] == 1, title
        assert snapshot["by_reason"]["unsupported"] == 0, title
        assert recorder.calls == 1, title
    # The outage is open (401 = auth) and the knock did not come — a refusal without an HTTP call.
    service, recorder = make_service(settings, [httpx.Response(401, text="nope")])
    with pytest.raises(DecisionUnavailable):
        service.decide(STATE, [noul_question()], operation="judge")
    with pytest.raises(DecisionUnavailable) as paused:
        service.decide(STATE, [noul_question()], operation="judge")
    assert paused.value.reason == "unavailable"
    assert recorder.calls == 1
    assert service.snapshot()["by_reason"]["unavailable"] == 2


def test_by_reason_keys_are_exactly_three(monkeypatch) -> None:
    """`by_reason` — always exactly three keys, `fallbacks == sum(by_reason)` (§7.3/FR-6.3)."""
    expected = {"unavailable", "unsupported", "low_confidence"}
    service, _ = make_service(decision_settings(monkeypatch), [answers({})])
    fresh = service.snapshot()
    assert set(fresh["by_reason"]) == expected
    assert fresh["by_reason"] == dict(ZERO_REASONS)
    assert fresh["fallbacks"] == sum(fresh["by_reason"].values())
    with pytest.raises(DecisionUnavailable):
        service.decide(STATE, [noul_question()], operation="judge")
    snapshot = service.snapshot()
    assert set(snapshot["by_reason"]) == expected
    assert snapshot["fallbacks"] == sum(snapshot["by_reason"].values())


def test_unknown_reason_is_a_development_error(monkeypatch) -> None:
    """A reason outside the dictionary of the three — a development error (`ValueError`), and not a new counter (§13.6)."""
    service, _ = make_service(decision_settings(monkeypatch), [answers({})])
    with pytest.raises(ValueError):
        service._fallback("timeout", operation="judge")
    assert service.snapshot()["fallbacks"] == 0
    assert set(service.snapshot()["by_reason"]) == {
        "unavailable",
        "unsupported",
        "low_confidence",
    }
