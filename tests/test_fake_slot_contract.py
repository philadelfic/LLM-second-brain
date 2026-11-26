"""The contour stub provider: the contract of the decision slot (acceptance 3.2.0, scenario 9).

Why this test. The branches of acceptance scenario 9 (`scripts/slot_fake.sh on decision-*`)
point the `decision` slot at `scripts/fake_slot.py`. The stub knew only a LIST
of questions with the `name` field (the pilot form of LSBN-T-13), while the release sends `questions`
as an OBJECT "name → question" (`type`/`instructions`/`criteria`) — as ollama ≥ 0.35.1
(`llm_client._systemone_payload`). The stub answered 422, and `check_decision()`
reads 422 as "the model cannot do decision" → the slot is switched off
(`/health.decision` = `enabled=true, ok=false, answers=0`), and not a single decision
is asked — the whole decision block in the acceptance goes red on a live, working
product (a run of 12.10.2026).

The test starts a REAL stub in a thread and runs the real client of the slot through it:
the startup check, the judge's decision and two switch reasons. This is exactly
the "harness ↔ contract" coupling that the unit tests did not have.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator

import httpx
import pytest

from app.config import get_settings
from app.services.decision import DecisionService, DecisionUnavailable
from app.services.llm_client import (
    DECISION_CHECK_AUTH_FAILED,
    DECISION_CHECK_OK,
    DECISION_CHECK_UNSUPPORTED,
    LLMClient,
    SlotSpec,
)
from app.services.prompts import PromptRegistry
from scripts.fake_slot import DEFAULT_MODELS, FakeSlotServer

MODE_OK = "decision-ok"
MODE_LOW = "decision-low-confidence"
MODE_UNSUPPORTED = "decision-unsupported"

# The threshold and the zone of the contour (docker-compose.test.yml — the release defaults).
THRESHOLD = "0.5"
ZONE = "0.05"


@contextlib.contextmanager
def running_fake(mode: str, *, delay: float = 0.0) -> Iterator[str]:
    """Start a real contour stub in a thread; yield — its base URL."""
    server = FakeSlotServer(("127.0.0.1", 0), mode, DEFAULT_MODELS, False, delay=delay)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{server.server_address[0]}:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def decision_slot(monkeypatch: pytest.MonkeyPatch, url: str) -> tuple[object, LLMClient]:
    """The settings and the client of the decision slot pointed at the stub."""
    monkeypatch.setenv("DECISION_ENABLED", "true")
    monkeypatch.setenv("DECISION_BASE_URL", url)
    monkeypatch.setenv("DECISION_MODEL", "fake-decision")
    monkeypatch.setenv("DECISION_THRESHOLD", THRESHOLD)
    monkeypatch.setenv("DECISION_UNCERTAINTY_ZONE", ZONE)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings, LLMClient(SlotSpec.for_decision(settings))


@pytest.mark.parametrize(
    ("mode", "expected"),
    (
        (MODE_OK, DECISION_CHECK_OK),
        (MODE_LOW, DECISION_CHECK_OK),
        (MODE_UNSUPPORTED, DECISION_CHECK_UNSUPPORTED),
        ("auth", DECISION_CHECK_AUTH_FAILED),
    ),
)
def test_startup_check_reads_the_contour_fake_honestly(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: str
) -> None:
    """`check_decision()` against the stub: ok / unsupported / auth — to the point."""
    with running_fake(mode) as url:
        _settings, client = decision_slot(monkeypatch, url)
        try:
            assert client.check_decision() == expected
        finally:
            client.close()


def test_fake_accepts_both_question_shapes() -> None:
    """The server contract is an object of questions; the pilot form (a list) is accepted too."""
    object_form = {
        "model": "fake-decision",
        "state": "probe",
        "questions": {
            "probe": {"type": "noul", "instructions": "Is it a probe?"},
        },
    }
    legacy_form = {
        "model": "fake-decision",
        "state": "probe",
        "questions": [{"name": "probe", "type": "noul", "text": "Is it a probe?"}],
    }
    choice_form = {
        "model": "fake-decision",
        "state": "note",
        "questions": {
            "note_section": {
                "type": "choice",
                "instructions": "Which section does the note belong to?",
                "criteria": {"work": None, "generic": None},
            },
        },
    }
    with running_fake(MODE_OK) as url:
        for payload in (object_form, legacy_form, choice_form):
            answer = httpx.post(f"{url}/v1/systemone", json=payload, timeout=5.0)
            assert answer.status_code == 200, payload
            assert answer.json()["answers"], payload
        # The `choice` labels — the `criteria` keys (the server contract), not the `labels` field.
        labels = httpx.post(f"{url}/v1/systemone", json=choice_form, timeout=5.0)
        assert labels.json()["answers"]["note_section"]["choice"] == "work"


def test_chat_delay_keeps_the_queues_observable() -> None:
    """A fast profile: the chat answers with a delay, the decision — without it.

    Instant answers make the checks "the work is visible in the queue while the slot is idle"
    blind (an acceptance run #9, six red ones in the scenarios 2/4/8), therefore the
    stub has a `--delay`. The decision slot gets no delay: its checks do not need
    speed, and the extra seconds in the judge's queue would break their windows.
    """
    with running_fake(MODE_OK, delay=0.3) as url:
        started = time.monotonic()
        chat = httpx.post(f"{url}/api/chat",
                          json={"model": "ornith:35b",
                                "messages": [{"role": "user",
                                              "content": "summarise the note"}]},
                          timeout=10.0)
        chat_elapsed = time.monotonic() - started
        assert chat.status_code == 200, chat
        assert chat_elapsed >= 0.3, chat_elapsed

        started = time.monotonic()
        decision = httpx.post(f"{url}/v1/systemone",
                              json={"model": "fake-decision", "state": "probe",
                                    "questions": {"probe": {"type": "noul",
                                                            "instructions": "probe"}}},
                              timeout=10.0)
        decision_elapsed = time.monotonic() - started
        assert decision.status_code == 200, decision
        assert decision_elapsed < 0.3, decision_elapsed


def test_judge_decides_through_the_fake_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge gets a decision from the stub: the probability, the label, the decision counter."""
    with running_fake(MODE_OK) as url:
        settings, client = decision_slot(monkeypatch, url)
        try:
            service = DecisionService(
                settings, llm=client, registry=PromptRegistry()
            )
            questions = service.questions_for("judge")
            assert [question.name for question in questions] == ["is_text_duplicate"]
            result = service.decide(
                "TEXT 1: the note\nTEXT 2: the same note",
                questions,
                operation="judge",
            )
            answer = result.answers["is_text_duplicate"]
            assert answer.probability == pytest.approx(0.1)
            assert answer.label == "false"  # a confident "no" — there is no merge
            snapshot = service.snapshot()
            assert snapshot["answers"] == 1
            assert snapshot["fallbacks"] == 0
            assert snapshot["by_reason"] == {
                "unavailable": 0,
                "unsupported": 0,
                "low_confidence": 0,
            }
        finally:
            client.close()


def test_low_confidence_and_unsupported_slot_are_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probability in the zone → `low_confidence`; the stub "cannot do decision" → `unsupported`.

    The stub in the `decision-unsupported` mode honestly answers "cannot do
    decision" — this is the CONTRACTUAL outcome of the check; it also sets the switch reason:
    `unsupported` ("the model cannot"), and not `unavailable` (f12-04).
    """
    with running_fake(MODE_LOW) as url:
        settings, client = decision_slot(monkeypatch, url)
        try:
            service = DecisionService(
                settings, llm=client, registry=PromptRegistry()
            )
            questions = service.questions_for("judge")
            with pytest.raises(DecisionUnavailable) as low:
                service.decide("TEXT 1: a\nTEXT 2: b", questions, operation="judge")
            assert low.value.reason == "low_confidence"
            snapshot = service.snapshot()
            assert snapshot["answers"] == 0
            assert snapshot["fallbacks"] == 1
            assert snapshot["by_reason"]["low_confidence"] == 1
        finally:
            client.close()

    with running_fake(MODE_UNSUPPORTED) as url:
        settings, client = decision_slot(monkeypatch, url)
        try:
            assert client.check_decision() == DECISION_CHECK_UNSUPPORTED
            service = DecisionService(
                settings, llm=client, registry=PromptRegistry()
            )
            service.disable(outcome=DECISION_CHECK_UNSUPPORTED)
            questions = service.questions_for("judge")
            with pytest.raises(DecisionUnavailable) as unavailable:
                service.decide("TEXT 1: a\nTEXT 2: b", questions, operation="judge")
            assert unavailable.value.reason == "unsupported"
            snapshot = service.snapshot()
            assert snapshot["ok"] is False
            assert snapshot["by_reason"]["unsupported"] == 1
            assert snapshot["by_reason"]["unavailable"] == 0
        finally:
            client.close()
