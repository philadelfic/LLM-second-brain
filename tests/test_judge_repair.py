"""JudgeService on the shared repair cycle (release 3.10.0, P-19, LSBN-F-40).

AC-40.15 (the service part): an invalid verdict → a claim → a valid one
(`rounds = 2`); invalid twice without progress → the quarantine outcome
`no_progress`; a runaway → ONE call and a quarantine. The carrier is not
connected in this stage (`carrier = None`; `attention` — the worker handler,
the next stage).

The cycle itself (rounds, the progress rule, the journal, the counters) is
covered once by lot E (`tests/test_repair_loop.py`); here only the judge's
wiring is checked.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services.judge import JudgeError, JudgeService

TEXT_NEW = "По дороге домой зашёл в магазин: взял молоко и хлеб."
TEXT_CANDIDATE = "Купил молоко и хлеб по дороге домой."

INVALID = "Не могу определить, разные ли тексты."
VALID = "**DUPLICATE**"


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings with the overridden env (the test environment by default)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def body(content: str, *, done_reason: str = "stop") -> dict:
    """An ollama chat answer with the given content."""
    return {
        "model": "test-model",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
    }


class Script:
    """An ollama transport handing out the scripted answers (the last repeats)."""

    def __init__(self, contents: list[str], *, done_reason: str = "stop") -> None:
        self.contents = contents
        self.done_reason = done_reason
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self.contents) - 1)
        return httpx.Response(
            200, json=body(self.contents[index], done_reason=self.done_reason)
        )

    @property
    def calls(self) -> int:
        return len(self.requests)

    def last_payload(self) -> dict:
        return json.loads(self.requests[-1].read().decode())


# --- the repair of an invalid verdict ----------------------------------------


def test_invalid_then_valid_is_repaired_in_two_rounds(monkeypatch) -> None:
    """No marker → the claim of `bad_marker` → the valid verdict; rounds = 2."""
    settings = make_settings(monkeypatch)
    script = Script([INVALID, VALID])
    service = JudgeService(settings, transport=httpx.MockTransport(script.handler))
    try:
        result = service.judge(TEXT_NEW, TEXT_CANDIDATE)
    finally:
        service.close()
    assert result.verdict is True
    assert result.meta.rounds == 2
    assert service.last_attempt_ok is True
    # the claim of round 1 went into the thread of round 2
    assert script.calls == 2
    followup = script.last_payload()["messages"][-1]
    assert followup["role"] == "user"
    assert "Нужен ровно один" in followup["content"]
    assert "DUPLICATE" in followup["content"]


def test_invalid_twice_without_progress_is_a_no_progress_quarantine(
    monkeypatch,
) -> None:
    """The same invalid answer twice → `no_progress` after the second call."""
    settings = make_settings(monkeypatch)
    script = Script([INVALID])
    service = JudgeService(settings, transport=httpx.MockTransport(script.handler))
    try:
        with pytest.raises(JudgeError) as caught:
            service.judge(TEXT_NEW, TEXT_CANDIDATE)
    finally:
        service.close()
    error = caught.value
    assert error.stop_reason == "no_progress"
    assert error.rounds == 2
    assert error.violation is not None
    assert error.violation.kind == "bad_marker"
    assert error.repair is not None
    assert error.repair.status == "quarantine"
    assert script.calls == 2
    assert service.last_attempt_ok is False


# --- the runaway ---------------------------------------------------------------


def test_runaway_is_one_call_and_a_quarantine(monkeypatch) -> None:
    """`length` without a sent limit (`unlimited`) → `runaway`, no repair round."""
    settings = make_settings(monkeypatch)
    script = Script(["**DUPLICATE** but the answer was cut"], done_reason="length")
    service = JudgeService(settings, transport=httpx.MockTransport(script.handler))
    try:
        with pytest.raises(JudgeError) as caught:
            service.judge(TEXT_NEW, TEXT_CANDIDATE)
    finally:
        service.close()
    error = caught.value
    assert error.stop_reason == "runaway"
    assert error.rounds == 1
    assert error.violation is None  # the answer is not checked (spec 6.7)
    assert error.repair is not None
    assert error.repair.status == "quarantine"
    assert error.repair.watchdog == "length_unlimited"
    assert script.calls == 1
    assert service.last_attempt_ok is False
