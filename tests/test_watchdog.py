"""The soft watchdog (release 3.10.0, P-13/P-13b; spec 6.7, design 4.6, D-6)."""

from __future__ import annotations

import httpx
import pytest

from app.services import repair_stats
from app.services.llm_client import (
    ChatMeta,
    LLMClient,
    LLMError,
    SlotSpec,
    _record_watchdog_sample,
    reset_watchdog,
    watchdog_deadline,
    watchdog_snapshot,
)
from app.services.repair import repair
from app.services.validators import ValidationContext, Verdict


@pytest.fixture(autouse=True)
def clean_watchdog():
    reset_watchdog()
    repair_stats.reset()
    yield
    reset_watchdog()
    repair_stats.reset()


def make_spec(**over: object) -> SlotSpec:
    base: dict[str, object] = {
        "name": "summarize",
        "provider": "ollama",
        "base_url": "http://slot.test",
        "model": "m",
        "api_key": "",
        "read_timeout": 90.0,
    }
    base.update(over)
    return SlotSpec(**base)  # type: ignore[arg-type]


def test_base_20_gives_the_soft_deadline_60() -> None:
    deadline, kind = watchdog_deadline("summarize", 120.0, 20)
    assert deadline == 60.0
    assert kind == "soft"


def test_explicit_base_makes_the_snapshot_active() -> None:
    """M-5: an explicit `<OP>_WATCHDOG_SEC` activates the soft wall - and the
    snapshot says so even with no successful samples yet."""
    watchdog_deadline("summarize", 90.0, 20)
    entry = watchdog_snapshot()["summarize"]
    assert entry["samples"] == 0
    assert entry["base_sec"] == 20.0
    assert entry["active"] is True


def test_soft_is_inactive_below_three_successful_calls() -> None:
    deadline, kind = watchdog_deadline("summarize", 90.0, None)
    assert deadline == 90.0
    assert kind is None


def test_successful_calls_fill_the_window() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "ответ"},
                "done": True,
                "done_reason": "stop",
            },
        )

    client = LLMClient(make_spec(), transport=httpx.MockTransport(handler))
    for _ in range(3):
        client.chat_result("sys", "user")
    snapshot = watchdog_snapshot()
    assert snapshot["summarize"]["samples"] == 3
    assert snapshot["summarize"]["active"] is True


def test_soft_deadline_from_the_median_of_successful_calls() -> None:
    for seconds in (1.0, 2.0, 3.0):
        _record_watchdog_sample("summarize", seconds)
    deadline, kind = watchdog_deadline("summarize", 900.0, None)
    # The median is 2 s -> max(6, 30) = the floor of 30 s.
    assert deadline == 30.0
    assert kind == "soft"


def test_soft_deadline_fires_as_runaway() -> None:
    reads: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        # I-3(a): the deadline is checked on the request itself (I-4 of 4.9):
        # removing the per-request timeout from `_request_json` must fail here.
        reads.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("висящий провайдер", request=request)

    # The operator's base is 20 s -> the request's read timeout is 60 s.
    client = LLMClient(
        make_spec(watchdog_sec=20),
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMError) as exc_info:
        client.chat_result("sys", "user")
    assert reads == [60.0]  # base 20 s x 3, below the hard 90 s
    assert exc_info.value.timeout is True
    assert exc_info.value.meta is not None
    assert exc_info.value.meta.stop_reason == "runaway"
    assert exc_info.value.meta.watchdog == "soft_wall"


def test_hard_deadline_fires_as_timeout() -> None:
    reads: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        reads.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("висящий провайдер", request=request)

    client = LLMClient(make_spec(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as exc_info:
        client.chat_result("sys", "user")
    assert reads == [90.0]  # no base sample -> the hard deadline itself
    assert exc_info.value.meta is not None
    assert exc_info.value.meta.stop_reason == "timeout"
    assert exc_info.value.meta.watchdog is None


def test_length_without_a_limit_is_runaway() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "обрыв"},
                "done": True,
                "done_reason": "length",
            },
        )

    client = LLMClient(
        make_spec(no_output_limits=True), transport=httpx.MockTransport(handler)
    )
    result = client.chat_result("sys", "user")
    assert result.content == "обрыв"
    assert result.meta.stop_reason == "runaway"
    assert result.meta.watchdog == "length_unlimited"


def test_runaway_does_not_land_in_repair_quarantine() -> None:
    meta = ChatMeta(
        slot="summarize",
        provider="ollama",
        model="m",
        operation="summarize",
        model_type="generation",
        budget=100,
        budget_source="context",
        prompt_tokens=None,
        completion_tokens=None,
        reasoning_tokens=None,
        had_thinking=False,
        thinking_chars=0,
        finish_reason=None,
        truncated=False,
        duration_ms=60_000,
        stop_reason="runaway",
        watchdog="soft_wall",
    )
    error = LLMError("мягкий дедлайн", timeout=True, meta=meta)

    def call(pairs: tuple):
        raise error

    def validator(answer: str, ctx: ValidationContext) -> Verdict:
        return Verdict((), answer, answer)

    outcome = repair(
        call,
        "sys",
        "user",
        validator,
        ValidationContext(operation="summarize", contract="text"),
        operation="summarize",
        job="watchdog-job",
        mask=(),
    )
    assert outcome.stop_reason == "runaway"
    snapshot = repair_stats.snapshot()
    counters = snapshot["counters"]
    # One outcome - one counter (I-9): the soft-wall runaway is NOT a repair
    # quarantine (spec 6.9); the event is counted once, by its sign.
    assert counters["repair_quarantine"] == 0
    assert counters["runaway"] == 1
    assert snapshot["watchdog"] == {"soft_wall": 1}
    assert snapshot["stop_reasons"]["runaway"] == 1
