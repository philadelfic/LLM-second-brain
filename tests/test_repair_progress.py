"""The round progress rule (release 3.10.0, P-14b; spec 6.4, D-5)."""

from __future__ import annotations

from app.services import repair as repair_module
from app.services.llm_client import ChatMeta, ChatResult
from app.services.repair import repair, round_progress
from app.services.validators import ValidationContext, Verdict, Violation


def verdict(*violations: Violation, normalized: str = "") -> Verdict:
    return Verdict(tuple(violations), None, normalized)


def too_long(got: float, normalized: str) -> Verdict:
    return verdict(Violation("too_long", need=150, got=got), normalized=normalized)


def test_213_to_180_is_progress() -> None:
    progressed, measures = round_progress(
        too_long(213, "a" * 213), too_long(180, "a" * 180)
    )
    assert progressed is True
    assert measures == {"too_long": 30.0}


def test_213_to_220_is_not_progress() -> None:
    progressed, _ = round_progress(
        too_long(213, "a" * 213), too_long(220, "a" * 220)
    )
    assert progressed is False


def test_same_answer_is_not_progress() -> None:
    text = "a" * 213
    progressed, _ = round_progress(too_long(213, text), too_long(213, text))
    assert progressed is False


def test_changed_measureless_kind_is_progress() -> None:
    previous = verdict(Violation("bad_schema"), normalized="one")
    current = verdict(Violation("bad_schema"), normalized="two")
    progressed, _ = round_progress(previous, current)
    assert progressed is True


def test_changed_kind_set_is_progress() -> None:
    previous = verdict(Violation("too_long", need=150, got=213), normalized="a" * 213)
    current = verdict(
        Violation("too_long", need=150, got=160),
        Violation("low_coverage", need=0.5, got=0.2),
        normalized="a" * 160,
    )
    progressed, _ = round_progress(previous, current)
    assert progressed is True


def test_one_measure_grew_is_not_progress() -> None:
    previous = verdict(
        Violation("too_long", need=150, got=200),
        Violation("low_coverage", need=0.5, got=0.4),
        normalized="prev",
    )
    current = verdict(
        Violation("too_long", need=150, got=180),
        Violation("low_coverage", need=0.5, got=0.3),
        normalized="cur",
    )
    progressed, _ = round_progress(previous, current)
    assert progressed is False


def _meta() -> ChatMeta:
    return ChatMeta(
        slot="summarize",
        provider="ollama",
        model="m",
        operation="summarize",
        model_type="generation",
        budget=100,
        budget_source="context",
        prompt_tokens=1,
        completion_tokens=1,
        reasoning_tokens=None,
        had_thinking=False,
        thinking_chars=0,
        finish_reason="stop",
        truncated=False,
        duration_ms=10,
    )


def _scripted(verdicts: list[Verdict]):
    queue = list(verdicts)
    calls: list[int] = []

    def call(pairs: tuple) -> ChatResult:
        calls.append(len(pairs))
        return ChatResult(content=f"ответ {len(calls)}", meta=_meta())

    def validator(answer: str, ctx: ValidationContext) -> Verdict:
        return queue.pop(0)

    return call, validator, calls


def test_identical_answer_stops_after_the_second_round() -> None:
    same = too_long(213, "a" * 213)
    call, validator, calls = _scripted([same, same])
    outcome = repair(
        call,
        "sys",
        "user",
        validator,
        ValidationContext(operation="summarize", contract="text"),
        operation="summarize",
        job="progress-same",
        max_rounds=3,
        mask=(),
    )
    assert len(calls) == 2
    assert outcome.stop_reason == repair_module.NO_PROGRESS
    assert outcome.rounds == 2
