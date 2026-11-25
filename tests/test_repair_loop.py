"""The shared repair cycle (release 3.10.0, P-12/P-14, LSBN-F-40).

The journal is the REAL `RoundJournal` writing to a captured logger: the
records of a job are counted as `1 repair_job / N repair_round / 1
repair_result` - including the job that leaves by an exception (the review of
lot C, M-4/N-3/N-4).
"""

from __future__ import annotations

import logging

import httpx
import pytest

from app.services import repair as repair_module
from app.services import repair_stats
from app.services.llm_client import (
    ChatMeta,
    ChatResult,
    LLMClient,
    LLMError,
    SlotSpec,
    _messages_tokens,
)
from app.services.repair import RepairError, repair, round_progress
from app.services.round_journal import RoundJournal
from app.services.validators import ValidationContext, Verdict, Violation


def make_meta(**over: object) -> ChatMeta:
    base: dict[str, object] = {
        "slot": "summarize",
        "provider": "ollama",
        "model": "m",
        "operation": "summarize",
        "model_type": "generation",
        "budget": 100,
        "budget_source": "context",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "reasoning_tokens": None,
        "had_thinking": False,
        "thinking_chars": 0,
        "finish_reason": "stop",
        "truncated": False,
        "duration_ms": 1000,
    }
    base.update(over)
    return ChatMeta(**base)  # type: ignore[arg-type]


def result(content: str, **over: object) -> ChatResult:
    return ChatResult(content=content, meta=make_meta(**over))


class JournalCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(dict(record.__dict__))


def make_journal() -> tuple[RoundJournal, list[dict]]:
    logger = logging.getLogger("test.repair_rounds")
    logger.handlers[:] = []
    logger.setLevel(logging.INFO)
    capture = JournalCapture()
    logger.addHandler(capture)
    return RoundJournal((), logger=logger), capture.records


def events(records: list[dict], name: str) -> list[dict]:
    return [record for record in records if record.get("event") == name]


class ScriptedCall:
    """The `call` of the cycle: a sequence of results/errors per round."""

    def __init__(self, *items: object) -> None:
        self.items = list(items)
        self.pairs: list[tuple] = []

    def __call__(self, pairs: tuple) -> ChatResult:
        self.pairs.append(pairs)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        assert isinstance(item, ChatResult)
        return item


def ctx(operation: str = "summarize") -> ValidationContext:
    return ValidationContext(operation=operation, contract="text")


def stub_validator(verdicts: list[Verdict]):
    queue = list(verdicts)

    def validate(answer: str, context: ValidationContext) -> Verdict:
        return queue.pop(0)

    return validate


VALID = Verdict((), "выжимка", "выжимка")
INVALID_LONG = Verdict((Violation("too_long", need=150, got=213),), None, "a" * 213)
INVALID_SHORTER = Verdict((Violation("too_long", need=150, got=180),), None, "a" * 180)
INVALID_LONGER = Verdict((Violation("too_long", need=150, got=220),), None, "a" * 220)


@pytest.fixture(autouse=True)
def fresh_stats():
    repair_stats.reset()
    yield
    repair_stats.reset()


# --- P-12: the thread ---------------------------------------------------------


def test_followups_grow_prompt_tokens_and_keep_the_request() -> None:
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        payloads.append(json.loads(request.read().decode()))
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "ответ"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 1,
            },
        )

    spec = SlotSpec(
        name="summarize",
        provider="ollama",
        base_url="http://slot.test",
        model="m",
        api_key="",
        read_timeout=5.0,
    )
    client = LLMClient(spec, transport=httpx.MockTransport(handler))
    reply = "ответ " * 20
    claim = "Сократи вдвое, сохрани числа и даты."
    first_tokens = _messages_tokens("sys", "user")
    second_tokens = _messages_tokens("sys", "user", ((reply, claim),))
    assert second_tokens > first_tokens
    client.chat_result("sys", "user", num_predict=10)
    client.chat_result("sys", "user", num_predict=10, followups=((reply, claim),))
    assert len(payloads[0]["messages"]) == 2
    assert len(payloads[1]["messages"]) == 4
    assert payloads[1]["messages"][2] == {"role": "assistant", "content": reply.strip()}
    assert payloads[1]["messages"][3] == {"role": "user", "content": claim}
    assert payloads[0]["options"]["num_predict"] == payloads[1]["options"]["num_predict"]
    assert payloads[0]["options"].get("think") == payloads[1]["options"].get("think")
    # Without followups the request is the old one.
    assert payloads[0]["messages"][0]["role"] == "system"


def test_empty_answer_gets_the_stub_in_the_thread() -> None:
    call = ScriptedCall(
        LLMError("пусто", empty=True, meta=make_meta()),
        result("выжимка"),
    )
    journal, records = make_journal()
    from app.services.prompts import CLAIM_EMPTY, EMPTY_ANSWER_STUB

    outcome = repair(
        call,
        "sys",
        "user",
        stub_validator([VALID]),
        ctx(),
        operation="summarize",
        job="j1",
        journal=journal,
    )
    assert outcome.status == repair_module.STATUS_OK
    assert outcome.rounds == 2
    # The stub is applied by the ONE message builder of the client (P-12).
    from app.services.llm_client import _chat_messages

    assert call.pairs[1][0][0] == ""
    assert (
        _chat_messages("sys", "user", call.pairs[1])[2]["content"]
        == EMPTY_ANSWER_STUB
    )
    assert outcome.repair_reasons == ("empty",)
    rounds = events(records, "repair_round")
    assert rounds[0]["claim"] == CLAIM_EMPTY
    assert rounds[1]["claim"] is None


# --- P-14: the loop -----------------------------------------------------------


def test_three_invalid_with_progress_exhaust_the_rounds() -> None:
    call = ScriptedCall(
        result("a" * 213), result("a" * 180), result("a" * 150)
    )
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        stub_validator([INVALID_LONG, INVALID_SHORTER, INVALID_SHORTER]),
        ctx(),
        operation="summarize",
        job="j2",
        max_rounds=3,
        journal=journal,
        carrier="note",
    )
    assert len(call.pairs) == 3
    assert outcome.status == repair_module.STATUS_QUARANTINE
    assert outcome.stop_reason == repair_module.ROUNDS_EXHAUSTED
    assert outcome.rounds == 3
    assert len(events(records, "repair_job")) == 1
    assert len(events(records, "repair_round")) == 3
    assert len(events(records, "repair_result")) == 1
    assert events(records, "repair_result")[0]["carrier"] == "note"


def test_valid_on_the_second_round_is_two_calls() -> None:
    call = ScriptedCall(result("a" * 213), result("выжимка"))
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        stub_validator([INVALID_LONG, VALID]),
        ctx(),
        operation="summarize",
        job="j3",
        journal=journal,
    )
    assert len(call.pairs) == 2
    assert outcome.status == repair_module.STATUS_OK
    assert outcome.rounds == 2
    assert outcome.value == "выжимка"
    assert outcome.meta is not None and outcome.meta.rounds == 2
    result_record = events(records, "repair_result")[0]
    assert result_record["outcome"] == "repair_ok"
    assert result_record["saved"] is True


@pytest.mark.parametrize(
    "meta_over, stop",
    [
        ({"stop_reason": "runaway", "watchdog": "length_unlimited"}, "runaway"),
        ({"stop_reason": "timeout"}, "timeout"),
        (
            {"stop_reason": "budget_eaten_by_reasoning"},
            "budget_eaten_by_reasoning",
        ),
    ],
)
def test_quarantine_stops_do_not_reach_the_validator(
    meta_over: dict, stop: str
) -> None:
    validated: list[str] = []

    def validator(answer: str, context: ValidationContext) -> Verdict:
        validated.append(answer)
        return VALID

    call = ScriptedCall(result("a" * 213, **meta_over))
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        validator,
        ctx(),
        operation="summarize",
        job="j4",
        journal=journal,
    )
    assert len(call.pairs) == 1
    assert validated == []
    assert outcome.status == repair_module.STATUS_QUARANTINE
    assert outcome.stop_reason == stop
    assert len(events(records, "repair_round")) == 1
    assert events(records, "repair_result")[0]["outcome"] == "quarantine"


def test_timeout_exception_carries_the_stop_reason() -> None:
    error = LLMError(
        "дедлайн", timeout=True, meta=make_meta(stop_reason="timeout")
    )
    call = ScriptedCall(error)
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        stub_validator([VALID]),
        ctx(),
        operation="summarize",
        job="j5",
        journal=journal,
    )
    assert outcome.stop_reason == "timeout"
    assert len(events(records, "repair_round")) == 1


def test_validator_exception_is_off_contract_with_one_result() -> None:
    def validator(answer: str, context: ValidationContext) -> Verdict:
        raise RuntimeError("схема валидатора сломана")

    call = ScriptedCall(result("a" * 213))
    journal, records = make_journal()
    with pytest.raises(RepairError) as exc_info:
        repair(
            call,
            "sys",
            "user",
            validator,
            ctx(),
            operation="summarize",
            job="j6",
            journal=journal,
        )
    assert exc_info.value.stop_reason == "off_contract"
    assert len(call.pairs) == 1
    assert len(events(records, "repair_job")) == 1
    assert len(events(records, "repair_round")) == 1
    result_record = events(records, "repair_result")[0]
    assert result_record["stop_reason"] == "off_contract"
    assert result_record["outcome"] == "quarantine"


def test_one_loop_serves_summarize_and_judge() -> None:
    for operation in ("summarize", "judge"):
        call = ScriptedCall(result("ответ"))
        journal, _ = make_journal()
        outcome = repair(
            call,
            "sys",
            "user",
            stub_validator([VALID]),
            ctx(operation),
            operation=operation,
            job=f"job-{operation}",
            journal=journal,
        )
        assert outcome.status == repair_module.STATUS_OK
        assert outcome.rounds == 1


def test_journal_field_names_match_spec() -> None:
    assert repair_module.REQUEST_FIELDS == (
        "prompt_tokens",
        "sent_budget",
        "num_predict_sent",
        "deadline_sec",
        "watchdog_sec",
    )
    assert repair_module.ANSWER_FIELDS == (
        "done_reason",
        "thinking_chars",
        "eval_count",
        "completion_tokens",
        "reasoning_tokens",
        "wall_ms",
        "answer_chars",
        "answer_text",
    )
    request = repair_module.request_record(make_meta())
    answer = repair_module.answer_record(make_meta(), "текст")
    assert tuple(request) == repair_module.REQUEST_FIELDS
    assert tuple(answer) == repair_module.ANSWER_FIELDS
    assert answer["answer_chars"] == len("текст")
    assert repair_module.RESULT_FIELDS[:3] == ("job", "slot", "rounds")


def test_round_progress_213_to_180_is_progress() -> None:
    progressed, measures = round_progress(INVALID_LONG, INVALID_SHORTER)
    assert progressed is True
    assert measures["too_long"] == 30
