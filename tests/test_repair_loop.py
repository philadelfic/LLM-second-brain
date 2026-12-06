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
    reset_watchdog,
)
from app.services.repair import RepairError, repair
from app.services.round_journal import RoundJournal
from app.services.splitter import count_tokens
from app.services.validators import (
    ValidationContext,
    Verdict,
    Violation,
    format_claim,
    validate_judge,
    validate_summarize,
)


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
    reset_watchdog()
    yield
    repair_stats.reset()
    reset_watchdog()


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
        raise RuntimeError("boom-marker-xyz")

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
    # I-1 / NFR-11: the round record carries the type, the message and the
    # traceback of the failure (the operator sees the cause, not only the fact).
    verdict = events(records, "repair_round")[0]["verdict"]
    error = verdict["validator_error"]
    assert error["type"] == "RuntimeError"
    assert "boom-marker-xyz" in error["message"]
    assert "Traceback" in error["traceback"]
    assert "boom-marker-xyz" in error["traceback"]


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
    # N-1: `repair_result` carries EXACTLY the names of spec 6.10, not only the
    # first three (the constant was decorative before).
    call = ScriptedCall(result("a" * 213), result("выжимка"))
    journal, records = make_journal()
    repair(
        call,
        "sys",
        "user",
        stub_validator([INVALID_LONG, VALID]),
        ctx(),
        operation="summarize",
        job="j-fields",
        journal=journal,
    )
    result_record = events(records, "repair_result")[0]
    assert set(repair_module.RESULT_FIELDS) <= set(result_record)


# --- I-3: the criteria that must be able to fail -------------------------------


def test_followups_reduce_the_sent_budget_by_the_round_text() -> None:
    """I-3(b): the round budget is computed from the prompt, not fixed.

    Without an explicit `num_predict` the budget of round 2 is less than the
    budget of round 1 exactly by the tokens of the answer and the claim; a
    return to the old `count_tokens(system) + count_tokens(user)` formula
    fails this test.
    """
    def handler(request: httpx.Request) -> httpx.Response:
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
        context_tokens=1000,
        prompt_reserve_tokens=10,
        max_output_tokens=1_000_000,
        budget_mode="unlimited",
    )
    client = LLMClient(spec, transport=httpx.MockTransport(handler))
    answer = "ответ " * 20
    claim = "Сократи вдвое, сохрани числа и даты."
    first = client.chat_result("sys", "user")
    second = client.chat_result("sys", "user", followups=((answer, claim),))
    delta = count_tokens(answer.strip()) + count_tokens(claim)
    assert first.meta.budget_mode == "unlimited"
    assert first.meta.sent_budget - second.meta.sent_budget == delta


@pytest.mark.parametrize(
    "operation, contract, invalid, valid",
    [
        ("summarize", "text", "a" * 30, "кратко"),
        ("judge", "marker", "привет", "DUPLICATE"),
    ],
)
def test_one_loop_with_the_real_validators_repairs(
    operation: str, contract: str, invalid: str, valid: str
) -> None:
    """I-3(c): the cycle is wired to the REAL validators of `validators.py`.

    Round 1 is invalid, round 2 is valid: two calls, `ok`, and the claim of
    round 1 is exactly the text `format_claim` builds for that violation (the
    stub-validator tests could pass without the real wiring).
    """
    validator = validate_summarize if operation == "summarize" else validate_judge
    context = ValidationContext(
        operation=operation, contract=contract, max_summary_chars=10
    )
    expected_claim = format_claim(validator(invalid, context).violations[0], context)
    call = ScriptedCall(result(invalid), result(valid))
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        validator,
        context,
        operation=operation,
        job=f"j-real-{operation}",
        journal=journal,
    )
    assert len(call.pairs) == 2
    assert outcome.status == repair_module.STATUS_OK
    assert outcome.rounds == 2
    rounds = events(records, "repair_round")
    assert rounds[0]["claim"] == expected_claim
    assert rounds[1]["claim"] is None


def test_empty_with_thinking_claim_carries_the_number() -> None:
    """I-4: the claim names the reasoning characters, never `None`."""
    error = LLMError(
        "пусто",
        empty=True,
        meta=make_meta(had_thinking=True, thinking_chars=777),
    )
    call = ScriptedCall(error, result("выжимка"))
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        stub_validator([VALID]),
        ctx(),
        operation="summarize",
        job="j-thinking",
        journal=journal,
    )
    claim = events(records, "repair_round")[0]["claim"]
    assert "777 симв." in claim
    assert "None" not in claim
    assert outcome.repair_reasons == ("empty_with_thinking",)


def test_empty_runaway_exception_quarantines_without_the_validator() -> None:
    """C-1: the empty runaway leaves the client as an EXCEPTION (I-13); the
    cycle recognises the stop by `meta.stop_reason` - one call, no validator."""
    validated: list[str] = []

    def validator(answer: str, context: ValidationContext) -> Verdict:
        validated.append(answer)
        return VALID

    meta = make_meta(
        finish_reason="length",
        truncated=True,
        stop_reason="runaway",
        watchdog="length_unlimited",
    )
    error = LLMError("пустой content при 'length'", truncated=True, meta=meta)
    call = ScriptedCall(error)
    journal, records = make_journal()
    outcome = repair(
        call,
        "sys",
        "user",
        validator,
        ctx(),
        operation="summarize",
        job="j-runaway-empty",
        journal=journal,
    )
    assert len(call.pairs) == 1
    assert validated == []
    assert outcome.status == repair_module.STATUS_QUARANTINE
    assert outcome.stop_reason == "runaway"
    assert outcome.watchdog == "length_unlimited"
    assert len(events(records, "repair_round")) == 1
    assert events(records, "repair_result")[0]["outcome"] == "quarantine"


def test_followups_for_the_openai_provider() -> None:
    """M-6: the thread of the openai provider: 4 messages, the stub, one limit."""
    import json

    from app.services.prompts import EMPTY_ANSWER_STUB

    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.read().decode()))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ответ"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    spec = SlotSpec(
        name="judge",
        provider="openai",
        base_url="http://slot.test",
        model="m",
        api_key="",
        read_timeout=5.0,
    )
    client = LLMClient(spec, transport=httpx.MockTransport(handler))
    claim = "Сократи вдвое, сохрани числа и даты."
    client.chat_result("sys", "user", num_predict=10)
    client.chat_result("sys", "user", num_predict=10, followups=(("", claim),))
    assert len(payloads[1]["messages"]) == 4
    assert payloads[1]["messages"][2] == {
        "role": "assistant",
        "content": EMPTY_ANSWER_STUB,
    }
    assert payloads[0]["max_tokens"] == payloads[1]["max_tokens"]


# --- release 3.10.0: the honest carrier and the transport counter ------------


def test_transport_failure_has_no_carrier_and_its_own_counter() -> None:
    """A transport failure (auth/unreachable/5xx): no carrier, `transport`.

    The exception leaves the cycle (the calling side repeats the job with a
    back-off) - the carrier was NOT applied, so the record must not name it
    (the carrier honesty fix). The termination the client could not classify
    is a transport failure: its own counter, not `runaway`.
    """
    error = LLMError("слот недоступен", status=503, transient=True)
    call = ScriptedCall(error)
    journal, records = make_journal()
    with pytest.raises(LLMError):
        repair(
            call,
            "sys",
            "user",
            stub_validator([VALID]),
            ctx(),
            operation="summarize",
            job="j-transport",
            journal=journal,
            carrier="attention",
        )
    result_record = events(records, "repair_result")[0]
    assert result_record["carrier"] is None
    assert result_record["stop_reason"] is None
    counters = repair_stats.snapshot()["counters"]
    assert counters["transport"] == 1
    assert counters["runaway"] == 0
    assert counters["repair_quarantine"] == 0


def test_off_contract_has_no_carrier() -> None:
    """A validator crash (`off_contract`): no carrier, its own counter."""

    def validator(answer: str, context: ValidationContext) -> Verdict:
        raise RuntimeError("boom-marker-xyz")

    call = ScriptedCall(result("a" * 213))
    journal, records = make_journal()
    with pytest.raises(RepairError):
        repair(
            call,
            "sys",
            "user",
            validator,
            ctx(),
            operation="summarize",
            job="j-off-contract",
            journal=journal,
            carrier="attention",
        )
    result_record = events(records, "repair_result")[0]
    assert result_record["carrier"] is None
    assert result_record["stop_reason"] == "off_contract"
    counters = repair_stats.snapshot()["counters"]
    assert counters["off_contract"] == 1
    assert counters["transport"] == 0
    assert counters["runaway"] == 0


def test_the_quarantine_carrier_is_written_as_before() -> None:
    """A real quarantine (the carrier of the calling side) keeps its carrier."""
    call = ScriptedCall(result("a" * 213))
    journal, records = make_journal()
    repair(
        call,
        "sys",
        "user",
        stub_validator([INVALID_LONG]),
        ctx(),
        operation="summarize",
        job="j-quarantine",
        max_rounds=1,
        journal=journal,
        carrier="attention",
    )
    result_record = events(records, "repair_result")[0]
    assert result_record["stop_reason"] == "rounds_exhausted"
    assert result_record["carrier"] == "attention"
    counters = repair_stats.snapshot()["counters"]
    assert counters["repair_quarantine"] == 1


def test_the_claims_of_the_earlier_rounds_stay_in_the_journal_only() -> None:
    """Rounds 3+: the claims of rounds 1 and 2 are in the journal, not the thread.

    The thread of every round is FOUR messages (FR-40.1, BR-16: the answers of
    the earlier rounds are only in the journal) - so the model of round 3 sees
    the claim of round 2, and the claim of round 1 stays in the journal. The
    test pins that state of the code (the night handoff of 3.10.0).
    """
    from app.services.llm_client import _chat_messages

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
        job="j-history",
        max_rounds=3,
        journal=journal,
        carrier="note",
    )
    assert outcome.stop_reason == "rounds_exhausted"
    assert outcome.rounds == 3
    rounds = events(records, "repair_round")
    assert len(rounds) == 3
    claims = [record["claim"] for record in rounds]
    assert claims[0] and claims[1], "the claims of rounds 1 and 2 are in the journal"
    # The thread of round 3: four messages - the answer and the claim of round
    # 2 only (FR-40.1).
    assert len(call.pairs[2]) == 1
    assert len(_chat_messages("sys", "user", call.pairs[2])) == 4
