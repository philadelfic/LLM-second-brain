"""merge and split on the shared repair loop (P-18, AC-40.12; also 39.13, 40.10, 40.11).

The private `MERGE_MAX_ROUNDS` cycle is gone (FR-40.12): both parts
operations run `repair()` with the P-10b validators — a violation comes back
as a claim in the SAME thread (four messages, FR-40.1), the answer of every
round is validated WHOLE (FR-40.11), the claim names the violated parts with
their sizes (FR-40.10). The rounds come from the operation env — the
transition contour value 2 gives exactly two calls. `MergeIncompleteError`
carries `rounds`/`stop_reason`/`violation`; the split's nested titles go
through the same loop (design §4.5).

The baseline of the transition (tests/test_merge_split_baseline.py) stays the
frozen reference of the pair 2000 + 2000. The provider here is scripted
(httpx.MockTransport, one host per operation); no network.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from e2_baseline import DELIMITER, drop_numbers, note_text

from app.config import Settings, get_settings
from app.services import repair_stats
from app.services.slot_outcome import SlotOutcome
from app.services.summary import MergeIncompleteError, SummaryError, SummaryService

MERGE_HOST = "merge.e2.local"
SPLIT_HOST = "split.e2.local"
TITLE_HOST = "title.e2.local"


@dataclass
class _ScriptedProvider:
    """A scripted ollama-compatible provider: canned answers per operation."""

    answers: dict[str, list[str]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    bodies: list[dict[str, Any]] = field(default_factory=list)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        self.calls[operation] = self.calls.get(operation, 0) + 1
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        scripted = self.answers.get(operation) or [""]
        content = scripted[min(self.calls[operation] - 1, len(scripted) - 1)]
        return httpx.Response(
            200,
            json={
                "model": "scripted-e2",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 120,
                "eval_count": 40,
            },
        )


def _settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str
) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("MERGE_BASE_URL", f"http://{MERGE_HOST}:1")
    monkeypatch.setenv("SPLIT_BASE_URL", f"http://{SPLIT_HOST}:1")
    monkeypatch.setenv("TITLE_BASE_URL", f"http://{TITLE_HOST}:1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    resolved = get_settings()
    # Keep the settings cache EMPTY (like make_settings in test_summary_service):
    # the tests without their own env must re-resolve the settings, not receive
    # the mock hosts and MAX_ROUNDS of this file.
    get_settings.cache_clear()
    return resolved


TEXT_A = note_text("1743", start=1000)
TEXT_B = note_text("2907", start=5000)


def test_transition_value_two_calls_and_rounds(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transition contour (`MERGE_MAX_ROUNDS=2`): two invalid answers WITH
    progress — exactly 2 calls, `rounds = 2`; the exception carries the
    loop's numbers (FR-40.12)."""
    settings = _settings(tmp_path, monkeypatch, MERGE_MAX_ROUNDS="2")
    round1 = f"{drop_numbers(TEXT_A, keep=1)}\n{DELIMITER}\n{TEXT_B}"
    round2 = f"{TEXT_A}\n{DELIMITER}\n{drop_numbers(TEXT_B, keep=1)}"
    provider = _ScriptedProvider({"merge": [round1, round2]})
    service = SummaryService(settings, transport=provider.transport)

    with pytest.raises(MergeIncompleteError) as exc_info:
        service.merge(TEXT_A, TEXT_B)

    assert provider.calls["merge"] == 2
    exc = exc_info.value
    assert exc.rounds == 2
    assert exc.stop_reason == "rounds_exhausted"
    assert exc.violation is not None
    assert exc.violation.kind == "low_coverage"
    assert exc.meta is not None and exc.meta.rounds == 2


def test_followup_call_is_four_messages(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.1 for the parts operations: the follow-up call continues the
    SAME thread — exactly four messages, the claim names the coverage
    numbers."""
    settings = _settings(tmp_path, monkeypatch, MERGE_MAX_ROUNDS="2")
    round1 = f"{drop_numbers(TEXT_A, keep=1)}\n{DELIMITER}\n{TEXT_B}"
    provider = _ScriptedProvider({"merge": [round1]})
    service = SummaryService(settings, transport=provider.transport)

    with pytest.raises(MergeIncompleteError):
        service.merge(TEXT_A, TEXT_B)

    messages = provider.bodies[1]["messages"]
    assert len(messages) == 4
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == round1
    assert messages[3]["role"] == "user"
    assert "Покрытие" in messages[3]["content"]
    assert "нужно не ниже 1" in messages[3]["content"]


def test_claim_names_part_number_and_sizes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.10: a part over the limit — the claim names the part's NUMBER
    and BOTH sizes (the part's length and the limit)."""
    settings = _settings(
        tmp_path, monkeypatch, MERGE_MAX_ROUNDS="2", MAX_NOTE_CHARS="5000"
    )
    small = note_text("1111", length=4000, start=1000)
    oversized = note_text("2222", length=5312, start=9000)
    round1 = f"{small}\n{DELIMITER}\n{oversized}"
    provider = _ScriptedProvider({"merge": [round1]})
    service = SummaryService(settings, transport=provider.transport)

    with pytest.raises(MergeIncompleteError) as exc_info:
        service.merge(small, oversized)

    assert provider.calls["merge"] == 2
    assert exc_info.value.violation.kind == "part_too_long"
    assert exc_info.value.violation.part == 2
    assert exc_info.value.violation.need == 5000
    # The claim measures the part as the validator parsed it (the edge
    # whitespace stripped).
    oversized_len = len(oversized.strip())
    claim = provider.bodies[1]["messages"][3]["content"]
    # M-2 (review): the claim must DISTINGUISH the part it names — a bare "2"
    # substring is true for a claim to any part (it also matches "5312").
    assert "Часть 2" in claim
    assert "Часть 1" not in claim
    assert str(oversized_len) in claim
    assert "5000" in claim


def test_empty_answer_gets_the_no_parts_claim_round(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.13 for merge: empty content (done_reason=stop) is the `no_parts`
    violation — the cycle continues with a claim (4 messages on round 2),
    not a SummaryError back-off retry."""
    settings = _settings(tmp_path, monkeypatch, MERGE_MAX_ROUNDS="2")
    round2 = f"{TEXT_A}\n{DELIMITER}\n{TEXT_B}"
    provider = _ScriptedProvider({"merge": ["", round2]})
    service = SummaryService(settings, transport=provider.transport)

    result = service.merge(TEXT_A, TEXT_B)

    assert provider.calls["merge"] == 2
    assert result.rounds == 2
    messages = provider.bodies[1]["messages"]
    assert len(messages) == 4
    assert messages[2]["content"] == "(пустой ответ)"  # the empty answer, quoted by its marker
    assert messages[3]["role"] == "user"
    assert messages[3]["content"]  # the no_parts claim is there


def test_split_twice_invalid_is_merge_incomplete_with_numbers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-5 (review): the split quarantine through the SHARED loop, on the REAL
    service: two invalid answers — `MergeIncompleteError` with the loop's
    numbers (`rounds`, `stop_reason`, `violation`)."""
    settings = _settings(tmp_path, monkeypatch, SPLIT_MAX_ROUNDS="2")
    provider = _ScriptedProvider(
        {"split": ["ответ без разделителя", "совсем другой ответ без разделителя"]}
    )
    service = SummaryService(settings, transport=provider.transport)

    with pytest.raises(MergeIncompleteError) as exc_info:
        service.split(TEXT_A)

    assert provider.calls["split"] == 2
    assert exc_info.value.rounds == 2
    assert exc_info.value.stop_reason == "rounds_exhausted"
    assert exc_info.value.violation is not None
    # A delimiter-less answer parses as ONE scrap part (below the floor):
    # the validator's first violation is `short_part` (+ low_coverage).
    assert exc_info.value.violation.kind == "short_part"


def test_part1_violated_after_part2_claim(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.11: the answer of the next round is validated WHOLE — after the
    claim on part 2, a broken part 1 gives a new `part_too_long` with
    `part = 1`."""
    settings = _settings(
        tmp_path, monkeypatch, MERGE_MAX_ROUNDS="2", MAX_NOTE_CHARS="5000"
    )
    small = note_text("1111", length=4000, start=1000)
    oversized = note_text("2222", length=5312, start=9000)
    round1 = f"{small}\n{DELIMITER}\n{oversized}"
    # The second round: part 1 is over the limit now, part 2 is within it —
    # the whole answer is checked again.
    round2 = (
        f"{note_text('3333', length=6000, start=9000)}\n{DELIMITER}\n"
        f"{note_text('4444', length=4000, start=9000)}"
    )
    provider = _ScriptedProvider({"merge": [round1, round2]})
    service = SummaryService(settings, transport=provider.transport)

    with pytest.raises(MergeIncompleteError) as exc_info:
        service.merge(small, oversized)

    assert provider.calls["merge"] == 2
    violation = exc_info.value.violation
    assert violation.kind == "part_too_long"
    assert violation.part == 1


def test_split_valid_with_nested_titles(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The split on the shared loop: one split call (valid round 1), the
    nested titles through the same loop — one call per part, the parts keep
    their texts and get the titles."""
    settings = _settings(tmp_path, monkeypatch, SPLIT_MAX_ROUNDS="2")
    source = f"{TEXT_A}{TEXT_B}"
    provider = _ScriptedProvider(
        {"split": [f"{TEXT_A}\n{DELIMITER}\n{TEXT_B}"], "title": ["Сводка"]}
    )
    service = SummaryService(settings, transport=provider.transport)

    result = service.split(source)

    assert provider.calls["split"] == 1
    assert provider.calls["title"] == 2  # one title call per part
    assert result.rounds == 1
    assert [part.text for part in result.parts] == [TEXT_A, TEXT_B]
    assert [part.title for part in result.parts] == ["Сводка", "Сводка"]
    assert result.meta.rounds == 1
    assert len(result.metas) == 1


class _RoundsCapture(logging.Handler):
    """The collector of the `app.rounds` records (the proof of M-4)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if getattr(r, "event", None) == name]


def test_repair_job_record_carries_the_pair_address(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-4 (review G1): the `repair_job` record of merge carries BOTH ids of
    the pair - `note_id` (the newer note) and `older_id` (the earlier one)."""
    settings = _settings(tmp_path, monkeypatch)
    provider = _ScriptedProvider({"merge": [f"{TEXT_A}\n{DELIMITER}\n{TEXT_B}"]})
    service = SummaryService(settings, transport=provider.transport)

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        service.merge(TEXT_A, TEXT_B, note_id=42, older_id=7)
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    jobs = rounds.events("repair_job")
    assert len(jobs) == 1
    assert getattr(jobs[0], "note_id", None) == 42
    assert getattr(jobs[0], "older_id", None) == 7


def test_repair_job_record_carries_the_split_address(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-4 (review G1): the `repair_job` record of split carries the address
    (`note_id` and `older_id`: the note under the split is both the job's
    note and the old row the parts replace); the nested titles inherit
    `note_id` (the same address, one record per part)."""
    settings = _settings(tmp_path, monkeypatch)
    source = f"{TEXT_A}{TEXT_B}"
    provider = _ScriptedProvider(
        {"split": [f"{TEXT_A}\n{DELIMITER}\n{TEXT_B}"], "title": ["Сводка"]}
    )
    service = SummaryService(settings, transport=provider.transport)

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        service.split(source, note_id=42, older_id=42)
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    split_jobs = [j for j in rounds.events("repair_job") if j.job == "split"]
    title_jobs = [j for j in rounds.events("repair_job") if j.job == "title"]
    assert len(split_jobs) == 1 and len(title_jobs) == 2
    assert getattr(split_jobs[0], "note_id", None) == 42
    assert getattr(split_jobs[0], "older_id", None) == 42
    assert all(getattr(j, "note_id", None) == 42 for j in title_jobs)


#: The reasoning of the D-27 measurement (25.11.2026, flint:latest, think=true):
#: 52 536 characters of reasoning and an EMPTY content.
FLINT_THINKING = "размышление о слиянии. " * 4380


class _FlintRunawayProvider:
    """flint with think=true: the reasoning ate the whole output budget.

    The D-27 form (the measurement of 25.11.2026): `done_reason=length`, the
    content is EMPTY, the reasoning is tens of thousands of characters. The
    limit WAS sent (the budget of the operation), so this is not the runaway
    of an unlimited run - it is the budget eaten by the reasoning.
    """

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.bodies: list[dict[str, Any]] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        self.calls[operation] = self.calls.get(operation, 0) + 1
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "flint",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": FLINT_THINKING,
                },
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 120,
                "eval_count": 16000,
            },
        )


def test_flint_think_true_merge_is_quarantined_by_reasoning(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-27 (the flint form): the empty content under a non-empty reasoning is
    classified SEPARATELY - `budget_eaten_by_reasoning`, not a common slot
    failure and not a repair quarantine."""
    settings = _settings(
        tmp_path, monkeypatch, MERGE_THINK="true", MERGE_NUM_PREDICT="16000"
    )
    provider = _FlintRunawayProvider()
    service = SummaryService(settings, transport=provider.transport)
    repair_stats.reset()

    with pytest.raises(SummaryError) as exc_info:
        service.merge(TEXT_A, TEXT_B)

    exc = exc_info.value
    # The reason is named - the empty content with a non-empty reasoning is
    # NOT the "common slot failure" and NOT the `no_parts` claim.
    assert exc.stop_reason == "budget_eaten_by_reasoning"
    assert exc.outcome == SlotOutcome.TRUNCATED
    # A watchdog-class stop - not the `rounds_exhausted`/`no_progress` path
    # of the incomplete merge (the pair is deferred, not "incomplete").
    assert not isinstance(exc, MergeIncompleteError)
    # The request was the flint form: the thinking was NOT banned and the limit
    # WAS sent (the budget of the operation) - so the empty answer is the
    # reasoning eating the limit, not an unlimited runaway.
    body = provider.bodies[0]
    assert body.get("think") is not False
    assert body.get("options", {}).get("num_predict") is not None

    counters = repair_stats.snapshot()["counters"]
    assert counters["budget_eaten_by_reasoning"] == 1
    assert counters["runaway"] == 0
    assert counters["repair_quarantine"] == 0
    assert counters["transport"] == 0
    assert counters["off_contract"] == 0
    snapshot = repair_stats.snapshot()
    assert snapshot["stop_reasons"]["budget_eaten_by_reasoning"] == 1
    # The block of the operation in `/health.operations` - the slice of ITS
    # slot (P-R1): the reason is visible in the operation, not only globally.
    slot_slice = repair_stats.snapshot_by_slot()["merge"]
    assert slot_slice["counters"]["budget_eaten_by_reasoning"] == 1
    assert slot_slice["stop_reasons"]["budget_eaten_by_reasoning"] == 1


def test_flint_think_true_split_is_quarantined_by_reasoning(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-27 on the split: the same form - the empty content with a non-empty
    reasoning lands in the `budget_eaten_by_reasoning` quarantine, and the
    journal names that reason in the terminal record."""
    settings = _settings(
        tmp_path, monkeypatch, SPLIT_THINK="true", SPLIT_NUM_PREDICT="16000"
    )
    provider = _FlintRunawayProvider()
    service = SummaryService(settings, transport=provider.transport)
    repair_stats.reset()

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        with pytest.raises(SummaryError) as exc_info:
            service.split(TEXT_A)
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    exc = exc_info.value
    assert exc.stop_reason == "budget_eaten_by_reasoning"
    assert exc.outcome == SlotOutcome.TRUNCATED
    assert not isinstance(exc, MergeIncompleteError)

    counters = repair_stats.snapshot()["counters"]
    assert counters["budget_eaten_by_reasoning"] == 1
    assert counters["runaway"] == 0
    assert counters["repair_quarantine"] == 0

    # The journal: the terminal record carries the reason AND the size of the
    # runaway reasoning - the operator sees the D-27 form, not "empty".
    results = rounds.events("repair_result")
    assert len(results) == 1
    assert getattr(results[0], "stop_reason", None) == "budget_eaten_by_reasoning"
    assert getattr(results[0], "outcome", None) == "quarantine"
    round_records = rounds.events("repair_round")
    assert len(round_records) == 1
    assert getattr(round_records[0], "answer", {})["thinking_chars"] >= 50000
