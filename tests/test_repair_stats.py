"""The counters of the repair cycle (release 3.10.0, P-14; spec 6.9, design 4.7).

One outcome - one counter (I-9). `timeout` and `budget_eaten_by_reasoning` are
their own counters, NOT `repair_quarantine`; `repair_quarantine` receives only
`rounds_exhausted` and `no_progress`; a termination without a `stop_reason`
(the transport) is not a repair quarantine either - and NOT a runaway: it has
its own counter `transport` (release 3.10.0).
"""

from __future__ import annotations

import pytest

from app.services import repair_stats


@pytest.fixture(autouse=True)
def clean_counters():
    repair_stats.reset()
    yield
    repair_stats.reset()


def test_the_seven_outcomes_increase_exactly_one_counter_each() -> None:
    """The review's set of seven outcomes (I-2): the form of design 4.7."""
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 1, stop_reason="timeout"
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE,
        1,
        stop_reason="budget_eaten_by_reasoning",
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE,
        1,
        stop_reason="runaway",
        watchdog="length_unlimited",
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 2, stop_reason="no_progress"
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 3, stop_reason="rounds_exhausted"
    )
    # A transport failure after the call: the client classified nothing.
    repair_stats.finish_job(repair_stats.OUTCOME_QUARANTINE, 1, stop_reason=None)
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 1, stop_reason="off_contract"
    )

    counters = repair_stats.snapshot()["counters"]
    assert counters["repair_quarantine"] == 2
    assert counters["timeout"] == 1
    assert counters["runaway"] == 1
    assert counters["budget_eaten_by_reasoning"] == 1
    assert counters["off_contract"] == 1
    # The transport failure is NOT a runaway (release 3.10.0): its own counter.
    assert counters["transport"] == 1
    assert counters["repair_ok"] == 0
    # Seven outcomes, seven increments: no outcome counts twice.
    assert sum(counters.values()) == 7


def test_transport_failure_is_not_a_repair_quarantine() -> None:
    repair_stats.finish_job(repair_stats.OUTCOME_QUARANTINE, 1, stop_reason=None)
    counters = repair_stats.snapshot()["counters"]
    assert counters["repair_quarantine"] == 0
    assert counters["runaway"] == 0
    assert counters["transport"] == 1


def test_ok_and_repair_ok_are_the_same_counter() -> None:
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1)
    repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 2)
    counters = repair_stats.snapshot()["counters"]
    assert counters["repair_ok"] == 2
    assert sum(counters.values()) == 2


def test_one_watchdog_event_is_counted_once() -> None:
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE,
        1,
        stop_reason="runaway",
        watchdog="length_unlimited",
    )
    snapshot = repair_stats.snapshot()
    assert snapshot["watchdog"] == {"length_unlimited": 1}


def test_snapshot_has_the_average_rounds_and_the_spec_keys() -> None:
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1)
    repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 3)
    snapshot = repair_stats.snapshot()
    assert snapshot["jobs"] == 2
    assert snapshot["rounds"] == 4
    assert snapshot["avg_rounds"] == 2.0
    assert set(snapshot["counters"]) >= {
        "repair_ok",
        "repair_quarantine",
        "runaway",
        "timeout",
        "budget_eaten_by_reasoning",
        "off_contract",
        "transport",
    }


def test_the_last_job_is_in_the_state_of_the_counters() -> None:
    """M-2 (P-23): the writer-side state of the last job - the health reads the
    fields of the last job from here, NOT from the journal of the rounds (the
    channel inherits LOG_LEVEL: above INFO the fields of the health freeze).
    """
    repair_stats.note_detail(
        3,
        repair_stats.OUTCOME_QUARANTINE,
        "rounds_exhausted",
        {"kind": "too_long", "need": 150, "got": 213, "part": None},
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 3, stop_reason="rounds_exhausted"
    )
    last = repair_stats.snapshot()["last_job"]
    assert last is not None
    assert last["rounds"] == 3
    assert last["outcome"] == repair_stats.OUTCOME_QUARANTINE
    assert last["stop_reason"] == "rounds_exhausted"
    assert last["detail"] == {
        "kind": "too_long",
        "need": 150,
        "got": 213,
        "part": None,
    }


def test_the_detail_of_another_job_is_not_inherited() -> None:
    """The detail belongs to its job: a job without a violation does not
    inherit the violation of the previous one (the handoff is named with the
    job it belongs to).
    """
    repair_stats.note_detail(
        2,
        repair_stats.OUTCOME_REPAIR_OK,
        None,
        {"kind": "too_long", "need": 150, "got": 213, "part": None},
    )
    repair_stats.finish_job(repair_stats.OUTCOME_QUARANTINE, 1, stop_reason="timeout")
    last = repair_stats.snapshot()["last_job"]
    assert last is not None
    assert last["detail"] is None


def test_the_last_job_detail_keeps_only_the_four_fields() -> None:
    """The detail of the state - the four fields of the health (the parts and
    the detail of the violation are the journal's business, not the state's).
    """
    repair_stats.note_detail(
        1,
        repair_stats.OUTCOME_REPAIR_OK,
        None,
        {
            "kind": "too_long",
            "need": 150,
            "got": 213,
            "part": None,
            "parts": [1],
            "detail": "the whole text of the violation",
        },
    )
    repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 1)
    last = repair_stats.snapshot()["last_job"]
    assert last is not None
    assert last["detail"] == {
        "kind": "too_long",
        "need": 150,
        "got": 213,
        "part": None,
    }
