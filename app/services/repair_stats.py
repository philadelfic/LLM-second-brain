"""The counters of the repair cycle (release 3.10.0, P-14, LSBN-F-40).

A LEAF module (design D-7): the cycle writes the counters, the worker and
`/health` only read them. It must not import the worker (or anything that
pulls the heavy chain in): the guard test of the I-1 fix catches a services
module that drags `observability` or the worker into its import graph.

One outcome - one counter (I-9), the names and the make-up per spec 6.9 and
design 4.7:

- `repair_ok` - the answer was valid in the first round or after a repair;
- `repair_quarantine` - ONLY `rounds_exhausted` and `no_progress` (spec 6.9);
- `runaway` - the soft watchdog fired or `length` without a sent limit: the
  runaway of the REASONING (the answer grew without a limit);
- `timeout` - the hard deadline;
- `budget_eaten_by_reasoning` - the capped auto-retry is exhausted;
- `off_contract` - a wiring bug (NFR-11): the validator itself failed. It is
  named so that no outcome is left uncounted (I-9);
- `transport` - a termination the client could not classify (no
  `stop_reason`): a transport failure (auth/unreachable/HTTP 5xx). It is NOT
  a reasoning runaway and NOT a repair quarantine - it has its own name
  (release 3.10.0, the transport counter).

The `watchdog` dictionary is keyed by the SIGN of the deadline event
(`soft_wall` / `length_unlimited`); the event is counted exactly once (the
previous form counted it twice: under `watchdog` and under its sign).

The state of the LAST finished job (`last_job`) lives here too (M-2, P-23):
the health reads the fields of the last job from this state, NOT from the
journal of the rounds - the channel `app.rounds` inherits LOG_LEVEL, so above
INFO its records do not reach the reader and the fields freeze.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Any

_LOCK = threading.Lock()
_COUNTERS: Counter[str] = Counter()
_DEFECTS: Counter[str] = Counter()
_STOPS: Counter[str] = Counter()
_WATCHDOGS: Counter[str] = Counter()
#: The last finished job - the writer-side state (M-2, P-23, release 3.10.0).
_LAST_JOB: dict[str, Any] = {}
#: The violation of the job that is about to end - the writer hands it over
#: before the counters are closed (M-2, P-23).
_PENDING_DETAIL: dict[str, Any] | None = None

#: The outcome names of a job (spec 6.10, the `repair_result` record).
OUTCOME_OK = "ok"
OUTCOME_REPAIR_OK = "repair_ok"
OUTCOME_QUARANTINE = "quarantine"

#: The counter names of design 4.7 (the `counters` object of `/health.operations`).
COUNTER_OK = "repair_ok"
COUNTER_QUARANTINE = "repair_quarantine"
COUNTER_RUNAWAY = "runaway"
COUNTER_TIMEOUT = "timeout"
COUNTER_BUDGET_EATEN = "budget_eaten_by_reasoning"
COUNTER_OFF_CONTRACT = "off_contract"
#: The transport failure (release 3.10.0): a termination the client could
#: not classify - auth/unreachable/HTTP 5xx, no `stop_reason`.
COUNTER_TRANSPORT = "transport"

#: The stop reasons that are a repair quarantine (spec 6.9).
QUARANTINE_STOP_REASONS = frozenset({"rounds_exhausted", "no_progress"})

#: The named counters in the order of design 4.7; the seventh is the
#: transport counter of release 3.10.0.
COUNTER_NAMES: tuple[str, ...] = (
    COUNTER_OK,
    COUNTER_QUARANTINE,
    COUNTER_RUNAWAY,
    COUNTER_TIMEOUT,
    COUNTER_BUDGET_EATEN,
    COUNTER_OFF_CONTRACT,
    COUNTER_TRANSPORT,
)

#: The fields of the detail of the last job - the violation of the job
#: (the health shows these four).
DETAIL_FIELDS: tuple[str, ...] = ("kind", "need", "got", "part")


def note_round(rounds: int) -> None:
    """Count one round of a job (the total feeds the average)."""
    with _LOCK:
        _COUNTERS["rounds"] += max(0, int(rounds))


def note_defect(kind: str) -> None:
    """Count one violation kind of a round (FR-42.5/T-45)."""
    with _LOCK:
        _DEFECTS[str(kind)] += 1


def note_detail(
    rounds: int,
    outcome: str,
    stop_reason: str | None,
    detail: dict[str, Any] | None,
) -> None:
    """The violation of the job that is about to end (M-2, P-23, release 3.10.0).

    The writer of the terminal record (the journal of the rounds) hands the
    violation over before the counters are closed: `finish_job` closes the last
    job with it. The detail is taken from the WRITER, NOT from the log
    channel - the channel inherits LOG_LEVEL and above INFO its records do
    not reach the reader (the fields of the health froze, M-2, P-23).

    The job is named with it (`rounds`/`outcome`/`stop_reason`): the detail is
    taken only by the job it belongs to - a job without a violation never
    inherits the violation of another one.
    """
    with _LOCK:
        global _PENDING_DETAIL
        _PENDING_DETAIL = {
            "rounds": int(rounds),
            "outcome": str(outcome),
            "stop_reason": stop_reason,
            "detail": dict(detail) if detail else None,
        }


def outcome_counter(outcome: str, stop_reason: str | None) -> str | None:
    """The ONE counter of an ended job - the mapping of spec 6.9/design 4.7.

    `None` means no counter takes this outcome. Quarantine without a stop
    reason is the unclassified termination (transport): it is counted as a
    transport failure, NOT as a repair quarantine and NOT as a runaway (the
    runaway is the runaway of the reasoning - release 3.10.0).
    `off_contract` has its own name so that the outcome is not left
    uncounted.
    """
    if outcome in (OUTCOME_OK, OUTCOME_REPAIR_OK):
        return COUNTER_OK
    if stop_reason in QUARANTINE_STOP_REASONS:
        return COUNTER_QUARANTINE
    if stop_reason == COUNTER_TIMEOUT:
        return COUNTER_TIMEOUT
    if stop_reason == COUNTER_BUDGET_EATEN:
        return COUNTER_BUDGET_EATEN
    if stop_reason == COUNTER_OFF_CONTRACT:
        return COUNTER_OFF_CONTRACT
    if stop_reason == COUNTER_RUNAWAY:
        return COUNTER_RUNAWAY
    # A termination the client could not classify (no reason): a transport
    # failure (auth/unreachable/HTTP 5xx) - it has its own counter.
    return COUNTER_TRANSPORT


def finish_job(
    outcome: str,
    rounds: int,
    *,
    stop_reason: str | None = None,
    watchdog: str | None = None,
) -> None:
    """One job ended: its single outcome counter, the stop reason, the sign.

    The last job is closed here too (M-2, P-23): the writer-side state of the
    counters is what the health reads - NOT the journal channel (the channel
    inherits LOG_LEVEL: above INFO its records do not reach the reader and the
    fields of the health freeze).
    """
    counter = outcome_counter(outcome, stop_reason)
    with _LOCK:
        _COUNTERS["jobs"] += 1
        _COUNTERS["rounds"] += max(0, int(rounds))
        if counter is not None:
            _COUNTERS[counter] += 1
        if stop_reason:
            _STOPS[str(stop_reason)] += 1
        if watchdog:
            # One event - one entry: keyed by its sign (soft_wall, ...).
            _WATCHDOGS[str(watchdog)] += 1
        global _PENDING_DETAIL
        pending = _PENDING_DETAIL
        _PENDING_DETAIL = None
        detail = None
        if pending is not None and (
            pending["rounds"] == max(0, int(rounds))
            and pending["outcome"] == str(outcome)
            and pending["stop_reason"] == stop_reason
        ):
            detail = pending["detail"]
        _LAST_JOB.clear()
        _LAST_JOB.update(
            {
                "rounds": max(0, int(rounds)),
                "outcome": str(outcome),
                "stop_reason": stop_reason,
                "detail": (
                    {key: detail.get(key) for key in DETAIL_FIELDS}
                    if detail
                    else None
                ),
            }
        )


def snapshot() -> dict[str, Any]:
    """The counters for `/health.operations` (design 4.7) - a plain dict."""
    with _LOCK:
        jobs = _COUNTERS["jobs"]
        rounds = _COUNTERS["rounds"]
        return {
            "jobs": jobs,
            "rounds": rounds,
            "avg_rounds": round(rounds / jobs, 2) if jobs else 0.0,
            "counters": {
                name: _COUNTERS[name] for name in COUNTER_NAMES
            },
            "watchdog": dict(_WATCHDOGS),
            "stop_reasons": dict(_STOPS),
            "defects": dict(_DEFECTS),
            # M-2 (P-23): the last job - the writer-side state.
            "last_job": dict(_LAST_JOB) if _LAST_JOB else None,
        }


def reset() -> None:
    """Forget the counters (a restart, the tests)."""
    global _PENDING_DETAIL
    with _LOCK:
        _COUNTERS.clear()
        _DEFECTS.clear()
        _STOPS.clear()
        _WATCHDOGS.clear()
        _LAST_JOB.clear()
        _PENDING_DETAIL = None
