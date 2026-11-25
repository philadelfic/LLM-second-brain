"""The counters of the repair cycle (release 3.10.0, P-14, LSBN-F-40).

A LEAF module (design D-7): the cycle writes the counters, the worker and
`/health` only read them. It must not import the worker (or anything that
pulls the heavy chain in): the guard test of the I-1 fix catches a services
module that drags `observability` or the worker into its import graph.

One outcome - one counter: a job that was valid in the first round increases
no outcome counter at all and is counted only in the average rounds (design
4.3).

The runaway of the soft watchdog does NOT land in `quarantine` (P-13b): the
event is a deadline, not a contract failure, so it goes to the `watchdog`
counter and stays distinguishable in `/health` (OQ-9).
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

#: The outcome names of a job (spec 6.10, the `repair_result` record).
OUTCOME_OK = "ok"
OUTCOME_REPAIR_OK = "repair_ok"
OUTCOME_QUARANTINE = "quarantine"

#: The name of the event "the soft watchdog dropped the call" (P-13b).
WATCHDOG_EVENT = "watchdog"


def note_round(rounds: int) -> None:
    """Count one round of a job (the total feeds the average)."""
    with _LOCK:
        _COUNTERS["rounds"] += max(0, int(rounds))


def note_defect(kind: str) -> None:
    """Count one violation kind of a round (FR-42.5/T-45)."""
    with _LOCK:
        _DEFECTS[str(kind)] += 1


def finish_job(
    outcome: str,
    rounds: int,
    *,
    stop_reason: str | None = None,
    watchdog: str | None = None,
) -> None:
    """One job ended: its outcome, the stop reason and the deadline sign."""
    with _LOCK:
        _COUNTERS["jobs"] += 1
        _COUNTERS["rounds"] += max(0, int(rounds))
        if outcome == OUTCOME_REPAIR_OK:
            _COUNTERS[OUTCOME_REPAIR_OK] += 1
        elif outcome == OUTCOME_QUARANTINE:
            # The runaway of the soft watchdog is a deadline event, not a
            # contract failure: it is NOT counted in `quarantine` (P-13b).
            if watchdog:
                _WATCHDOGS[WATCHDOG_EVENT] += 1
            else:
                _COUNTERS[OUTCOME_QUARANTINE] += 1
        if stop_reason:
            _STOPS[str(stop_reason)] += 1
        if watchdog:
            _WATCHDOGS[str(watchdog)] += 1


def snapshot() -> dict[str, Any]:
    """The counters for `/health.operations` (design 4.7) - a plain dict."""
    with _LOCK:
        jobs = _COUNTERS["jobs"]
        rounds = _COUNTERS["rounds"]
        return {
            "jobs": jobs,
            "rounds": rounds,
            "avg_rounds": round(rounds / jobs, 2) if jobs else 0.0,
            "repair_ok": _COUNTERS[OUTCOME_REPAIR_OK],
            "quarantine": _COUNTERS[OUTCOME_QUARANTINE],
            "watchdog": dict(_WATCHDOGS),
            "stop_reasons": dict(_STOPS),
            "defects": dict(_DEFECTS),
        }


def reset() -> None:
    """Forget the counters (a restart, the tests)."""
    with _LOCK:
        _COUNTERS.clear()
        _DEFECTS.clear()
        _STOPS.clear()
        _WATCHDOGS.clear()
