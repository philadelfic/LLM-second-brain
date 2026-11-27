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
  named so that no outcome is left uncounted (I-9). Since release 3.10.0
  (LSBN-D-38) the counter also counts the CONTRACT FAILURES of the slot that
  the repair cycle did not count as a job outcome (the journal's
  `off_contract` events): the metric read 0 while the journal showed the
  failures (T-35, D-2). One event - one increment: the validator crash is
  counted by the job's outcome (`finish_job`) and NOT a second time here.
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

The counters are counted PER SLOT (release 3.10.0, P-R1): the slot of the
journal is the key of the slice, and the global snapshot is the SUM of the
slices. The block of an operation in `/health.operations` is the slice of its
slot - a block never shows the counters of a neighbour (D-32: "only its own
state"), and the blocks add up to the global snapshot.
"""

from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_LOCK = threading.Lock()
#: The state of ONE SLOT (the slot of the journal) - a slice of the journal of
#: the repair cycle (release 3.10.0, P-R1). The global snapshot is the SUM of
#: the slices: the per-operation blocks of `/health.operations` add up to it.
_SLOTS: dict[str, "_SlotState"] = {}
#: The last finished job of ANY slot - the writer-side state (M-2, P-23).
_LAST_JOB: dict[str, Any] = {}
#: The violation of the job that is about to end - the writer hands it over
#: before the counters are closed (M-2, P-23). One entry per slot: the
#: violation belongs to the job of THAT slot (P-R1).
_PENDING_DETAIL: dict[str, dict[str, Any]] = {}

#: The bucket of the jobs without a slot (a caller that does not name one):
#: they are counted globally, but they belong to no operation.
UNASSIGNED_SLOT = ""


@dataclass
class _SlotState:
    """The counters of ONE slot (the journal's slot) - a slice of the journal."""

    counters: Counter[str] = field(default_factory=Counter)
    defects: Counter[str] = field(default_factory=Counter)
    stops: Counter[str] = field(default_factory=Counter)
    watchdogs: Counter[str] = field(default_factory=Counter)
    jobs: int = 0
    rounds: int = 0
    last_job: dict[str, Any] = field(default_factory=dict)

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


def note_round(rounds: int, *, slot: str | None = None) -> None:
    """Count one round of a job (the total feeds the average)."""
    with _LOCK:
        _state(slot).rounds += max(0, int(rounds))


def note_defect(kind: str, *, slot: str | None = None) -> None:
    """Count one violation kind of a round (FR-42.5/T-45).

    `slot` - the slot of the journal the violation belongs to (P-R1): the
    defects of an operation are the defects of ITS journal.
    """
    with _LOCK:
        _state(slot).defects[str(kind)] += 1


def note_off_contract(*, slot: str | None = None) -> None:
    """Count one contract failure of a slot (release 3.10.0, LSBN-D-38).

    The journal's `off_contract` events (the slot outcome `off_contract` of a
    failed call) were NOT counted anywhere: the counter of `/health.operations`
    read 0 while the journal showed the failures (T-35, D-2). The increment
    goes into the slice of the OWNING operation - the same counters the repair
    outcomes use (`finish_job`), so the sum of the blocks of
    `/health.operations` stays the global snapshot (P-R1).

    `slot` - the slot of the operation that owns the failure (the breaker key
    of the operation): the block of the operation shows its own failures only.
    """
    with _LOCK:
        _state(slot).counters[COUNTER_OFF_CONTRACT] += 1


def note_detail(
    rounds: int,
    outcome: str,
    stop_reason: str | None,
    detail: dict[str, Any] | None,
    *,
    slot: str | None = None,
) -> None:
    """The violation of the job that is about to end (M-2, P-23, release 3.10.0).

    The writer of the terminal record (the journal of the rounds) hands the
    violation over before the counters are closed: `finish_job` closes the last
    job with it. The detail is taken from the WRITER, NOT from the log
    channel - the channel inherits LOG_LEVEL and above INFO its records do
    not reach the reader (the fields of the health froze, M-2, P-23).

    The job is named with it (`rounds`/`outcome`/`stop_reason`): the detail is
    taken only by the job it belongs to - a job without a violation never
    inherits the violation of another one. The SLOT is named with it too
    (P-R1): the violation belongs to the job of that slot.
    """
    with _LOCK:
        _PENDING_DETAIL[_key(slot)] = {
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
    slot: str | None = None,
) -> None:
    """One job ended: its single outcome counter, the stop reason, the sign.

    The last job is closed here too (M-2, P-23): the writer-side state of the
    counters is what the health reads - NOT the journal channel (the channel
    inherits LOG_LEVEL: above INFO its records do not reach the reader and the
    fields of the health freeze).

    `slot` - the slot of the journal the job belongs to (P-R1): the counters of
    the job are counted in the slice of THAT slot, and the global snapshot is
    the sum of the slices.
    """
    counter = outcome_counter(outcome, stop_reason)
    with _LOCK:
        state = _state(slot)
        state.jobs += 1
        state.rounds += max(0, int(rounds))
        if counter is not None:
            state.counters[counter] += 1
        if stop_reason:
            state.stops[str(stop_reason)] += 1
        if watchdog:
            # One event - one entry: keyed by its sign (soft_wall, ...).
            state.watchdogs[str(watchdog)] += 1
        pending = _PENDING_DETAIL.pop(_key(slot), None)
        detail = None
        if pending is not None and (
            pending["rounds"] == max(0, int(rounds))
            and pending["outcome"] == str(outcome)
            and pending["stop_reason"] == stop_reason
        ):
            detail = pending["detail"]
        last = {
            "rounds": max(0, int(rounds)),
            "outcome": str(outcome),
            "stop_reason": stop_reason,
            "detail": (
                {key: detail.get(key) for key in DETAIL_FIELDS}
                if detail
                else None
            ),
        }
        state.last_job = dict(last)
        _LAST_JOB.clear()
        _LAST_JOB.update(last)


def _key(slot: str | None) -> str:
    """The key of the slice of a slot (the empty one - the bucket of the
    jobs without a slot)."""
    text = str(slot).strip() if slot else ""
    return text or UNASSIGNED_SLOT


def _state(slot: str | None) -> _SlotState:
    """The slice of a slot - created on the first write. The caller holds the
    lock."""
    key = _key(slot)
    state = _SLOTS.get(key)
    if state is None:
        state = _SlotState()
        _SLOTS[key] = state
    return state


def _slice(state: _SlotState | None) -> dict[str, Any]:
    """The view of one slice: the same shape as the global snapshot."""
    if state is None:
        return {
            "jobs": 0,
            "rounds": 0,
            "avg_rounds": 0.0,
            "counters": {name: 0 for name in COUNTER_NAMES},
            "watchdog": {},
            "stop_reasons": {},
            "defects": {},
            "last_job": None,
        }
    jobs = state.jobs
    rounds = state.rounds
    return {
        "jobs": jobs,
        "rounds": rounds,
        "avg_rounds": round(rounds / jobs, 2) if jobs else 0.0,
        "counters": {name: state.counters[name] for name in COUNTER_NAMES},
        "watchdog": dict(state.watchdogs),
        "stop_reasons": dict(state.stops),
        "defects": dict(state.defects),
        "last_job": dict(state.last_job) if state.last_job else None,
    }


def snapshot() -> dict[str, Any]:
    """The counters for `/health.operations` (design 4.7) - a plain dict.

    The global view is the SUM of the slices of the slots (P-R1): the blocks of
    the operations of `/health.operations` add up to it.
    """
    with _LOCK:
        jobs = 0
        rounds = 0
        counters: Counter[str] = Counter()
        defects: Counter[str] = Counter()
        stops: Counter[str] = Counter()
        watchdogs: Counter[str] = Counter()
        for state in _SLOTS.values():
            jobs += state.jobs
            rounds += state.rounds
            counters.update(state.counters)
            defects.update(state.defects)
            stops.update(state.stops)
            watchdogs.update(state.watchdogs)
        return {
            "jobs": jobs,
            "rounds": rounds,
            "avg_rounds": round(rounds / jobs, 2) if jobs else 0.0,
            "counters": {
                name: counters[name] for name in COUNTER_NAMES
            },
            "watchdog": dict(watchdogs),
            "stop_reasons": dict(stops),
            "defects": dict(defects),
            # M-2 (P-23): the last job - the writer-side state.
            "last_job": dict(_LAST_JOB) if _LAST_JOB else None,
        }


def snapshot_by_slot() -> dict[str, dict[str, Any]]:
    """The slices of the slots: `{slot: the counters of that slot}` (P-R1).

    A slot is the slot of the journal (the operation the job belongs to): the
    block of an operation in `/health.operations` is the slice of its slot.
    """
    with _LOCK:
        return {key: _slice(state) for key, state in _SLOTS.items()}


def reset() -> None:
    """Forget the counters (a restart, the tests)."""
    with _LOCK:
        _SLOTS.clear()
        _LAST_JOB.clear()
        _PENDING_DETAIL.clear()
