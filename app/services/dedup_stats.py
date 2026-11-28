"""The dedup action counters and the day quota (LSBN-F-31, release 3.10.0).

A LEAF module (the `repair_stats.py` precedent, design D-7): the worker
writes, `/health` only reads. It must not import the worker, the services
chain or the settings - the limit travels in as an argument, so the module
stays importable from anywhere (the I-1 guard watches the graph).

Two process states live here:

- the action counters `{merge, conflict, related, nothing, uncertain,
  deferred}` (spec 6.4, OQ-4) - one increment per judged pair; a deferred
  action is NOT counted in its action name (it did not apply), it has its
  own `deferred` counter;
- the day quota `{date_utc, used}` (FR-31.8): the auto-actions (`merge` +
  `link`) of ONE calendar UTC day; the counter is in-process - a restart
  resets it (the known behavior, pinned by a test; the journal keeps the
  history).

The counters are observability, not a gate: the ONLY decision they take part
in is the quota's `try_consume` (rank and cosine never consult them).
"""

from __future__ import annotations

import datetime
import threading
from typing import Any

_LOCK = threading.Lock()


def _today() -> str:
    """The calendar UTC day (YYYY-MM-DD) - the quota's window. A module
    function (not inline) so a test can turn the date (the day rollover)."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


#: The action counter names (spec 6.4, the `actions` object). The link kinds
#: ARE the counter names - "how many conflicts/related links today" reads
#: directly.
ACTION_NAMES: tuple[str, ...] = (
    "merge",
    "conflict",
    "related",
    "nothing",
    "uncertain",
    "deferred",
)

_ACTIONS: dict[str, int] = {name: 0 for name in ACTION_NAMES}
_QUOTA: dict[str, Any] = {"date_utc": _today(), "used": 0}


def note_action(name: str) -> None:
    """Count one judged pair's outcome; a foreign name is a wiring error."""
    if name not in _ACTIONS:
        raise ValueError(
            f"dedup_stats: unknown action {name!r} - one of "
            + ", ".join(ACTION_NAMES)
        )
    with _LOCK:
        _ACTIONS[name] += 1


def try_consume(limit: int, *, today: str | None = None) -> bool:
    """Take one auto-action slot (`merge`/`link`) of the UTC day; the verdict.

        False - the day's quota (`limit`) is spent: the caller journals
        `dedup_deferred` and applies NOTHING. The date rolls on the first
        call of a new UTC day (the counter restarts); a restart resets it
        too (the module state is in-process by design, spec FR-31.8).
    """
    day = today if today is not None else _today()
    with _LOCK:
        if _QUOTA["date_utc"] != day:
            _QUOTA["date_utc"] = day
            _QUOTA["used"] = 0
        if _QUOTA["used"] >= limit:
            return False
        _QUOTA["used"] += 1
        return True


def quota_left(limit: int, *, today: str | None = None) -> int:
    """The remaining auto-action slots of the day (for `dedup_action`)."""
    day = today if today is not None else _today()
    with _LOCK:
        if _QUOTA["date_utc"] != day:
            return limit
        return max(0, limit - _QUOTA["used"])


def snapshot(daily_limit: int) -> dict[str, Any]:
    """The `/health.operations.decision` part (spec 6.4): the action
    counters, the day's limit and the used slots. The limit is passed in
    from the settings at read time - the module keeps no config copy."""
    with _LOCK:
        if _QUOTA["date_utc"] != _today():
            used = 0  # the stored day is stale - nothing was used today yet
        else:
            used = _QUOTA["used"]
        return {
            "actions": {name: _ACTIONS[name] for name in ACTION_NAMES},
            "daily_limit": int(daily_limit),
            "used_today": used,
        }


def reset() -> None:
    """Forget the counters and the quota (the tests)."""
    with _LOCK:
        for name in ACTION_NAMES:
            _ACTIONS[name] = 0
        _QUOTA["date_utc"] = _today()
        _QUOTA["used"] = 0


def order_key(pair_rank: float, cosine: float, candidate_id: int) -> tuple:
    """The deterministic order of pairs (FR-31.7): the rank DESC, then the
    cosine DESC (the equal-rank tie - the candidate floor decides), then the
    SMALLER id. A pure key for `sorted`/`min` - the quota walk itself stays
    cosine-ordered (OQ-3: no global day buffer), so the key serves the
    explicit orderings (the A/B bench, a future ranking report), not the
    live loop.
    """
    return (-float(pair_rank), -float(cosine), int(candidate_id))
