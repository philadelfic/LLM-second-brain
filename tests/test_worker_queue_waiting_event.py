"""The `queue_waiting` event at deferred work (#39, 3.2.0; arch §6.9/§7.4).

    FR-2.3/#39: "there is work, but it is not being done" is visible in the journal
    not only by `pending` but by `waiting` too — waiting for a deferred
    slot/dependency stays visible although it does not drive the loop into a
    busy-loop. A fully empty queue stays silent.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from app.services.jobs import BackoffState, JobSpec, _log_queue_waiting, run_loop


def patch_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant timeout of the job loop's event wait (D-35).

    After D-35 the "on demand" grown wait is `wait_for(event, interval)`;
    a test with no signal counts the ladder step as fully elapsed: the call
    is recorded and `TimeoutError` is raised at once. Foreign `wait_for`
    calls (the test's own guard) run for real.
    """
    real_wait_for = asyncio.wait_for
    timeouts: list[float] = []

    async def spy(awaitable, timeout=None, *args: object, **kwargs: object):  # noqa: ANN001, ANN202
        if getattr(awaitable, "__qualname__", "") == "Event.wait":
            timeouts.append(float(timeout) if timeout is not None else -1.0)
            awaitable.close()  # the coroutine is not awaited - as on a real timeout
            raise asyncio.TimeoutError()
        return await real_wait_for(awaitable, timeout, *args, **kwargs)

    monkeypatch.setattr(asyncio, "wait_for", spy)
    return timeouts


async def _noop() -> int:
    return 0


def _spec(queue_stat) -> JobSpec:
    """A minimal job with a queue: only `queue_stat` matters for the event."""
    return JobSpec(
        name="probe",
        queue="probe",
        interval_sec=30,
        batch=None,
        enabled=True,
        process=_noop,
        queue_empty=None,
        wait_event=None,
        idle_hook=None,
        queue_stat=queue_stat,
    )


def _waiting_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "queue_waiting"
    ]


@pytest.mark.asyncio
async def test_event_on_waiting_only(caplog) -> None:
    """pending=0 but waiting>0 → the `queue_waiting` event carries `waiting`."""
    caplog.clear()
    spec = _spec(lambda: {
        "pending": 0, "oldest_pending_sec": None, "waiting": 2, "attention": 1,
    })
    with caplog.at_level(logging.INFO, logger="app"):
        await _log_queue_waiting(spec)
    records = _waiting_records(caplog)
    assert len(records) == 1
    assert records[0].queue == "probe"
    assert records[0].pending == 0
    assert records[0].waiting == 2


@pytest.mark.asyncio
async def test_event_silent_on_fully_empty(caplog) -> None:
    """A fully empty queue (pending=0, waiting=0) — no event."""
    caplog.clear()
    empty = _spec(lambda: {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0,
    })
    with caplog.at_level(logging.INFO, logger="app"):
        await _log_queue_waiting(empty)
    assert _waiting_records(caplog) == []


@pytest.mark.asyncio
async def test_event_once_per_iteration_on_idle_run(monkeypatch, caplog) -> None:
    """An idle run: `queue_waiting` — exactly once per loop iteration (#39).

                A task the slot refuses is not work for the loop (no39-05): after one
                lost-wakeup chance the loop goes into a wait and writes the event ONCE
                — otherwise a hail of `queue_waiting` would mirror the idle storm of
                2026-10-12 (an event per run without sleep).
    """
    caplog.clear()
    waits = patch_wait(monkeypatch)
    calls = {"runs": 0}

    async def process() -> int:
        calls["runs"] += 1
        return 0

    spec = JobSpec(
        name="probe",
        queue="probe",
        interval_sec=30,
        batch=None,
        enabled=True,
        process=process,
        queue_empty=lambda: False,
        wait_event=asyncio.Event(),
        idle_hook=None,
        queue_stat=lambda: {
            "pending": 1, "oldest_pending_sec": 0, "waiting": 0, "attention": 0,
        },
    )
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: len(waits) >= 2, BackoffState(30)), timeout=1.0
        )
    # Two wait iterations: one event each (the runs — 2 × lost wakeup); the
    # wait itself is the D-35 interruptible one, with no signal it takes the
    # full ladder step (the instant timeout of the patch).
    assert calls["runs"] == 4
    assert len(_waiting_records(caplog)) == 2
