"""The background job framework (lsb-0014, release 3.1.0): the registry, the unified loop, the journal.

The units run on a **synthetic** job: there is no copy of the loop in the
tests — a job is described by a `JobSpec` (registered via the registry) and
served by `run_loop`. Exactly what cannot be seen on the existing loops is
checked: the interval reset on progress, the back-off of empty runs up to the
15 min cap, the iteration supervisor, a disabled job, a wake-up by an event,
the queue recheck after `clear()` (pool 6, the lost wakeup) and a deferred
job (0 processed — the loop goes to sleep instead of spinning idle). The
behavior of the existing loops is not changed by this brief — their
regression lives in tests/test_worker*.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import pytest
from fakes import FixedSummarizer, HashEmbedder

import app.services.jobs as jobs
from app.config import get_settings
from app.services import worker as worker_module
from app.services.jobs import (
    MAX_INTERVAL_SEC,
    BackoffState,
    JobSpec,
    build_job_specs,
    log_job,
    next_interval,
    run_loop,
)
from app.services.worker import (
    EXPIRATION_CLEANUP_INTERVAL_SEC,
    BackgroundWorker,
)
from app.storage.db import init_db


async def _noop_process() -> int:
    """A stub run: processes nothing."""
    return 0


def make_spec(
    process,
    *,
    interval_sec: int = 30,
    enabled: bool = True,
    queue: str | None = None,
    batch: int | None = None,
    queue_empty=None,
    wait_event: asyncio.Event | None = None,
    idle_hook=None,
    queue_stat=None,
    gate=None,
    is_gated=None,
) -> JobSpec:
    """A synthetic job: the run is set by the test, the rest — by the defaults."""
    return JobSpec(
        name="synthetic",
        queue=queue,
        interval_sec=interval_sec,
        batch=batch,
        enabled=enabled,
        process=process,
        queue_empty=queue_empty,
        wait_event=wait_event,
        idle_hook=idle_hook,
        queue_stat=queue_stat,
        gate=gate,
        is_gated=is_gated,
    )


async def wait_until(predicate, timeout: float = 1.0) -> None:
    """Wait for the condition of the live loop (polling with yields)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("условие не наступило за отведённое время")


@pytest.fixture
def settings(test_env):
    """Settings on a test DB (the environment is set by the autouse fixture)."""
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def patch_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant asyncio.sleep with a record of the requested pauses.

    The back-off of the framework is real (30 s → 15 min), but the test does
    not wait for it: the pause is recorded and replaced by a yield. The tests
    where the loop must really sleep do not use this helper.
    """
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def spy(delay: float, *args: object, **kwargs: object) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy)
    return delays


def patch_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant timeout of the job loop event wait (D-35).

    After D-35 the on-demand grown wait is `wait_for(event, interval)`: the
    tests without a signal count the ladder step as fully elapsed — the call
    is recorded, `TimeoutError` is raised at once. Foreign `wait_for` calls
    (the test's own external guard) run for real.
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


# --- the registry: a registration by description --------------------------------


@pytest.mark.asyncio
async def test_registered_job_is_served_by_unified_loop(monkeypatch) -> None:
    """A registry job is served by the unified loop; progress does not let it sleep.

    There is no copy of the loop in the test: the registry is assembled by
    `build_job_specs`, served by `run_loop`; a run returned > 0 — the next
    batch goes at once, zero pauses.
    """
    delays = patch_sleep(monkeypatch)
    runs: list[int] = []

    async def process() -> int:
        runs.append(1)
        return 1

    spec = make_spec(process, interval_sec=300)
    # An inapplicable job (the builder returned None) does not get into the registry.
    monkeypatch.setattr(
        jobs, "JOB_BUILDERS", (lambda worker, settings: None, lambda w, s: spec)
    )
    specs = build_job_specs(object(), object())
    assert specs == [spec]
    await asyncio.wait_for(
        run_loop(specs[0], lambda: len(runs) >= 3, BackoffState(300)), timeout=1.0
    )
    assert len(runs) >= 3
    assert delays == []  # progress: the queue is drained without sleep


@pytest.mark.asyncio
async def test_progress_resets_interval(monkeypatch) -> None:
    """Progress resets the grown back-off to the job start interval."""
    patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 1

    state = BackoffState(30)
    state.interval = float(MAX_INTERVAL_SEC)  # the back-off has grown to the cap
    spec = make_spec(process, interval_sec=30)
    await asyncio.wait_for(run_loop(spec, lambda: calls >= 2, state), timeout=1.0)
    assert state.interval == 30.0


@pytest.mark.asyncio
async def test_empty_runs_grow_backoff_to_cap(monkeypatch) -> None:
    """An empty run grows the back-off: 30 s → x2 → the 15 minutes cap."""
    delays = patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    state = BackoffState(30)
    spec = make_spec(process, interval_sec=30)
    await asyncio.wait_for(run_loop(spec, lambda: calls >= 8, state), timeout=1.0)
    assert delays[:6] == [30.0, 60.0, 120.0, 240.0, 480.0, float(MAX_INTERVAL_SEC)]
    assert delays[6] == float(MAX_INTERVAL_SEC)  # it does not grow above the cap
    assert state.interval == float(MAX_INTERVAL_SEC)
    assert next_interval(MAX_INTERVAL_SEC, 30) == MAX_INTERVAL_SEC


@pytest.mark.asyncio
async def test_zero_progress_does_not_spin_on_nonempty_queue(monkeypatch, caplog) -> None:
    """A refused job is not a progress of the loop (no. 39, no39-05, the lsbdef-0011 class).

    An on-demand spec with a non-empty queue: the run returned 0 — there is
    work, but the job does not take it (the slot refuses the job, the job
    stays `pending`). One chance for a lost wakeup (the queue recheck after
    `clear()`) — and the loop goes into waiting by the back-off instead of
    repeating the idle run without sleep. The live case of 12.10.2026
    (`decision` unavailable + `DECISION_FALLBACK=false`): ~11 calls/s, 2687
    `decision_fallback` events in 4 minutes.
    """
    waits = patch_wait(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(
        process,
        interval_sec=30,
        queue="judge",
        wait_event=asyncio.Event(),
        queue_empty=lambda: False,
        queue_stat=lambda: {"pending": 1, "oldest_pending_sec": 0},
    )
    state = BackoffState(30)
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: len(waits) >= 1, state), timeout=1.0
        )
    assert calls == 2             # a common run + one immediate (the lost wakeup)
    assert waits == [30.0]        # the idle run — a wait by the back-off, not a sleepless repeat
    assert state.interval == 60.0  # the pause grows by the back-off: a refusal is not a progress
    assert len(_queue_waiting_records(caplog)) == 1  # one event per iteration


# --- the reliability contract ---------------------------------------------------


@pytest.mark.asyncio
async def test_gate_blocks_process_and_zero_is_not_progress(
    monkeypatch, caplog
) -> None:
    """The slot gate in the framework (3.4.1, LSBN-T-29; arch §6.2/§6.7).

    `JobSpec.gate` is the single point of the slot break check: closed gates —
    `process()` is not called at all (the model is not burned). Gate-0 — "a
    refused job is not a progress" (no39-05): `queue_waiting` — a snapshot
    through `is_gated` → `gated_queue_stat`, the work is visible as waiting —
    and a sleep by the back-off, no busy-loop.
    """
    delays = patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 1  # if the body is called at closed gates — the test will see it

    spec = make_spec(
        process,
        interval_sec=30,
        queue="gated",
        queue_stat=lambda: {"pending": 2, "oldest_pending_sec": 4},
        gate=lambda: False,
        is_gated=lambda: True,
    )
    state = BackoffState(30)
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: len(delays) >= 1, state), timeout=1.0
        )
    assert calls == 0        # the gates are closed — the run body did not execute
    assert delays == [30.0]  # 0 is not a progress: a sleep by the back-off
    assert state.interval == 60.0
    waited = _queue_waiting_records(caplog)
    assert len(waited) == 1
    assert waited[0].pending == 0
    assert waited[0].waiting == 2  # the work waits for the slot (pending → waiting)


@pytest.mark.asyncio
async def test_iteration_failure_does_not_kill_loop(caplog) -> None:
    """An iteration failure does not kill the loop: `loop_iteration_failed` with job, the work goes on."""
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("boom")
        return 1

    spec = make_spec(process, interval_sec=30)
    with caplog.at_level(logging.WARNING, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: calls >= 2, BackoffState(0)), timeout=1.0
        )
    assert calls >= 2  # the next iteration executed
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "loop_iteration_failed"
    ]
    assert len(failed) == 1
    assert failed[0].job == "synthetic"  # the mandatory field of the job journal
    assert failed[0].exc_info is not None  # the supervisor writes the traceback


@pytest.mark.asyncio
async def test_disabled_job_does_not_start(monkeypatch) -> None:
    """A disabled job does not start but does not vanish from the registry (the queue is visible)."""
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(process, enabled=False, interval_sec=3600)
    monkeypatch.setattr(jobs, "JOB_BUILDERS", (lambda worker, settings: spec,))
    assert build_job_specs(object(), object()) == [spec]
    await asyncio.wait_for(run_loop(spec, lambda: False, BackoffState(3600)), timeout=0.5)
    assert calls == 0


@pytest.mark.asyncio
async def test_wait_event_wakes_loop_immediately() -> None:
    """On demand: the event wakes the loop immediately, without waiting for the interval."""
    event = asyncio.Event()
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(
        process, interval_sec=3600, wait_event=event, queue_empty=lambda: True
    )
    task = asyncio.create_task(run_loop(spec, lambda: False, BackoffState(3600)))
    try:
        await wait_until(lambda: calls >= 1)
        await asyncio.sleep(0.05)
        assert calls == 1  # the interval is 3600 s: the loop itself will not wake
        event.set()  # work appeared — wake the loop
        await wait_until(lambda: calls >= 2, timeout=0.5)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_queue_recheck_before_sleep_does_not_spin(monkeypatch) -> None:
    """A missing event does not lose the work, and an idle run is not a progress.

    The event is never set — there is no signal, but the queue recheck after
    `clear()` sees the untaken job: the loop gives it ONE immediate run (the
    lost wakeup is closed) and goes into waiting by the back-off. The run is
    empty (0) — repeating it without sleep is not allowed (no. 39, no39-05: a
    refused job is not a progress — otherwise a slot refusing the job would
    spin the loop idle). After D-35 the wait is an interruptible `wait_for`
    (a signal wakes it), but without a signal the schedule is the same: a
    full ladder step, then the interval growth.
    """
    waits = patch_wait(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(
        process,
        interval_sec=3600,
        wait_event=asyncio.Event(),
        queue_empty=lambda: False,
    )
    state = BackoffState(3600)
    await asyncio.wait_for(
        run_loop(spec, lambda: len(waits) >= 2, state), timeout=1.0
    )
    # Two runs per iteration: a common one and one immediate (the lost
    # wakeup), then a wait instead of a repetition (without it there would be
    # dozens of runs here).
    assert calls == 4
    # Full ladder steps: the wait timeout = the current interval, a growth
    # after each. The back-off cap is 15 min: the growth from the start
    # interval runs into it.
    assert waits == [3600.0, float(MAX_INTERVAL_SEC)]
    assert state.interval == float(MAX_INTERVAL_SEC)


@pytest.mark.asyncio
async def test_signal_in_grown_wait_gives_one_threshold_iteration(monkeypatch) -> None:
    """D-35 (the ruling of 2026-11-27): a job signal wakes the grown wait.

    The live QA-6 case on a unit: a fresh note arrives while the loop holds
    a grown ladder (640 s after a long outage) with a non-empty queue — the
    "bare" sleep made the note wait the whole ladder; now the loop wakes,
    waits out the rest of the no39-05 threshold (an attempt no earlier than
    `interval_sec` after the last one) and takes the batch EXACTLY ONCE.
    The signal does not reset the ladder — it grows only after a full step.

    `wait_for` is real (the event must be able to wake), the threshold rest
    is instant (a spy): the pace is proven by the recorded pause, not by
    hours.
    """
    delays = patch_sleep(monkeypatch)
    event = asyncio.Event()
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0  # the channel is muted — the work stays pending

    spec = make_spec(
        process,
        interval_sec=30,
        wait_event=event,
        queue_empty=lambda: False,
    )
    state = BackoffState(30)
    state.interval = 640.0  # the ladder after a long outage
    task = asyncio.create_task(run_loop(spec, lambda: False, state))
    try:
        await wait_until(lambda: calls >= 2)  # the ladder run + the lost wakeup
        await asyncio.sleep(0.05)
        assert calls == 2  # the loop holds the grown wait: it will not wake by itself
        marked = len(delays)  # the test own pauses are in the list too — cut them off
        event.set()  # the signal: a fresh note (notify_summary_pending)
        await wait_until(lambda: calls >= 3, timeout=1.0)
        # The no39-05 threshold: an attempt no earlier than interval_sec
        # after the last one — the gate swallowed the early wake and slept
        # out the rest of the threshold (the test polling pauses are in the
        # list too — a filter by value).
        threshold_sleeps = [d for d in delays[marked:] if d > 25.0]
        assert len(threshold_sleeps) == 1 and threshold_sleeps[0] > 25.0
        await asyncio.sleep(0.05)
        assert calls == 3  # exactly one iteration per signal, no storm
        assert state.interval == 640.0  # the ladder is not reset by the signal
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_signal_stream_capped_at_one_attempt_per_interval() -> None:
    """A signal stream on a muted channel — at most 1 attempt per interval_sec
    per job (the no39-05 threshold, the D-35 ruling §5 stop condition).

    The clocks are real (the threshold lives in real pauses): the interval is
    1 s, the event is set every 50 ms — the attempts follow the threshold
    pace, not the signal one. The first pair of runs — the ladder start of
    the iteration (a common one + the lost wakeup), its pace is set by
    no39-05 and is not changed by this step.
    """
    event = asyncio.Event()
    stamps: list[float] = []

    async def process() -> int:
        stamps.append(time.monotonic())
        return 0  # the channel is muted

    async def storm(rounds: int, period: float) -> None:
        for _ in range(rounds):
            event.set()
            await asyncio.sleep(period)

    spec = make_spec(
        process,
        interval_sec=1,
        wait_event=event,
        queue_empty=lambda: False,
    )
    task = asyncio.create_task(run_loop(spec, lambda: False, BackoffState(1)))
    hail = asyncio.create_task(storm(rounds=50, period=0.05))
    try:
        await wait_until(lambda: len(stamps) >= 4, timeout=8.0)
        await asyncio.sleep(0.05)
    finally:
        hail.cancel()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(hail, task, return_exceptions=True)
    # The signal attempts (after the start pair) — the threshold pace, not the signal one.
    gaps = [b - a for a, b in zip(stamps[2:], stamps[3:])]
    assert gaps and all(g >= 0.8 for g in gaps)
    assert len(stamps) <= 6  # no storm: 50 signals give a few attempts


@pytest.mark.asyncio
async def test_deferred_job_waits_instead_of_spinning() -> None:
    """A deferred job (0 processed, pending left) sends the loop to sleep.

    Otherwise "the model is unavailable" would turn into a busy-loop without
    a back-off.
    """
    calls = 0
    idle: list[int] = []

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(process, interval_sec=3600, idle_hook=lambda: idle.append(1))
    task = asyncio.create_task(run_loop(spec, lambda: False, BackoffState(3600)))
    try:
        await wait_until(lambda: calls >= 1)
        await asyncio.sleep(0.1)  # the interval is 3600 s: the loop must sleep
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert calls == 1  # it does not spin idle
    assert idle == [1]  # the idle branch (hygiene) ran before the sleep


# --- the journal -----------------------------------------------------------------


def test_log_job_carries_job_and_common_fields(caplog) -> None:
    """The `log_job` events carry the mandatory job field and the common format fields (FR-1.4)."""
    spec = make_spec(_noop_process)
    with caplog.at_level(logging.INFO, logger="app"):
        log_job(
            spec, "links_sweep", note_id=7, outcome="ok", target="default", count=3
        )
        log_job(spec, "links_idle", reason="empty")
    first, second = caplog.records
    assert first.levelno == logging.INFO
    assert (first.event, first.job) == ("links_sweep", "synthetic")
    assert (first.note_id, first.outcome, first.target, first.count) == (
        7,
        "ok",
        "default",
        3,
    )
    assert (second.event, second.job, second.reason) == (
        "links_idle",
        "synthetic",
        "empty",
    )
    assert not hasattr(second, "outcome")  # inapplicable fields are not written


def test_backoff_helpers_shared_with_worker() -> None:
    """The back-off lives in the framework: the worker reuses the same names (the behavior is the same).

    3.10.0: the worker imports the helpers from `app.services.jobs` (the
    repair loop moved them there) — the guard checks the framework reuse
    itself, not a re-import of the historical name into worker.py.
    """
    assert worker_module.run_loop is run_loop
    assert worker_module.MAX_INTERVAL_SEC == MAX_INTERVAL_SEC


# --- moving the worker loops onto the framework (lsb-0014-02) ------------------


def test_registry_contains_worker_jobs_and_links(settings) -> None:
    """The registry assembles the worker jobs: the names, the queues, the intervals and the shapes.

    The five worker loops + the `links` job from its own module (`links.py`
    registers itself, the lsb-0010-03 brief), the `nodes` job (lsb-0011-01,
    the `default` sweep) and the `migration` job (M2 3.4.0, `migration.py`
    registers itself) — the registry order is set by the import
    (`app.services` → links, migration, then worker).

    The operations mode (LSBN-S-21): the summary loop is split into three
    jobs (`title`/`summarize`/`merge`, 3.9.0 LSBN-S-6) — there is no
    `summary` job in the registry.
    """
    worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("С."))
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    assert list(specs) == [
        "links",
        "migration",
        "embedding",
        "title",
        "summarize",
        "merge",
        "judge",
        "areas",
        "expiration",
        "nodes",
    ]
    retry = settings.pending_retry_sec
    assert specs["embedding"].queue == "vector"
    assert specs["title"].queue == "title"
    assert specs["summarize"].queue == "summarize"
    assert specs["merge"].queue == "merge"
    assert specs["judge"].queue == "judge"
    assert specs["areas"].queue == "areas"
    assert specs["expiration"].queue is None  # the queue is not observable
    # The links job (lsb-0010-03): its own queue and the schedule from the env.
    assert specs["links"].queue == "links"
    assert specs["links"].interval_sec == settings.job_links_interval_sec
    assert specs["links"].batch == settings.job_links_batch
    assert specs["links"].idle_hook is not None  # the purge_orphans hygiene
    assert specs["links"].queue_stat is not None
    # The shape "by interval + the `links` event" (the gate decision 1c): a
    # ready note vector wakes the loop — the event is taken from the worker.
    assert specs["links"].wait_event is not None
    # The migration job (M2 3.4.0): its own queue, the shape "by interval"
    # (without an event: the waiting notes appear only at the migration start
    # itself); the summary slot — the split inherits its slot when SPLIT_* are
    # not set.
    assert specs["migration"].queue == "migration"
    # 3.4.1 (LSBN-T-27): the slot pacer — its own settings, not foreign meanings
    assert specs["migration"].interval_sec == settings.migration_pause_sec
    assert specs["migration"].batch == settings.migration_batch
    assert specs["migration"].pause_after_run is True
    assert specs["migration"].wait_event is None
    assert specs["migration"].queue_empty is not None
    assert specs["migration"].queue_stat is not None
    # The operations mode (LSBN-S-21): the split slot — the `split` operation
    # (in the `legacy` mode it was the `summary` slot).
    assert specs["migration"].slot == "split"
    # The default sweep job (lsb-0011): its own queue and the schedule from
    # the env; the shape "by interval + an event + a queue recheck" — the
    # `nodes` signal wakes the loop right after the stitching (lsb-0012), and
    # `queue_empty` closes the lost wakeup window (since 2026-09-20).
    assert specs["nodes"].queue == "nodes"
    assert specs["nodes"].interval_sec == settings.job_nodes_interval_sec
    assert specs["nodes"].batch == settings.job_nodes_batch
    assert specs["nodes"].wait_event is not None
    assert specs["nodes"].queue_empty is not None
    assert specs["nodes"].queue_stat is not None
    for name in ("embedding", "title", "summarize", "merge", "judge", "areas"):
        assert specs[name].interval_sec == retry  # as before (FR-1.5)
    assert specs["expiration"].interval_sec == EXPIRATION_CLEANUP_INTERVAL_SEC
    # The shape "by interval + the `embedding` event + a queue recheck"
    # (gate 2026-09-19; the lost wakeup recheck — LSBN-T-30): a fresh pending
    # note wakes the loop at once — the event is taken from the worker (the
    # owner of the vectorization queue), and the recheck
    # (`_embedding_queue_empty`) backs up the signal erased by `clear()`
    # (pool 6); there is no storm at unavailable models — a refusal is not a
    # progress (no39-05), one immediate run — and a sleep by the back-off.
    assert specs["embedding"].wait_event is worker._embedding_event
    assert specs["embedding"].queue_empty is not None
    assert specs["expiration"].wait_event is None
    assert specs["title"].wait_event is not None
    assert specs["summarize"].wait_event is not None
    assert specs["merge"].wait_event is not None
    assert specs["judge"].wait_event is not None
    assert specs["areas"].wait_event is not None
    # The worker_jobs hygiene — the idle branch of the embedding job (pool 5).
    assert specs["embedding"].idle_hook == worker._purge_done_jobs


def test_summary_job_is_not_registered_without_summarizer(settings) -> None:
    """Without a summarizer the summary job is inapplicable — it does not get into the registry."""
    worker = BackgroundWorker(settings, HashEmbedder(8))
    names = [spec.name for spec in build_job_specs(worker, settings)]
    assert "summary" not in names
    assert names == ["links", "embedding", "judge", "areas", "expiration", "nodes"]


@pytest.mark.asyncio
async def test_fixed_schedule_ignores_progress_and_does_not_grow(
    monkeypatch,
) -> None:
    """A fixed schedule (expiration): a 300 s pause, progress does not shift it.

    The back-off state with `fixed=True`: a run that reported a done cleanup
    does not shift the schedule — the framework sleeps exactly `interval_sec`
    and does not grow the interval (300 s "as it is now", FR-1.5).
    """
    delays = patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 1  # "the cleanup is done" — a progress for the queue, not for the schedule

    state = BackoffState(300, fixed=True)
    spec = make_spec(process, interval_sec=300)
    await asyncio.wait_for(run_loop(spec, lambda: calls >= 4, state), timeout=1.0)
    assert calls == 4
    assert delays == [300.0, 300.0, 300.0, 300.0]
    assert state.interval == 300.0  # the back-off did not grow


@pytest.mark.asyncio
async def test_fixed_schedule_does_not_grow_on_failure(caplog, monkeypatch) -> None:
    """An iteration failure of a fixed job: a warning, a 300 s pause, no growth."""
    delays = patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        raise RuntimeError("boom")

    state = BackoffState(300, fixed=True)
    spec = make_spec(process, interval_sec=300)
    with caplog.at_level(logging.WARNING, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: calls >= 3, state), timeout=1.0
        )
    assert calls == 3  # the loop is alive after the failures
    assert delays == [300.0, 300.0, 300.0]
    assert state.interval == 300.0


@pytest.mark.asyncio
async def test_run_serves_registry_jobs(settings, monkeypatch) -> None:
    """`run()` serves the registry jobs: the worker has no loops of its own anymore."""
    called = asyncio.Event()

    async def process() -> int:
        called.set()
        return 0  # empty: the job goes into a pause (the loop lives, there is a yield)

    spec = make_spec(process, interval_sec=3600)
    monkeypatch.setattr(jobs, "JOB_BUILDERS", (lambda worker, settings: spec,))
    worker = BackgroundWorker(settings, HashEmbedder(8))
    task = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(called.wait(), timeout=1.0)
    finally:
        worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# --- the queue observability (lsb-0014-03) --------------------------------------


def _queue_waiting_records(caplog) -> list:
    """The `queue_waiting` events from the journal (FR-2.3)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "queue_waiting"
    ]


@pytest.mark.asyncio
async def test_queue_waiting_logged_when_waiting_with_pending_queue(
    monkeypatch, caplog
) -> None:
    """FR-2.3: going into waiting with a non-empty queue — the `queue_waiting` event.

    A job of the "by interval" shape (without an event, like `expiration`):
    the run is empty, its own queue is not empty (`queue_stat`) — "there is
    work but it is not executed" is visible in the journal, not only in
    `/health`.
    """
    patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    spec = make_spec(
        process,
        interval_sec=300,
        queue="vector",
        queue_stat=lambda: {"pending": 3, "oldest_pending_sec": 42},
    )
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: calls >= 2, BackoffState(300)), timeout=1.0
        )
    waited = _queue_waiting_records(caplog)
    assert len(waited) == 2  # one event per each going into waiting
    first = waited[0]
    assert (first.job, first.queue) == ("synthetic", "vector")
    assert (first.pending, first.oldest_pending_sec) == (3, 42)


@pytest.mark.asyncio
async def test_queue_waiting_logged_before_event_wait(monkeypatch, caplog) -> None:
    """The on-demand shape: before the event wait — the same signal.

    The event is set a bit later (the loop itself calls `clear()` after the
    run — the on-demand shape rechecks the queue), the code path is the
    same: `queue_stat` before `wait_for`.
    """
    patch_sleep(monkeypatch)
    event = asyncio.Event()
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        asyncio.get_running_loop().call_later(0.01, event.set)
        return 0

    spec = make_spec(
        process,
        interval_sec=300,
        queue="judge",
        wait_event=event,
        queue_empty=lambda: True,
        queue_stat=lambda: {"pending": 1, "oldest_pending_sec": 0},
    )
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: calls >= 2, BackoffState(300)), timeout=1.0
        )
    waited = _queue_waiting_records(caplog)
    assert len(waited) == 2
    assert (waited[0].job, waited[0].queue) == ("synthetic", "judge")
    assert (waited[0].pending, waited[0].oldest_pending_sec) == (1, 0)


@pytest.mark.asyncio
async def test_queue_waiting_silent_on_empty_or_absent_queue(
    monkeypatch, caplog
) -> None:
    """An empty queue and a job without a queue — `queue_waiting` is not written.

    An empty queue — there is nothing to wait for; `expiration` has no queue
    at all (`queue=None`) — the snapshot is not taken even if it would be
    non-empty.
    """
    patch_sleep(monkeypatch)
    calls = 0

    async def process() -> int:
        nonlocal calls
        calls += 1
        return 0

    empty = make_spec(
        process,
        interval_sec=300,
        queue="vector",
        queue_stat=lambda: {"pending": 0, "oldest_pending_sec": None},
    )
    invisible = make_spec(
        process,
        interval_sec=300,
        queue=None,
        queue_stat=lambda: {"pending": 5, "oldest_pending_sec": 7},
    )
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(empty, lambda: calls >= 1, BackoffState(300)), timeout=1.0
        )
        await asyncio.wait_for(
            run_loop(invisible, lambda: calls >= 2, BackoffState(300)), timeout=1.0
        )
    assert _queue_waiting_records(caplog) == []
