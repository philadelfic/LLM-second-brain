"""lsb-0010-03: the link calculation job and backfill.

The `links` job on the lsb-0014 frame: the queue is the service marker `notes.links_at`,
a single selection rule for the one-off backfill and the increment (the freshest first,
a batch per run), `queue_stat` for `/health.queues`, the `purge_orphans` hygiene in
the idle branch. Unit tests on the host: `vector_status` is set directly, the vector
may be absent from notes_vec — the link calculation does not call models (FR-2.2), so
the marker setting and the processing order are checked without external services.

The link output (level 1 in the transport) is spec 10: only the calculation lives here.

The job form is "by interval + the `links` event" (gate 1c decision): a note that
received a ready vector (`BackgroundWorker.process_pending`) wakes the loop
with the `_links_event` (`notify_links_pending`) — level 1 is computed right away,
not after the interval. Here it is also checked that with unavailable models
(`EmbeddingError`) there is no signal and the loop falls into the ordinary wait with back-off.

The queue re-check (`queue_empty`, pool 6, lost wakeup): before waiting the loop
looks at the same selection as `recompute_batch` — a signal that arrived in the window before
`clear()` does not lose its work, and a note with `vector_status='pending'` does not
make the queue non-empty (the loop sleeps instead of spinning idle).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder

from app.config import Settings, get_settings
from app.services.jobs import MAX_INTERVAL_SEC, BackoffState, build_job_specs, run_loop
from app.services.links import LINKS_JOB, LinksService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session

DIM = 8


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The schema in the test DB; dimension 8 — vectors are not needed (calculation without an LLM)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def make_worker(settings: Settings) -> BackgroundWorker:
    """A worker with a summarizer: the registry holds every job (including `links`)."""
    return BackgroundWorker(settings, HashEmbedder(DIM), FixedSummarizer("Фикс."))


def links_spec(worker: BackgroundWorker, settings: Settings):
    """The spec of the `links` job from the frame registry."""
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    return specs[LINKS_JOB]


def _ts(seconds_ago: int) -> str:
    """An ISO-8601 UTC label "N seconds ago" — the way the tables write it."""
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _seed(settings: Settings, rows: list[tuple]) -> None:
    """Notes by direct SQL: (id, title, text, vector_status, updated_at)."""
    with session(settings) as conn:
        for note_id, title, text, vector_status, updated_at in rows:
            conn.execute(
                "INSERT INTO notes "
                "(id, title, text, namespace, vector_status, updated_at) "
                "VALUES (?, ?, ?, 'default', ?, ?)",
                (note_id, title, text, vector_status, updated_at),
            )


def _links_at(settings: Settings, note_id: int) -> str | None:
    with session(settings) as conn:
        return conn.execute(
            "SELECT links_at FROM notes WHERE id = ?", (note_id,)
        ).fetchone()[0]


def _sql_links_stat(settings: Settings) -> dict:
    """Direct SQL over the `links` queue — the reference for the job snapshot."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS pending, "
            "MAX(CAST(strftime('%s','now') AS INTEGER) - "
            "CAST(strftime('%s', updated_at) AS INTEGER)) AS oldest_pending_sec "
            "FROM notes WHERE deleted_at IS NULL AND vector_status = 'ok' "
            "AND links_at IS NULL"
        ).fetchone()
    pending = int(row["pending"])
    oldest = row["oldest_pending_sec"]
    return {
        "pending": pending,
        "oldest_pending_sec": None if pending == 0 or oldest is None else int(oldest),
    }


def _run(spec) -> int:
    """One job run (its `process` is async: synchronous SQL in a thread)."""
    return asyncio.run(spec.process())


def patch_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant asyncio.sleep that records the requested pauses (as in test_jobs)."""
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def spy(delay: float, *args: object, **kwargs: object) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy)
    return delays


def patch_wait_event_timeout(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant event-wait timeout that records the requested pauses.

    The "by interval + event" form waits with `wait_for(event.wait(), timeout)`:
    the test would not survive the real timeout (300 s) — the wait is replaced by
    an instant `TimeoutError`, the pause is recorded, the loop grows the back-off.
    """
    delays: list[float] = []

    async def spy(awaitable, timeout=None, *args: object, **kwargs: object):
        awaitable.close()  # we do not await the event.wait() coroutine — as on a timeout
        delays.append(float(timeout))
        raise asyncio.TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", spy)
    return delays


async def _wait_until(predicate, timeout: float = 1.0) -> None:
    """Wait for a live loop condition (polling with yields)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("условие не наступило за отведённое время")


# --- registration and the schedule from the environment -----------------------


def test_links_job_is_registered(settings: Settings) -> None:
    """The job is registered by a spec: queue, interval, batch, form, hooks."""
    worker = make_worker(settings)
    spec = links_spec(worker, settings)
    assert spec.queue == LINKS_JOB
    assert spec.interval_sec == 300 == settings.job_links_interval_sec
    assert spec.batch == 100 == settings.job_links_batch
    assert spec.enabled is True
    # The "by interval + the `links` event" form (gate 1c): a ready note vector
    # wakes the loop — the event is taken from the worker (the owner of the embedding queue).
    assert spec.wait_event is worker._links_event
    # The queue re-check is set (pool 6, lost wakeup) — the form with `queue_empty`:
    # work that landed in the window before `clear()` is not lost.
    assert spec.queue_empty is not None
    assert spec.idle_hook is not None  # the purge_orphans hygiene
    assert spec.queue_stat is not None  # the queue snapshot for /health


def test_job_env_overrides_schedule(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three job env vars (FR-1.2): interval/batch/disable from the environment."""
    monkeypatch.setenv("JOB_LINKS_INTERVAL_SEC", "45")
    monkeypatch.setenv("JOB_LINKS_BATCH", "7")
    monkeypatch.setenv("JOB_LINKS_ENABLED", "false")
    get_settings.cache_clear()
    overridden = get_settings()
    spec = links_spec(make_worker(overridden), overridden)
    assert spec.interval_sec == 45
    assert spec.batch == 7
    assert spec.enabled is False


# --- batch, backfill and increment ----------------------------------------------


def test_run_processes_at_most_batch(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run processes at most JOB_LINKS_BATCH notes."""
    monkeypatch.setenv("JOB_LINKS_BATCH", "2")
    get_settings.cache_clear()
    overridden = get_settings()
    _seed(
        overridden,
        [
            (1, "Первая", "текст", "ok", _ts(30)),
            (2, "Вторая", "текст", "ok", _ts(20)),
            (3, "Третья", "текст", "ok", _ts(10)),
        ],
    )
    spec = links_spec(make_worker(overridden), overridden)
    assert spec.batch == 2

    assert _run(spec) == 2  # three notes in the queue — the batch ceiling holds
    assert sum(_links_at(overridden, i) is not None for i in (1, 2, 3)) == 2
    assert _run(spec) == 1  # the remainder is handled by the next run
    assert all(_links_at(overridden, i) is not None for i in (1, 2, 3))


def test_backfill_newest_first_in_batches(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backfill: N notes are handled over several runs, the freshest first."""
    monkeypatch.setenv("JOB_LINKS_BATCH", "2")
    get_settings.cache_clear()
    overridden = get_settings()
    _seed(
        overridden,
        [
            (1, "Самая старая", "текст", "ok", _ts(400)),
            (2, "Вторая", "текст", "ok", _ts(300)),
            (3, "Третья", "текст", "ok", _ts(200)),
            (4, "Самая свежая", "текст", "ok", _ts(100)),
        ],
    )
    spec = links_spec(make_worker(overridden), overridden)
    assert spec.batch == 2

    assert _run(spec) == 2
    assert _links_at(overridden, 4) is not None
    assert _links_at(overridden, 3) is not None
    assert _links_at(overridden, 2) is None and _links_at(overridden, 1) is None

    assert _run(spec) == 2
    assert _links_at(overridden, 2) is not None and _links_at(overridden, 1) is not None

    assert _run(spec) == 0  # the backlog is empty — the job sleeps


def test_pending_vector_note_waits_for_vector(settings: Settings) -> None:
    """A note without a vector is not selected and not marked; after it gets one — yes."""
    _seed(
        settings,
        [
            (1, "Готовая", "текст", "ok", _ts(0)),
            (2, "Ждёт вектора", "текст", "pending", _ts(0)),
        ],
    )
    spec = links_spec(make_worker(settings), settings)

    assert _run(spec) == 1  # the pending note was not in the selection
    assert _links_at(settings, 1) is not None
    assert _links_at(settings, 2) is None  # the task is not lost — it waits for the vector
    assert spec.queue_stat()["pending"] == 0  # a pending vector is invisible in the links queue

    with session(settings) as conn:
        conn.execute("UPDATE notes SET vector_status = 'ok' WHERE id = 2")

    assert spec.queue_stat()["pending"] == 1  # the newly vectorised note entered the queue
    assert _run(spec) == 1  # the newly vectorised note got into the selection
    assert _links_at(settings, 2) is not None


def test_edit_returns_note_to_queue(settings: Settings) -> None:
    """Increment: editing the text/title (resetting the marker) puts it back in the queue."""
    _seed(settings, [(1, "Заметка", "текст", "ok", _ts(0))])
    spec = links_spec(make_worker(settings), settings)

    assert spec.queue_stat()["pending"] == 1
    assert _run(spec) == 1
    assert spec.queue_stat()["pending"] == 0

    # NoteService.update resets links_at = NULL when text/title is edited.
    with session(settings) as conn:
        conn.execute("UPDATE notes SET links_at = NULL WHERE id = 1")

    assert spec.queue_stat()["pending"] == 1
    assert _run(spec) == 1
    assert spec.queue_stat()["pending"] == 0


# --- the `links` event: a ready vector wakes the loop (gate 1c decision) ----------


def test_process_pending_wakes_links_event(settings: Settings) -> None:
    """A ready note vector wakes the `links` job: level 1 is computed right away."""
    _seed(settings, [(1, "Заметка", "текст про встречу", "pending", _ts(0))])
    worker = make_worker(settings)
    assert worker._links_event.is_set() is False  # no signal before vectorisation

    assert worker.process_pending() == 1  # the note actually got a vector
    assert worker._links_event.is_set()  # the links loop will wake up immediately

    spec = links_spec(worker, settings)
    assert _run(spec) == 1  # level 1 is computed, the marker is set
    assert _links_at(settings, 1) is not None


def test_embedding_error_does_not_wake_links(settings: Settings) -> None:
    """An encoding refusal: no event, the task waits for a ready vector (back-off)."""
    _seed(settings, [(1, "Заметка", "текст про встречу", "pending", _ts(0))])
    worker = BackgroundWorker(settings, FailingEmbedder(), FixedSummarizer("Ф."))

    assert worker.process_pending() == 0  # the models are unavailable — the statuses are untouched
    assert worker._links_event.is_set() is False  # no signal (the contract is kept)
    spec = links_spec(worker, settings)
    assert spec.queue_stat()["pending"] == 0  # the links queue is empty: there is no vector
    assert _run(spec) == 0  # the task is not lost — it waits for a ready vector
    assert _links_at(settings, 1) is None


@pytest.mark.asyncio
async def test_links_event_wakes_loop_immediately(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `links` signal wakes the loop immediately, without waiting for the interval (gate 1c)."""
    worker = make_worker(settings)
    spec = links_spec(worker, settings)
    calls: list[int] = []

    def counting(self, limit: int) -> int:
        calls.append(limit)
        return 0

    monkeypatch.setattr(LinksService, "recompute_batch", counting)
    task = asyncio.create_task(
        run_loop(spec, lambda: False, BackoffState(spec.interval_sec))
    )
    try:
        await _wait_until(lambda: len(calls) >= 1)
        await asyncio.sleep(0.05)
        assert calls == [spec.batch]  # the interval is 300 s: the loop alone would not wake up
        worker.notify_links_pending()  # the note received a ready vector
        await _wait_until(lambda: len(calls) >= 2, timeout=0.5)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# --- pool 6: the lost wakeup -----------------------------------------------


def test_queue_empty_matches_recompute_selection(settings: Settings) -> None:
    """`queue_empty` looks at exactly the `recompute_batch` selection (the same logic).

    The queue is non-empty only because of an active note with a ready vector and an empty
    marker; a computed, a deleted and a vector-waiting note are not a queue.
    """
    _seed(
        settings,
        [
            (1, "Ждёт расчёта", "текст", "ok", _ts(0)),
            (2, "Уже посчитана", "текст", "ok", _ts(0)),
            (3, "Ждёт вектора", "текст", "pending", _ts(0)),
            (4, "Удалена", "текст", "ok", _ts(0)),
        ],
    )
    with session(settings) as conn:
        conn.execute("UPDATE notes SET links_at = ? WHERE id = 2", (_ts(0),))
        conn.execute("UPDATE notes SET deleted_at = ? WHERE id = 4", (_ts(0),))
    spec = links_spec(make_worker(settings), settings)

    assert spec.queue_empty() is False  # note 1 waits for the calculation
    assert _run(spec) == 1  # the run sweeps exactly that one
    assert spec.queue_empty() is True  # the queue emptied together with the selection
    assert spec.queue_stat()["pending"] == 0


@pytest.mark.asyncio
async def test_lost_wakeup_window_closed(settings: Settings, monkeypatch) -> None:
    """Work that appeared before `clear()` is not lost: the next run happens right away.

    The race window is `idle_hook` before `clear()`: the note got a ready vector and
    `notify_links_pending` is already set (without the re-check `clear()` would wipe
    the signal, and the note would wait for the interval/back-off). The queue re-check after
    `clear()` sees a non-empty selection — the loop does NOT fall asleep but computes right away.
    """
    _seed(settings, [(1, "Заметка", "текст про встречу", "pending", _ts(0))])
    worker = make_worker(settings)

    def deliver(self) -> int:
        # Idle-branch hygiene: the signal arrives exactly in this window — BEFORE `clear()`.
        with session(settings) as conn:
            conn.execute("UPDATE notes SET vector_status = 'ok' WHERE id = 1")
        worker.notify_links_pending()
        return 0

    # The hook is replaced BEFORE the job is built: `JobSpec` keeps the bound method.
    monkeypatch.setattr(LinksService, "purge_orphans", deliver)
    spec = links_spec(worker, settings)
    slept_early: list[bool] = []  # did the loop fall asleep before draining the queue

    async def spy_wait_for(awaitable, timeout=None, *args, **kwargs):
        awaitable.close()  # we do not await the event.wait() coroutine — as on a timeout
        slept_early.append(_links_at(settings, 1) is None)
        raise asyncio.TimeoutError

    real_wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    await real_wait_for(
        run_loop(
            spec, lambda: _links_at(settings, 1) is not None, BackoffState(300)
        ),
        timeout=2.0,
    )
    assert slept_early == []  # not a single sleep: the work was handled immediately
    assert _links_at(settings, 1) is not None  # computed right away, not after the interval
    assert spec.queue_stat()["pending"] == 0


@pytest.mark.asyncio
async def test_pending_vector_note_does_not_spin_loop(
    settings: Settings, monkeypatch
) -> None:
    """A note waiting for a vector does not spin the loop idle — it falls asleep.

    `queue_empty` is the same selection as `recompute_batch` (`vector_status='ok'`):
    a pending note does not make the queue non-empty, so instead of a busy loop the
    loop sleeps with back-off, and the task will come as a vectorisation event.
    """
    _seed(settings, [(1, "Ждёт вектора", "текст", "pending", _ts(0))])
    spec = links_spec(make_worker(settings), settings)
    calls: list[int] = []
    monkeypatch.setattr(
        LinksService,
        "recompute_batch",
        lambda self, limit: calls.append(limit) or 0,
    )
    real_wait_for = asyncio.wait_for  # the test wait — captured before the attribute is replaced
    waits = patch_wait_event_timeout(monkeypatch)  # the wait is instant, the pause is recorded
    state = BackoffState(300)

    await real_wait_for(
        run_loop(spec, lambda: len(waits) >= 2, state), timeout=2.0
    )
    assert spec.queue_empty() is True  # a pending vector is not part of the links queue
    assert calls == [spec.batch, spec.batch]  # exactly one run per wait
    assert waits[:2] == [300.0, 600.0]  # it fell asleep and grows the back-off


# --- back-off, sleep and the idle branch --------------------------------------


@pytest.mark.asyncio
async def test_progress_resets_backoff(settings: Settings, monkeypatch) -> None:
    """Progress (a note was handled) resets a grown back-off."""
    patch_sleep(monkeypatch)
    _seed(settings, [(1, "Заметка", "текст", "ok", _ts(0))])
    spec = links_spec(make_worker(settings), settings)
    state = BackoffState(30)
    state.interval = float(MAX_INTERVAL_SEC)  # the back-off had grown to the ceiling

    await asyncio.wait_for(
        run_loop(spec, lambda: _links_at(settings, 1) is not None, state),
        timeout=2.0,
    )
    assert state.interval == float(spec.interval_sec)


@pytest.mark.asyncio
async def test_empty_queue_waits_event_and_grows_backoff(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty selection: the idle-branch hygiene, then waiting for an event with back-off.

    The "by interval + event" form: without a signal the loop does not spin idle —
    it waits with `wait_for(event, timeout)` and on a timeout grows the interval (300 -> 600).
    """
    idle: list[int] = []
    monkeypatch.setattr(
        LinksService, "purge_orphans", lambda self: idle.append(1) or 0
    )
    real_wait_for = asyncio.wait_for
    delays = patch_wait_event_timeout(monkeypatch)
    spec = links_spec(make_worker(settings), settings)
    state = BackoffState(300)

    task = asyncio.create_task(run_loop(spec, lambda: len(delays) >= 2, state))
    await real_wait_for(task, timeout=2.0)
    # Empty runs: the hygiene ran before every wait, the wait timeout
    # grows the back-off (300 -> 600 -> the ceiling 900) — the loop does not
    # spin idle.
    assert delays[:2] == [300.0, 600.0]
    assert state.interval == 900.0
    assert idle == [1, 1]


@pytest.mark.asyncio
async def test_idle_hook_db_error_does_not_kill_loop(
    settings: Settings, monkeypatch, caplog
) -> None:
    """A hygiene failure (a DB error) does not kill the job: a warning and the loop continues."""
    def boom(self) -> int:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(LinksService, "purge_orphans", boom)
    delays = patch_sleep(monkeypatch)
    spec = links_spec(make_worker(settings), settings)

    with caplog.at_level(logging.WARNING, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: len(delays) >= 1, BackoffState(300)), timeout=2.0
        )
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "loop_iteration_failed"
    ]
    assert failed and failed[0].job == LINKS_JOB  # the loop is alive, the failure is visible in the log


@pytest.mark.asyncio
async def test_disabled_job_not_started_but_queue_visible(
    settings: Settings, monkeypatch
) -> None:
    """JOB_LINKS_ENABLED=false: the job does not start, but the queue is visible in /health."""
    monkeypatch.setenv("JOB_LINKS_ENABLED", "false")
    get_settings.cache_clear()
    disabled = get_settings()
    _seed(disabled, [(1, "Заметка", "текст", "ok", _ts(0))])
    called: list[int] = []
    monkeypatch.setattr(
        LinksService, "recompute_batch", lambda self, limit: called.append(limit) or 0
    )
    worker = make_worker(disabled)
    spec = links_spec(worker, disabled)

    assert spec.enabled is False
    queues = worker.queues_health()  # the registry keeps the job
    assert "links" in queues
    assert queues["links"]["pending"] == 1  # the accumulation is visible even when disabled

    await asyncio.wait_for(
        run_loop(spec, lambda: False, BackoffState(300)), timeout=0.5
    )
    assert called == []  # a disabled job does not start


# --- the queue snapshot (FR-2.2) ---------------------------------------------


def test_queue_stat_matches_direct_sql(settings: Settings) -> None:
    """The snapshot matches direct SQL: the count and the age of the waiting notes."""
    _seed(
        settings,
        [
            (1, "Ждёт", "текст", "ok", _ts(120)),
            (2, "Ждёт", "текст", "ok", _ts(5)),
            (3, "Ждёт вектора", "текст", "pending", _ts(0)),
            (4, "Посчитана", "текст", "ok", _ts(0)),
        ],
    )
    with session(settings) as conn:  # id=4 is already computed — not in the links queue
        conn.execute("UPDATE notes SET links_at = '2026-01-01T00:00:00Z' WHERE id = 4")
    spec = links_spec(make_worker(settings), settings)

    stat = spec.queue_stat()
    assert stat["pending"] == 2  # a pending vector and a computed note are not counted
    assert stat["oldest_pending_sec"] == pytest.approx(
        _sql_links_stat(settings)["oldest_pending_sec"], abs=1
    )
    assert stat["oldest_pending_sec"] >= 119


def test_queue_stat_empty_is_null(settings: Settings) -> None:
    """An empty queue: pending 0, oldest_pending_sec — null."""
    spec = links_spec(make_worker(settings), settings)
    assert spec.queue_stat() == {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0
    }
