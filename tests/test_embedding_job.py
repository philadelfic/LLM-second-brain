"""The `embedding` job on the lsb-0014 frame: the "by interval + event" form.

The gate of 2026-09-19 (a continuation of the decision of the 1c gate for
`links`): the write/edit of a note (`memory_save`/`memory_update`), the merge
of the duplicates (`merge_pair`) and the generation of the title return the
note to `vector_status='pending'` and wake the embedding loop with the
`notify_embedding_pending` signal. This closes two problems:

* FR-2.3 (the observability of the queues): earlier the `queue_waiting` event
  appeared only when the loop happened to wake up on the grown back-off and
  entered the wait with a non-empty queue — in the acceptance window (dozens
  of seconds) it could be missing; now a fresh pending note wakes the loop,
  and the fall asleep with a non-empty queue is written at once
  (deterministically);
* a fresh note is vectorized immediately and not after the grown back-off
  (up to 15 min) — the model does not see it as `pending` longer than
  necessary, the search finds it at once.

The reliability contract is kept: the job lives in the note itself
(`vector_status='pending'`), the event only accelerates it; with the models
unavailable (`EmbeddingError`) there is no signal and the loop honestly waits
by the back-off — the queue recheck (`queue_empty` → `_embedding_queue_empty`,
LSBN-T-30) does not break it: a failure is not the progress of the loop
(arch §3.2, no39-05), there are exactly two runs per interval (the usual one
+ the immediate lost-wakeup one, pool 6), then sleep. The recheck guards the
signal erased by `clear()` (a lost wakeup), and its drivers are checked here
as well: the embedding slot gap makes the queue empty for the loop, a pending
chunk — a takeable job.

The units on the host: HashEmbedder/fakes, no network is needed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import pytest
from fakes import FailingEmbedder, HashEmbedder

from app.config import Settings, get_settings
from app.main import create_app
from app.services.embedding import EmbeddingError
from app.services.jobs import BackoffState, build_job_specs, run_loop
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.worker import EMBEDDING_JOB, BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The schema in the test DB; the dimension is 8 — the vectors are small, no network is needed."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def make_worker(settings: Settings, embedding=None) -> BackgroundWorker:
    """The worker without a summarizer: the embedding job does not depend on it."""
    return BackgroundWorker(settings, embedding or HashEmbedder(DIM))


def embedding_spec(worker: BackgroundWorker, settings: Settings):
    """The description of the `embedding` job from the registry of the frame."""
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    return specs[EMBEDDING_JOB]


def _seed_pending(settings: Settings, note_id: int = 1) -> None:
    """A note with `vector_status='pending'` by direct SQL (the vectorization queue)."""
    with session(settings) as conn:
        conn.execute(
            "INSERT INTO notes (id, title, text, namespace, vector_status) "
            "VALUES (?, 'Заметка', 'текст про встречу', 'default', 'pending')",
            (note_id,),
        )


def _vector_pending(settings: Settings) -> int:
    """The number of the pending ones in the vectorization queue by direct SQL — the reference of the job."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS pending FROM notes "
            "WHERE deleted_at IS NULL AND vector_status = 'pending'"
        ).fetchone()
    return int(row["pending"])


class TransientFailEmbedder(FailingEmbedder):
    """A FailingEmbedder with the transient outcome UNAVAILABLE (arch §13.2).

    A transient failure does NOT open the embedding slot gap
    (`SlotBreaker._TRANSIENT_OUTCOMES`) — the gates take the batch, and the
    picture of the loop iteration is clean: two runs, then sleep by the
    back-off (the slot gap scenario is in
    test_worker_queue_unavailable_models.py).
    """

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        raise EmbeddingError(self.message, outcome=SlotOutcome.UNAVAILABLE)


def patch_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant timeout of the embedding loop's event wait, with the recording.

    With the queue recheck (LSBN-T-30) the iteration with a non-empty queue
    ends in the event wait — after D-35 it is `wait_for(event, interval)`;
    this test has no signal, so every ladder step counts as fully elapsed:
    the call is recorded (the pause the loop would hold) and `TimeoutError`
    is raised at once — the test would not survive the real pause. Foreign
    `wait_for` calls (the test's own guard) run for real.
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


async def _wait_until(predicate, timeout: float = 1.0) -> None:
    """Wait for the condition of the live loop (a poll with yields)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("условие не наступило за отведённое время")


def _queue_waiting_records(caplog) -> list:
    """The `queue_waiting` events from the log (FR-2.3)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "queue_waiting"
    ]


# --- the registration: the "by interval + event" form ---------------------------


def test_embedding_job_has_event_and_queue_recheck(settings: Settings) -> None:
    """The registration: an interval with a back-off + the `embedding` event + `queue_empty`."""
    worker = make_worker(settings)
    spec = embedding_spec(worker, settings)
    assert spec.queue == "vector"
    assert spec.interval_sec == settings.pending_retry_sec
    # The event is taken from the worker (the owner of the vectorization queue),
    # save/update set it via NoteService.
    assert spec.wait_event is worker._embedding_event
    # The queue recheck (LSBN-T-30) guards the signal erased by `clear()`
    # (pool 6, a lost wakeup); it does not allow an idle storm with an
    # unavailable encoder — a failure is not counted as progress (no39-05), after
    # one immediate run the loop falls asleep by the back-off.
    assert spec.queue_empty == worker._embedding_queue_empty
    # The worker_jobs hygiene stayed in the idle branch.
    assert spec.idle_hook == worker._purge_done_jobs
    assert spec.queue_stat is not None


def test_main_wires_vector_notifier(settings: Settings) -> None:
    """main.py wires the signal: the write of a note wakes the embedding loop of the worker."""
    app = create_app()
    notes = app.state.services.notes
    assert notes._vector_notifier == app.state.worker.notify_embedding_pending


# --- the signal: the write of a note wakes the loop ------------------------------


def test_save_signals_vector_pending(settings: Settings) -> None:
    """`save` signals exactly once; a verbatim duplicate — no signal."""
    signals: list[int] = []
    notes = NoteService(
        settings, FailingEmbedder(), vector_notifier=lambda: signals.append(1)
    )
    notes.save("текст новой заметки про встречу")
    assert signals == [1]  # the note is written with vector_status='pending'
    notes.save("текст новой заметки про встречу")  # a verbatim duplicate
    assert signals == [1]  # the queue did not grow — there is nothing to wake


def test_update_and_merge_signal_vector_pending(settings: Settings) -> None:
    """An edit of the text and a merge of the duplicates signal; an edit without the text — no."""
    signals: list[int] = []
    notes = NoteService(
        settings, FailingEmbedder(), vector_notifier=lambda: signals.append(1)
    )
    older = notes.save("ранний текст заметки про встречу")["id"]
    newer = notes.save("поздний текст заметки про встречу")["id"]
    signals.clear()

    notes.update(older, text="исправленный текст заметки про встречу")
    assert signals == [1]  # the text is replaced → vector_status='pending'

    signals.clear()
    notes.update(older, summary="готовая суммари")
    assert signals == []  # the text is untouched — the vectorization queue did not change

    merged = notes.merge_pair(older, "слитый текст заметки про встречу", newer)
    assert merged["merged"] is True
    assert signals == [1]  # the merge returned the earlier note to the vector queue


@pytest.mark.asyncio
async def test_save_wakes_loop_and_logs_queue_waiting(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A fresh pending note wakes the loop immediately (the interval of 30 s is
    not waited for).

    The first run (an empty queue) sends the loop to sleep for
    `PENDING_RETRY_SEC`; the `save` via NoteService sets the signal — the
    loop wakes up at once, the run is empty (the model is unavailable) and
    the fall asleep with a non-empty queue writes `queue_waiting` — FR-2.3 is
    visible deterministically, without an accidental wake-up by the back-off.
    """
    worker = make_worker(settings, FailingEmbedder())
    spec = embedding_spec(worker, settings)
    notes = NoteService(
        settings, FailingEmbedder(),
        vector_notifier=worker.notify_embedding_pending,
    )
    runs: list[int] = []

    def counting(self, limit=None) -> int:
        runs.append(1)
        return 0  # the model is unavailable — the statuses are untouched

    monkeypatch.setattr(BackgroundWorker, "process_pending", counting)
    with caplog.at_level(logging.INFO, logger="app"):
        task = asyncio.create_task(
            run_loop(spec, lambda: False, BackoffState(spec.interval_sec))
        )
        try:
            await _wait_until(lambda: len(runs) >= 1)
            await asyncio.sleep(0.05)
            # The loop reached the wait: the queue is empty — `queue_waiting` keeps silent.
            assert _queue_waiting_records(caplog) == []
            notes.save("свежая заметка про встречу", title="Свежая заметка")
            started = time.monotonic()
            await _wait_until(lambda: len(runs) >= 2, timeout=1.0)
            assert time.monotonic() - started < 1.0  # not the 30 s back-off
            await _wait_until(
                lambda: _queue_waiting_records(caplog), timeout=1.0
            )
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    record = _queue_waiting_records(caplog)[0]
    assert (record.job, record.queue) == (EMBEDDING_JOB, "vector")
    assert record.pending == 1
    assert spec.queue_stat()["pending"] == _vector_pending(settings) == 1


@pytest.mark.asyncio
async def test_embedding_error_sends_no_signal_and_grows_backoff(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A failure of the encoding: there is no signal, the loop waits by the
    back-off (no busy-loop).

    The note is pending (the models are unavailable) — the event is not set;
    the iteration is exactly TWO runs (the usual one + the immediate
    lost-wakeup one of the recheck, LSBN-T-30), then a pause with the growth
    of the interval: 30 → 60 s. There is no idle storm: a failure is not the
    progress of the loop (arch §3.2, no39-05).
    """
    _seed_pending(settings)
    worker = make_worker(settings, TransientFailEmbedder())
    spec = embedding_spec(worker, settings)
    real_wait_for = asyncio.wait_for
    waits = patch_wait(monkeypatch)
    runs: list[int] = []

    def counting(self, limit=None) -> int:
        runs.append(1)
        return 0  # the model is unavailable — the statuses are untouched

    monkeypatch.setattr(BackgroundWorker, "process_pending", counting)
    with caplog.at_level(logging.INFO, logger="app"):
        await real_wait_for(
            run_loop(spec, lambda: len(waits) >= 2, BackoffState(spec.interval_sec)),
            timeout=2.0,
        )
    assert runs == [1, 1, 1, 1]  # two runs per iteration, not dozens (no storm)
    # The back-off grows: each wait holds the full grown interval (D-35 made
    # it interruptible — with no signal the step elapses whole), then the
    # interval grows: 30 -> 60.
    assert waits == [30.0, 60.0]
    assert worker._embedding_event.is_set() is False  # EmbeddingError — there is no signal
    assert spec.queue_stat()["pending"] == _vector_pending(settings) == 1
    # "There is a job, but it is not being done" (FR-2.3) — it is visible in the log.
    assert _queue_waiting_records(caplog)


# --- the driver of the loop `_embedding_queue_empty` (LSBN-T-30) ----------------


def test_slot_breaker_makes_queue_empty(settings: Settings) -> None:
    """The embedding slot gap — the queue for the loop is empty even with a pending job.

    The loop sleeps by the back-off and does not call the model (no39-05):
    the gates do not take the batch, counting a non-empty queue as a job
    would mean spinning a busy-loop.
    """
    _seed_pending(settings)
    worker = make_worker(settings, HashEmbedder(DIM))
    assert worker._embedding_queue_empty() is False  # a takeable job
    # An AUTH failure opens the gap immediately (SlotBreaker, FR-4.3).
    worker._breakers["embed"].note_failure(SlotOutcome.AUTH)
    assert worker._breakers["embed"].is_paused() is True
    assert worker._embedding_queue_empty() is True


def test_pending_chunk_counts_as_work(settings: Settings) -> None:
    """A pending chunk without pending notes — a takeable job (queue_empty False).

    The chunk queue is the same embedding job (the decision №10), the pending
    predicate is the same as in the read of `_read_chunk_batch`: a chunk
    without a row in `notes_chunks_vec` (an anti-join). Without a chunk and
    without pending notes the queue is empty.
    """
    worker = make_worker(settings, HashEmbedder(DIM))
    assert worker._embedding_queue_empty() is True  # empty: neither notes nor chunks
    with session(settings) as conn, transaction(conn):
        # A note with a ready vector (not a job), but a chunk without a vector — a job.
        conn.execute(
            "INSERT INTO notes (id, title, text, namespace, vector_status) "
            "VALUES (1, 'Заметка', 'текст про встречу', 'default', 'ok')"
        )
        conn.execute(
            "INSERT INTO notes_chunks (note_id, idx, text, tokens) "
            "VALUES (1, 0, 'текст про встречу', 3)"
        )
    assert worker._embedding_queue_empty() is False
