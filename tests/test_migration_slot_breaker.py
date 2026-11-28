"""Slicing-slot breaker (3.4.1, LSBN-T-27).

During the job rollout the migration takes a batch of `MIGRATION_BATCH` notes,
processes it and yields the generation slot for `MIGRATION_PAUSE_SEC` (a pause
AFTER the run, `pause_after_run` in the job harness), then takes the next one.
The queue is single-threaded. The numbers are its OWN: the batch is not taken
from `embedding_batch_size` (chunks of /api/embed vectorization),
the interval is not taken from `pending_retry_sec` (pre-processing retry); the behaviour
of vectorization and pre-processing has not changed — their tests are green in the suite,
here the decoupling is fixed.

Fakes (FixedSummarizer), no network; the scenario is the descent 20000 → 1500 as in
test_migration_split.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import pytest

from app.config import Settings, get_settings
from app.services import jobs
from app.services.migration import MIGRATION_JOB, build_migration_job
from app.services.notes import NoteService
from app.services.operations import breaker_key
from app.services.slot_outcome import SlotOutcome
from app.storage.db import init_db, session, transaction
from app.storage.migration import (
    MIGRATION_NOTES_TABLE,
    run_startup_migration,
    startup_plan,
)
from fakes import FixedSummarizer

_LONG = "длинная заметка про окно раскатки нарезки " * 150  # ~5100 chars


def _seed_legacy(settings: Settings, waiting: int) -> None:
    """Legacy base (CHECK 20000): 1 short + `waiting` long notes in the waiting status."""
    init_db(settings, note_chars=20000)
    with session(settings) as conn, transaction(conn):
        conn.execute("INSERT INTO notes(id, text) VALUES (1, 'короткая заметка')")
        for old_id in range(2, 2 + waiting):
            conn.execute(
                "INSERT INTO notes(id, text) VALUES (?, ?)", (old_id, _LONG)
            )


def _migrate_down(monkeypatch: pytest.MonkeyPatch, waiting: int) -> None:
    """Full descent 20000 → 1500: the active base + `waiting` notes in the waiting status."""
    settings = get_settings()
    _seed_legacy(settings, waiting)
    monkeypatch.setenv("MAX_NOTE_CHARS", "1500")
    get_settings.cache_clear()
    run_startup_migration(get_settings(), startup_plan(get_settings()))


class _FakeWorker:
    """Duck for build_migration_job: summarizer, notes, no warnings.

    Release 3.9.0 (LSBN-S-11): the builder asks the worker for the breaker key
    of the `split` operation and for the sink of the splitting's failure (the
    same contract as the `warnings` job — the S-9 precedent). The duck records
    the reported failures instead of writing them into a breaker (it has none).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._summarizer = FixedSummarizer()
        self._notes = NoteService(settings)
        self._warnings = None
        self._judge = None
        self.reported: list[tuple[str, SlotOutcome]] = []

    def _operation_slot(self, operation: str) -> str:
        """The breaker key of an operation (operation registry — precedent S-9)."""
        return breaker_key(operation, self._settings)

    def _note_split_failure(self, job: str, outcome: SlotOutcome) -> None:
        """Split failure → the breaker of the `split` operation (in the duck — into the list)."""
        self.reported.append((job, outcome))


def _waiting_ids() -> list[int]:
    with session(get_settings()) as conn:
        return [
            int(r["old_id"])
            for r in conn.execute(
                f"SELECT old_id FROM {MIGRATION_NOTES_TABLE} "
                "WHERE status IN ('ожидает', 'карантин') ORDER BY old_id"
            )
        ]


# --- the breaker batch ------------------------------------------------------


class TestBatch:
    def test_job_takes_exactly_migration_batch(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The job run takes exactly MIGRATION_BATCH waiting notes (not all at once):
        6 waiting, batch 4 → runs 4 → 2 → 0 (the queue is drained)."""
        monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
        monkeypatch.setenv("EMBEDDING_DIM", "8")
        monkeypatch.setenv("MIGRATION_BATCH", "4")
        get_settings.cache_clear()
        _migrate_down(monkeypatch, waiting=6)
        assert len(_waiting_ids()) == 6
        settings = get_settings()
        spec = build_migration_job(_FakeWorker(settings), settings)
        assert spec is not None and spec.batch == 4

        async def scenario() -> list[int]:
            return [await spec.process(), await spec.process(), await spec.process()]

        runs = asyncio.run(scenario())
        assert runs == [4, 2, 0]  # exactly batch, remainder, empty (drained)
        assert _waiting_ids() == []

    def test_foreign_batch_settings_do_not_leak(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """embedding_batch_size/pending_retry_sec no longer define the batch and the
        slicing interval (LSBN-T-27): with foreign numbers 32/7 the batch is 2, the pause 45."""
        monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
        monkeypatch.setenv("EMBEDDING_DIM", "8")
        monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "32")
        monkeypatch.setenv("PENDING_RETRY_SEC", "7")
        monkeypatch.setenv("MIGRATION_BATCH", "2")
        monkeypatch.setenv("MIGRATION_PAUSE_SEC", "45")
        get_settings.cache_clear()
        _migrate_down(monkeypatch, waiting=5)
        settings = get_settings()
        assert settings.embedding_batch_size == 32  # the foreign number in place
        assert settings.pending_retry_sec == 7
        spec = build_migration_job(_FakeWorker(settings), settings)
        assert spec is not None
        assert spec.batch == 2  # NOT embedding_batch_size
        assert spec.interval_sec == 45  # NOT pending_retry_sec

        async def scenario() -> list[int]:
            return [await spec.process(), await spec.process()]

        assert asyncio.run(scenario()) == [2, 2]  # the batch is MIGRATION_BATCH


# --- the pause AFTER the run in the job harness --------------------------------------


def _spec(
    processed_results: list[int],
    *,
    pause_after_run: bool,
    queue_empty_results: list[bool] | None = None,
    on_run: Callable[[int], None] | None = None,
) -> jobs.JobSpec:
    """JobSpec with programmed runs (and a queue, if one is given)."""
    queue = list(processed_results)
    empty = list(queue_empty_results or [])

    async def process() -> int:
        result = queue.pop(0) if queue else 0
        if on_run is not None:
            on_run(result)
        return result

    async def queue_empty() -> bool:
        return empty.pop(0) if empty else True

    return jobs.JobSpec(
        name="migration",
        queue=MIGRATION_JOB,
        interval_sec=42,
        batch=3,
        enabled=True,
        process=process,
        queue_empty=queue_empty,
        wait_event=None,
        idle_hook=None,
        queue_stat=None,
        slot="summary",
        pause_after_run=pause_after_run,
    )


def _run_loop_timeline(
    processed_results: list[int],
    *,
    pause_after_run: bool,
    queue_empty_results: list[bool] | None = None,
    stop_after: int,
) -> list[tuple[str, float | int]]:
    """A loop with a fake sleep; the event timeline ("run", n) and ("sleep", delay)."""
    timeline: list[tuple[str, float | int]] = []

    def on_run(result: int) -> None:
        timeline.append(("run", result))

    spec = _spec(
        processed_results,
        pause_after_run=pause_after_run,
        queue_empty_results=queue_empty_results,
        on_run=on_run,
    )
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float, *args, **kwargs) -> None:
        timeline.append(("sleep", delay))
        await real_sleep(0)

    async def scenario() -> None:
        state = jobs.BackoffState(spec.interval_sec)
        iterations = {"n": 0}

        def stopping() -> bool:
            iterations["n"] += 1
            return iterations["n"] > stop_after

        jobs.asyncio.sleep = fake_sleep
        try:
            await jobs.run_loop(spec, stopping, state)
        finally:
            jobs.asyncio.sleep = real_sleep

    asyncio.run(scenario())
    return timeline


class TestPauseAfterRun:
    def test_productive_runs_paused_by_interval(self) -> None:
        """After EVERY productive run — a pause of interval_sec, while
        the queue is not empty (LSBN-T-27): the slot is yielded before the next batch.
        The pause is not a "period from the start": the sleep goes BETWEEN the runs."""
        timeline = _run_loop_timeline(
            [1, 1, 0],
            pause_after_run=True,
            queue_empty_results=[False, False],
            stop_after=3,
        )
        assert timeline == [
            ("run", 1),
            ("sleep", 42.0),  # the pause AFTER the run (slot breaker)
            ("run", 1),
            ("sleep", 42.0),  # another pause — the queue is not empty yet
            ("run", 0),
            ("sleep", 42.0),  # an empty run — the usual loop wait
        ]

    def test_drained_queue_skips_pause(self) -> None:
        """The queue drained after the run — no pause: the loop immediately does
        an idle run (the done phase does not wait for the breaker pause)."""
        timeline = _run_loop_timeline(
            [1, 0],
            pause_after_run=True,
            queue_empty_results=[True],
            stop_after=2,
        )
        assert timeline == [
            ("run", 1),
            # no pause after the productive run — the queue is empty
            ("run", 0),
            ("sleep", 42.0),  # an empty run — the usual loop wait
        ]

    def test_default_flag_keeps_immediate_drain(self) -> None:
        """Without the flag (other jobs: vectorization, pre-processing, links)
        the behaviour is the old one — the productive runs go one after another without a pause."""
        timeline = _run_loop_timeline(
            [2, 2, 0], pause_after_run=False, stop_after=3
        )
        assert timeline == [
            ("run", 2),
            ("run", 2),  # draining without a pause — as before 3.4.1
            ("run", 0),
            ("sleep", 42.0),
        ]
