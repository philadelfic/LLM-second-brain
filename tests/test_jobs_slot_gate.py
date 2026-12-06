"""The slot gate for the external jobs and the areas (3.4.1, LSBN-T-29; arch §6.2/§6.7).

Before 3.4.1 migration/warnings declared the slot `summary`, but on a break
they kept calling the dead slot (they had no gate), and the areas encoded
with the embedding slot, without declaring it. Now the gate is in the harness: `JobSpec.gate`
(for `run_loop`, with a trial knock) and `JobSpec.is_gated` (for the snapshots
of the queues — only memory/SQL, it never calls the models). A unit without network:
the job service is replaced by a fake with a counter of the calls, the break is opened
manually.

links and terms_normalize intentionally have no gate: the slot None — the links calculation
does not call the models (the cosine over the ready vector + FTS), the normalization of the terms
works without an LLM (§13.10) — a break does not threaten them.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import ClassVar

import pytest
from fakes import FixedClassifier, FixedSummarizer, HashEmbedder

from app.config import get_settings
from app.services import jobs, migration
from app.services import warnings as warnings_module
from app.services.jobs import BackoffState, run_loop
from app.services.llm_client import CHECK_AUTH_FAILED
from app.services.migration import build_migration_job
from app.services.slot_outcome import SlotOutcome
from app.services.warnings import build_warnings_job
from app.services.worker import (
    BackgroundWorker,
    build_areas_job,
    build_summarize_job,
)
from app.storage.db import init_db, session, transaction


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _freeze(monkeypatch, start: float = 1000.0) -> dict:
    """Freeze the clock of the break module (deterministic pauses)."""
    clock = {"t": start}
    monkeypatch.setattr("app.services.slot_breaker.time.time", lambda: clock["t"])
    return clock


def patch_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant `asyncio.sleep` with a record of the requested pauses (the test_jobs pattern)."""
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def spy(delay: float, *args: object, **kwargs: object) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy)
    return delays


def _open_break(worker: BackgroundWorker, operation: str) -> None:
    """Open the break of the operation manually (auth — an immediate break, arch §13.2).

    LSBN-S-21 (3.10.0): the break of the operation — by the name of the OPERATION (the breaker key),
    and not by the name of the slot group.
    """
    worker._breakers[operation].note_failure(SlotOutcome.AUTH)


# --- (a) the summary break stops migration and warnings ---------------------


class _CountingSplitService:
    """A fake `MigrationService` with a counter of the runs (the substitution of the builder class)."""

    instances: ClassVar[list[_CountingSplitService]] = []

    def __init__(self, settings, *, summarizer, notes, warnings=None, judge=None) -> None:
        self.process_calls = 0
        type(self).instances.append(self)

    def process_batch(self, limit: int | None = None) -> int:
        self.process_calls += 1
        return 0

    def queue_empty(self) -> bool:
        return False

    def queue_stat(self) -> dict:
        return {"pending": 3, "oldest_pending_sec": 5}


class _CountingWarningsService:
    """A fake `WarningsService` with a counter of the runs (the substitution of the builder class)."""

    instances: ClassVar[list[_CountingWarningsService]] = []

    def __init__(self, settings, classifier=None, namespaces=None) -> None:
        self.process_calls = 0
        type(self).instances.append(self)

    def run(self, batch: int | None = None) -> int:
        self.process_calls += 1
        return 0

    def queue_empty(self) -> bool:
        return False

    def queue_stat(self) -> dict:
        return {"pending": 2, "oldest_pending_sec": 8}


def test_summary_break_stops_migration(settings, monkeypatch, caplog) -> None:
    """A summary break: the migration job does not take a batch, the queue waits for the slot.

    The run of the service is not called at all (`process_batch` — the counter is at zero),
    the gate-0 — not a progress of the loop (no39-05): one `queue_waiting` (the snapshot through
    `is_gated`: pending=0, waiting>0) and a sleep by the back-off. The job queue in
    `/health.queues` (`queues_health`) moves pending → waiting, as of
    the other slot jobs.
    """
    monkeypatch.setattr(migration, "MigrationService", _CountingSplitService)
    worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("Ф."))
    spec = build_migration_job(worker, settings)
    service = _CountingSplitService.instances[-1]
    _open_break(worker, "split")
    assert spec.gate is not None and spec.gate() is False

    delays = patch_sleep(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(
            run_loop(
                spec, lambda: len(delays) >= 1, BackoffState(spec.interval_sec)
            )
        )
    assert service.process_calls == 0  # the service does not call the dead slot
    assert delays == [float(spec.interval_sec)]  # 0 — a sleep by the back-off, not a storm

    stat = worker.queues_health()["migration"]
    assert stat == {
        "pending": 0, "oldest_pending_sec": 5, "waiting": 3, "attention": 0,
    }
    waited = [
        record for record in caplog.records
        if getattr(record, "event", None) == "queue_waiting"
        and getattr(record, "job", None) == "migration"
    ]
    assert len(waited) == 1
    assert waited[0].pending == 0
    assert waited[0].waiting == 3  # the event sees "the work waits for the slot"


def test_summary_break_stops_warnings(settings, monkeypatch) -> None:
    """A summary break: the warnings job does not take a batch, the queue waits for the slot."""
    monkeypatch.setattr(warnings_module, "WarningsService", _CountingWarningsService)
    worker = BackgroundWorker(
        settings, HashEmbedder(8), FixedSummarizer("Ф."),
        classifier=FixedClassifier(),
    )
    spec = build_warnings_job(worker, settings)
    service = _CountingWarningsService.instances[-1]
    _open_break(worker, "classify")
    assert spec.gate is not None and spec.gate() is False

    delays = patch_sleep(monkeypatch)
    asyncio.run(
        run_loop(spec, lambda: len(delays) >= 1, BackoffState(spec.interval_sec))
    )
    assert service.process_calls == 0
    assert delays == [float(spec.interval_sec)]
    assert worker.queues_health()["warnings"] == {
        "pending": 0, "oldest_pending_sec": 8, "waiting": 2, "attention": 0,
    }


# --- (b) the embedding break stops the areas ---------------------------------


@pytest.mark.asyncio
async def test_embedding_break_stops_areas(settings, monkeypatch, caplog) -> None:
    """An embedding break: the areas job does not take a batch, the work accumulates in waiting.

    The areas encode with the embedding slot (№39, arch §6.9) — now the slot is declared
    (`JobSpec.slot`), the gates hold the batch, and `/health.queues` shows
    the waiting for the slot (before the job was not gated at all).
    """
    worker = BackgroundWorker(settings, HashEmbedder(8))
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO assistant_logs (action, reason) VALUES ('deploy', 'why')"
        )
    calls: list[int] = []

    async def counting_process() -> int:
        calls.append(1)
        return 0

    monkeypatch.setattr(worker, "_process_areas", counting_process)
    spec = build_areas_job(worker, settings)  # it captures the substituted run
    assert spec.slot == "embed"  # LSBN-S-21: the breaker key — the operation
    worker._breakers["embed"].note_failure(SlotOutcome.AUTH)
    assert spec.gate is not None and spec.gate() is False
    # The harness wrapper (exactly the one in both `run_loop` calls):
    assert await jobs._gated_process(spec) == 0
    assert calls == []

    with (
        caplog.at_level(logging.INFO, logger="app"),
        contextlib.suppress(asyncio.TimeoutError),
    ):
        # A real loop run of 0.2 s: the gates hold all the time.
        await asyncio.wait_for(
            run_loop(spec, lambda: False, BackoffState(spec.interval_sec)),
            timeout=0.2,
        )
    assert calls == []  # the batch was not taken, the encoder was not called

    raw_pending = worker._areas_queue_stat()["pending"]
    assert raw_pending >= 1  # the accumulation is in place
    stat = worker.queues_health()["areas"]
    assert stat["pending"] == 0
    assert stat["waiting"] == raw_pending  # the work waits for the embedding slot
    waited = [
        record for record in caplog.records
        if getattr(record, "event", None) == "queue_waiting"
        and getattr(record, "job", None) == "areas"
    ]
    assert waited and waited[0].pending == 0 and waited[0].waiting == raw_pending


# --- (c) a snapshot of the queue without side effects ---------------------------------


class _ProbeSummarizer:
    """A fake summarizer with a probe counter: `summarize` must not be called."""

    def __init__(self) -> None:
        self.probe_calls = 0

    def probe(self) -> str:
        self.probe_calls += 1
        return CHECK_AUTH_FAILED

    def summarize(self, text: str, *, note_id=None) -> None:
        raise AssertionError("снимок очереди не зовёт модель")

    def close(self) -> None:  # the compatibility with the SummaryService interface
        return None


def test_is_gated_has_no_side_effects(settings, monkeypatch) -> None:
    """`is_gated` — only memory: the probe is not called and the pause is not shifted.

    The contract of `/health.queues`: the observability does not burn the calls. Even with
    an EXPIRED pause (the knock "it is time") the snapshot answers "not blocked", without making
    a trial knock and without shifting the pause; the knock is the concern of `gate` (the path
    `run_loop`): it calls the probe and shifts the pause on auth_failed.
    """
    clock = _freeze(monkeypatch)
    summarizer = _ProbeSummarizer()
    worker = BackgroundWorker(settings, HashEmbedder(8), summarizer)
    spec = build_summarize_job(worker, settings)
    _open_break(worker, "summarize")

    assert spec.is_gated is not None and spec.is_gated() is True
    assert summarizer.probe_calls == 0  # the snapshot is silent

    clock["t"] += settings.slot_pause_sec + 1  # the pause has expired — the knock "it is time"
    assert spec.is_gated() is False
    assert summarizer.probe_calls == 0  # the probe was NOT called
    assert worker._breakers["summarize"].probe_due() is True  # the pause is not shifted

    assert spec.gate() is False  # the run_loop path: one knock
    assert summarizer.probe_calls == 1
    assert worker._breakers["summarize"].is_paused() is True  # auth shifted it
    assert spec.is_gated() is True
