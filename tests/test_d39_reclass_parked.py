"""D-39: the `reclass` task of a note under a frozen summarize carrier is parked.

T-35 (layer B, D-1): a note whose summary was quarantined (`rounds_exhausted`)
kept its `reclass` task pending forever — the task was never taken (the note
has no ready summary) and never parked: it occupied the `classify` queue's
`pending`, the queue never drained and the GPU idled for 85 minutes.

The fix: the parked task does not occupy the `pending` counter and the loop
does not take it; the frozen carrier is ALREADY the attention unit (LSBN-D-36)
— the parking adds no second one; the release of the carrier (the operator's
retry or the edit of the note) un-parks the task and the reclass runs.

The note is seeded by SQL, the classifier is a fake.
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from fakes import FixedClassifier, FixedSummarizer, HashEmbedder

from app.config import Settings, get_settings
from app.services.classifier import Classification
from app.services.jobs import build_job_specs
from app.services.namespaces import NamespaceService
from app.services.validators import Violation
from app.services.worker import NODES_JOB, BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _worker(settings: Settings, classifier) -> BackgroundWorker:
    return BackgroundWorker(
        settings,
        HashEmbedder(DIM),
        FixedSummarizer("Фикс-суммари."),
        classifier=classifier,
    )


def _nodes_spec(worker: BackgroundWorker, settings: Settings):
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    return specs[NODES_JOB]


def _run_nodes(worker: BackgroundWorker, settings: Settings) -> int:
    return asyncio.run(_nodes_spec(worker, settings).process())


def _seed_note(settings: Settings, note_id: int = 1) -> int:
    """A note in `work` without a ready summary (the reclass waits for it)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes (id, title, text, namespace, summary, "
            "summary_status, updated_at) VALUES (?, ?, ?, ?, '', 'pending', "
            "strftime('%Y-%m-%dT%H:%M:%SZ','now'))",
            (note_id, f"Заметка {note_id}", "текст объединённой заметки", "work"),
        )
    return note_id


def _carrier_id(settings: Settings, note_id: int) -> int:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id FROM worker_jobs WHERE slot = 'summarize' "
            "AND kind = 'summarize' AND note_id = ?",
            (note_id,),
        ).fetchone()
    return int(row["id"])


def _job_status(settings: Settings, note_id: int) -> list[str]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT status FROM worker_jobs WHERE kind = 'reclass' "
            "AND note_id = ? ORDER BY id",
            (note_id,),
        ).fetchall()
    return [str(row["status"]) for row in rows]


def _note_row(settings: Settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status, classified_at, namespace "
            "FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _parked(settings: Settings, note_id: int = 1):
    """A note under a frozen summarize carrier with a pending reclass task."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = _worker(settings, classifier)
    worker._ensure_job_table()
    note_id = _seed_note(settings, note_id)
    # The summary was quarantined: the note waits for a human.
    worker._quarantine_note(
        "summarize", note_id, "rounds_exhausted", Violation(kind="too_long")
    )
    # The reclass task of the merged note (as the merge places it).
    worker._ensure_job(NODES_JOB, "reclass", note_id)
    return worker, classifier, note_id


def test_the_parked_task_does_not_occupy_the_pending(settings: Settings) -> None:
    """D-39: the queue drains — the parked task is not the `pending` work."""
    worker, _classifier, note_id = _parked(settings)

    queues = worker.queues_health()
    assert queues["classify"]["pending"] == 0  # the task is parked
    assert queues["nodes"]["pending"] == 0
    # The task is not lost: the row is still there, pending.
    assert _job_status(settings, note_id) == ["pending"]


def test_the_parked_task_adds_no_second_attention(settings: Settings) -> None:
    """D-39 + D-36: the frozen carrier is the attention unit — the parking
    adds no second one."""
    worker, _classifier, note_id = _parked(settings)

    queues = worker.queues_health()
    assert queues["summarize"]["attention"] == 1  # the carrier of the note
    assert queues["classify"]["attention"] == 0  # the parked task is not one
    assert len(worker.attention_jobs()) == 1


def test_the_parked_task_is_not_taken_by_the_loop(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """D-39: the loop has no work on the parked task — no call, no progress."""
    worker, classifier, note_id = _parked(settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run_nodes(worker, settings) == 0
    assert classifier.calls == []  # the classifier was not called
    # The task was not even TOUCHED: no "summary_pending" decision.
    assert [
        record
        for record in caplog.records
        if getattr(record, "reason", None) == "summary_pending"
    ] == []
    assert _job_status(settings, note_id) == ["pending"]  # the task waits


def test_after_the_release_the_reclass_task_runs(settings: Settings) -> None:
    """D-39: the release of the carrier un-parks the task — the summary is
    taken again and the reclass runs."""
    worker, classifier, note_id = _parked(settings)
    carrier_id = _carrier_id(settings, note_id)

    released = worker.release_attention(carrier_id)
    assert released["released"] is True
    # The released note is the work of the summarize loop again.
    assert worker.queues_health()["summarize"]["pending"] == 1
    # The release WAKES the summarize loop (the operator's handle has no
    # other notification — without it the note waits for the back-off).
    assert worker._summary_event.is_set()

    # The summarize loop takes the note; the ready summary wakes the nodes loop.
    assert worker.process_summary_pending() == 1
    assert _note_row(settings, note_id)["summary_status"] == "ok"

    # The nodes loop takes the reclass task now.
    assert _run_nodes(worker, settings) == 1
    assert classifier.calls  # the classifier was called
    assert _job_status(settings, note_id) == ["done"]  # the task left the queue
    assert _note_row(settings, note_id)["classified_at"] is not None
