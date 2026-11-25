"""The quarantine carrier of the operations without task rows (P-17, AC-40.16/40.9).

Unit test on the host: `summarize`, `title` and the classify sweep have no task
rows of their own, so the quarantine freezes a NOTE-carrying `worker_jobs` row
(slot = kind = operation, note_id — D-4/OQ-2, no DDL). The carrier row: is
created idempotently by `_quarantine_note` (and `_quarantine_job` freezes an
EXISTING row without the `_note_attempt` counter); takes the note OUT of the
loop samples and the `pending` counters; is released by each of the reset
protocols — the operator handle, a start with a changed configuration
fingerprint (`reason = startup`), a note text edit (`reason = edit`) — and a
released carrier row is CLOSED (`status = 'done'`), not left `pending`; the
repeated slot migration does not touch the carriers; the purge closes the
carriers of the trashed notes.
"""

from __future__ import annotations

import json
import logging

import pytest
from fakes import FailingEmbedder, FixedSummarizer

from app.config import Settings, get_settings
from app.services.notes import NoteService
from app.services.validators import Violation
from app.services.worker import (
    SLOT_CONFIG_META_KEY,
    BackgroundWorker,
    _NODES_CLASSIFY_SELECT,
    _note_text_fingerprint,
    migrate_slots,
)
from app.storage.db import init_db, session, transaction


def _settings(tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _worker(settings, summarizer=None) -> BackgroundWorker:
    worker = BackgroundWorker(
        settings, FailingEmbedder(), summarizer=summarizer
    )
    worker._ensure_job_table()
    return worker


def _seed_note(
    settings,
    *,
    title: str | None = "заготовленный заголовок",
    text: str = "текст заметки для носителя",
    summary: str = "",
    summary_status: str = "pending",
    classified_at: str | None = None,
    node_order_at: str | None = None,
    namespace: str = "default",
) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (namespace, title, text, summary, summary_status, "
            "classified_at, node_order_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                namespace,
                title,
                text,
                summary,
                summary_status,
                classified_at,
                node_order_at,
            ),
        )
        return int(cursor.lastrowid or 0)


def _carrier_row(settings, operation: str, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id, slot, kind, note_id, payload, status, attempts, "
            "last_outcome, last_error, attention_at "
            "FROM worker_jobs WHERE slot = ? AND kind = ? AND note_id = ?",
            (operation, operation, note_id),
        ).fetchone()
    return dict(row) if row is not None else {}


def _carrier_id(settings, operation: str, note_id: int) -> int:
    row = _carrier_row(settings, operation, note_id)
    assert row, f"no carrier row for ({operation}, {note_id})"
    return int(row["id"])


def _job_by_id(settings, job_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id, slot, kind, note_id, payload, status, attempts, "
            "last_outcome, last_error, attention_at "
            "FROM worker_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _trash(settings, note_id: int) -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET deleted_at = strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE id = ?",
            (note_id,),
        )


def _attention_events(caplog, event: str) -> list:
    return [
        record for record in caplog.records if getattr(record, "event", None) == event
    ]


# --- the carrier row itself --------------------------------------------------


def test_quarantine_note_freezes_carrier_row(tmp_path, monkeypatch, caplog) -> None:
    """`_quarantine_note`: the frozen row with the fingerprint payload + the event."""
    settings = _settings(tmp_path, monkeypatch, SLOT_MAX_ATTEMPTS="3")
    caplog.set_level(logging.INFO, logger="app")
    worker = _worker(settings)
    note_id = _seed_note(settings, text="текст до правки")
    result = worker._quarantine_note(
        "summarize", note_id, "empty", Violation(kind="empty"), rounds=2
    )
    assert result["attention"] is True
    assert result["attempts"] == 3  # slot_max_attempts, not the pair counter
    row = _carrier_row(settings, "summarize", note_id)
    assert row["slot"] == "summarize" and row["kind"] == "summarize"
    assert row["status"] == "pending"
    assert row["attention_at"] is not None
    assert row["attempts"] == 3
    assert row["last_outcome"] == "empty"
    payload = json.loads(row["payload"])
    assert payload["reason"] == "empty"
    assert payload["rounds"] == 2
    assert payload["note_text_fp"] == _note_text_fingerprint("текст до правки")
    events = _attention_events(caplog, "job_attention")
    assert events and events[-1].slot == "summarize"
    assert events[-1].note_id == note_id


def test_quarantine_note_idempotent(tmp_path, monkeypatch) -> None:
    """A second quarantine of the same note does not multiply the rows."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    note_id = _seed_note(settings)
    worker._quarantine_note("summarize", note_id, "empty")
    worker._quarantine_note("summarize", note_id, "timeout")
    with session(settings) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM worker_jobs WHERE slot = 'summarize' "
            "AND kind = 'summarize' AND note_id = ?",
            (note_id,),
        ).fetchone()[0]
    assert count == 1


def test_quarantine_job_freezes_existing_row(tmp_path, monkeypatch) -> None:
    """`_quarantine_job` (a judge pair): same fields, the payload MERGED, no counter.

    The release behavior of a NON-carrier row is unchanged: the row stays
    `pending` and returns to its queue (the operator handle / the startup reset
    keep working as before).
    """
    settings = _settings(tmp_path, monkeypatch, SLOT_MAX_ATTEMPTS="3")
    worker = _worker(settings)
    note_id = _seed_note(settings)
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id, payload) "
            "VALUES ('judge', 'dedup', ?, ?)",
            (note_id, json.dumps({"older_id": 7, "candidate_id": 3})),
        )
        job_id = int(cursor.lastrowid or 0)
    result = worker._quarantine_job(
        job_id, "bad_marker", Violation(kind="bad_marker", detail="no marker"), rounds=2
    )
    assert result["attention"] is True
    row = _job_by_id(settings, job_id)
    assert row["slot"] == "judge" and row["kind"] == "dedup"  # the row is not moved
    assert row["status"] == "pending"
    assert row["attention_at"] is not None
    assert row["attempts"] == 3
    assert row["last_outcome"] == "bad_marker"
    assert row["last_error"] == "no marker"
    payload = json.loads(row["payload"])
    assert payload["older_id"] == 7 and payload["candidate_id"] == 3  # merged
    assert payload["reason"] == "bad_marker" and payload["rounds"] == 2
    # The non-carrier release: attention cleared, the row stays pending.
    assert worker.release_attention(job_id)["released"] is True
    row = _job_by_id(settings, job_id)
    assert row["attention_at"] is None
    assert row["status"] == "pending"


# --- the samples and the counters -------------------------------------------


def test_frozen_note_out_of_summarize_sample(tmp_path, monkeypatch) -> None:
    """A frozen note is not taken by the batch and is not counted in `pending`."""
    settings = _settings(tmp_path, monkeypatch)
    frozen_id = _seed_note(settings, text="замороженная заметка")
    live_id = _seed_note(settings, text="живая заметка")
    worker = _worker(settings, FixedSummarizer("фикс-суммари."))
    worker._quarantine_note("summarize", frozen_id, "empty", Violation(kind="empty"))
    assert worker.process_summary_pending() == 1  # only the live note
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, summary_status FROM notes WHERE id IN (?, ?)",
            (frozen_id, live_id),
        ).fetchall()
    statuses = {int(row["id"]): row["summary_status"] for row in rows}
    assert statuses[frozen_id] == "pending"  # untouched — it waits for a human
    assert statuses[live_id] == "ok"
    stat = worker._summarize_queue_stat()
    assert stat["pending"] == 0  # the live one was brought to 'ok' by the run


def test_frozen_note_out_of_title_sample(tmp_path, monkeypatch) -> None:
    """A frozen note is not taken by the title loop and is not counted."""
    settings = _settings(tmp_path, monkeypatch)
    frozen_id = _seed_note(settings, title=None, text="замороженная без заголовка")
    live_id = _seed_note(settings, title=None, text="живая без заголовка")
    worker = _worker(settings, FixedSummarizer("Заголовок три слова"))
    worker._quarantine_note("title", frozen_id, "format", Violation(kind="format"))
    assert worker.process_title_pending() == 1  # only the live note
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, title FROM notes WHERE id IN (?, ?)",
            (frozen_id, live_id),
        ).fetchall()
    titles = {int(row["id"]): row["title"] for row in rows}
    assert titles[frozen_id] is None
    assert titles[live_id] is not None
    assert worker._title_queue_stat()["pending"] == 0


def test_frozen_note_out_of_classify_pool(tmp_path, monkeypatch) -> None:
    """A frozen note is out of `_NODES_CLASSIFY_SELECT` and the `nodes` counter."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(
        settings,
        summary="готовое саммари для классификатора",
        summary_status="ok",
    )
    worker = _worker(settings)
    worker._quarantine_note("classify", note_id, "label", Violation(kind="label"))
    with session(settings) as conn:
        rows = conn.execute(_NODES_CLASSIFY_SELECT, (10,)).fetchall()
    assert rows == []
    assert worker._nodes_queue_stat()["pending"] == 0


def test_summary_queue_empty_ignores_carriers(tmp_path, monkeypatch) -> None:
    """Only frozen notes → the queue is EMPTY for the loop (no busy-loop)."""
    settings = _settings(tmp_path, monkeypatch)
    summarize_id = _seed_note(settings)  # summary_status='pending'
    title_id = _seed_note(settings, title=None)
    worker = _worker(settings)
    worker._quarantine_note("summarize", summarize_id, "empty")
    worker._quarantine_note("title", title_id, "format")
    assert worker._summary_queue_empty() is True
    assert worker._summary_queue_stat()["pending"] == 0


# --- the release protocols ---------------------------------------------------


def test_startup_releases_carrier_on_fingerprint_change(
    tmp_path, monkeypatch, caplog
) -> None:
    """Changed config fingerprint at startup → `reason = startup`, the row CLOSED."""
    settings = _settings(tmp_path, monkeypatch)
    caplog.set_level(logging.INFO, logger="app")
    worker = _worker(settings)
    note_id = _seed_note(settings)
    worker._quarantine_note("summarize", note_id, "empty")
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (SLOT_CONFIG_META_KEY, "old-fingerprint"),
        )
    assert worker._startup_attention_reset() == 1
    row = _carrier_row(settings, "summarize", note_id)
    assert row["attention_at"] is None
    assert row["status"] == "done"  # the released carrier is closed, not pending
    events = _attention_events(caplog, "job_attention_released")
    assert any(
        getattr(record, "reason", None) == "startup"
        and getattr(record, "note_id", None) == note_id
        for record in events
    )


def test_operator_release_closes_carrier(tmp_path, monkeypatch) -> None:
    """The operator handle releases the carrier — the row closes (`done`)."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    note_id = _seed_note(settings)
    worker._quarantine_note("summarize", note_id, "empty")
    job_id = _carrier_id(settings, "summarize", note_id)
    assert worker.release_attention(job_id)["released"] is True
    row = _carrier_row(settings, "summarize", note_id)
    assert row["status"] == "done"
    assert row["attention_at"] is None


def test_text_edit_releases_carrier_at_process_start(
    tmp_path, monkeypatch, caplog
) -> None:
    """A text edit → the step at the beginning releases the carrier (`reason = edit`)."""
    settings = _settings(tmp_path, monkeypatch)
    caplog.set_level(logging.INFO, logger="app")
    worker = _worker(settings, FixedSummarizer("фикс-суммари."))
    note_id = _seed_note(settings, text="старый текст заметки")
    worker._quarantine_note("summarize", note_id, "empty", Violation(kind="empty"))
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET text = 'новый текст заметки' WHERE id = ?", (note_id,))
    assert worker.process_summary_pending() == 1  # the released note re-enters at once
    row = _carrier_row(settings, "summarize", note_id)
    assert row["status"] == "done"
    assert row["attention_at"] is None
    events = _attention_events(caplog, "job_attention_released")
    assert any(getattr(record, "reason", None) == "edit" for record in events)
    with session(settings) as conn:
        status = conn.execute(
            "SELECT summary_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()["summary_status"]
    assert status == "ok"


def test_unchanged_text_keeps_carrier(tmp_path, monkeypatch) -> None:
    """No edit → the step releases nothing; the frozen note stays out of the batch."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, FixedSummarizer("фикс-суммари."))
    note_id = _seed_note(settings, text="неизменный текст")
    worker._quarantine_note("summarize", note_id, "empty", Violation(kind="empty"))
    assert worker.process_summary_pending() == 0
    row = _carrier_row(settings, "summarize", note_id)
    assert row["status"] == "pending"
    assert row["attention_at"] is not None


# --- the neighbours: migration and hygiene -----------------------------------


def test_slot_migration_leaves_carriers_alone(tmp_path, monkeypatch) -> None:
    """The repeated forward migration neither moves nor freezes the carriers."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    ids = {
        operation: _seed_note(settings, text=f"заметка {operation}")
        for operation in ("summarize", "title", "classify")
    }
    for operation, note_id in ids.items():
        worker._quarantine_note(operation, note_id, "empty")
    for _ in range(2):  # the first run and a REPEATED one — the same result
        result = migrate_slots(settings)
        assert result["migrated"] == 0
        assert result["attention"] == 0
        assert result["unknown"] == 0
    for operation, note_id in ids.items():
        row = _carrier_row(settings, operation, note_id)
        assert row["slot"] == operation and row["kind"] == operation
        assert row["status"] == "pending"
        assert row["attention_at"] is not None  # frozen exactly as the carrier made it


def test_purge_closes_trashed_carrier(tmp_path, monkeypatch) -> None:
    """A note gone to the trash → its carrier row closed; the live one untouched."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    trashed_id = _seed_note(settings, text="заметка в корзину")
    live_id = _seed_note(settings, text="живая заметка")
    worker._quarantine_note("summarize", trashed_id, "empty")
    worker._quarantine_note("title", live_id, "format")
    _trash(settings, trashed_id)
    worker._purge_done_jobs()
    closed = _carrier_row(settings, "summarize", trashed_id)
    assert closed["status"] == "done"
    assert closed["attention_at"] is None
    alive = _carrier_row(settings, "title", live_id)
    assert alive["status"] == "pending"
    assert alive["attention_at"] is not None


def test_purge_hygiene_keeps_task_rows(tmp_path, monkeypatch) -> None:
    """The trash closure is the CARRIERS' hygiene: a judge row of a trashed note
    keeps the existing behavior (the pair-review protocol owns it)."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    note_id = _seed_note(settings)
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id) "
            "VALUES ('judge', 'dedup', ?)",
            (note_id,),
        )
    _trash(settings, note_id)
    worker._purge_done_jobs()
    with session(settings) as conn:
        row = conn.execute(
            "SELECT status FROM worker_jobs WHERE slot = 'judge' AND kind = 'dedup'"
        ).fetchone()
    assert row["status"] == "pending"


def test_note_service_roundtrip(tmp_path, monkeypatch) -> None:
    """Sanity: the seeded notes are visible to the worker's queue counters."""
    settings = _settings(tmp_path, monkeypatch)
    notes = NoteService(settings, FailingEmbedder())
    notes.save("обычная заметка")
    worker = _worker(settings)
    assert worker._summarize_queue_stat()["pending"] == 1
