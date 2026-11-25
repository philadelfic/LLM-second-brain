"""The tests of the cleanup job of the expired notes (lsb-0004-02, stage 4).

A background thread every 5 minutes: SELECT note_id FROM note_expirations
WHERE expires_at <= now(); for each id — a full physical deletion
(notes + notes_chunks + notes_chunks_vec + notes_vec + notes_fts) +
the deletion of the row from note_expirations. It is idempotent and safe: if the note
is already deleted (by the operator) — just skip it, do not fail.

We check process_expired_notes() (the synchronous core of the loop) — as the other
units of the worker (test_worker.py tests process_* directly).
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services.jobs import run_loop
from app.services.notes import NoteService
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.worker import (
    EXPIRATION_CLEANUP_INTERVAL_SEC,
    BackgroundWorker,
    build_expiration_job,
)
from app.storage import chunks, vectors
from app.storage.db import delete_note_physical, init_db, session, transaction

# ISO-8601 UTC, as in the DB (strftime('%Y-%m-%dT%H:%M:%SZ','now')).
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def make_worker(settings) -> BackgroundWorker:
    return BackgroundWorker(settings, HashEmbedder(settings.embedding_dim))


def _insert_note_with_ttl(settings, text: str, expires_at: str) -> int:
    """Create a note with the chunks/vector and a row in note_expirations.

    Returns note_id. expires_at is an absolute ISO-8601 UTC (the past for
    an expired one, the future for a non-expired one).
    """
    note_id = NoteService(settings, HashEmbedder(settings.embedding_dim)).save(
        text
    )["id"]
    with session(settings) as conn, transaction(conn):
        # The chunks + their vectors (as the worker would do after a save).
        chunk_ids = chunks.replace_note_chunks(
            conn, note_id, [(text, len(text))]
        )
        for cid in chunk_ids:
            chunks.upsert_vector(conn, cid, [0.1] * settings.embedding_dim)
        # The full vector of the note.
        vectors.upsert(conn, note_id, [0.2] * settings.embedding_dim, "default")
        # The row in the deletion queue.
        conn.execute(
            "INSERT INTO note_expirations (note_id, expires_at) VALUES (?, ?)",
            (note_id, expires_at),
        )
    return note_id


def _insert_plain_note(settings, text: str, namespace: str | None = None) -> int:
    """An ordinary note without a TTL (for the links of the neighbours); returns note_id."""
    return NoteService(settings, HashEmbedder(settings.embedding_dim)).save(
        text, namespace=namespace
    )["id"]


def _counts(settings, note_id: int) -> dict[str, int]:
    """The number of the rows per note in all the tables (0 = physically deleted)."""
    with session(settings) as conn:
        return {
            "notes": conn.execute(
                "SELECT COUNT(*) FROM notes WHERE id = ?", (note_id,)
            ).fetchone()[0],
            "chunks": conn.execute(
                "SELECT COUNT(*) FROM notes_chunks WHERE note_id = ?",
                (note_id,),
            ).fetchone()[0],
            "chunks_vec": conn.execute(
                "SELECT COUNT(*) FROM notes_chunks_vec WHERE chunk_id IN "
                "(SELECT id FROM notes_chunks WHERE note_id = ?)",
                (note_id,),
            ).fetchone()[0],
            "vec": conn.execute(
                "SELECT COUNT(*) FROM notes_vec WHERE note_id = ?",
                (note_id,),
            ).fetchone()[0],
            "fts": conn.execute(
                "SELECT COUNT(*) FROM notes_fts WHERE rowid = ?", (note_id,)
            ).fetchone()[0],
            "expirations": conn.execute(
                "SELECT COUNT(*) FROM note_expirations WHERE note_id = ?",
                (note_id,),
            ).fetchone()[0],
        }


class TestExpirationCleanup:
    def test_expired_note_fully_deleted(self, settings) -> None:
        """An expired note is deleted from ALL the tables + note_expirations."""
        note_id = _insert_note_with_ttl(settings, "просроченная заметка", "2000-01-01T00:00:00Z")
        # Sanity: the note and all the indexes exist before the cleanup.
        assert _counts(settings, note_id) == {
            "notes": 1, "chunks": 1, "chunks_vec": 1, "vec": 1, "fts": 1,
            "expirations": 1,
        }
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 1
        assert _counts(settings, note_id) == {
            "notes": 0, "chunks": 0, "chunks_vec": 0, "vec": 0, "fts": 0,
            "expirations": 0,
        }

    def test_non_expired_note_remains(self, settings) -> None:
        """A non-expired note (expires_at in the future) stays untouched."""
        note_id = _insert_note_with_ttl(settings, "живая заметка", "2999-01-01T00:00:00Z")
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 0
        assert _counts(settings, note_id) == {
            "notes": 1, "chunks": 1, "chunks_vec": 1, "vec": 1, "fts": 1,
            "expirations": 1,
        }

    def test_expired_and_live_mixed(self, settings) -> None:
        """A mix: only the expired one is deleted, the alive one stays."""
        expired = _insert_note_with_ttl(settings, "просроченная", "2000-01-01T00:00:00Z")
        live = _insert_note_with_ttl(settings, "живая", "2999-01-01T00:00:00Z")
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 1
        assert _counts(settings, expired)["notes"] == 0
        assert _counts(settings, live)["notes"] == 1
        assert _counts(settings, live)["expirations"] == 1

    def test_expiration_row_deleted_even_if_note_gone(self, settings) -> None:
        """The idempotence: the note is already deleted (by the operator) — we do not fail,
        the row from note_expirations is still removed."""
        note_id = _insert_note_with_ttl(settings, "удалённая оператором", "2000-01-01T00:00:00Z")
        # The operator physically deleted the note, but the row in the queue remained.
        with session(settings) as conn, transaction(conn):
            conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 1  # the row is removed
        assert _counts(settings, note_id)["expirations"] == 0

    def test_idempotent_second_run(self, settings) -> None:
        """A repeated run after the cleanup — it does not fail, it deletes nothing."""
        note_id = _insert_note_with_ttl(settings, "просроченная", "2000-01-01T00:00:00Z")
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 1
        assert worker.process_expired_notes() == 0  # the queue is empty
        assert _counts(settings, note_id)["notes"] == 0

    def test_empty_queue_returns_zero(self, settings) -> None:
        """An empty queue — 0, without errors."""
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 0

    def test_physical_delete_drops_links(self, settings) -> None:
        """no46-03: a physical deletion cleans the `links` of the note from BOTH sides
        (note_a and note_b) in the same transaction, without touching the links of the neighbours."""
        expired = _insert_note_with_ttl(
            settings, "просроченная заметка со связями", "2000-01-01T00:00:00Z"
        )
        left = _insert_plain_note(settings, "сосед слева от удаляемой")
        right = _insert_plain_note(settings, "сосед справа от удаляемой")
        with session(settings) as conn, transaction(conn):
            # Deleted from both sides of the pair: one row as note_a, the other as note_b.
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) VALUES (?,?,?,?)",
                (expired, left, "cosine", 0.9),
            )
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) VALUES (?,?,?,?)",
                (right, expired, "mention", None),
            )
            # The link of the neighbours between themselves — a physical deletion does not touch it.
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) VALUES (?,?,?,?)",
                (left, right, "entities", 0.5),
            )
        worker = make_worker(settings)
        assert worker.process_expired_notes() == 1
        with session(settings) as conn:
            dangling = conn.execute(
                "SELECT COUNT(*) FROM links WHERE note_a = ? OR note_b = ?",
                (expired, expired),
            ).fetchone()[0]
            kept = conn.execute(
                "SELECT COUNT(*) FROM links WHERE note_a = ? AND note_b = ?",
                (left, right),
            ).fetchone()[0]
        assert dangling == 0                # not a single row of the deleted note
        assert kept == 1                    # the link of the neighbours is not affected
        assert _counts(settings, expired)["notes"] == 0

    def test_interval_constant(self) -> None:
        """The interval is fixed — 5 minutes (the decision of O. 2026-09-09)."""
        assert EXPIRATION_CLEANUP_INTERVAL_SEC == 5 * 60


# --- the job harness (lsb-0014-02): the expiration job on the common loop --------------


def test_expiration_job_is_pinned_to_fixed_schedule(settings) -> None:
    """The cleanup job: the schedule is fixed — 300 s without a back-off (FR-1.5).

    The description of the job (queue=None, no signal, the interval 300 s) plus the state
    of the back-off with `fixed=True`: the harness loop keeps the pause of 300 s, the growth of the interval
    on the empty runs and on a failure of the iteration is switched off — as it was before the translation.
    """
    worker = make_worker(settings)
    spec = build_expiration_job(worker, settings)
    assert (spec.name, spec.queue, spec.wait_event) == ("expiration", None, None)
    assert spec.enabled and spec.idle_hook is None  # without a queue and without an event
    assert spec.interval_sec == EXPIRATION_CLEANUP_INTERVAL_SEC == 5 * 60
    assert worker._backoff["expiration"].fixed is True


@pytest.mark.asyncio
async def test_expiration_loop_keeps_fixed_300(
    settings, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """The loop of the cleanup job: the pause is exactly 300 s, the progress does not shift the schedule.

    A run with the deletion of an expired note (the progress) and the empty runs —
    the pause is always EXPIRATION_CLEANUP_INTERVAL_SEC (the back-off does not grow), the event
    `expiration_cleanup` carries the mandatory field `job` (FR-1.4/FR-1.5).
    """
    note_id = _insert_note_with_ttl(
        settings, "просроченная заметка", "2000-01-01T00:00:00Z"
    )
    worker = make_worker(settings)
    spec = build_expiration_job(worker, settings)
    state = worker._backoff["expiration"]  # the live state of the job of the worker
    real_process = worker.process_expired_notes
    calls = 0

    def counting_process() -> int:
        nonlocal calls
        calls += 1
        return real_process()

    worker.process_expired_notes = counting_process
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def spy_sleep(delay: float, *args: object, **kwargs: object) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", spy_sleep)
    with caplog.at_level(logging.INFO, logger="app"):
        await asyncio.wait_for(
            run_loop(spec, lambda: calls >= 3, state), timeout=2.0
        )
    assert calls == 3
    assert delays == [300.0, 300.0, 300.0]  # fixed 300 s, without a growth
    assert state.interval == float(EXPIRATION_CLEANUP_INTERVAL_SEC)
    # The cleanup is done (the removal went on), the event carries the field job.
    assert _counts(settings, note_id)["notes"] == 0
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "expiration_cleanup"
    ]
    assert [record.job for record in events] == ["expiration"]
    assert events[0].count == 1


# --- the reading of the links after a physical deletion (no46-03) ----------------------


def test_links_read_hides_deleted(settings) -> None:
    """no46-03: a physically deleted note is not visible in the reading of the links.

    Before the deletion the link of level 1 is visible (the notes in different nodes), after
    the physical deletion — there are no `links` rows with its id, and the output `related`
    does not show it (the cutoff on the reading + the removal in the same transaction).
    """
    NamespaceService(settings).create("work", "Узел для проверки чтения связей.")
    reader = _insert_plain_note(settings, "заметка-читатель связей")
    gone = _insert_plain_note(
        settings, "удаляемая заметка в другом узле", namespace="work"
    )
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) VALUES (?,?,?,?)",
            (reader, gone, "cosine", 0.9),
        )
        conn.execute(
            "UPDATE notes SET links_at = strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE id = ?",
            (reader,),
        )
    links = LinksService(settings)
    assert [row["id"] for row in links.related(reader)] == [gone]  # the link is visible
    with session(settings) as conn, transaction(conn):
        delete_note_physical(conn, gone)
    with session(settings) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM links WHERE note_a = ? OR note_b = ?",
            (gone, gone),
        ).fetchone()[0] == 0
    assert links.related(reader) == []  # we do not show the deleted one
