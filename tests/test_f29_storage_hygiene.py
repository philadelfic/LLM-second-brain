"""LSBN-F-29: the storage hygiene — the deletion label, the trash retention,
the cleanup pass and the state counters of /health.

The trash has no term by default: a USER deletion is purged after
`TRASH_RETENTION_DAYS` (30 by default), a MERGE absorption never (it is the
base of the unmerge), and the counters of /health show the notes and the
vectors by state.

The tests here: the label of the deletion (P-1), the setting and its
validation (P-2), the cleanup pass and its boundary (P-3), the counters
(P-4).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage import chunks, vectors
from app.storage.db import delete_note_physical, init_db, session, transaction

DIM = 8

# The ISO-8601 UTC format of the `deleted_at` column (the same one the DB
# writes): "YYYY-MM-DDTHH:MM:SSZ".
_ISO = "%Y-%m-%dT%H:%M:%SZ"


def _days_ago(days: int) -> str:
    """The `deleted_at` value of a note deleted `days` days ago.

            The dates are computed from the CURRENT moment — a test with a
            hardcoded date would be green at any retention (the relative
            boundary is the point).
    """
    moment = datetime.now(UTC) - timedelta(days=days)
    return moment.strftime(_ISO)


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def notes(settings):
    return NoteService(settings, HashEmbedder(DIM))


@pytest.fixture
def worker(settings):
    return BackgroundWorker(settings, HashEmbedder(DIM))


def _label(settings, note_id: int) -> str | None:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT deleted_source FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
    return row["deleted_source"]


def _deleted_at(settings, note_id: int) -> str | None:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT deleted_at FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
    return row["deleted_at"]


def _set_deleted_at(settings, note_id: int, value: str | None) -> None:
    """The operator's undo — the direct DB edit (the canon FR-6)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET deleted_at = ? WHERE id = ?", (value, note_id)
        )


def _add_vector(settings, note_id: int) -> None:
    """The note's full vector (as the embedding loop writes it)."""
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, note_id, [0.2] * DIM, "default")


def _row_counts(settings, note_id: int) -> dict[str, int]:
    """The number of the rows per note in all the tables."""
    with session(settings) as conn:
        return {
            "notes": conn.execute(
                "SELECT COUNT(*) FROM notes WHERE id = ?", (note_id,)
            ).fetchone()[0],
            "chunks": conn.execute(
                "SELECT COUNT(*) FROM notes_chunks WHERE note_id = ?", (note_id,)
            ).fetchone()[0],
            "vec": conn.execute(
                "SELECT COUNT(*) FROM notes_vec WHERE note_id = ?", (note_id,)
            ).fetchone()[0],
            "fts": conn.execute(
                "SELECT COUNT(*) FROM notes_fts WHERE rowid = ?", (note_id,)
            ).fetchone()[0],
            "comment_fts": conn.execute(
                "SELECT COUNT(*) FROM notes_comment_fts WHERE rowid = ?", (note_id,)
            ).fetchone()[0],
            "links": conn.execute(
                "SELECT COUNT(*) FROM links WHERE note_a = ? OR note_b = ?",
                (note_id, note_id),
            ).fetchone()[0],
        }


# --- P-1: the label of the deletion ----------------------------------------


def test_user_deletion_is_labelled_user(notes, settings) -> None:
    """A user deletion — the label 'user' (the trash cleanup may purge it)."""
    note_id = notes.save("заметка оператора")["id"]
    assert _label(settings, note_id) is None
    assert notes.delete(note_id)["deleted"] is True
    assert _label(settings, note_id) == "user"


def test_merge_absorption_is_labelled_merge(notes, settings) -> None:
    """Both originals of a merge into parts — the label 'merge' (never purged)."""
    older_id = notes.save("ранняя заметка пары")["id"]
    newer_id = notes.save("поздняя заметка пары")["id"]
    outcome = notes.merge_into_parts(
        older_id, newer_id, [("Слитая", "Обе заметки слились в одну часть.")]
    )
    assert outcome["merged"] is True
    assert _label(settings, older_id) == "merge"
    assert _label(settings, newer_id) == "merge"


def test_merge_pair_labels_the_absorbed_note(notes, settings) -> None:
    """merge_pair (the pair path) — the absorbed note goes to trash with 'merge'."""
    older_id = notes.save("текст ранней")["id"]
    newer_id = notes.save("текст поздней")["id"]
    outcome = notes.merge_pair(older_id, "слитый текст", newer_id)
    assert outcome["merged"] is True
    assert _label(settings, newer_id) == "merge"
    # The survivor stays active — no label.
    assert _label(settings, older_id) is None


def test_migration_backfills_the_trash_labels(tmp_path, monkeypatch) -> None:
    """A database from before the release — the column appears and the trash
            gets its labels: a merge-absorbed note — 'merge', the rest — 'user'.
    """
    db_path = tmp_path / "old.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    # The old shape: no `deleted_source` column at all.
    with session(settings) as conn, transaction(conn):
        conn.execute("ALTER TABLE notes DROP COLUMN deleted_source")
        conn.execute(
            "INSERT INTO notes (text, title, deleted_at) VALUES ('a', 'A', ?)",
            (_days_ago(400),),
        )
        conn.execute(
            "INSERT INTO notes (text, title, deleted_at) VALUES ('b', 'B', ?)",
            (_days_ago(401),),
        )
        conn.execute(
            "INSERT INTO record_versions (entity, entity_id, version, event, source, "
            "changed) VALUES ('note', 1, 2, 'delete', 'merge', '[]')"
        )

    init_db(settings)  # the start — the migration

    with session(settings) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(notes)")}
        labels = {
            int(row["id"]): row["deleted_source"]
            for row in conn.execute(
                "SELECT id, deleted_source FROM notes ORDER BY id"
            )
        }
    assert "deleted_source" in columns
    assert labels == {1: "merge", 2: "user"}

    init_db(settings)  # a repeated start — a no-op
    with session(settings) as conn:
        again = {
            int(row["id"]): row["deleted_source"]
            for row in conn.execute(
                "SELECT id, deleted_source FROM notes ORDER BY id"
            )
        }
    assert again == labels


# --- P-2: the setting --------------------------------------------------------


def test_trash_retention_setting(monkeypatch, tmp_path) -> None:
    """TRASH_RETENTION_DAYS — the value comes from the environment; 0 — off."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("TRASH_RETENTION_DAYS", "45")
    get_settings.cache_clear()
    assert get_settings().trash_retention_days == 45
    monkeypatch.setenv("TRASH_RETENTION_DAYS", "0")
    get_settings.cache_clear()
    assert get_settings().trash_retention_days == 0


def test_trash_retention_out_of_range_is_refused(monkeypatch, tmp_path) -> None:
    """A negative value or one above 3650 — a fatal refusal naming the field."""
    from app.config import ConfigError, load_settings

    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    for value in ("-1", "4000"):
        monkeypatch.setenv("TRASH_RETENTION_DAYS", value)
        get_settings.cache_clear()
        with pytest.raises(ConfigError) as exc:
            load_settings()
        assert "trash_retention_days" in str(exc.value)


# --- P-3: the cleanup pass ---------------------------------------------------


def test_cleanup_purges_only_the_expired_user_trash(
    notes, settings, worker
) -> None:
    """A user deletion older than the retention — purged from all the indexes;
            a fresh one — stays; a merge absorption — stays (never purged).

            The dates are RELATIVE to now: a note deleted 31 days ago is
            purged, one deleted 29 days ago is not (the boundary is the
            point — a hardcoded date would be green at any retention).
    """
    retention = settings.trash_retention_days  # the default (30 days)
    old_id = notes.save("давно удалённая")["id"]
    fresh_id = notes.save("недавно удалённая")["id"]
    merged_id = notes.save("поглощённая слиянием")["id"]
    notes.delete(old_id)
    notes.delete(fresh_id)
    notes.merge_into_parts(
        merged_id, notes.save("вторая сторона пары")["id"], [("Часть", "текст части")]
    )
    _set_deleted_at(settings, old_id, _days_ago(retention + 1))
    _set_deleted_at(settings, fresh_id, _days_ago(retention - 1))
    _set_deleted_at(settings, merged_id, _days_ago(365))
    _add_vector(settings, old_id)
    _add_vector(settings, fresh_id)
    _add_vector(settings, merged_id)

    assert worker.process_trash_notes() == 1

    assert _row_counts(settings, old_id) == {
        "notes": 0,
        "chunks": 0,
        "vec": 0,
        "fts": 0,
        "comment_fts": 0,
        "links": 0,
    }
    assert _row_counts(settings, fresh_id)["notes"] == 1
    assert _row_counts(settings, merged_id)["notes"] == 1
    # The merge absorption keeps its history — the unmerge base.
    with session(settings) as conn:
        versions = conn.execute(
            "SELECT COUNT(*) FROM record_versions WHERE entity = 'note' "
            "AND entity_id = ?",
            (merged_id,),
        ).fetchone()[0]
    assert versions > 0


def test_cleanup_boundary_moves_with_the_retention(
    notes, settings, worker, monkeypatch
) -> None:
    """The boundary is the retention itself: a note deleted (retention + 1)
            days ago is purged, one deleted (retention - 1) days ago is not —
            the SQL threshold and the dates agree.
    """
    retention = settings.trash_retention_days
    old_id = notes.save("давно удалённая")["id"]
    fresh_id = notes.save("недавно удалённая")["id"]
    notes.delete(old_id)
    notes.delete(fresh_id)
    _set_deleted_at(settings, old_id, _days_ago(retention + 1))
    _set_deleted_at(settings, fresh_id, _days_ago(retention - 1))

    assert worker.process_trash_notes() == 1
    assert _row_counts(settings, old_id)["notes"] == 0
    assert _row_counts(settings, fresh_id)["notes"] == 1


def test_the_second_pass_of_the_expiration_job_is_the_cleanup(
    notes, settings, worker
) -> None:
    """FR-4 is anchored in the JOB: the second pass of `_process_expiration`
            purges the trash — without it the note stays.

            The check reads the job's own run (the async wrapper), so the
            pass cannot be removed from the chain unnoticed.
    """
    retention = settings.trash_retention_days
    old_id = notes.save("давно удалённая")["id"]
    notes.delete(old_id)
    _set_deleted_at(settings, old_id, _days_ago(retention + 1))

    assert asyncio.run(worker._process_expiration()) == 0  # no expired notes
    assert _row_counts(settings, old_id)["notes"] == 0  # the trash is purged


def test_a_restored_note_is_not_purged(notes, settings, worker) -> None:
    """The race with the operator's restore: the note is restored between the
            selection of the candidates and the delete transaction — the note
            (its row, its vector, its FTS and its versions) stays.

            The restore is planted right after the candidates are read (the
            first connection of the pass) — the window the reviewer described.
    """
    import contextlib

    from app.services import worker as worker_module

    retention = settings.trash_retention_days
    note_id = notes.save("восстановленная между выбором и транзакцией")["id"]
    notes.delete(note_id)
    _set_deleted_at(settings, note_id, _days_ago(retention + 1))
    _add_vector(settings, note_id)

    real_session = worker_module.session
    opened = {"n": 0}

    @contextlib.contextmanager
    def racing_session(settings_arg):
        # The first connection of the pass reads the candidates; the restore
        # lands right after that read, before the delete transaction.
        with real_session(settings_arg) as conn:
            yield conn
        opened["n"] += 1
        if opened["n"] == 1:
            with real_session(settings_arg) as conn:
                conn.execute(
                    "UPDATE notes SET deleted_at = NULL WHERE id = ?", (note_id,)
                )

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(worker_module, "session", racing_session)
    try:
        assert worker.process_trash_notes() == 0
    finally:
        monkeypatch.undo()

    counts = _row_counts(settings, note_id)
    assert counts["notes"] == 1
    assert counts["vec"] == 1
    assert counts["fts"] == 1
    with session(settings) as conn:
        versions = conn.execute(
            "SELECT COUNT(*) FROM record_versions WHERE entity = 'note' "
            "AND entity_id = ?",
            (note_id,),
        ).fetchone()[0]
    assert versions > 0


def test_a_broken_note_does_not_stop_the_pass(notes, settings, worker) -> None:
    """A poison note (the deletion fails) does not block the rest of the
            trash: the failure is journaled and the pass goes on.
    """
    retention = settings.trash_retention_days
    broken_id = notes.save("сломанная заметка")["id"]
    good_id = notes.save("обычная заметка")["id"]
    notes.delete(broken_id)
    notes.delete(good_id)
    _set_deleted_at(settings, broken_id, _days_ago(retention + 1))
    _set_deleted_at(settings, good_id, _days_ago(retention + 1))

    real_delete = delete_note_physical

    def failing_delete(conn, target_id: int) -> None:
        if target_id == broken_id:
            raise RuntimeError("the row is broken")
        real_delete(conn, target_id)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(
        "app.services.worker.delete_note_physical", failing_delete
    )
    try:
        assert worker.process_trash_notes() == 1  # the good note is purged
    finally:
        monkeypatch.undo()

    assert _row_counts(settings, broken_id)["notes"] == 1  # it stays in the trash
    assert _row_counts(settings, good_id)["notes"] == 0


def test_cleanup_is_off_when_the_retention_is_zero(
    notes, settings, worker, monkeypatch
) -> None:
    """TRASH_RETENTION_DAYS=0 — the trash is kept forever."""
    monkeypatch.setenv("TRASH_RETENTION_DAYS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    worker = BackgroundWorker(settings, HashEmbedder(DIM))
    note_id = notes.save("удалённая навсегда")["id"]
    notes.delete(note_id)
    _set_deleted_at(settings, note_id, _days_ago(400))
    assert worker.process_trash_notes() == 0
    assert _row_counts(settings, note_id)["notes"] == 1


def test_cleanup_event(caplog, notes, settings, worker) -> None:
    """A non-empty pass — one 'trash_cleanup' event with the numbers."""
    import logging

    note_id = notes.save("удалённая давно")["id"]
    notes.delete(note_id)
    _set_deleted_at(settings, note_id, _days_ago(400))
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_trash_notes() == 1
    events = [
        rec for rec in caplog.records if getattr(rec, "event", None) == "trash_cleanup"
    ]
    assert len(events) == 1
    assert events[0].deleted == 1
    assert events[0].retention_days == settings.trash_retention_days


def test_restore_before_the_retention_returns_the_note(notes, settings) -> None:
    """FR-6: the operator's restore (the direct DB edit) — the note is back in
            the search, its vector and its status are untouched, and nothing
            is queued for vectorization again.
    """
    from app.services.search import SearchService

    service = SearchService(settings, HashEmbedder(DIM))
    note_id = notes.save("восстанавливаемая заметка")["id"]
    _add_vector(settings, note_id)
    # The note is vectorized (as the embedding loop leaves it).
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET vector_status = 'ok' WHERE id = ?", (note_id,)
        )
    notes.delete(note_id)
    with session(settings) as conn:
        before = conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()["vector_status"]
        vector_before = conn.execute(
            "SELECT embedding FROM notes_vec WHERE note_id = ?", (note_id,)
        ).fetchone()["embedding"]
    assert service.search("восстанавливаемая")["results"] == []

    # The operator's restore — the canon FR-6: the direct DB edit.
    _set_deleted_at(settings, note_id, None)

    assert service.search("восстанавливаемая")["results"]
    with session(settings) as conn:
        after = conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()["vector_status"]
        vector_after = conn.execute(
            "SELECT embedding FROM notes_vec WHERE note_id = ?", (note_id,)
        ).fetchone()["embedding"]
    # The vector and the status are untouched — no re-vectorization.
    assert after == before == "ok"
    assert vector_after == vector_before


# --- P-4: the counters -------------------------------------------------------


def test_health_counters_by_state(notes, settings) -> None:
    """Two active notes, one user-trash and one merge-trash — the counters."""
    service = NoteService(settings, HashEmbedder(DIM))
    active_a = notes.save("активная первая")["id"]
    active_b = notes.save("активная вторая")["id"]
    user_id = notes.save("удалённая пользователем")["id"]
    notes.delete(user_id)
    # The merge pair: the survivor stays active, the absorbed one goes to the
    # trash with the 'merge' label.
    absorbed_id = notes.save("поглощённая")["id"]
    notes.merge_pair(active_b, "слитый текст", absorbed_id)
    _add_vector(settings, active_a)
    _add_vector(settings, absorbed_id)

    counts = service.health_counts()
    assert counts["notes_active"] == 2
    assert counts["notes_count"] == 2
    assert counts["notes_trash_user"] == 1
    assert counts["notes_trash_merge"] == 1
    assert counts["notes_trash_other"] == 0
    assert counts["vectors_active"] == 1
    assert counts["vectors_trash"] == 1
    assert counts["vectors_orphan"] == 0


def test_orphan_vector_is_visible(notes, settings) -> None:
    """A vector without a note row — the orphan counter sees it (a defect)."""
    service = NoteService(settings, HashEmbedder(DIM))
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes_vec(note_id, ns, embedding) VALUES (9999, 'default', ?)",
            (b"\x00" * (4 * DIM),),
        )
    counts = service.health_counts()
    assert counts["vectors_orphan"] == 1


def test_cleanup_leaves_no_orphans(notes, settings, worker) -> None:
    """After the cleanup — no orphan vectors: the vector goes with the note."""
    service = NoteService(settings, HashEmbedder(DIM))
    note_id = notes.save("удалённая давно")["id"]
    notes.delete(note_id)
    _set_deleted_at(settings, note_id, _days_ago(400))
    _add_vector(settings, note_id)
    assert service.health_counts()["vectors_trash"] == 1
    assert worker.process_trash_notes() == 1
    counts = service.health_counts()
    assert counts["vectors_orphan"] == 0
    assert counts["vectors_trash"] == 0


def test_counters_on_an_empty_database(settings) -> None:
    """An empty database — the counters are zeros (the fields are always there)."""
    service = NoteService(settings, HashEmbedder(DIM))
    counts = service.health_counts()
    assert counts["notes_active"] == 0
    assert counts["notes_trash_user"] == 0
    assert counts["notes_trash_merge"] == 0
    assert counts["notes_trash_other"] == 0
    assert counts["vectors_active"] == 0
    assert counts["vectors_trash"] == 0
    assert counts["vectors_orphan"] == 0


def test_health_response_carries_the_counters(client) -> None:
    """The /health response — the new fields are there (the docker healthcheck
            does not break: the response stays 200).
    """
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    for field in (
        "notes_active",
        "notes_trash_user",
        "notes_trash_merge",
        "notes_trash_other",
        "vectors_active",
        "vectors_trash",
        "vectors_orphan",
    ):
        assert field in body
        assert isinstance(body[field], int)
    assert body["notes_count"] == body["notes_active"]


def test_chunk_rows_go_with_the_purged_note(notes, settings, worker) -> None:
    """The physical deletion — the chunks of the note go too."""
    note_id = notes.save("удалённая с чанками")["id"]
    notes.delete(note_id)
    _set_deleted_at(settings, note_id, _days_ago(400))
    with session(settings) as conn, transaction(conn):
        chunks.replace_note_chunks(conn, note_id, [("удалённая с чанками", 10)])
    assert chunks_count(settings, note_id) == 1
    assert worker.process_trash_notes() == 1
    assert chunks_count(settings, note_id) == 0


def chunks_count(settings, note_id: int) -> int:
    with session(settings) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM notes_chunks WHERE note_id = ?", (note_id,)
        ).fetchone()[0]
