"""Migration of the title index (lsb-0001-01, step 1): the FTS schema + the vectors.

Emulation of a live DB v2.1.1 (notes_fts with a single text column, the full vectors of
the notes and the chunk vectors are in place) → a repeated init_db: the FTS is rebuilt
under (title, text) with a pour, notes_vec is dropped (all the notes, including
trash, → pending), notes_chunks_vec stays valid; the idempotence —
the meta key title_index_version (the R4 gate decision — a migration at the startup,
not a job). The triggers after the migration synchronize the title as well
(NoteService.save/update), a soft delete does not touch FTS (ARCH §4.6).
"""

from __future__ import annotations

import logging
import re
import sqlite3

import pytest
from fakes import FailingEmbedder, HashEmbedder

from app.config import get_settings
from app.services.notes import NoteService
from app.storage import chunks, vectors
from app.storage.db import init_db, session, transaction

# Unique substrings (the trigram search looks for ≥3 chars): one lives only in the title,
# the other — only in the text. The matches by TITLE_NEEDLE before the migration must be
# empty (the index is by text only) and appear only after it.
TITLE_NEEDLE = "квантовариум"
TEXT_NEEDLE = "паровозостроение"

NOTE_A_TEXT = "заметка про ежедневный бэкап сервера"
NOTE_B_TEXT = "план релиза и паровозостроение в приложении"
NOTE_C_TEXT = "легаси-заметка эпохи миграции без названия"


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A DB with the dimension 8 (the vectors are literals, without external services)."""
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _match(conn: sqlite3.Connection, needle: str) -> list[int]:
    """The rowids of the notes containing the substring needle (as in test_storage)."""
    rows = conn.execute(
        "SELECT rowid FROM notes_fts WHERE notes_fts MATCH ?",
        (f'"{needle}"',),
    ).fetchall()
    return [row[0] for row in rows]


def _seed_v211_db(settings) -> None:
    """A live DB of the v2.1.1 kind: 3 notes ('ok' + full vectors + chunks
    with vectors), the third — trash and without a title; the FTS is rolled back to the old
    1-column schema, the title-migration stamp is erased (the meta without the key)."""
    embedder = HashEmbedder(8)
    seeded: list[tuple[int, str, str | None]] = [
        (1, NOTE_A_TEXT, f"Отчёт {TITLE_NEEDLE}"),  # the substring is only in the title
        (2, NOTE_B_TEXT, "Сводка по релизам"),  # the substring is only in the text
        (3, NOTE_C_TEXT, None),  # legacy: title NULL (the migration notes)
    ]
    with session(settings) as conn, transaction(conn):
        for note_id, text, title in seeded:
            conn.execute(
                "INSERT INTO notes (id, text, title, vector_status) "
                "VALUES (?, ?, ?, 'ok')",
                (note_id, text, title),
            )
            vectors.upsert(conn, note_id, embedder.embed(text))
            chunk_ids = chunks.replace_note_chunks(conn, note_id, [(text, 7)])
            chunks.upsert_vector(conn, chunk_ids[0], embedder.embed(text))
        # the third — trash: the migration must catch it too (an UPDATE without WHERE)
        conn.execute(
            "UPDATE notes SET deleted_at = strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE id = 3"
        )
        # Manual rollback of the FTS to the v2.1.1 schema: a single text column, the triggers
        # text-only, the pour from notes without a title.
        conn.execute("DROP TRIGGER IF EXISTS notes_fts_ai")
        conn.execute("DROP TRIGGER IF EXISTS notes_fts_au")
        conn.execute("DROP TABLE notes_fts")
        conn.execute(
            "CREATE VIRTUAL TABLE notes_fts USING fts5("
            "  text, content='notes', content_rowid='id', tokenize='trigram')"
        )
        conn.execute(
            "CREATE TRIGGER notes_fts_ai AFTER INSERT ON notes BEGIN "
            "INSERT INTO notes_fts(rowid, text) VALUES (new.id, new.text); END"
        )
        conn.execute(
            "CREATE TRIGGER notes_fts_au AFTER UPDATE OF text ON notes BEGIN "
            "INSERT INTO notes_fts(notes_fts, rowid, text) "
            "VALUES ('delete', old.id, old.text); "
            "INSERT INTO notes_fts(rowid, text) VALUES (new.id, new.text); END"
        )
        conn.execute(
            "INSERT INTO notes_fts(rowid, text) SELECT id, text FROM notes"
        )
        # before the migration there is no stamp: the DB "does not know" about the title index
        conn.execute("DELETE FROM meta WHERE key = 'title_index_version'")


def test_v211_db_migrates_fts_and_vectors(dim8, caplog) -> None:
    """An old DB → init_db: the FTS under (title, text), the vectors are reset to pending,
    the chunk vectors are alive, the stamp is set, the migration events are in the log."""
    _seed_v211_db(dim8)
    # a precondition: the old index searches by text and does NOT search by title
    with session(dim8) as conn:
        assert _match(conn, TITLE_NEEDLE) == []
        assert _match(conn, TEXT_NEEDLE) == [2]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        init_db(get_settings())

    with session(get_settings()) as conn:
        # (a) the DDL notes_fts now starts with the title column.
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='notes_fts'"
        ).fetchone()[0]
        assert re.search(r"fts5\(\s*title", ddl)
        # (b) the substring from the title is found (the title index works).
        assert _match(conn, TITLE_NEEDLE) == [1]
        # (c) the substring from the text is still found.
        assert _match(conn, TEXT_NEEDLE) == [2]
        # (d) all the notes (including trash id=3) — pending, notes_vec is empty,
        # notes_chunks_vec is untouched (the chunk vector is in place).
        statuses = [
            row[0]
            for row in conn.execute(
                "SELECT vector_status FROM notes ORDER BY id"
            )
        ]
        assert statuses == ["pending", "pending", "pending"]
        assert vectors.count(conn) == 0
        assert chunks.count_vectors(conn) == 3
        chunk_id = chunks.get_note_chunks(conn, 1)[0][0]
        assert chunks.get_vector(conn, chunk_id) == pytest.approx(
            HashEmbedder(8).embed(NOTE_A_TEXT), abs=1e-6
        )
        # (e) the migration stamp is set and equals "2".
        stamp = conn.execute(
            "SELECT value FROM meta WHERE key = 'title_index_version'"
        ).fetchone()[0]
        assert stamp == "2"
        # the triggers are recreated for the new columns.
        triggers = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger'"
            )
        }
        assert {"notes_fts_ai", "notes_fts_au"} <= triggers
    # (f) the migration events in the log with reason="title_index" (Part A + Part B).
    started = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "reindex_started"
    ]
    done = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "reindex_done"
    ]
    assert started and done
    assert all(record.reason == "title_index" for record in started + done)


def test_migration_is_idempotent(dim8, caplog) -> None:
    """A repeated init_db: no repeated rebuild, the state does not change."""
    _seed_v211_db(dim8)
    init_db(get_settings())  # the migration itself

    caplog.clear()
    init_db(get_settings())  # an idempotent restart
    with session(get_settings()) as conn:
        statuses = [
            row[0]
            for row in conn.execute(
                "SELECT vector_status FROM notes ORDER BY id"
            )
        ]
        assert statuses == ["pending", "pending", "pending"]
        assert vectors.count(conn) == 0
        assert chunks.count_vectors(conn) == 3  # the chunk vector is in place
        stamp = conn.execute(
            "SELECT value FROM meta WHERE key = 'title_index_version'"
        ).fetchone()[0]
        assert stamp == "2"
    started = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "reindex_started"
    ]
    assert not started  # no new migration events


def test_triggers_index_title_on_save_and_update(dim8) -> None:
    """The triggers synchronize the title too: a save with a title is searchable by it,
    an update with a new title switches the index (the old title leaves)."""
    notes = NoteService(dim8, FailingEmbedder())
    nid = notes.save(
        "текст новой заметки про кеш", title=f"Заметка {TITLE_NEEDLE}"
    )["id"]
    with session(dim8) as conn:
        assert _match(conn, TITLE_NEEDLE) == [nid]  # the title got into the index

    notes.update(
        nid, "текст новой заметки про кеш", title=f"Переименование {TEXT_NEEDLE}"
    )
    with session(dim8) as conn:
        assert _match(conn, TITLE_NEEDLE) == []  # the old title left
        assert _match(conn, TEXT_NEEDLE) == [nid]  # the new one — got in


def test_soft_delete_keeps_fts_row(dim8) -> None:
    """A soft delete does not touch FTS (ARCH §4.6): the index row is physically alive."""
    notes = NoteService(dim8, FailingEmbedder())
    nid = notes.save(
        "заметка про индексацию памяти", title="Индексация памяти"
    )["id"]
    assert notes.delete(nid) == {"id": nid, "deleted": True}
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT deleted_at FROM notes WHERE id = ?", (nid,)
        ).fetchone()
        assert row["deleted_at"] is not None
        assert _match(conn, "Индексация") == [nid]  # the FTS row stays