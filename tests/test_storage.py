"""Tests of the storage layer (Phase 2, Step 2.1): the schema, the FTS sync, the pragmas.

ARCHITECTURE §3.3: notes + notes_fts (external content, trigram) + triggers;
WAL + busy_timeout; the CHECK limit; the idempotent initialization at start.
"""

from __future__ import annotations

import logging
import pathlib
import sqlite3

import pytest

from app.config import Settings, get_settings
from app.storage.db import (
    BUSY_TIMEOUT_MS,
    StorageError,
    init_db,
    note_chars_limit,
    session,
)


@pytest.fixture
def initialized_db() -> None:
    """Initialize the schema in the test DB (DB_PATH comes from test_env)."""
    init_db(get_settings())


def _match(conn: sqlite3.Connection, needle: str) -> list[int]:
    """The rowids of the notes containing the needle substring (trigram ≥ 3 chars)."""
    rows = conn.execute(
        "SELECT rowid FROM notes_fts WHERE notes_fts MATCH ?",
        (f'"{needle}"',),
    ).fetchall()
    return [row[0] for row in rows]


class TestSchemaCreated:
    def test_notes_columns(self) -> None:
        """The notes table — the columns from ARCHITECTURE §3.3 (+Phase 10 §5.7):
        9 base ones + namespace/classified_at + the hint markup hint_path/
        confidence + expires_at (lsb-0004-02) + links_at (lsb-0010-02 — the
        marker of the level 1 link calculation) + node_order_at (lsb-0011-01 —
        the marker of the default traversal) + warnings_at (№12, 3.2.0 — the
        marker of the check by the `warnings` job).
        no24-01 (3.2.0): + comment — the note mark (a domain limit of 250,
        not a schema CHECK).
        lsb-0005-04: the
        domain_hint/subdomain_hint pair is dropped from the schema — the
        grouping moved to a single hint_path.
        3.6.2: + origin_note_id — the group of the origin at the slicing/merge
        parts (not a reference: no FK and no index; NULL = an ordinary note)."""
        init_db(get_settings())
        with session(get_settings()) as conn:
            columns = {
                row["name"]: row for row in conn.execute("PRAGMA table_info(notes)")
            }
        assert set(columns) == {
            "id", "text", "title", "summary", "author", "vector_status",
            "summary_status", "created_at", "updated_at", "deleted_at",
            "namespace", "classified_at", "hint_path", "confidence",
            "expires_at", "links_at", "node_order_at", "warnings_at",
            "comment",  # no24-01 (3.2.0): the note mark (NULL = none)
            "origin_note_id",  # 3.6.2: the origin group of the part (NULL = ordinary)
            "deleted_source",  # LSBN-F-29 (3.10.0): the source of the deletion
        }
        # The DDL defaults: an empty summary, pending statuses, an unknown author.
        assert columns["summary"]["dflt_value"] == "''"
        assert columns["vector_status"]["dflt_value"] == "'pending'"
        assert columns["summary_status"]["dflt_value"] == "'pending'"
        assert columns["author"]["dflt_value"] == "'unknown'"
        assert columns["deleted_at"]["notnull"] == 0  # NULL = active
        assert columns["namespace"]["dflt_value"] == "'default'"  # Phase 10
        assert columns["classified_at"]["notnull"] == 0  # Phase 10: NULL = not classified
        assert columns["expires_at"]["notnull"] == 0  # lsb-0004-02: NULL = permanent
        assert columns["links_at"]["notnull"] == 0  # lsb-0010-02: NULL = the links are not calculated
        assert columns["node_order_at"]["notnull"] == 0  # lsb-0011-01: NULL = the traversal did not process it
        assert columns["warnings_at"]["notnull"] == 0  # №12: NULL = the warnings are not checked
        assert columns["origin_note_id"]["notnull"] == 0  # 3.6.2: NULL = not a part of the group

    def test_fts_external_content_trigram(self) -> None:
        """notes_fts — FTS5 external content with a trigram tokenizer."""
        init_db(get_settings())
        with session(get_settings()) as conn:
            sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE name='notes_fts'"
            ).fetchone()[0]
        assert "content='notes'" in sql
        assert "content_rowid='id'" in sql
        assert "tokenize='trigram'" in sql

    def test_sync_triggers_installed(self) -> None:
        init_db(get_settings())
        with session(get_settings()) as conn:
            names = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='trigger'"
                )
            }
        assert {"notes_fts_ai", "notes_fts_au"} <= names  # the DELETE trigger is not needed

    def test_note_expirations_table_created(self) -> None:
        """lsb-0004-02: the note_expirations cleanup queue is created at start."""
        init_db(get_settings())
        with session(get_settings()) as conn:
            ddl = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' "
                "AND name='note_expirations'"
            ).fetchone()[0]
        assert "note_id" in ddl and "expires_at" in ddl
        assert "PRIMARY KEY" in ddl

    def test_expiration_migration_idempotent_on_live_db(self) -> None:
        """A live DB without expires_at/note_expirations → init_db adds them;
        a repeated init_db does not break it (idempotency)."""
        settings = get_settings()
        init_db(settings)
        with session(settings) as conn:
            conn.execute("INSERT INTO notes(text) VALUES ('заметка')")
            # A manual rollback to the schema before lsb-0004-02: drop the column and the table.
            conn.execute("ALTER TABLE notes DROP COLUMN expires_at")
            conn.execute("DROP TABLE note_expirations")
        init_db(settings)  # the migration adds the column and the table
        with session(settings) as conn:
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(notes)")
            }
            assert "expires_at" in columns
            assert conn.execute(
                "SELECT name FROM sqlite_master WHERE name='note_expirations'"
            ).fetchone()
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
        init_db(settings)  # a repeated run — no errors, the data is intact
        with session(settings) as conn:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1

    def test_hint_path_backfilled_from_legacy_subscripts(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """lsb-0005-02: the single hint_path is backfilled from the domain_hint/
        subdomain_hint pair of the OLD DBs (X/Y → 'X/Y'; X+NULL → 'X'; both
        NULL → NULL); a repeated init_db is idempotent. lsb-0005-04: the fresh
        schema does not create the pair, so the test emulates a legacy DB by
        drawing the columns."""
        monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
        get_settings.cache_clear()
        settings = get_settings()
        init_db(settings)
        # Emulation of an old DB: the legacy pair of columns + an empty hint_path.
        with session(settings) as conn:
            conn.execute("ALTER TABLE notes ADD COLUMN domain_hint TEXT")
            conn.execute("ALTER TABLE notes ADD COLUMN subdomain_hint TEXT")
            conn.execute(
                "INSERT INTO notes (text, domain_hint, subdomain_hint) "
                "VALUES ('x', 'work', 'subo')"
            )
            conn.execute(
                "INSERT INTO notes (text, domain_hint, subdomain_hint) "
                "VALUES ('y', 'work', NULL)"
            )
            conn.execute(
                "INSERT INTO notes (text, domain_hint, subdomain_hint) "
                "VALUES ('z', NULL, NULL)"
            )
        init_db(settings)  # a repeated run — the backfill on demand
        with session(settings) as conn:
            rows = conn.execute(
                "SELECT text, hint_path FROM notes ORDER BY text"
            ).fetchall()
        assert {r["text"]: r["hint_path"] for r in rows} == {
            "x": "work/subo",
            "y": "work",
            "z": None,
        }

    def test_check_backstop_rejects_out_of_range(self) -> None:
        """The CHECK is the last line of defence: an empty and an overly long text are rejected."""
        init_db(get_settings())
        with session(get_settings()) as conn:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO notes(text) VALUES ('')")
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO notes(text) VALUES (?)", ("x" * 35001,))

    def test_env_limit_substituted_into_check(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CHECK limit is taken from the env at the first initialization (ARCH §3.3)."""
        monkeypatch.setenv("MAX_NOTE_CHARS", "600")
        get_settings.cache_clear()
        settings = get_settings()
        init_db(settings)
        with session(settings) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES (?)",
                ("x" * settings.max_note_chars,),
            )
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO notes(text) VALUES (?)",
                    ("x" * (settings.max_note_chars + 1),),
                )

    def test_start_survives_max_note_chars_diverged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A mismatch of the env with the ready DB is no longer fatal (LSBN-F-22).

        Before F-22 a start with a different MAX_NOTE_CHARS broke the start
        (StorageError). The decision of 15.10.2026: `_assert_note_chars_limit`
        returns the live CHECK limit (the overflow decision —
        `app.storage.migration` in the lifespan), the mismatch is the
        `note_chars_mismatch` warning in the start log.
        """
        monkeypatch.setenv("MAX_NOTE_CHARS", "600")
        get_settings.cache_clear()
        init_db(get_settings())  # the DB is created with the limit 600
        monkeypatch.setenv("MAX_NOTE_CHARS", "500")
        get_settings.cache_clear()
        init_db(get_settings())  # the previous behaviour — StorageError; there is none now
        settings = get_settings()
        with session(settings) as conn:
            assert note_chars_limit(conn) == 600
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app"):
            init_db(get_settings())  # one more run — the warning is reproducible
        mismatches = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "note_chars_mismatch"
        ]
        assert len(mismatches) == 1
        assert mismatches[0].schema_limit == 600
        assert mismatches[0].env_limit == 500

    def test_note_chars_limit_fresh_and_checkless(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No table or no CHECK — `note_chars_limit` returns None (there is nothing to compare with)."""
        monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
        get_settings.cache_clear()
        settings = get_settings()
        init_db(settings)
        with session(settings) as conn:
            conn.execute("DROP TABLE notes")
            conn.execute(
                "CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT)"
            )  # a handmade schema without a CHECK
            assert note_chars_limit(conn) is None

    def test_start_ok_with_same_limit(self) -> None:
        """A restart with the same limit — the comparison does not interfere (idempotency)."""
        init_db(get_settings())
        init_db(get_settings())

    def test_idempotent_and_data_preserved(self) -> None:
        settings = get_settings()
        init_db(settings)
        with session(settings) as conn:
            conn.execute("INSERT INTO notes(text) VALUES ('заметка')")
        with session(settings) as conn:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
        init_db(settings)  # the second run without errors, the data is intact
        with session(settings) as conn:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1

    def test_defaults_on_insert(self, initialized_db: None) -> None:
        """The service fields are filled with the DDL defaults."""
        with session(get_settings()) as conn:
            conn.execute("INSERT INTO notes(text) VALUES ('заметка')")
            row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["summary"] == ""
        assert row["author"] == "unknown"
        assert row["vector_status"] == "pending"
        assert row["summary_status"] == "pending"
        assert row["deleted_at"] is None
        # UTC ISO-8601, the DDL format: 2026-08-29T12:34:56Z
        assert row["created_at"] and row["created_at"].endswith("Z")
        assert len(row["created_at"]) == 20
        assert row["updated_at"] == row["created_at"]  # one second, one change


class TestPragmas:
    def test_wal_mode_persisted(self, initialized_db: None) -> None:
        with session(get_settings()) as conn:
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    def test_busy_timeout(self) -> None:
        with session(get_settings()) as conn:
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == BUSY_TIMEOUT_MS


class TestInit:
    def test_unwritable_path_is_storage_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A path whose parent is a file gives a clear StorageError."""
        settings = get_settings()
        blocked = settings.db_path + "-file"  # a FILE in place of the directory
        with open(blocked, "w", encoding="utf-8") as handle:
            handle.write("занято")

        monkeypatch.setenv("DB_PATH", f"{blocked}/notes.db")
        get_settings.cache_clear()
        broken: Settings = get_settings()
        with pytest.raises(StorageError):
            init_db(broken)
        assert broken is not settings  # the singleton is untouched (the cache was cleaned)

    def test_schema_on_startup_of_app(self, client) -> None:
        """The acceptance criterion: the schema is created at the start of the application."""
        with session(get_settings()) as conn:
            objects = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table','trigger')"
                )
            }
        assert {"notes", "notes_fts", "notes_fts_ai", "notes_fts_au"} <= objects


class TestFtsSync:
    def test_insert_indexes_text(self, initialized_db: None) -> None:
        with session(get_settings()) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES (?)",
                ("Сервис TaskFlow развёрнут на 192.168.1.50",),
            )
            assert _match(conn, "TaskFlow") == [1]

    def test_update_resyncs_fts(self, initialized_db: None) -> None:
        with session(get_settings()) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES ('Сервис TaskFlow запущен')"
            )
            assert _match(conn, "TaskFlow") == [1]
            conn.execute("UPDATE notes SET text='Сервис TestFlow запущен' WHERE id=1")
            assert _match(conn, "TaskFlow") == []  # the old word is gone from the index
            assert _match(conn, "TestFlow") == [1]  # the new one is in

    def test_non_text_update_does_not_touch_fts(self, initialized_db: None) -> None:
        """An UPDATE of the other columns (summary) does not duplicate the index records."""
        with session(get_settings()) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES ('Сервис TaskFlow запущен')"
            )
            conn.execute(
                "UPDATE notes SET summary = 'краткое содержание' WHERE id = 1"
            )
            assert _match(conn, "TaskFlow") == [1]  # exactly one record

    def test_soft_delete_keeps_row_and_index(self, initialized_db: None) -> None:
        """The soft delete touches neither the row nor the FTS index (trash, ARCH §4.6)."""
        with session(get_settings()) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES ('Сервис TaskFlow запущен')"
            )
            conn.execute("UPDATE notes SET deleted_at = CURRENT_TIMESTAMP WHERE id=1")
            row = conn.execute(
                "SELECT text, deleted_at FROM notes WHERE id = 1"
            ).fetchone()
            assert row["text"] == "Сервис TaskFlow запущен"  # physically alive
            assert row["deleted_at"] is not None
            assert _match(conn, "TaskFlow") == [1]  # the index is kept

    def test_trigram_finds_wordforms_by_substring(
        self, initialized_db: None
    ) -> None:
        """Trigram semantics: substrings of ≥3 chars, including the Russian forms.

        The query shares a common stem piece with the text. The full word of
        the query that is not in the text (a different suffix) is NOT
        searched — such is the trigram contract (REQUIREMENTS §5.4:
        substrings, without an external stemmer).
        """
        with session(get_settings()) as conn:
            conn.execute(
                "INSERT INTO notes(text) VALUES ('Развёртывание сервера выполнено')"
            )
            assert conn.execute(
                "SELECT rowid FROM notes_fts WHERE notes_fts MATCH ?",
                ('"развёртыван"',),
            ).fetchall()
            # the exact token/address is found in the text:
            conn.execute("UPDATE notes SET text='IP: 192.168.1.50' WHERE id=1")
            assert _match(conn, "192.168.1.50") == [1]
            # two or fewer chars — guaranteed empty:
            assert _match(conn, "ab") == []

    def test_fts_matches_only_indexed_text_not_summary(
        self, initialized_db: None
    ) -> None:
        """summary is not indexed (ARCH §3.3: "not indexed by FTS")."""
        with session(get_settings()) as conn:
            conn.execute("INSERT INTO notes(text) VALUES ('заметка про задачи')")
            conn.execute(
                "UPDATE notes SET summary='Об АРХИВНОМ хранилище' WHERE id = 1"
            )
            assert _match(conn, "АРХИВНОМ") == []  # only text is in the index

    def test_rebuild_heals_direct_operator_edit(self) -> None:
        """An operator changed notes.text bypassing the triggers → the start self-heals."""
        settings = get_settings()
        init_db(settings)
        with session(settings) as conn:  # the note got into FTS by the regular trigger
            conn.execute("INSERT INTO notes(text) VALUES ('Было в индексе')")
        raw = sqlite3.connect(settings.db_path)
        raw.execute("UPDATE notes SET text='Прямая правка мимо триггера'")
        raw.commit()
        raw.close()
        init_db(settings)  # integrity-check catches it, rebuild fixes it — without an error
        with session(settings) as conn:
            assert _match(conn, "правка") == [1]
            assert _match(conn, "триггера") == [1]
            assert _match(conn, "Было") == []  # the stale tokens are cleaned