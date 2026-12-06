"""The migration cycle forward → reverse → forward and the observability of the slicing
(DEF-5/DEF-6/DEF-7a — the QA addition 27.10.2026).

tmp_path (test_env), without a model: a repeated forward does NOT wipe the chain base
(a copy of the parts of the first run lives in notes.<limit>.db); the slicing job
writes slot_call for every model call (as merge/dedup in the worker);
/health.migration phase=split during the slicing, done — after the queue is drained.
"""

from __future__ import annotations

import json
import logging
import pathlib
import sqlite3

import pytest
from fakes import FixedSummarizer
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services.migration import MigrationService
from app.services.notes import NoteService
from app.storage.db import init_db, note_chars_limit, session, transaction
from app.storage.migration import (
    MIGRATION_NOTES_TABLE,
    read_state,
    run_startup_migration,
    sibling_db_path,
    startup_plan,
)

_LONG_TEXT = "длинная заметка про цепочку миграций " * 150  # ~5100 chars


def _env(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Move the env limit and reset the settings cache (a new "service start")."""
    monkeypatch.setenv("MAX_NOTE_CHARS", str(limit))
    get_settings.cache_clear()


def _seed_source(settings, long_ids: tuple[int, ...] = (2,)) -> None:
    """The base for the descent (CHECK 20000): a short id=1 + long ones waiting."""
    init_db(settings, note_chars=20000)
    with session(settings) as conn, transaction(conn):
        conn.execute("INSERT INTO notes(id, text) VALUES (1, 'короткая заметка')")
        for old_id in long_ids:
            conn.execute(
                "INSERT INTO notes(id, text) VALUES (?, ?)", (old_id, _LONG_TEXT)
            )


def _run_plan() -> str:
    """Run the startup migration plan; the mode is backward (a scenario step)."""
    plan = startup_plan(get_settings())
    run_startup_migration(get_settings(), plan)
    return str(plan["mode"])


def _simulate_split_part(title: str, text: str) -> int:
    """M2 simulation: a part of the slicing in the active base (the test_migration_storage pattern).

    The part + the history source='migration_split', the source note id=2 moves
    to the split status: on the reverse pour the part is excluded from the
    delta and stays ONLY in the outgoing base — as in the QA cluster run
    (215 parts in notes.1500.db).
    """
    settings = get_settings()
    with session(settings) as conn, transaction(conn):
        conn.execute("INSERT INTO notes(text, title) VALUES (?, ?)", (text, title))
        part_id = int(
            conn.execute("SELECT id FROM notes WHERE title = ?", (title,)).fetchone()[0]
        )
        conn.execute(
            "INSERT INTO record_versions(entity, entity_id, version, source) "
            "VALUES ('note', ?, 1, 'migration_split')",
            (part_id,),
        )
        conn.execute(
            f"UPDATE {MIGRATION_NOTES_TABLE} SET status = 'нарезана', new_ids = ? "
            "WHERE old_id = 2",
            (json.dumps([part_id]),),
        )
    return part_id


def _migration_phase() -> str | None:
    """The migration phase from the state of the active base (None — there is no migration)."""
    with session(get_settings()) as conn:
        state = read_state(conn)
    return None if state is None else str(state.get("phase"))


def _service(summarizer: FixedSummarizer) -> MigrationService:
    """MigrationService on the current settings (notes — the real one, without a model)."""
    settings = get_settings()
    return MigrationService(
        settings, summarizer=summarizer, notes=NoteService(settings)
    )


# --- DEF-5: the cycle forward → reverse → forward ---------------------------------


class TestForwardReverseForward:
    def test_second_forward_spares_chain_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repeated forward does not wipe notes.1500.db: both former bases are alive,
        the chain describes both, the part of the first run stays in the chain base."""
        settings = get_settings()
        _seed_source(settings)
        # forward 20000 → 1500: long 2 stays waiting, the slicing gives a part.
        _env(1500, monkeypatch)
        assert _run_plan() == "down"
        part_id = _simulate_split_part("Часть первая", "самодостаточная часть текста")
        # reverse 1500 → 20000: the part is excluded from the delta and stays only
        # in the outgoing notes.1500.db (QA D9: "the parts stay in the outgoing base").
        _env(20000, monkeypatch)
        assert _run_plan() == "up_chain"
        low_path = sibling_db_path(settings.db_path, 1500)
        assert pathlib.Path(low_path).is_file()
        # A repeated forward 20000 → 1500 (QA D10): the target name notes.1500.db
        # is taken by the alive chain base — it must not be wiped.
        _env(1500, monkeypatch)
        assert startup_plan(get_settings())["mode"] == "down"
        assert _run_plan() == "down"
        # ALL the chain files exist: notes.20000.db (the outgoing one) and
        # notes.1500.db (the chain one, the part of the first run) are not deleted.
        assert pathlib.Path(sibling_db_path(settings.db_path, 20000)).is_file()
        assert pathlib.Path(low_path).is_file()
        assert not pathlib.Path(low_path + ".incoming").exists()  # the swap renamed it
        with session(get_settings()) as conn:
            # The active one is the new base (CHECK 1500), there are no foreign parts in it.
            assert note_chars_limit(conn) == 1500
            assert part_id not in {
                int(r[0]) for r in conn.execute("SELECT id FROM notes")
            }
            meta = dict(
                conn.execute("SELECT key, value FROM meta").fetchall()
            )
        state = json.loads(meta["migration.state"])
        chain = json.loads(meta["migration.chain"])
        assert state["phase"] == "pour"
        assert {entry["file"] for entry in chain} == {
            "notes.20000.db",
            "notes.1500.db",
        }
        assert all(
            (pathlib.Path(settings.db_path).parent / entry["file"]).is_file()
            for entry in chain
        )
        # The only copy of the part of the first run is in the chain base.
        with session(
            settings.model_copy(update={"db_path": low_path})
        ) as conn:
            assert part_id in {
                int(r[0]) for r in conn.execute("SELECT id FROM notes")
            }

    def test_crash_leftover_without_chain_is_still_rebuilt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file under the target name WITHOUT a chain record (under-poured, a break before
        the swap) — it is wiped and poured again (design §6, as it was)."""
        settings = get_settings()
        _seed_source(settings)
        garbage = sibling_db_path(settings.db_path, 1500)
        conn = sqlite3.connect(garbage)
        conn.execute("CREATE TABLE half_poured(x)")
        conn.commit()
        conn.close()
        _env(1500, monkeypatch)
        assert _run_plan() == "down"
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 1500
            assert conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'half_poured'"
            ).fetchone() is None


# --- DEF-6: slot_call for every slicing call ---------------------------------


class TestSplitSlotCall:
    def test_split_logs_slot_call_per_model_call(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A successful slicing writes slot_call (slot=summary, job=migration) with
        operation/model/call duration — as merge in the worker."""
        _env(1500, monkeypatch)
        settings = get_settings()
        _seed_source(settings)
        assert _run_plan() == "down"
        with caplog.at_level(logging.INFO, logger="app"):
            assert _service(FixedSummarizer()).process_batch() == 1
        calls = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "slot_call"
        ]
        assert len(calls) == 1  # one model call — one slot_call row
        record = calls[0]
        assert record.slot == "summary"
        assert record.job == "migration"
        assert record.note_id == 2
        assert record.operation == "split"
        assert record.model
        assert record.duration_ms >= 0


# --- DEF-7a: phase=split during the slicing -------------------------------------


class TestSplitPhaseHealth:
    def test_health_phase_split_during_slicing_done_after_drain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """pour after the pour → split with the first batch of the slicing (the state and
        /health) → done after the queue is drained (an empty run, as it was)."""
        _env(1500, monkeypatch)
        settings = get_settings()
        _seed_source(settings, long_ids=(2, 3))
        assert _run_plan() == "down"
        # 'pour' right after the pour (the state; a live worker under TestClient
        # could have taken a batch — the 'pour' phase is checked without the app).
        assert _migration_phase() == "pour"
        service = _service(FixedSummarizer())
        # The first batch: the slicing phase is visible in the state and /health (the second long
        # one stays waiting — the slicing is not over, done will not come).
        assert service.process_batch(limit=1) == 1
        assert _migration_phase() == "split"
        with TestClient(create_app()) as client:
            assert client.get("/health").json()["migration"]["phase"] == "split"
        # The second batch finishes the slicing; done is set by the next EMPTY run.
        assert service.process_batch() == 1
        assert _migration_phase() == "split"
        assert service.process_batch() == 0
        assert _migration_phase() == "done"
        with TestClient(create_app()) as client:
            assert client.get("/health").json()["migration"]["phase"] == "done"
