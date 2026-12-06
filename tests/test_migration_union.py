"""LSBN-F-22, M3: union reads (search/get/list/dedup), writes to legacy,
migration abort, counter reconciliation.

tmp_path (test_env), no network: the descent 20000 -> 1500 with M1 primitives
(run_startup_migration), splitting — FixedSummarizer (the M2 pattern),
the union context — refresh_migration_context (in unit tests lifespan does not
start: a None context = zero overhead, checked explicitly).
"""

from __future__ import annotations

import pathlib

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services.migration import (
    MigrationService,
    abort_migration,
    legacy_visible_ids,
    migration_context,
    migration_health,
    refresh_migration_context,
)
from app.services.notes import (
    HINT_SOURCE_SPLIT,
    NoteService,
    NoteValidationError,
)
from app.services.search import SearchService
from app.storage.db import init_db, note_chars_limit, session, transaction
from app.storage.migration import (
    MIGRATION_NOTES_TABLE,
    read_chain,
    read_state,
    run_startup_migration,
    set_state_phase,
    sibling_db_path,
    startup_plan,
)
from fakes import FixedSummarizer

_LONG_PLAN = "длинный план миграции хранилища по шагам " * 120  # ~4400
_LONG_CHART = "чертёж заливки новой базы заметками по слоям " * 120
_LONG_TTL = "просроченный длинный чертёж с истёкшим таймером " * 120


def _env(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setenv("MAX_NOTE_CHARS", str(limit))
    get_settings.cache_clear()


# The process-wide union context is reset between tests by the autouse test_env
# (conftest): the holder outlives tests, the migration lifespan sets it.


def _seed_legacy(settings) -> None:
    """The former base (CHECK 20000): 2 short + 3 long (50 — TTL expired).

    The ids have headroom (10..50): after the pour the active base hands new
    notes max(id)+1 = 31 — outside the source ids; the collision is checked by
    a separate test with an explicit insert of id 20 (see TestAbort).
    """
    init_db(settings, note_chars=20000)
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes(id, text, title) VALUES "
            "(10, 'короткая заметка про ядро хранилища', 'Ядро')"
        )
        conn.execute(
            "INSERT INTO notes(id, text, title) VALUES (20, ?, 'Длинный план')",
            (_LONG_PLAN,),
        )
        conn.execute(
            "INSERT INTO notes(id, text, title) VALUES "
            "(30, 'вторая короткая заметка про поиск', 'Поиск')"
        )
        conn.execute(
            "INSERT INTO notes(id, text, title) VALUES (40, ?, 'Чертёж заливки')",
            (_LONG_CHART,),
        )
        conn.execute(
            "INSERT INTO notes(id, text, title, expires_at) "
            "VALUES (50, ?, 'Просроченный чертёж', '2020-01-01T00:00:00Z')",
            (_LONG_TTL,),
        )
        # The listing order is deterministic: note 20 is noticeably older than the rest.
        conn.execute(
            "UPDATE notes SET updated_at = '2020-01-01T00:00:00Z' WHERE id = 20"
        )
        # The production former base was served by the worker — the worker_jobs queue
        # exists there (created lazily at worker start, not by init_db); without it
        # /health does not read the queues after an abort (REST e2e).
        conn.execute(
            "CREATE TABLE IF NOT EXISTS worker_jobs ("
            "  id           INTEGER PRIMARY KEY,"
            "  slot         TEXT NOT NULL,"
            "  kind         TEXT NOT NULL,"
            "  note_id      INTEGER NOT NULL,"
            "  payload      TEXT,"
            "  status       TEXT NOT NULL DEFAULT 'pending',"
            "  created_at   TEXT NOT NULL DEFAULT "
            "    (strftime('%Y-%m-%dT%H:%M:%SZ','now')),"
            "  updated_at   TEXT NOT NULL DEFAULT "
            "    (strftime('%Y-%m-%dT%H:%M:%SZ','now')),"
            "  attempts     INTEGER NOT NULL DEFAULT 0,"
            "  last_outcome TEXT,"
            "  last_error   TEXT,"
            "  attention_at TEXT"
            ")"
        )


def _migrate_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full descent 20000 -> 1500 (pour + swap): the active base + the "waiting" ones."""
    settings = get_settings()
    _seed_legacy(settings)
    _env(monkeypatch, 1500)
    run_startup_migration(get_settings(), startup_plan(get_settings()))


def _service(summarizer: FixedSummarizer | None = None) -> MigrationService:
    settings = get_settings()
    return MigrationService(
        settings,
        summarizer=summarizer or FixedSummarizer(),
        notes=NoteService(settings),
    )


def _legacy_settings():
    return get_settings().model_copy(
        update={"db_path": sibling_db_path(get_settings().db_path, 20000)}
    )


def _statuses() -> dict[int, str]:
    with session(get_settings()) as conn:
        return {
            int(r["old_id"]): str(r["status"])
            for r in conn.execute(
                f"SELECT old_id, status FROM {MIGRATION_NOTES_TABLE}"
            )
        }


def _note_ids(results: list[dict]) -> list[int]:
    return [int(item["id"]) for item in results]


# --- union reads: search / search_title -------------------------------------


class TestSearchUnion:
    def test_union_finds_waiting_and_hides_split_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Search over both bases: "waiting" is visible from legacy, "split"/"expired"
        — not (the source is replaced by parts), fitting ones — without legacy duplicates."""
        _migrate_down(monkeypatch)
        search = SearchService(get_settings())
        # There is no context yet — the former base is invisible (zero overhead).
        assert migration_context() is None
        assert 20 not in _note_ids(search.search("длинный план")["results"])

        refresh_migration_context(get_settings())
        assert migration_context() is not None
        assert 20 in _note_ids(search.search("длинный план")["results"])
        # Split: 20/40 are split, 50 is expired — the sources are no longer served.
        assert _service().process_batch() == 3
        assert _statuses() == {20: "нарезана", 40: "нарезана", 50: "expired"}
        assert 20 not in _note_ids(search.search("длинный план")["results"])
        assert 40 not in _note_ids(search.search("чертёж заливки")["results"])
        assert 50 not in _note_ids(search.search("просроченный чертёж")["results"])
        # The split parts are available in the active base.
        assert search.search("самодостаточная часть")["results"]
        # A fitting note is met exactly once: it is poured into both bases,
        # the fuse_rrf merge joins it by id (no legacy duplicates).
        core = search.search("короткая заметка про ядро")["results"]
        assert _note_ids(core).count(10) == 1

    def test_title_search_union(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Title search is a union too: the title of a "waiting" note lives in legacy."""
        _migrate_down(monkeypatch)
        search = SearchService(get_settings())
        assert 20 not in _note_ids(search.search_title("длинный план")["results"])
        refresh_migration_context(get_settings())
        assert 20 in _note_ids(search.search_title("длинный план")["results"])
        # A poured note — without a duplicate.
        core = search.search_title("ядро")["results"]
        assert _note_ids(core).count(10) == 1

    def test_union_context_gates_on_phase(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """phase=done/aborted — the union is off (a None context)."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        assert migration_context() is not None  # phase=pour
        with session(get_settings()) as conn, transaction(conn):
            set_state_phase(conn, "done")
        refresh_migration_context(get_settings())
        assert migration_context() is None
        with session(get_settings()) as conn, transaction(conn):
            set_state_phase(conn, "aborted")
        refresh_migration_context(get_settings())
        assert migration_context() is None

    def test_job_flips_phase_done_when_drained(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Phase 7: the split queue is empty -> the job sets phase=done, the union is off."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        assert _service().process_batch() == 3  # 20/40 are split, 50 is expired
        assert _service().process_batch() == 0  # an empty run — the collapse
        with session(get_settings()) as conn:
            state = read_state(conn)
        assert state is not None and state["phase"] == "done"
        assert migration_context() is None
        # There is nothing to abort after the collapse — a soft refusal.
        assert abort_migration(get_settings())["aborted"] is False


# --- union reads: get / list -------------------------------------------------


class TestGetListUnion:
    def test_get_fallback_to_legacy_and_split_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """get: a fallback by id into legacy; after "split" the source is not served."""
        _migrate_down(monkeypatch)
        notes = NoteService(get_settings())
        assert notes.get([20])["notes"] == []  # without a context legacy is invisible
        refresh_migration_context(get_settings())
        found = notes.get([10, 20, 30])
        assert [note["id"] for note in found["notes"]] == [10, 20, 30]
        assert found["notes"][1]["text"] == _LONG_PLAN
        assert found["notes"][1]["chars"] == len(_LONG_PLAN)
        _service().process_batch()  # 20/40 are split, 50 is expired
        gone = notes.get([20])
        assert gone["notes"] == []
        assert "memory_list" in gone["hint"]

    def test_list_merges_pages_and_totals(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """list: a merge by updated_at, total = the sum of both bases, pagination."""
        _migrate_down(monkeypatch)
        notes = NoteService(get_settings())
        assert notes.list(limit=50)["total"] == 2  # without a context there is no legacy
        refresh_migration_context(get_settings())
        whole = notes.list(limit=50)
        assert whole["total"] == 5
        assert [item["id"] for item in whole["items"]] == [50, 40, 30, 10, 20]
        assert whole["items"][-1]["id"] == 20  # the oldest one — from legacy
        page = notes.list(limit=3, offset=3)
        assert page["total"] == 5 and page["has_more"] is False
        assert [item["id"] for item in page["items"]] == [10, 20]
        # 20/40 are split, 50 is expired: the legacy page is empty, total = the active one.
        _service().process_batch()
        after = notes.list(limit=50)
        assert after["total"] == 6  # 10, 30 + 2 parts each from 20 and 40
        ids = [item["id"] for item in after["items"]]
        assert 20 not in ids and 40 not in ids

    def test_legacy_visible_ids_exclude_shadowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A shadowed id (the active base gave it to a new note) is not visible."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        assert legacy_visible_ids(get_settings()) == {20, 40, 50}
        with session(get_settings()) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO notes(id, text, title) VALUES "
                "(20, 'новая заметка на чужом id', 'Тень')"
            )
        assert legacy_visible_ids(get_settings()) == {40, 50}


# --- dedup and writes: both bases / the route into legacy -----------------------


class TestDedupAndWrites:
    def test_save_duplicate_of_waiting_source_soft_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Re-saving of a long source during the descent — a soft refusal:
        the validation of the ACTIVE limit (env) runs before the dedup (LSBN-T-26). The text
        of the "waiting" note 40 lives only in legacy and is longer than the active
        limit — it cannot be saved again; edits go to the former base
        via update (see test_update_delete_route_to_legacy)."""
        _migrate_down(monkeypatch)
        notes = NoteService(get_settings())
        # The active path is intact: a duplicate of a poured note is found in the active base.
        core = notes.save("короткая заметка про ядро хранилища")
        assert core["duplicated"] is True and core["id"] == 10
        refresh_migration_context(get_settings())
        with pytest.raises(NoteValidationError):
            notes.save(_LONG_CHART)
        # There is no insert — the source is still absent from the active base.
        with session(get_settings()) as conn:
            assert (
                conn.execute("SELECT COUNT(*) c FROM notes WHERE id = 40").fetchone()["c"]
                == 0
            )

    def test_update_delete_route_to_legacy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Editing/deleting a "waiting" note goes to the former base; after
        "split" — a soft refusal with a hint."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        notes = NoteService(get_settings())
        # The text is longer than the soft limit of the active base: the ceiling is the legacy CHECK.
        long_edit = "поправленный длинный план миграции хранилища " * 100
        assert len(long_edit) > 1500
        assert notes.update(20, text=long_edit) == {
            "id": 20,
            "updated": True,
            "summary_pending": True,
        }
        with session(get_settings()) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM notes WHERE id = 20"
            ).fetchone()[0] == 0  # not in the active base
        with session(_legacy_settings()) as legacy:
            assert str(
                legacy.execute("SELECT text FROM notes WHERE id = 20").fetchone()[0]
            ) == long_edit
        assert notes.delete(20)["deleted"] is True
        with session(_legacy_settings()) as legacy:
            assert legacy.execute(
                "SELECT deleted_at FROM notes WHERE id = 20"
            ).fetchone()[0] is not None
        # After the splitting the source is closed for editing and deletion.
        _service().process_batch()
        update_outcome = notes.update(40, text="любой текст")
        assert update_outcome["updated"] is False
        assert update_outcome["hint"] == HINT_SOURCE_SPLIT
        delete_outcome = notes.delete(40)
        assert delete_outcome["deleted"] is False
        assert delete_outcome["hint"] == HINT_SOURCE_SPLIT


# --- abort and reconciliation --------------------------------------------------


class TestAbort:
    def test_abort_returns_delta_and_stays_on_previous_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Abort: the delta is returned, the parts and the shadowed ids are not; the service stays on the
        former base; a restart with the same env does not migrate again."""
        _migrate_down(monkeypatch)
        notes = NoteService(get_settings())
        saved = notes.save("написано после миграции", title="Послемиграционное")
        assert saved["stored"] is True
        post_id = int(saved["id"])  # 31: outside the source ids (20/40/50)
        # Splitting runs partially: 20 is split, 40/50 still wait — there is something for the abort
        # to stop (after a complete drain the job sets done itself).
        assert _service().process_batch(limit=1) == 1
        assert _statuses()[20] == "нарезана"
        refresh_migration_context(get_settings())
        assert migration_context() is not None

        outcome = abort_migration(get_settings())
        assert outcome["aborted"] is True
        assert outcome["phase"] == "aborted"
        assert outcome["prev_file"] == "notes.20000.db"
        assert outcome["counters"]["kept_parts"] == 2  # note 20 parts not poured

        # The service is on the former base (CHECK 20000), the union is off.
        assert migration_context() is None
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 20000
            rows = {
                int(r["id"]): str(r["text"])
                for r in conn.execute("SELECT id, text FROM notes")
            }
            state = read_state(conn)
            assert conn.execute(
                f"SELECT COUNT(*) FROM {MIGRATION_NOTES_TABLE}"
            ).fetchone()[0] == 0  # the split queue in the former base is empty
        # Everything came back intact, the delta (a new note) was poured.
        assert set(rows) == {10, 20, 30, 40, 50, post_id}
        assert rows[20] == _LONG_PLAN
        assert rows[40] == _LONG_CHART
        assert rows[post_id] == "написано после миграции"
        assert state is not None and state["phase"] == "aborted"
        # The new base is not deleted.
        assert pathlib.Path(
            sibling_db_path(get_settings().db_path, 1500)
        ).is_file()
        # A repeated abort — already aborted.
        assert abort_migration(get_settings())["aborted"] is False
        # A restart with the same env (1500) on top of CHECK 20000 does NOT migrate again.
        plan = startup_plan(get_settings())
        assert plan["mode"] == "none" and plan.get("aborted") is True

    def test_abort_leaves_shadowed_new_note_in_kept_base(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A delta note whose id coincided with a source id (max+1) is not poured:
        an upsert would overwrite the original of the former base. It stays in the leaving file."""
        _migrate_down(monkeypatch)
        with session(get_settings()) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO notes(id, text, title) VALUES "
                "(20, 'коллизия на чужом id', 'Тень')"
            )
        assert _service().process_batch(limit=1) == 1  # 20 is split, 40/50 wait
        assert abort_migration(get_settings())["aborted"] is True
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 20000
            assert str(
                conn.execute("SELECT text FROM notes WHERE id = 20").fetchone()[0]
            ) == _LONG_PLAN  # the original is not overwritten

    def test_rest_abort_and_health_migration(
        self, monkeypatch: pytest.MonkeyPatch, test_env: dict
    ) -> None:
        """REST e2e: /health.migration during pour, POST /migration/abort, phase."""
        settings = get_settings()
        _seed_legacy(settings)
        _env(monkeypatch, 1500)
        headers = {"Authorization": f"Bearer {test_env['MCP_AUTH_TOKEN']}"}
        with TestClient(create_app()) as client:
            health = client.get("/health").json()
            # The startup phase: "pour" before the first job batch, "split" — as soon as
            # it took work (DEF-7a); both are valid before the abort (a live worker
            # under TestClient may manage to take a batch).
            assert health["migration"]["phase"] in ("pour", "split")
            assert health["migration"]["counters"] == {
                "old_total": 5,
                "poured": 2,
                "split_notes": 0,
                "parts": 0,
                "quarantine": 0,
                "expired": 0,
                "waiting": 3,
                "attention": 0,
            }
            assert health["migration"]["invariant_ok"] is True
            aborted = client.post("/migration/abort", headers=headers)
            assert aborted.status_code == 200
            assert aborted.json()["aborted"] is True
            health = client.get("/health").json()
            assert health["migration"]["phase"] == "aborted"
            assert health["notes_count"] == 5
        assert startup_plan(get_settings())["mode"] == "none"


class TestHealthCounters:
    def test_counters_and_invariant_after_split(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reconciliation (the pilot decision — the counters live in the NOTES) and the invariant."""
        _migrate_down(monkeypatch)
        assert _service().process_batch() == 3
        block = migration_health(get_settings())
        # Phase "split" while the queue is not drained (DEF-7a); done is set by
        # an empty job run.
        assert block["phase"] == "split"
        assert block["counters"] == {
            "old_total": 5,
            "poured": 2,  # notes 10 and 30 — poured 1:1
            "split_notes": 2,  # 20 and 40
            "parts": 4,  # 2 parts each by FixedSummarizer
            "quarantine": 0,
            "expired": 1,  # 50
            "waiting": 0,
            "attention": 0,
        }
        assert block["invariant_ok"] is True
        # The invariant in plain words: old_total = poured + split + waiting + quarantine
        # + expired + attention.
        c = block["counters"]
        assert c["old_total"] == (
            c["poured"]
            + c["split_notes"]
            + c["waiting"]
            + c["quarantine"]
            + c["expired"]
            + c["attention"]
        )

    def test_reverse_health_block_is_interpretable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DEF-7b (LSBN-D-11): after the return upwards the block is honestly marked
        reverse — the forward pour is absent, the delta rows and the not-poured
        parts are called by their names, the forward invariant is not computed."""
        _migrate_down(monkeypatch)
        _env(monkeypatch, 20000)  # raise the target back — a return along the chain
        plan = startup_plan(get_settings())
        assert plan["mode"] == "up_chain"
        run_startup_migration(get_settings(), plan)
        block = migration_health(get_settings())
        assert block["direction"] == "reverse"
        assert block["phase"] == "done"
        c = block["counters"]
        assert c["poured"] is None  # the forward pour counter does not exist
        assert c["poured_rows"] > 0  # rows of ALL tables of the delta
        assert c["kept_parts"] == 0  # a descent without splitting — no parts
        assert block["invariant_ok"] is None

    def test_forward_health_block_is_marked_forward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The forward direction: direction=forward, the reverse-mode fields do not appear."""
        _migrate_down(monkeypatch)
        block = migration_health(get_settings())
        assert block["direction"] == "forward"
        assert "poured_rows" not in block["counters"]
        assert "kept_parts" not in block["counters"]
        assert block["invariant_ok"] is True

    def test_quarantine_counts_and_keeps_phase(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The quarantine is visible in the counters, the phase stays split (the queue is not empty)."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        summarizer.split_mode = "incomplete"
        assert _service(summarizer).process_batch() == 3  # 20/40 quarantined + 50 expired
        block = migration_health(get_settings())
        assert block["counters"]["quarantine"] == 2
        assert block["counters"]["split_notes"] == 0
        assert block["counters"]["expired"] == 1
        assert block["invariant_ok"] is True
        # The job does not collapse the migration: the quarantine is still work (DEF-7a:
        # the split phase is "split", done comes only after the queue is drained).
        with session(get_settings()) as conn:
            assert read_state(conn)["phase"] == "split"


# --- the id range reserve (design §8.1) -----------------------------------------


class TestIdFloor:
    def test_floor_in_state_and_new_ids_above_legacy_max(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """id_floor (= MAX(id) of the former base + 1) lives in state; new notes
        and split parts get ids strictly above the former range."""
        _migrate_down(monkeypatch)
        with session(get_settings()) as conn:
            assert read_state(conn)["id_floor"] == 51  # max of the former (50) + 1
        refresh_migration_context(get_settings())
        ctx = migration_context()
        assert ctx is not None and ctx.id_floor == 51
        notes = NoteService(get_settings())
        assert int(notes.save("заметка после перелива", title="Дельта")["id"]) > 50
        with session(get_settings()) as conn:
            before = {int(r["id"]) for r in conn.execute("SELECT id FROM notes")}
        assert _service().process_batch() == 3  # 20/40 are split, 50 is expired
        with session(get_settings()) as conn:
            after = {int(r["id"]) for r in conn.execute("SELECT id FROM notes")}
        parts = after - before
        assert len(parts) == 4  # 2 parts each by FixedSummarizer from 20 and 40
        assert all(part_id > 50 for part_id in parts)

    def test_union_sees_new_note_and_waiting_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """There is no shadowing: get/search see both the new note and the waiting source."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        notes = NoteService(get_settings())
        search = SearchService(get_settings())
        new_id = int(notes.save("резерв диапазона идентификаторов")["id"])
        found = notes.get([new_id, 20])
        assert [note["id"] for note in found["notes"]] == [new_id, 20]
        assert new_id in _note_ids(
            search.search("резерв диапазона идентификаторов")["results"]
        )
        assert 20 in _note_ids(search.search("длинный план")["results"])
        # Not a single old_id of the waiting sources is shadowed.
        assert legacy_visible_ids(get_settings()) == {20, 40, 50}

    def test_abort_returns_new_notes_and_sources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """New notes reach the collision zone and above (without the reserve the 10th one
        would get id 40 == the old_id of a waiting source and would be lost on
        abort); the abort returns both them and the sources intact."""
        _migrate_down(monkeypatch)
        refresh_migration_context(get_settings())
        notes = NoteService(get_settings())
        new_ids: list[int] = []
        for n in range(10):
            outcome = notes.save(f"дельта при живой миграции номер {n}")
            assert outcome["stored"] is True
            new_ids.append(int(outcome["id"]))
        assert all(note_id > 50 for note_id in new_ids)
        assert _service().process_batch(limit=1) == 1  # 20 is split, 40/50 wait
        assert abort_migration(get_settings())["aborted"] is True
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 20000
            rows = {
                int(r["id"]): str(r["text"])
                for r in conn.execute("SELECT id, text FROM notes")
            }
        for n, note_id in enumerate(new_ids):
            assert rows[note_id] == f"дельта при живой миграции номер {n}"
        assert rows[20] == _LONG_PLAN
        assert rows[40] == _LONG_CHART


class TestAwayNameCollision:
    """The away-name collision on swap (LSBN-D-12, a 3.4.1 acceptance find).

    The "down-up" cycle leaves a sibling base with the same CHECK as
    the active one; earlier the second return ran into "the former base name is taken
    by a foreign file" (fail-closed). Now the name of the leaving base is decided BEFORE
    the pour: a taken name gets the `.away` suffix, the bases are not deleted,
    the chain documents the actual name.
    """

    @staticmethod
    def _cycle_base(monkeypatch: pytest.MonkeyPatch) -> None:
        """Seed a base and walk down-up-down (the collision is ready)."""
        settings = get_settings()
        init_db(settings, note_chars=20000)
        with session(settings) as conn, transaction(conn):
            for i in range(3):
                conn.execute(
                    "INSERT INTO notes(text, title) VALUES (?, ?)",
                    ("длинный текст миграции туда и обратно " * 120, f"n{i}"),
                )
            conn.execute(
                "INSERT INTO notes(text, title) VALUES ('короткий', 'k')"
            )
        _env(monkeypatch, 1500)
        run_startup_migration(get_settings(), startup_plan(get_settings()))
        _env(monkeypatch, 20000)
        run_startup_migration(get_settings(), startup_plan(get_settings()))
        _env(monkeypatch, 1500)
        run_startup_migration(get_settings(), startup_plan(get_settings()))

    def test_second_up_survives_same_check_orphan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second raise with the leaving base name taken: the .away suffix."""
        self._cycle_base(monkeypatch)
        settings = get_settings()
        occupied = sibling_db_path(settings.db_path, 1500)
        assert pathlib.Path(occupied).is_file()  # a sibling base with the same CHECK
        _env(monkeypatch, 20000)
        plan = startup_plan(get_settings())
        assert plan["mode"] == "up_chain"
        run_startup_migration(get_settings(), plan)  # earlier — MigrationError
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 20000
        # The foreign file is untouched; the leaving base is under a free name.
        assert pathlib.Path(occupied).is_file()
        assert pathlib.Path(occupied + ".away").is_file()
        with session(get_settings()) as conn:
            chain_files = [entry["file"] for entry in read_chain(conn)]
        assert "notes.1500.db.away" in chain_files

    def test_abort_survives_same_check_orphan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An abort with the leaving base name taken does not crash (D-12):
        the leaving base goes under .away, the service stays on the former one."""
        self._cycle_base(monkeypatch)
        settings = get_settings()
        occupied = sibling_db_path(settings.db_path, 1500)
        outcome = abort_migration(get_settings())
        assert outcome["aborted"] is True
        # The active base is the former one (CHECK 20000); the foreign file is intact,
        # the leaving split base is under a free name.
        with session(get_settings()) as conn:
            assert note_chars_limit(conn) == 20000
        assert pathlib.Path(occupied).is_file()
        assert pathlib.Path(occupied + ".away").is_file()
        # A restart with the same env: the migration is not resumed (aborted).
        _env(monkeypatch, 1500)
        assert startup_plan(get_settings()).get("aborted") is True
