"""Operator registry mechanics (Phase 10, Step 6): grooming, rename, merge, delete.

Grooming (§5.7): an empty provisional list is cleaned automatically, empty
confirmed nodes and leaves with < NAMESPACE_GROOM_MIN_NOTES — signal only
(merge_candidates/empty_confirmed). Operator structural handles —
rename/merge_node/delete_node: all of them remap notes, default-note markup
(hint_path) and promotion verdicts — nothing is lost
(US-11). They work with leaves of depth 1..3 (lsb-0005-04).
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.namespaces import NamespaceError, NamespaceService
from app.storage.db import init_db, session, transaction


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _seed_note(settings, namespace: str, hint_path: str | None = None) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (text, namespace, hint_path, "
            "vector_status) VALUES (?, ?, ?, 'ok')",
            (f"заметка в {namespace}", namespace, hint_path),
        )
        return int(cursor.lastrowid or 0)


def _row(settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT namespace, hint_path, vector_status "
            "FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
    return dict(row)


def _verdict(settings, path: str):
    with session(settings) as conn:
        return conn.execute(
            "SELECT status, canonical_path FROM promotions WHERE hint_path = ?",
            (path,),
        ).fetchone()


class TestGroom:
    def test_empty_provisional_leaf_deleted(self, settings) -> None:
        """An empty provisional list is cleaned automatically (the system created it)."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/empty", "Никто не пришёл.", status="provisional")
        report = namespaces.groom()
        assert report["deleted"] == ["work/empty"]
        assert namespaces.get("work/empty") is None

    def test_empty_confirmed_leaf_not_deleted(self, settings) -> None:
        """An empty confirmed leaf is a signal, not a deletion (created by the operator).

        An empty work root also falls into the signal: it is the operator's, not
        provisional — it is not removed automatically (empty_confirmed signal).
        """
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/reserved", "Прибережён под будущий контент.")
        report = namespaces.groom()
        assert report["deleted"] == []
        assert set(report["empty_confirmed"]) == {"work", "work/reserved"}
        assert namespaces.get("work/reserved") is not None

    def test_leaf_below_minimum_is_merge_candidate(self, settings) -> None:
        """A leaf with < NAMESPACE_GROOM_MIN_NOTES (2) notes is a merge candidate."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/thin", "Маленький лист.")
        _seed_note(settings, "work/thin")
        report = namespaces.groom()
        assert report["merge_candidates"] == ["work/thin"]
        assert namespaces.get("work/thin") is not None  # untouched

    def test_provisional_with_minimum_stays(self, settings) -> None:
        """A provisional leaf with exactly 2 notes — within the norm, untouched."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/ok", "Норма.")
        _seed_note(settings, "work/ok")
        _seed_note(settings, "work/ok")
        report = namespaces.groom()
        assert report == {"deleted": [], "merge_candidates": [], "empty_confirmed": []}

    def test_empty_root_signaled_not_deleted(self, settings) -> None:
        """An empty root is a signal to the operator; roots are not removed automatically."""
        namespaces = NamespaceService(settings)
        namespaces.create("ghost", "Пустой корень.")
        report = namespaces.groom()
        assert report["empty_confirmed"] == ["ghost"]
        assert namespaces.get("ghost") is not None

    def test_default_never_reported(self, settings) -> None:
        """default is a system swap: grooming neither touches nor signals it."""
        report = NamespaceService(settings).groom()
        assert report == {"deleted": [], "merge_candidates": [], "empty_confirmed": []}


class TestRename:
    def test_rename_root_relocates_everything(self, settings) -> None:
        """Rename of a root: node + children + notes + hint_path + promotions."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020: сервисы HR.")
        namespaces.create("work/subo/deep", "Глубина 3.")
        note_leaf = _seed_note(settings, "work/subo")
        note_root = _seed_note(settings, "work")
        note_hint = _seed_note(settings, "default", hint_path="work")
        note_deep = _seed_note(settings, "default", hint_path="work/subo/deep")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/subo', 'merged', 'work/subo')"
            )
        renamed = namespaces.rename("work", "biz")
        assert renamed is not None and renamed["path"] == "biz"
        assert namespaces.get("biz/subo") is not None
        assert namespaces.get("work") is None
        for note_id, expected in ((note_leaf, "biz/subo"), (note_root, "biz")):
            with session(settings) as conn:
                row = conn.execute(
                    "SELECT namespace, vector_status FROM notes WHERE id = ?",
                    (note_id,),
                ).fetchone()
            assert row["namespace"] == expected
            assert row["vector_status"] == "pending"  # re-encoding of the partition
        with session(settings) as conn:
            hint = conn.execute(
                "SELECT hint_path FROM notes WHERE id = ?", (note_hint,)
            ).fetchone()
            deep = conn.execute(
                "SELECT hint_path FROM notes WHERE id = ?", (note_deep,)
            ).fetchone()
            verdict = _verdict(settings, "biz/subo")
        assert hint["hint_path"] == "biz"
        assert deep["hint_path"] == "biz/subo/deep"  # depth-3 descendants too
        assert verdict is not None  # domain and canonical moved, not lost

    def test_rename_leaf_relocates_hint_path(self, settings) -> None:
        """Rename of a leaf (depth 2): notes' namespace + hint_path of default notes."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020: сервисы HR.")
        note_leaf = _seed_note(settings, "work/subo")
        note_hint = _seed_note(settings, "default", hint_path="work/subo")
        namespaces.rename("work/subo", "work/sbos2020")
        with session(settings) as conn:
            row = conn.execute(
                "SELECT namespace FROM notes WHERE id = ?", (note_leaf,)
            ).fetchone()
            hint = conn.execute(
                "SELECT hint_path FROM notes WHERE id = ?", (note_hint,)
            ).fetchone()
        assert row["namespace"] == "work/sbos2020"
        assert hint["hint_path"] == "work/sbos2020"

    def test_rename_depth3_leaf_canonicalizes_hint_path(self, settings) -> None:
        """Rename of a depth-3 leaf: hint_path of default notes is canonicalized."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/proj", "Проект.")
        namespaces.create("work/proj/task", "Задача.")
        note_leaf = _seed_note(settings, "work/proj/task")
        note_hint = _seed_note(settings, "default", hint_path="work/proj/task")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/proj/task', 'merged', 'work/proj/task')"
            )
        namespaces.rename("work/proj/task", "work/proj/renamed")
        leaf = _row(settings, note_leaf)
        with session(settings) as conn:
            hint = conn.execute(
                "SELECT hint_path FROM notes WHERE id = ?", (note_hint,)
            ).fetchone()
            verdict = _verdict(settings, "work/proj/renamed")
        assert leaf["namespace"] == "work/proj/renamed"
        assert leaf["vector_status"] == "pending"
        assert hint["hint_path"] == "work/proj/renamed"  # canonicalized
        assert verdict is not None  # promotions follow the remap

    def test_rename_default_forbidden(self, settings) -> None:
        with pytest.raises(NamespaceError):
            NamespaceService(settings).rename("default", "misc")

    def test_rename_unknown_and_taken_fails(self, settings) -> None:
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("projects", "Личные проекты.")
        with pytest.raises(NamespaceError):
            namespaces.rename("ghost", "misc")
        with pytest.raises(NamespaceError):
            namespaces.rename("work", "projects")


class TestMergeNode:
    def test_merge_leaf_into_leaf_canonicalizes_hint(self, settings) -> None:
        """Merging a leaf (depth 2): hint_path is canonicalized to the target's full path."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020: сервисы HR.")
        namespaces.create("work/other", "Другой лист.")
        note_id = _seed_note(settings, "work/subo")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/subo', 'merged', 'work/subo')"
            )
        result = namespaces.merge_node("work/subo", "work/other")
        assert result == {"path": "work/subo", "into": "work/other", "moved": 1}
        assert namespaces.get("work/subo") is None
        with session(settings) as conn:
            row = _row(settings, note_id)
            verdict = _verdict(settings, "work/other")
            gone = _verdict(settings, "work/subo")
        assert row["namespace"] == "work/other"
        assert row["hint_path"] == "work/other"  # hint canonicalized to the target
        assert row["vector_status"] == "pending"
        # The source verdict migrated to the target's key (canonical_path too).
        assert verdict is not None and verdict["canonical_path"] == "work/other"
        assert gone is None

    def test_merge_leaf_into_root_nulls_hint(self, settings) -> None:
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020: сервисы HR.")
        note_id = _seed_note(settings, "work/subo")
        namespaces.merge_node("work/subo", "work")
        row = _row(settings, note_id)
        assert row["namespace"] == "work"
        assert row["hint_path"] is None  # "shared for the domain"

    def test_merge_depth3_canonicalizes_hint_path(self, settings) -> None:
        """Merging a depth-3 leaf: hint_path is canonicalized to the target's full path."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/proj", "Проект.")
        namespaces.create("work/proj/task", "Задача.")
        namespaces.create("work/proj/other", "Другой лист.")
        note_id = _seed_note(settings, "work/proj/task")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/proj/task', 'rejected', NULL)"
            )
        result = namespaces.merge_node("work/proj/task", "work/proj/other")
        assert result["moved"] == 1
        assert namespaces.get("work/proj/task") is None
        row = _row(settings, note_id)
        with session(settings) as conn:
            verdict = _verdict(settings, "work/proj/other")
            gone = _verdict(settings, "work/proj/task")
        assert row["namespace"] == "work/proj/other"
        assert row["hint_path"] == "work/proj/other"
        assert row["vector_status"] == "pending"
        assert verdict is not None and verdict["canonical_path"] is None
        assert gone is None  # the source key migrated into the target

    def test_no_note_loss_on_depth3_merge(self, settings) -> None:
        """Merging at depth 3 does not lose notes (vector-status pending preserved)."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/proj", "Проект.")
        namespaces.create("work/proj/task", "Задача.")
        namespaces.create("work/proj/other", "Другой лист.")
        ids = [_seed_note(settings, "work/proj/task") for _ in range(3)]
        namespaces.merge_node("work/proj/task", "work/proj/other")
        with session(settings) as conn:
            rows = conn.execute(
                "SELECT namespace, hint_path, vector_status FROM notes "
                "WHERE id IN (?, ?, ?)",
                (*ids,),
            ).fetchall()
        assert len(rows) == 3  # nothing lost
        assert all(r["namespace"] == "work/proj/other" for r in rows)
        assert all(r["hint_path"] == "work/proj/other" for r in rows)
        assert all(r["vector_status"] == "pending" for r in rows)

    def test_merge_conflicts(self, settings) -> None:
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020.")
        namespaces.create("projects", "Личные проекты.")
        with pytest.raises(NamespaceError):
            namespaces.merge_node("work/subo", "work/subo")  # into itself
        with pytest.raises(NamespaceError):
            namespaces.merge_node("work", "projects")  # a root — leaves only
        with pytest.raises(NamespaceError):
            namespaces.merge_node("ghost", "work")
        with pytest.raises(NamespaceError):
            namespaces.merge_node("work/subo", "ghost")


class TestDeleteNode:
    def test_delete_leaf_moves_notes_to_root(self, settings) -> None:
        """Deleting a leaf (depth 2): notes/verdicts → the parent root."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020.")
        note_id = _seed_note(settings, "work/subo")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/subo', 'merged', 'work/subo')"
            )
        result = namespaces.delete_node("work/subo")
        assert result == {"path": "work/subo", "moved": 1}
        assert namespaces.get("work/subo") is None
        row = _row(settings, note_id)
        with session(settings) as conn:
            verdict = _verdict(settings, "work")
            gone = _verdict(settings, "work/subo")
        assert row["namespace"] == "work"
        assert row["hint_path"] is None  # shared for the domain
        assert row["vector_status"] == "pending"
        assert verdict is not None and verdict["canonical_path"] == "work"
        assert gone is None  # the leaf verdict migrated to the parent

    def test_delete_depth3_leaf_moves_to_root(self, settings) -> None:
        """Deleting a depth-3 leaf: notes/verdicts → the domain root, hint NULL."""
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/proj", "Проект.")
        namespaces.create("work/proj/task", "Задача.")
        note_id = _seed_note(settings, "work/proj/task")
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status, canonical_path) "
                "VALUES ('work/proj/task', 'merged', 'work/proj/task')"
            )
        result = namespaces.delete_node("work/proj/task")
        assert result["moved"] == 1
        assert namespaces.get("work/proj/task") is None
        row = _row(settings, note_id)
        with session(settings) as conn:
            verdict = _verdict(settings, "work")
            gone = _verdict(settings, "work/proj/task")
        assert row["namespace"] == "work"  # domain root
        assert row["hint_path"] is None  # shared for the domain
        assert row["vector_status"] == "pending"
        assert verdict is not None and verdict["canonical_path"] == "work"
        assert gone is None

    def test_delete_empty_root_and_conflicts(self, settings) -> None:
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/subo", "СУБО 2020.")
        namespaces.create("ghost", "Пустой корень.")
        assert namespaces.delete_node("ghost") == {"path": "ghost", "moved": 0}
        with pytest.raises(NamespaceError):
            namespaces.delete_node("work")  # a root with children
        with pytest.raises(NamespaceError):
            namespaces.delete_node("default")
        with pytest.raises(NamespaceError):
            namespaces.delete_node("ghost")  # already deleted
        assert namespaces.get("work/subo") is not None  # subtree untouched
