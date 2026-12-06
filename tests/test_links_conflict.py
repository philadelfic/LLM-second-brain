"""LSBN-F-28 P-1: the `conflict` link kind surfaces (FR-28.1, FR-28.9).

The storage writer and the stickiness live in test_links_judged_pair.py
(LSBN-F-31 P-4, the same contract). This file covers the F-28-specific
surfaces:

* the environment map (LSBN-F-16) serves a `conflict` neighbor even in the
  OWN namespace (a dedup pair is same-namespace by construction) with
  `total` of the same filter - and the relaxation is `conflict`-only (a
  same-namespace mechanical row stays hidden, the map's old contract);
* `related()` is untouched: a conflict pair (always same-namespace) is not
  served there and the element shape is the former one;
* `conflicts()` - the `memory_get` hint's source: `{id, title}` of both
  sides, no namespace cutoff, trash excluded, freshness then the smaller id;
* the split's priority upsert (`_kind_upsert`) knows the judged priority in
  BOTH CASE arms (FR-28.1): a `conflict` operand must never fall into
  ELSE 1, where a mechanical candidate would downgrade it;
* the functional split case: a stored conflict row survives
  `merge_into_parts` with its kind and spawns no judged copies on parts.

Nobody calls the models: the rows go in by direct SQL, the vectors are set
explicitly.
"""

from __future__ import annotations

import inspect

import pytest

from app.config import Settings, get_settings
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.storage.db import init_db, session, transaction

DIM = 8
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _vec(cosine: float) -> list[float]:
    """A unit vector with the given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB with the nodes work/projects and same-namespace note pairs."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    with session(settings) as conn, transaction(conn):
        # 1-2: the same-namespace conflict pair (the dedup construction);
        # 3: another node - a cross-namespace neighbor for the `related` shape;
        # 4: the second conflict side of note 1 (the order test).
        for note_id, title, namespace, text in (
            (1, "Раннее", "default", "слот на .113 занят до вечера"),
            (2, "Позднее", "default", "слот на .109 занят до вечера"),
            (3, "Сосед", "work", "заметка другого узла"),
            (4, "Свежее", "default", "ещё одна заметка про слоты"),
        ):
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, vector_status) "
                "VALUES (?, ?, ?, ?, 'ok')",
                (note_id, title, text, namespace),
            )
        # Ready vectors: the level-0 pool of note 1 (KNN) serves note 3
        # (cross-namespace, cosine 0.9); note 2 is cut by its own namespace.
        from app.storage import vectors

        vectors.upsert(conn, 1, SOURCE, "default")
        vectors.upsert(conn, 2, _vec(0.9), "default")
        vectors.upsert(conn, 3, _vec(0.9), "work")
        vectors.upsert(conn, 4, _vec(0.4), "default")
    return settings


def _add_link(
    settings: Settings, note_a: int, note_b: int, kind: str, score: float | None = None
) -> None:
    """A `links` row by direct SQL + the `links_at` marker (as in test_links_map)."""
    first, second = sorted((note_a, note_b))
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) VALUES (?, ?, ?, ?)",
            (first, second, kind, score),
        )
        conn.execute(
            "UPDATE notes SET links_at = '2026-01-01T00:00:00Z' WHERE id IN (?, ?)",
            (first, second),
        )


def _touch(settings: Settings, note_id: int, updated_at: str) -> None:
    """The note's freshness - the order tie-break (`updated_at DESC`)."""
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET updated_at = ? WHERE id = ?", (updated_at, note_id))


def _soft_delete(settings: Settings, note_id: int) -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET deleted_at = '2026-01-02T00:00:00Z' WHERE id = ?",
            (note_id,),
        )


def test_map_shows_conflict_neighbor_in_own_namespace(settings: Settings) -> None:
    """FR-28.9: a same-namespace `conflict` row is a map row, `total` counts it."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    service = LinksService(settings)
    data = service.neighborhood(1, "1", 8, 0)
    assert data["level_used"] == 1
    assert data["total"] == 1
    assert data["neighbors"] == [
        {"id": 2, "title": "Позднее", "namespace": "default", "kind": "conflict"}
    ]
    # The other side reads the same pair both ways.
    reverse = service.neighborhood(2, "1", 8, 0)
    assert reverse["total"] == 1
    assert reverse["neighbors"][0]["id"] == 1
    assert reverse["neighbors"][0]["kind"] == "conflict"


def test_map_relaxation_is_conflict_only(settings: Settings) -> None:
    """A same-namespace MECHANICAL row stays hidden (the former map contract):
    only the judged `conflict` kind crosses the own-namespace cutoff."""
    _add_link(settings, 1, 2, "cosine", 0.99)
    service = LinksService(settings)
    data = service.neighborhood(1, "1", 8, 0)
    assert data == {"neighbors": [], "level_used": 1, "total": 0}
    # `auto` falls back to level 0 - the level-1 filter served nothing, as before.
    auto = service.neighborhood(1, "auto", 8, 0)
    assert auto["level_used"] == 0


def test_related_hides_conflict_pair_and_keeps_shape(settings: Settings) -> None:
    """OQ-5: `related()` (other nodes only) does not serve the conflict pair;
    the element shape is the former `{id, title, namespace, chars}`."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    _add_link(settings, 1, 3, "mention")
    service = LinksService(settings)
    related = service.related(1)
    assert related == [
        {"id": 3, "title": "Сосед", "namespace": "work", "chars": len("заметка другого узла")}
    ]


def test_conflicts_lists_both_sides_id_title(settings: Settings) -> None:
    """FR-28.10's source: `{id, title}` of the other side, both ways, no text."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    service = LinksService(settings)
    assert service.conflicts(1) == [{"id": 2, "title": "Позднее"}]
    assert service.conflicts(2) == [{"id": 1, "title": "Раннее"}]


def test_conflicts_order_fresh_then_lower_id(settings: Settings) -> None:
    """Several conflicts: freshness first, then the smaller id; trash is cut."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    _add_link(settings, 1, 4, "conflict", 0.8)
    _touch(settings, 2, "2026-01-01T00:00:00Z")  # 4 is fresher - first
    service = LinksService(settings)
    assert [item["id"] for item in service.conflicts(1)] == [4, 2]
    _soft_delete(settings, 4)
    assert [item["id"] for item in service.conflicts(1)] == [2]
    assert service.conflicts(4) == []  # the trash note itself gets nothing


def test_conflicts_empty_without_rows(settings: Settings) -> None:
    service = LinksService(settings)
    assert service.conflicts(1) == []


def test_auto_falls_back_when_level1_only_conflicts(settings: Settings) -> None:
    """The review fix: a lone same-namespace conflict row does NOT silence
    the `auto` map level - the F-16 contract is "like related": with the
    strict cutoffs that is "no links", so `auto` serves the level-0 pool
    (the cross-namespace neighbor is visible, level_used=0)."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    service = LinksService(settings)
    data = service.neighborhood(1, "auto", 8, 0)
    assert data["level_used"] == 0
    assert [item["id"] for item in data["neighbors"]] == [3]
    assert data["total"] == 1
    # The strict level stays honest: the conflict IS on level 1.
    strict = service.neighborhood(1, "1", 8, 0)
    assert strict["total"] == 1
    assert strict["neighbors"][0]["kind"] == "conflict"


def test_auto_keeps_level1_when_cross_node_rows_exist(settings: Settings) -> None:
    """A cross-namespace row keeps the map on level 1 - the conflict rides
    along (priority order: conflict first)."""
    _add_link(settings, 1, 2, "conflict", 0.9)
    _add_link(settings, 1, 3, "mention")
    service = LinksService(settings)
    data = service.neighborhood(1, "auto", 8, 0)
    assert data["level_used"] == 1
    assert data["total"] == 2
    assert [(item["id"], item["kind"]) for item in data["neighbors"]] == [
        (2, "conflict"),
        (3, "mention"),
    ]


def test_kind_upsert_case_knows_conflict() -> None:
    """FR-28.1's grep criterion, locked in code: BOTH CASE arms of the split's
    priority upsert rank `conflict` at 5 - a conflict operand never lands in
    ELSE 1, where a mechanical candidate would downgrade it."""
    source = inspect.getsource(NoteService.merge_into_parts)
    assert source.count("WHEN 'conflict' THEN 5") == 2


def test_merge_parts_keep_conflict_row_intact(settings: Settings) -> None:
    """The split does not smooth the conflict away: the original (1,2) row
    keeps kind='conflict', the parts earn no judged copy and no downgrade."""
    from app.storage import vectors

    _add_link(settings, 1, 2, "conflict", 0.9)
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, 2, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "default")
    result = NoteService(settings).merge_into_parts(
        older_id=1,
        newer_id=3,
        parts=[("Часть одна", "текст первой части"), ("Часть две", "текст второй")],
    )
    part_ids = [int(item["id"]) for item in result["parts"]]
    assert len(part_ids) == 2
    with session(settings) as conn:
        original = conn.execute(
            "SELECT kind FROM links WHERE note_a = 1 AND note_b = 2"
        ).fetchone()
        part_rows = conn.execute(
            "SELECT note_a, note_b, kind FROM links "
            "WHERE note_a IN (?, ?) OR note_b IN (?, ?)",
            (*part_ids, *part_ids),
        ).fetchall()
    assert original is not None
    assert original["kind"] == "conflict"
    # The parts carry only their own mention links to the sources - no judged
    # kind, no (part, 2) row at all (the judged kinds are not inherited).
    assert all(row["kind"] == "mention" for row in part_rows)
    assert all(
        row["note_b"] not in part_ids or row["note_a"] not in (2,)
        for row in part_rows
    )
