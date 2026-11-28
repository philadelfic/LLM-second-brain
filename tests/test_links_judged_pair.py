"""LSBN-F-31 P-4: the judged link kinds (`conflict`/`related`) and the writer.

What is covered: `store_judged_pair` writes exactly one row in the canonical
order `note_a < note_b`, does not spawn rows on a repeat, RAISES an existing
`cosine` row to the judged kind and never downgrades; a foreign kind is a
`ValueError` before any write; `links_at` is untouched. The STICKINESS (the
F-28 contract, mandatory here after the 28.11 spec correction - priority
alone does NOT save a pair): a judged row survives `compute_for_note` of BOTH
notes even when no mechanical side confirms the pair and the cosine is
computable; the control (an unconfirmed `cosine` pair still dies) keeps the
old deletion behavior. The guard test on `_KIND_PRIORITY` keeps the KeyError
regression away.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.links import LinksService, _KIND_PRIORITY
from app.storage import vectors
from app.storage.db import init_db, session, transaction

DIM = 8  # a small dimension: the cosines are set explicitly by vector
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _vec(cosine: float) -> list[float]:
    """A unit vector with the given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def seeded(monkeypatch: pytest.MonkeyPatch):
    """Notes 1 and 2 with ready vectors of a LOW cosine (0.5 < 0.70): no
    mechanical rule confirms the pair - only the judge's row can hold it."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    init_db(get_settings())
    settings = get_settings()
    with session(settings) as conn, transaction(conn):
        for note_id, title, text in (
            (1, "Alpha", "заметка про реестр контуров"),
            (2, "Beta", "заметка про планировщик очередей"),
            (3, "Gamma", "заметка про контрольный косинус"),
        ):
            conn.execute(
                "INSERT INTO notes "
                "(id, title, text, namespace, vector_status) "
                "VALUES (?, ?, ?, 'default', 'ok')",
                (note_id, title, text),
            )
        vectors.upsert(conn, 1, SOURCE, "default")
        vectors.upsert(conn, 2, _vec(0.5), "default")
        vectors.upsert(conn, 3, _vec(0.5), "default")
    return settings


def _row(settings, note_a: int, note_b: int):
    with session(settings) as conn:
        return conn.execute(
            "SELECT note_a, note_b, kind, score FROM links "
            "WHERE note_a = ? AND note_b = ?",
            (note_a, note_b),
        ).fetchone()


def _all_rows(settings) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT note_a, note_b, kind, score FROM links ORDER BY note_a, note_b"
        ).fetchall()


def test_kind_priority_guard_has_both_judged_kinds() -> None:
    """The KeyError guard: `_merge_kind`/`_prefer` index the dict directly."""
    assert _KIND_PRIORITY["conflict"] == 5
    assert _KIND_PRIORITY["related"] == 4
    # Above every mechanical kind.
    assert _KIND_PRIORITY["conflict"] > _KIND_PRIORITY["mention"]
    assert _KIND_PRIORITY["related"] > _KIND_PRIORITY["mention"]


def test_store_writes_one_canonical_row(seeded) -> None:
    service = LinksService(seeded)
    service.store_judged_pair(2, 1, "conflict", 0.7)  # the reverse order on purpose
    rows = _all_rows(seeded)
    assert len(rows) == 1
    assert (rows[0]["note_a"], rows[0]["note_b"]) == (1, 2)
    assert rows[0]["kind"] == "conflict"
    assert rows[0]["score"] == pytest.approx(0.7)


def test_store_twice_still_one_row(seeded) -> None:
    service = LinksService(seeded)
    service.store_judged_pair(1, 2, "conflict", 0.7)
    service.store_judged_pair(1, 2, "conflict", 0.9)
    rows = _all_rows(seeded)
    assert len(rows) == 1
    # Equal priority: the fresh verdict wins and refreshes the score.
    assert rows[0]["score"] == pytest.approx(0.9)


def test_cosine_row_is_raised_to_conflict(seeded) -> None:
    with session(seeded) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) VALUES (1, 2, 'cosine', 0.5)"
        )
    service = LinksService(seeded)
    service.store_judged_pair(1, 2, "conflict", 0.8)
    row = _row(seeded, 1, 2)
    assert row["kind"] == "conflict"
    assert row["score"] == pytest.approx(0.8)


def test_conflict_is_never_downgraded_to_related(seeded) -> None:
    service = LinksService(seeded)
    service.store_judged_pair(1, 2, "conflict", 0.8)
    service.store_judged_pair(1, 2, "related", 0.4)
    row = _row(seeded, 1, 2)
    assert row["kind"] == "conflict"
    assert row["score"] == pytest.approx(0.8)


def test_foreign_kind_is_value_error(seeded) -> None:
    service = LinksService(seeded)
    with pytest.raises(ValueError, match="nosuch"):
        service.store_judged_pair(1, 2, "nosuch", 0.5)
    assert _all_rows(seeded) == []


def test_store_does_not_reset_links_at(seeded) -> None:
    with session(seeded) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET links_at = '2026-01-01T00:00:00Z' WHERE id IN (1, 2)"
        )
    LinksService(seeded).store_judged_pair(1, 2, "related", 0.4)
    with session(seeded) as conn:
        stamps = conn.execute(
            "SELECT id, links_at FROM notes WHERE id IN (1, 2) ORDER BY id"
        ).fetchall()
    assert [stamp["links_at"] for stamp in stamps] == [
        "2026-01-01T00:00:00Z",
        "2026-01-01T00:00:00Z",
    ]


def test_judged_pair_survives_recompute_of_both_notes(seeded) -> None:
    """The 28.11 spec correction: stickiness, not priority, holds the row.

    The pair's cosine (0.5) is below LINK_COSINE_THRESHOLD (0.70), titles and
    texts confirm nothing - neither side's mechanical rules know the pair.
    `compute_for_note` of note 1 and then of note 2 must keep the judged row
    with the same kind and score.
    """
    service = LinksService(seeded)
    service.store_judged_pair(1, 2, "related", 0.4)
    service.compute_for_note(1)
    service.compute_for_note(2)
    row = _row(seeded, 1, 2)
    assert row is not None
    assert row["kind"] == "related"
    assert row["score"] == pytest.approx(0.4)


def test_conflict_pair_survives_recompute_of_both_notes(seeded) -> None:
    service = LinksService(seeded)
    service.store_judged_pair(1, 2, "conflict", 0.8)
    service.compute_for_note(2)
    service.compute_for_note(1)
    row = _row(seeded, 1, 2)
    assert row is not None
    assert row["kind"] == "conflict"


def test_unconfirmed_cosine_pair_still_dies(seeded) -> None:
    """The control: the old deletion behavior is not broken. A `cosine` pair
    below the threshold, confirmed by nobody, is removed at the recompute of
    either note (the neighbor's `links_at` is stamped - nobody awaits it)."""
    with session(seeded) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) VALUES (1, 3, 'cosine', 0.5)"
        )
        conn.execute(
            "UPDATE notes SET links_at = strftime('%Y-%m-%dT%H:%M:%SZ','now') "
            "WHERE id = 3"
        )
    LinksService(seeded).compute_for_note(1)
    assert _row(seeded, 1, 3) is None


def test_judged_row_is_not_inherited_by_merge_parts(seeded) -> None:
    """The review major (fix cycle 1): merge_into_parts must NOT copy the
    judge's rows onto the parts. A copied `conflict`/`related` would be
    STICKY in `_resolve_pairs` - an eternal false conflict on a note the
    judge never saw. The closure criterion: after store_judged_pair(N,X,
    'conflict') and merge_into_parts(N,O) there is NO (part,X) row with a
    judged kind - BEFORE and AFTER compute_for_note of the parts and X."""
    from app.services.notes import NoteService

    LinksService(seeded).store_judged_pair(1, 2, "conflict", 0.8)  # N=1, X=2
    result = NoteService(seeded).merge_into_parts(
        older_id=1,
        newer_id=3,
        parts=[("Часть одна", "текст первой части"), ("Часть две", "текст второй")],
    )
    part_ids = [int(item["id"]) for item in result["parts"]]
    assert len(part_ids) == 2

    def judged_rows() -> list[tuple[int, int, str]]:
        with session(seeded) as conn:
            rows = conn.execute(
                "SELECT note_a, note_b, kind FROM links "
                "WHERE kind IN ('conflict', 'related') ORDER BY note_a, note_b"
            ).fetchall()
        return [(row["note_a"], row["note_b"], row["kind"]) for row in rows]

    # BEFORE the recompute: the judged row lives only on the original pair.
    assert judged_rows() == [(1, 2, "conflict")]
    # The parts carry the mention links to the sources - not the judge's kind.
    with session(seeded) as conn:
        part_rows = conn.execute(
            "SELECT note_a, note_b, kind FROM links "
            "WHERE note_a IN (?, ?) OR note_b IN (?, ?) ORDER BY note_a, note_b",
            (part_ids[0], part_ids[1], part_ids[0], part_ids[1]),
        ).fetchall()
    assert all(row["kind"] == "mention" for row in part_rows)

    # AFTER the recompute of both parts and X: still no judged copy.
    links = LinksService(seeded)
    for part_id in part_ids:
        links.compute_for_note(part_id)
    links.compute_for_note(2)
    assert judged_rows() == [(1, 2, "conflict")]
