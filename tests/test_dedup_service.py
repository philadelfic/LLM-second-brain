"""DeduplicationService (Phase 3/8): the FTS fallback, the cosine candidates, trash.

In the synchronous save there is a verbatim dedup by the text. The paraphrases
below the threshold are saved — the background dedup catches them: Step 2.1
finds the cosine candidates (find_candidates, the DEDUP_CANDIDATE_* threshold),
Step 2.2 merges the duplicates, Step 3 will add the LLM judge.
"""

from __future__ import annotations

import math
import sqlite3

import pytest
from fakes import HashEmbedder, vectorize_notes

from app.config import get_settings
from app.services.dedup import (
    DEDUP_HINT,
    DeduplicationService,
    duplicate_response,
    normalize_text,
)
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.storage import vectors
from app.storage.db import init_db, session, transaction

E1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def notes(dim8) -> NoteService:
    """NoteService with a HashEmbedder — the successful vectorization path."""
    return NoteService(dim8, HashEmbedder(8), DeduplicationService(dim8))


# --- normalization --------------------------------------------------------


def test_normalize_case_and_spaces() -> None:
    """The folding of the spaces and the case — the only normalization of the dedup."""
    assert normalize_text("  Ежедневный   бэкап\nкластера  ") == (
        "ежедневный бэкап кластера"
    )


def test_duplicate_response_shape() -> None:
    response = duplicate_response({"id": 7, "text": "текст"})
    assert response == {
        "duplicated": True,
        "id": 7,
        "text": "текст",
        "hint": DEDUP_HINT,
    }


# --- the cosine dedup --------------------------------------------------------


def test_trash_hit_is_not_duplicate(dim8, notes) -> None:
    """The vector in trash is alive (ARCH §3.3), but the dedup reads only the active ones."""
    notes.save("уникальная заметка для удаления")
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1  # the trash vector is alive
    notes.delete(1)
    dedup = DeduplicationService(dim8)
    query = HashEmbedder(8).embed("уникальная заметка для удаления")
    assert dedup.find_candidates(query) == []  # trash — not a candidate
    # and the FTS fallback does not catch the deleted text either
    assert dedup.find_by_text("уникальная заметка для удаления") is None


# --- the FTS fallback --------------------------------------------------------


def test_find_by_text_exact(dim8, notes) -> None:
    notes.save("Ежедневный бэкап кластера в 03:00")
    found = DeduplicationService(dim8).find_by_text("Ежедневный бэкап кластера в 03:00")
    assert found is not None and found["id"] == 1


def test_find_by_text_normalized_spaces_and_case(dim8, notes) -> None:
    """Normalization: the case and the space fluctuations are not a difference."""
    notes.save("Ежедневный  бэкап\nкластера в 03:00")
    found = DeduplicationService(dim8).find_by_text("ежедневный бэкап кластера в 03:00")
    assert found is not None and found["id"] == 1


def test_find_by_text_short_exact_sql(dim8, notes) -> None:
    """A text shorter than 3 chars: the trigram is blind — the SQL equality catches it."""
    notes.save("он")
    assert DeduplicationService(dim8).find_by_text("он") is not None
    assert DeduplicationService(dim8).find_by_text("она") is None  # another text


def test_find_by_text_no_match(dim8, notes) -> None:
    notes.save("Тема А полностью уникальна тут")
    assert DeduplicationService(dim8).find_by_text("совсем другая формулировка") is None


def test_find_by_text_with_explicit_conn(dim8, notes) -> None:
    """Pool 3: find_by_text can work on a PASSED connection (a save inside a
    transaction) — the result is the same as with its own session(); without
    its own connection the method does not open one (a tool of the write
    atomicity)."""
    notes.save("Текст для явного conn")
    with session(dim8) as conn:
        found = DeduplicationService(dim8).find_by_text(
            "Текст для явного conn", conn=conn
        )
    assert found is not None and found["id"] == 1
    with session(dim8) as conn:  # and by the namespace filter on a foreign conn
        no_hit = DeduplicationService(dim8).find_by_text(
            "Текст для явного conn", namespace="work", conn=conn
        )
    assert no_hit is None  # in its own node the text does not lie


# --- the integration with save (the successful path) -------------------------


def test_save_duplicate_rejected_with_existing_info(dim8, notes) -> None:
    first = notes.save("Точный дубль сохранить дважды")
    assert vectorize_notes(dim8, HashEmbedder(8)) == 1  # Phase 8: the worker: the vector
    second = notes.save("Точный дубль сохранить дважды")
    assert second["duplicated"] is True  # a verbatim duplicate — synchronously (SQL/FTS)
    assert second == {
        "duplicated": True,
        "id": first["id"],
        "text": "Точный дубль сохранить дважды",
        "hint": DEDUP_HINT,
    }
    with session(dim8) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
        assert vectors.count(conn) == 1  # the duplicate does not write a vector


def test_save_paraphrase_below_threshold_kept(dim8, notes) -> None:
    """A paraphrase (cosine < 0.92) — a new note (REQUIREMENTS FR-4)."""
    first = notes.save("Первая формулировка мысли о деплое TaskFlow")
    second = notes.save("Совсем иное: кулинарный рецепт борща с пампушками")
    assert "duplicated" not in second
    assert second["id"] == first["id"] + 1
# --- the background dedup: find_candidates (Phase 8, Step 2.1) ----------------


def _vec_at_cos(value: float) -> list[float]:
    """A dim8 vector with cos(vector, E1) = value (two non-zero L2 axes).

    The cosine of vec0 is insensitive to the norm, the accuracy of the
    components is up to 1e-7 (a float32 in notes_vec): the comparisons go
    through pytest.approx.
    """
    return [value, math.sqrt(1.0 - value * value)] + [0.0] * 6


def note_with_vector(
    settings, notes: NoteService, text: str, vector: list[float]
) -> int:
    """An active note with a controlled vector (a unit of the dedup layer)."""
    saved = notes.save(text)
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, saved["id"], vector)
    return saved["id"]


@pytest.fixture
def dim8n(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """dim8 with the candidate parameters of Step 2: top-2, the threshold 0.9 (env §8)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("DEDUP_CANDIDATE_TOP_N", "2")
    monkeypatch.setenv("DEDUP_CANDIDATE_SIMILARITY", "0.9")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def dim8n_notes(dim8n) -> NoteService:
    """NoteService over dim8n — the save for note_with_vector."""
    return NoteService(dim8n, HashEmbedder(8), DeduplicationService(dim8n))


def test_find_candidates_threshold_and_order(dim8, notes) -> None:
    """The top-N by the descending cosine ≥ DEDUP_CANDIDATE_SIMILARITY (0.80 by default)."""
    note_with_vector(dim8, notes, "заметка-эталон для кандидатов", E1)  # cos 1.0
    note_with_vector(dim8, notes, "кандидат у верхней границы", _vec_at_cos(0.9))
    note_with_vector(dim8, notes, "кандидат ниже порога", _vec_at_cos(0.7))
    found = DeduplicationService(dim8).find_candidates(E1)
    # The threshold 0.80 (the default) cuts off cos 0.7; the order is by the descending closeness.
    assert [(note_id, pytest.approx(c, abs=1e-6)) for note_id, c in found] == [
        (1, 1.0),
        (2, 0.9),
    ]
    # the exclusion of a foreign id — does not change the output.
    assert DeduplicationService(dim8).find_candidates(E1, exclude_id=999) == found


def test_find_candidates_top_n_from_env(dim8n, dim8n_notes) -> None:
    """DEDUP_CANDIDATE_TOP_N cuts the output; the threshold and the top-N come from the env."""
    note_with_vector(dim8n, dim8n_notes, "первая заметка банка", E1)
    note_with_vector(dim8n, dim8n_notes, "близкий кандидат", _vec_at_cos(0.95))
    note_with_vector(dim8n, dim8n_notes, "на пороге кандидата", _vec_at_cos(0.9))
    note_with_vector(dim8n, dim8n_notes, "ниже порога кандидата", _vec_at_cos(0.85))
    found = DeduplicationService(dim8n).find_candidates(E1)
    # cos 0.90 ≥ the threshold 0.9, but the top-N=2: the best pair stays; 0.85 < the threshold.
    assert [(note_id, pytest.approx(c, abs=1e-6)) for note_id, c in found] == [
        (1, 1.0),
        (2, 0.95),
    ]


def test_find_candidates_exclude_self(dim8, notes) -> None:
    """A fresh note is not a candidate for itself: its vector is already in notes_vec."""
    note_with_vector(dim8, notes, "первая заметка пары", E1)
    dedup = DeduplicationService(dim8)
    assert dedup.find_candidates(E1) == [(1, pytest.approx(1.0, abs=1e-6))]
    assert dedup.find_candidates(E1, exclude_id=1) == []  # the only hit — self
    note_with_vector(dim8, notes, "вторая заметка той же темы", _vec_at_cos(0.9))
    second = DeduplicationService(dim8).find_candidates(
        _vec_at_cos(0.9), exclude_id=2
    )
    assert [note_id for note_id, _ in second] == [1]


def test_find_candidates_skips_trash(dim8, notes) -> None:
    """Trash (a soft delete) is not a candidate, although its vector is alive (ARCH §3.3)."""
    keeper = note_with_vector(dim8, notes, "живая заметка с вектором E1", E1)
    trashed = note_with_vector(
        dim8, notes, "удалённая заметка с близким вектором", _vec_at_cos(0.9)
    )
    notes.delete(trashed)
    found = DeduplicationService(dim8).find_candidates(E1)
    assert found == [(keeper, pytest.approx(1.0, abs=1e-6))]


def test_find_candidates_trash_does_not_consume_top_n(dim8, notes) -> None:
    """The trash vectors do not push the active ones out of the top-N: the KNN window is widened."""
    for index in range(3):  # the trash notes with the reference vectors in the bank
        trash_id = note_with_vector(dim8, notes, f"мусорная тема {index}", E1)
        notes.delete(trash_id)
    active = note_with_vector(dim8, notes, "активная заметка-эталон", E1)
    found = DeduplicationService(dim8).find_candidates(E1)
    assert found == [(active, pytest.approx(1.0, abs=1e-6))]


def test_find_candidates_empty_bank(dim8) -> None:
    """The vector bank is empty — there are no candidates."""
    assert DeduplicationService(dim8).find_candidates(E1) == []


# --- the atomic merge: NoteService.merge_pair (pool 6) ------------------------


def test_merge_pair_updates_earlier_deletes_later_atomically(dim8, notes) -> None:
    """Pool 6: merge_pair writes with a SINGLE transaction the update of the
    earlier one and the soft delete of the later one; the standard set of
    resets; the namespace/title of the earlier one are kept."""
    first = notes.save("первая заметка пары")
    second = notes.save("вторая заметка пары")
    outcome = notes.merge_pair(
        first["id"], "Объединённый текст пары.", second["id"]
    )
    assert outcome == {
        "older_id": first["id"],
        "merged": True,
        "newer_id": second["id"],
        "deleted": True,
    }
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, summary_status, deleted_at, title "
            "FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["text"] == "Объединённый текст пары."
    assert rows[0]["vector_status"] == "pending"  # the re-vectorization in the background
    assert rows[0]["summary_status"] == "pending"  # the re-summarization in the background
    assert rows[0]["deleted_at"] is None  # the earlier one is alive, the title is untouched
    assert rows[1]["deleted_at"] is not None  # the later one is in trash
    assert rows[1]["id"] == second["id"]


def test_merge_pair_preserves_namespace(dim8, notes) -> None:
    """Pool 6: the namespace of the earlier one is kept (merge_pair does not touch the node)."""
    NamespaceService(dim8).create("work", "Рабочие заметки.")
    first = notes.save("первая в узле work", namespace="work")
    second = notes.save("вторая в default")
    outcome = notes.merge_pair(first["id"], "Слитый текст в узле work.", second["id"])
    assert outcome["merged"] is True and outcome["deleted"] is True
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, namespace, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["namespace"] == "work"  # the namespace of the earlier one is kept
    assert rows[0]["deleted_at"] is None
    assert rows[1]["deleted_at"] is not None


def test_merge_pair_injection_failure_rolls_back(dim8, notes, monkeypatch) -> None:
    """Pool 6: a failure inside the transaction (a monkeypatch of _store_chunks →
    raise) → a rollback: the text of the earlier one has NOT changed AND the
    later one is NOT deleted — the half-merged state is excluded."""
    first_text = "первая заметка пары"
    first = notes.save(first_text)
    second = notes.save("вторая заметка пары")

    def boom(conn, note_id, chunks_data, note_vector):
        raise RuntimeError("инжектированный отказ записи чанков")

    monkeypatch.setattr(notes, "_store_chunks", boom)
    with pytest.raises(RuntimeError):
        notes.merge_pair(
            first["id"], "СЛИТЫЙ ТЕКСТ, НЕ ДОЛЖЕН СОХРАНИТЬСЯ", second["id"]
        )
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["text"] == first_text  # the earlier one has not changed (rollback)
    assert rows[0]["deleted_at"] is None
    assert rows[1]["deleted_at"] is None  # the later one is not deleted (rollback)


def test_merge_pair_missing_older_is_noop(dim8, notes) -> None:
    """Pool 6: there is no earlier active note → merged=False, nothing is
    written, the later one is NOT deleted (the worker drops the job after
    that)."""
    second = notes.save("вторая заметка пары без первой")
    outcome = notes.merge_pair(9999, "текст слияния", second["id"])
    assert outcome == {
        "older_id": 9999,
        "merged": False,
        "newer_id": second["id"],
        "deleted": False,
    }
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT text, deleted_at FROM notes WHERE id = ?",
            (second["id"],),
        ).fetchone()
    assert row["text"] == "вторая заметка пары без первой"
    assert row["deleted_at"] is None


# --- the plan hints of the dedup (pool 13) --------------------------------------


class _RecordingConn:
    """A wrapper over the connection: it records the SQL, the execution is delegated."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.executed: list[str] = []

    def execute(self, sql: str, params: tuple = ()) -> object:
        self.executed.append(sql)
        return self._conn.execute(sql, params)


def test_find_by_text_plan_hints(dim8, notes) -> None:
    """Pool 13: the plan hints in the dedup SQL — `NOT INDEXED` on the exact scan
    and `CROSS JOIN` (FTS-first) in the fallback. Without the hints the
    planner on a big DB takes idx_notes_namespace as the outer loop (the 50k
    bench: find_by_text with the ns filter — ~132 s, with the hints — 21 ms)."""
    text = "текст для проверки план-хинтов дедупа"
    notes.save(text)
    # The case variant of the same text: the exact scan MISSES (the case),
    # the normalized comparison matches — the FTS fallback is the one that runs.
    variant = "ТЕКСТ  ДЛЯ ПРОВЕРКИ  ПЛАН-ХИНТОВ ДЕДУПА"
    with session(dim8) as conn:
        spy = _RecordingConn(conn)
        found = DeduplicationService(dim8).find_by_text(
            variant, namespace="default", conn=spy
        )
    assert found is not None  # the normalized duplicate is found by the fallback
    assert "NOT INDEXED" in spy.executed[0]  # the exact scan: the plan hint
    assert "CROSS JOIN" in spy.executed[1]   # the FTS fallback: FTS-first


# --- the parts of one origin — not duplicates (LSBN-D-14, 3.6.2) ---------------


def _origin_parts(notes: NoteService, count: int) -> list[int]:
    """The parts of one slicing: the origin_note_id of all of them is the id of the origin (999)."""
    saved = notes.save_migration_parts(
        999,
        'default',
        [(f'часть {index}', f'текст части {index}') for index in range(count)],
    )
    return [int(part['id']) for part in saved['parts']]


def _part_vector(settings, note_id: int, vector: list[float]) -> None:
    """The vector of a part: the parts are born 'pending' — the test sets a controlled one."""
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, note_id, vector)


def test_find_candidates_excludes_same_origin(dim8, notes) -> None:
    """A candidate of the same origin (a neighbouring part of the slicing) — not a duplicate."""
    part_ids = _origin_parts(notes, 2)
    _part_vector(dim8, part_ids[0], _vec_at_cos(0.95))  # its own part — the closest of all
    _part_vector(dim8, part_ids[1], E1)                # the deduplicated part
    duplicate = note_with_vector(dim8, notes, 'настоящий дубль рядом', _vec_at_cos(0.9))
    found = DeduplicationService(dim8).find_candidates(E1, exclude_id=part_ids[1])
    assert [note_id for note_id, _ in found] == [duplicate]


def test_find_candidates_own_parts_do_not_eat_the_window(dim8, notes) -> None:
    """The WINDOW (3.6.2): the three "own" parts at the top do not push out the
    real duplicate.

    Without the widening of the window for the parts of its own group the KNN
    returns only them (the top-N is taken by the "own" ones), and the filter,
    not having seen the real candidate, returns nothing: the test goes red
    exactly on the widening of the window.
    """
    part_ids = _origin_parts(notes, 4)
    for part_id, value in zip(part_ids[:3], (0.99, 0.98, 0.97)):
        _part_vector(dim8, part_id, _vec_at_cos(value))
    _part_vector(dim8, part_ids[3], E1)  # the deduplicated part — the query itself
    duplicate = note_with_vector(
        dim8, notes, 'настоящий дубль четвёртым по близости', _vec_at_cos(0.96)
    )
    found = DeduplicationService(dim8).find_candidates(E1, exclude_id=part_ids[3])
    assert [note_id for note_id, _ in found] == [duplicate]


def test_find_candidates_null_origins_behave_as_before(dim8, notes) -> None:
    """Both origins are NULL (ordinary notes) — the behaviour is as before."""
    first = note_with_vector(dim8, notes, 'обычная заметка-эталон', E1)
    second = note_with_vector(dim8, notes, 'обычная близкая заметка', _vec_at_cos(0.9))
    with session(dim8) as conn:  # the precondition: the group is not set for anyone
        origins = [
            row['origin_note_id']
            for row in conn.execute('SELECT origin_note_id FROM notes ORDER BY id')
        ]
    assert origins == [None, None]
    found = DeduplicationService(dim8).find_candidates(E1, exclude_id=first)
    assert [note_id for note_id, _ in found] == [second]


def test_find_candidates_mixed_origins_not_excluded(dim8, notes) -> None:
    """One origin is NULL, the other one is set — we do not exclude (the rule about equal groups)."""
    ordinary = note_with_vector(dim8, notes, 'обычная заметка рядом с частью', E1)
    part_id = _origin_parts(notes, 1)[0]
    _part_vector(dim8, part_id, _vec_at_cos(0.9))
    dedup = DeduplicationService(dim8)
    # the dedup of an ordinary note: the part — a real candidate (NULL ≠ 999)
    assert [i for i, _ in dedup.find_candidates(E1, exclude_id=ordinary)] == [part_id]
    # the dedup of a part: an ordinary note — a candidate too (999 ≠ NULL)
    found = dedup.find_candidates(_vec_at_cos(0.9), exclude_id=part_id)
    assert [i for i, _ in found] == [ordinary]
