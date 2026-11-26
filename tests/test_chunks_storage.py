"""The chunk storage (Phase 7, step 2): notes_chunks + notes_chunks_vec + meta.

Unit tests on a live sqlite-vec (an extension of the pip package) — without external services:
the schema/migrations/meta, the FK cascades and the uniqueness, the replacement of the chunks, the anti-join
pending, the chunk vectors (KNN). The vectors in the tests are literal list[float],
the dimension of the DB is 4 (as in test_vectors_storage).
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.storage import chunks, vectors
from app.storage.db import StorageError, init_db, session, transaction

DDL_CHUNKS = "SELECT sql FROM sqlite_master WHERE type='table' AND name='notes_chunks'"
DDL_CHUNKS_VEC = (
    "SELECT sql FROM sqlite_master WHERE type='table' AND name='notes_chunks_vec'"
)


def make_settings(monkeypatch: pytest.MonkeyPatch, dim: int | None = None):
    """Settings with a clean cache; dim — an override of EMBEDDING_DIM."""
    if dim is not None:
        monkeypatch.setenv("EMBEDDING_DIM", str(dim))
    get_settings.cache_clear()
    return get_settings()


def _insert_note(settings, note_id: int, text: str = "текст заметки") -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes (id, text) VALUES (?, ?)", (note_id, text)
        )


# --- the schema and the migrations -------------------------------------------------------


def test_chunk_tables_created_with_configured_dim(tmp_path, monkeypatch) -> None:
    """init_db creates notes_chunks (FK+CASCADE+UNIQUE) and notes_chunks_vec
    with the dimension from EMBEDDING_DIM and the cosine metric."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=8)
    init_db(settings)
    with session(settings) as conn:
        chunks_ddl = conn.execute(DDL_CHUNKS).fetchone()[0]
        vec_ddl = conn.execute(DDL_CHUNKS_VEC).fetchone()[0]
    assert "REFERENCES notes(id)" in chunks_ddl
    assert "ON DELETE CASCADE" in chunks_ddl
    assert "UNIQUE(note_id, idx)" in chunks_ddl
    assert "float[8]" in vec_ddl
    assert "distance_metric=cosine" in vec_ddl


def test_chunk_vec_default_dim_4096(tmp_path, monkeypatch) -> None:
    """Without an override of EMBEDDING_DIM the chunk vectors are 4096 (the default §8)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch)
    init_db(settings)
    with session(settings) as conn:
        assert "float[4096]" in conn.execute(DDL_CHUNKS_VEC).fetchone()[0]


def test_meta_records_chunk_params(tmp_path, monkeypatch) -> None:
    """The chunk parameters are recorded in meta at the first start (from env)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("CHUNK_OVERLAP", "120")
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    assert settings.chunk_overlap == 120
    with session(settings) as conn:
        stored = {
            key: value
            for key, value in conn.execute("SELECT key, value FROM meta")
        }
    assert stored["chunk_size"] == str(settings.chunk_size)
    assert stored["chunk_overlap"] == "120"
    assert stored["chunk_min_target"] == str(settings.chunk_min_target)


def test_meta_chunk_params_value_migration_on_legacy_db(tmp_path, monkeypatch) -> None:
    """A live DB of the era of Phases 1–5: there are no chunk_* keys — a zero migration from env,
    the data is not touched, the notes are not re-chunked forcibly."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    _insert_note(settings, 1)
    with session(settings) as conn, transaction(conn):
        chunks.replace_note_chunks(conn, 1, [("первый чанк", 7)])
        vectors.upsert(conn, 1, [1.0, 0.0, 0.0, 0.0])
        # the emulation of the legacy: before Phase 7 there were no chunk keys in meta
        for key in ("chunk_size", "chunk_overlap", "chunk_min_target"):
            conn.execute("DELETE FROM meta WHERE key = ?", (key,))
    init_db(settings)  # the second start: the missing keys are created from env
    with session(settings) as conn:
        stored = {
            key: value
            for key, value in conn.execute("SELECT key, value FROM meta")
        }
        note_vector = vectors.get_vector(conn, 1)
        note_chunks = chunks.get_note_chunks(conn, 1)
    assert stored["chunk_size"] == str(get_settings().chunk_size)
    assert stored["chunk_overlap"] == str(get_settings().chunk_overlap)
    assert stored["chunk_min_target"] == str(get_settings().chunk_min_target)
    assert note_vector is not None  # the data is not touched
    assert note_chunks[0][2] == "первый чанк"


def test_dim_change_rechunks_notes_and_drops_chunk_vectors(
    tmp_path, monkeypatch
) -> None:
    """A change of the dimension: BOTH vector indexes are recreated; by brief §6
    the chunk texts are recomputed by the splitter (deterministic:
    the chunks from the same parameters do not change, the legacy notes get the chunks
    for the first time), the vectors are reset — everything in the pending of the worker (NFR-3)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note(settings, 1)
    with session(settings) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("текст чанка", 5)])
        chunks.upsert_vector(conn, ids[0], [1.0, 0.0, 0.0, 0.0])
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    init_db(get_settings())
    new_settings = get_settings()
    with session(new_settings) as conn:
        assert "float[8]" in conn.execute(DDL_CHUNKS_VEC).fetchone()[0]
        assert chunks.count_chunks(conn) == 1  # the chunk from the splitter is in place
        assert chunks.count_vectors(conn) == 0  # the vectors are reset by the drop
        # the re-chunking (brief §6): the chunk text is recomputed from the note text,
        # the handmade "chunk text" is replaced by an honest splitter output
        assert chunks.pending_chunk_rows(conn, 10)[0][1] == "текст заметки"
    init_db(new_settings)  # a repeated start spoils nothing
    with session(new_settings) as conn:
        assert chunks.count_chunks(conn) == 1


def test_init_db_idempotent_keeps_chunks_and_vectors(tmp_path, monkeypatch) -> None:
    """A repeated init_db does not recreate the tables and does not touch the chunk data."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    _insert_note(settings, 1)
    with session(settings) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1), ("б", 2)])
        chunks.upsert_vector(conn, ids[0], [1.0, 0.0, 0.0, 0.0])
    init_db(settings)  # the second run
    with session(settings) as conn:
        assert chunks.count_chunks(conn) == 2
        assert chunks.count_vectors(conn) == 1
        assert chunks.count_pending(conn) == 1


def test_existing_chunks_vec_dim_none_on_fresh_db(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    with session(settings) as conn:
        assert chunks.existing_vec_dim(conn) is None


# --- the cascades, the uniqueness, the FK ----------------------------------------------


@pytest.fixture
def dim4(tmp_path, monkeypatch):
    """An initialized DB with the 4-dimensional vector tables."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    return settings


def test_chunk_requires_existing_note(dim4) -> None:
    """FK note_id: a chunk for a non-existent note is impossible (FK ON)."""
    with pytest.raises(StorageError), session(dim4) as conn:
        chunks.replace_note_chunks(conn, 999, [("чанк без хозяина", 5)])


def test_unique_note_idx_rejects_duplicate(dim4) -> None:
    _insert_note(dim4, 1)
    with pytest.raises(StorageError), session(dim4) as conn:
        conn.execute(
            "INSERT INTO notes_chunks (note_id, idx, text, tokens) "
            "VALUES (1, 0, 'первый', 3), (1, 0, 'дубль-idx', 3)"
        )


def test_physical_note_delete_cascades_chunks(dim4) -> None:
    """A physical deletion of a note (the operator path) cleans the chunks by a cascade
    — the vectors, having no FK on vec0, remain orphans until the self-healing at the start."""
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1), ("б", 2)])
        chunks.upsert_vector(conn, ids[0], [1.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn, transaction(conn):
        conn.execute("PRAGMA foreign_keys=ON")  # as in session(), this is the default
        conn.execute("DELETE FROM notes WHERE id = 1")
    with session(dim4) as conn:
        assert chunks.count_chunks(conn) == 0
        assert chunks.count_vectors(conn) == 1  # an orphan: vec0 without FK
    # the self-healing at the next start (init_db → selfheal_chunk_orphans)
    init_db(dim4)
    with session(dim4) as conn:
        assert chunks.count_vectors(conn) == 0


def test_soft_delete_keeps_chunks(dim4) -> None:
    """A soft delete (trash) does not touch the chunks — the undo returns the note with the chunks."""
    _insert_note(dim4, 7, "привет")
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 7, [("чанк trash", 4)])
        chunks.upsert_vector(conn, ids[0], [0.0, 1.0, 0.0, 0.0])
        conn.execute(
            "UPDATE notes SET deleted_at = '2026-08-29T00:00:00Z' WHERE id = 7"
        )
    with session(dim4) as conn:
        assert chunks.count_chunks(conn) == 1
        assert chunks.count_vectors(conn) == 1
        assert chunks.get_note_chunks(conn, 7)[0][2] == "чанк trash"


# --- the operations over the chunks ---------------------------------------------------


def test_replace_inserts_in_order_and_returns_ids(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(
            conn, 1, [("раз", 3), ("два", 3), ("три", 3)]
        )
    assert len(set(ids)) == 3  # unique ids (PK)
    with session(dim4) as conn:
        rows = chunks.get_note_chunks(conn, 1)
    assert [row[0] for row in rows] == ids  # the row ids = the returned ones
    assert [row[1] for row in rows] == [0, 1, 2]  # idx in order
    assert [row[2] for row in rows] == ["раз", "два", "три"]
    assert [row[3] for row in rows] == [3, 3, 3]


def test_replace_wipes_old_chunks_and_their_vectors(dim4) -> None:
    """An update of the note (step 3) calls replace: the old chunks and their vectors
    leave without orphans — the newly inserted ones are still pending. The transaction deletes
    the vectors of the old ids before the insert of the new ones — the reuse of the ids is safe."""
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        old_ids = chunks.replace_note_chunks(conn, 1, [("старый", 5)])
        for chunk_id in old_ids:
            chunks.upsert_vector(conn, chunk_id, [1.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn, transaction(conn):
        new_ids = chunks.replace_note_chunks(conn, 1, [("новый а", 2), ("новый б", 2)])
    with session(dim4) as conn:
        rows = chunks.get_note_chunks(conn, 1)
        # the old rows are gone (the ids can be reused — SQLite without
        # AUTOINCREMENT, which is safe: the vectors of the old ids are deleted transactionally)
        assert {row[2] for row in rows} == {"новый а", "новый б"}
        assert chunks.count_vectors(conn) == 0  # the vectors of the old chunks are deleted
        assert chunks.count_pending(conn) == 2


def test_drop_note_chunks_clears_vectors(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1), ("б", 1)])
        for chunk_id in ids:
            chunks.upsert_vector(conn, chunk_id, [1.0, 0.0, 0.0, 0.0])
        chunks.drop_note_chunks(conn, 1)
    with session(dim4) as conn:
        assert chunks.count_chunks(conn) == 0
        assert chunks.count_vectors(conn) == 0


def test_pending_chunk_rows_oldest_first_and_limited(dim4) -> None:
    _insert_note(dim4, 1)
    _insert_note(dim4, 2)
    with session(dim4) as conn, transaction(conn):
        ids1 = chunks.replace_note_chunks(conn, 1, [("первой заметки", 1)])
        ids2 = chunks.replace_note_chunks(conn, 2, [("второй", 1), ("ещё", 1)])
        chunks.upsert_vector(conn, ids1[0], [1.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn:
        pending = chunks.pending_chunk_rows(conn, 10)
        assert [row[0] for row in pending] == ids2  # by id, the old ones first
        assert chunks.pending_chunk_rows(conn, 1)[0][1] == "второй"


# --- the chunk vectors ---------------------------------------------------------


def test_chunk_vector_roundtrip(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1)])
        chunks.upsert_vector(conn, ids[0], [0.25, 0.5, 0.75, 1.0])
    with session(dim4) as conn:
        assert chunks.get_vector(conn, ids[0]) == pytest.approx(
            [0.25, 0.5, 0.75, 1.0], rel=1e-6
        )


def test_chunk_vector_missing_returns_none(dim4) -> None:
    with session(dim4) as conn:
        assert chunks.get_vector(conn, 4242) is None


def test_chunk_vector_wrong_dim_raises(dim4) -> None:
    with pytest.raises(StorageError), session(dim4) as conn:
        chunks.upsert_vector(conn, 1, [1.0, 2.0, 3.0])  # 3 ≠ 4


def test_chunk_knn_orders_by_cosine(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("a", 1), ("b", 1), ("c", 1)])
        for chunk_id, vector in zip(ids, ([1.0, 0.0, 0.0, 0.0],
                                          [0.0, 1.0, 0.0, 0.0],
                                          [0.9, 0.1, 0.0, 0.0]), strict=True):
            chunks.upsert_vector(conn, chunk_id, vector)
    with session(dim4) as conn:
        hits = chunks.knn(conn, [1.0, 0.05, 0.0, 0.0], k=3)
        assert [chunk_id for chunk_id, _ in hits] == [ids[0], ids[2], ids[1]]
        assert hits[0][1] > 0.99
        assert hits[2][1] < 0.1


def test_chunk_knn_respects_k(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("a", 1), ("b", 1), ("c", 1)])
        for chunk_id in ids:
            chunks.upsert_vector(conn, chunk_id, [1.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn:
        assert len(chunks.knn(conn, [1.0, 0.0, 0.0, 0.0], k=2)) == 2


def test_chunk_knn_scale_invariant(dim4) -> None:
    """The cosine is insensitive to the norm — [2,0,...] is close to [1,0,...] at 1.0."""
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1)])
        chunks.upsert_vector(conn, ids[0], [2.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn:
        (_, cosine) = chunks.knn(conn, [1.0, 0.0, 0.0, 0.0], k=1)[0]
    assert cosine == pytest.approx(1.0)


def test_rank_chunks_skips_pending_and_orders_by_relevance(dim4) -> None:
    """lsb-0003: the ranking of the chunks of a note by the closeness to the query vector;
    the chunks without a vector (pending) are skipped; the order — by descending closeness."""
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("аааа", 1), ("бббб", 2), ("вввв", 3)])
        chunks.upsert_vector(conn, ids[0], [1.0, 0.0, 0.0, 0.0])  # idx 0
        chunks.upsert_vector(conn, ids[1], [0.0, 1.0, 0.0, 0.0])  # idx 1
        # idx 2 — without a vector (pending)
    with session(dim4) as conn:
        ranked = chunks.rank_chunks(conn, 1, [0.9, 0.1, 0.0, 0.0], limit=3)
    # the closest — idx 0, then idx 1; the pending idx 2 is skipped.
    assert ranked == [0, 1]


def test_rank_chunks_respects_limit(dim4) -> None:
    _insert_note(dim4, 1)
    with session(dim4) as conn, transaction(conn):
        ids = chunks.replace_note_chunks(conn, 1, [("а", 1), ("б", 1), ("в", 1)])
        chunks.upsert_vector(conn, ids[0], [1.0, 0.0, 0.0, 0.0])
        chunks.upsert_vector(conn, ids[1], [0.5, 0.5, 0.0, 0.0])
        chunks.upsert_vector(conn, ids[2], [0.0, 1.0, 0.0, 0.0])
    with session(dim4) as conn:
        top1 = chunks.rank_chunks(conn, 1, [1.0, 0.0, 0.0, 0.0], limit=1)
        top2 = chunks.rank_chunks(conn, 1, [1.0, 0.0, 0.0, 0.0], limit=2)
    assert top1 == [0]
    assert top2 == [0, 1]