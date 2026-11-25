"""The vector storage (Phase 3, step 3.1): notes_vec/vec0 — the schema, the serialization, the KNN.

Unit tests on a live sqlite-vec (an extension of the pip package) — without external servers:
the vectors in the tests are literal list[float]. The dimension of the DB is small (4),
so that pack/insert do not waste time.
"""

from __future__ import annotations

import logging

import pytest

from app.config import get_settings
from app.services.llm_client import SlotSpec
from app.storage import vectors
from app.storage.db import StorageError, init_db, session, transaction

DDL_SQL = "SELECT sql FROM sqlite_master WHERE type='table' AND name='notes_vec'"


def _embed_spec():
    """The spec of the `embed` operation (LSBN-S-21): the vectorization model
    and provider are the env of the operation, not of a slot group."""
    return SlotSpec.for_operation("embed", get_settings())[0]


def make_settings(monkeypatch: pytest.MonkeyPatch, dim: int | None = None):
    """Settings with a clean cache; dim — an override of EMBEDDING_DIM."""
    if dim is not None:
        monkeypatch.setenv("EMBEDDING_DIM", str(dim))
    get_settings.cache_clear()
    return get_settings()


# --- the schema / the dimension gate ---------------------------------------------


def test_vec_table_created_with_configured_dim(tmp_path, monkeypatch) -> None:
    """init_db creates notes_vec with the dimension from EMBEDDING_DIM and cosine."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=8)
    init_db(settings)
    with session(settings) as conn:
        ddl = conn.execute(DDL_SQL).fetchone()[0]
    assert "float[8]" in ddl
    assert "distance_metric=cosine" in ddl


def test_vec_table_default_dim_4096(tmp_path, monkeypatch) -> None:
    """Without an override of EMBEDDING_DIM — 4096 (the default REQUIREMENTS §8)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch)
    assert settings.embedding_dim == 4096
    init_db(settings)
    with session(settings) as conn:
        assert "float[4096]" in conn.execute(DDL_SQL).fetchone()[0]


def _insert_note_with_vector(settings, note_id: int, vector: list[float]) -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute("INSERT INTO notes (id, text) VALUES (?, 'текст')", (note_id,))
        vectors.upsert(conn, note_id, vector)


def test_dim_mismatch_reindexes(tmp_path, monkeypatch) -> None:
    """A change of EMBEDDING_DIM after the creation of the DB — an auto-reindexing at the start.

    The index is recreated under the new dimension, all the notes (including trash)
    go to vector_status='pending' — the background worker catches them up (NFR-3);
    the note itself is not lost.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))

    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])

    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    init_db(get_settings())  # ok: a reindex instead of a refusal

    new_settings = get_settings()
    with session(new_settings) as conn:
        assert "float[8]" in conn.execute(DDL_SQL).fetchone()[0]
        assert vectors.count(conn) == 0  # the old vectors are invalid — they are reset
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()[0] == "pending"
        # meta recorded the new configuration (a repeated run — does not touch it)
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_dim'"
        ).fetchone()[0] == "8"
    init_db(new_settings)
    with session(new_settings) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1


def test_dim_mismatch_reindexes_trash_too(tmp_path, monkeypatch) -> None:
    """The vectors of trash are also reset on a reindexing (otherwise the undo would return
    an invalid vector of the old model)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note_with_vector(settings, 5, [0.0, 0.5, 0.5, 0.0])
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET deleted_at = '2026-01-01T00:00:00Z' WHERE id = 5"
        )

    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    init_db(get_settings())
    with session(get_settings()) as conn:
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = 5"
        ).fetchone()[0] == "pending"


def test_model_change_reindexes_same_dim(tmp_path, monkeypatch) -> None:
    """A change of EMBED_MODEL at the same dimension — also an auto-reindexing:
    the computations of another model live in another vector space, the old
    vectors are incompatible with the new ones even at an equal dimension.

    LSBN-S-21: the vectorization model — the env of the operation `embed` (`EMBED_MODEL`).
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])

    monkeypatch.setenv("EMBED_MODEL", "bge-m3:other")
    get_settings.cache_clear()
    init_db(get_settings())
    with session(get_settings()) as conn:
        assert vectors.count(conn) == 0
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()[0] == "pending"
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_model'"
        ).fetchone()[0] == "bge-m3:other"


def test_meta_initialized_on_legacy_db_without_reindex(tmp_path, monkeypatch) -> None:
    """An inherited DB without meta: the record is created from env, the data is not touched
    (a zero migration — the vectors of this base are built with the current model anyway)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])
    # remove meta — the emulation of the legacy before this fix
    with session(settings) as conn:
        conn.execute("DROP TABLE meta")
    init_db(settings)
    with session(settings) as conn:
        assert vectors.count(conn) == 1  # the vectors are intact
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_model'"
        ).fetchone()[0] == _embed_spec().model


def test_provider_change_reindexes_same_model(tmp_path, monkeypatch) -> None:
    """A change of EMBED_PROVIDER at the same model name — an auto-reindexing:
    the vectors of another provider are incompatible even with an equal model/dimension
    (Phase 11, decision №4).

    LSBN-S-21: the vectorization provider — the env of the operation `embed`.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])

    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    get_settings.cache_clear()
    init_db(get_settings())
    with session(get_settings()) as conn:
        assert vectors.count(conn) == 0  # the old vectors are invalid — they are reset
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()[0] == "pending"
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_provider'"
        ).fetchone()[0] == "openai"


def test_provider_zero_migration_without_meta_key(tmp_path, monkeypatch) -> None:
    """For a DB without the meta key embedding_provider (before Phase 11) — a zero migration:
    the record from env WITHOUT a reindexing (the vectors are intact, the pattern of the chunk keys)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])
    # remove the provider key — the emulation of the DB before Phase 11
    with session(settings) as conn:
        conn.execute("DELETE FROM meta WHERE key = 'embedding_provider'")
    init_db(settings)
    with session(settings) as conn:
        assert vectors.count(conn) == 1  # the vectors are intact — without a reindexing
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'embedding_provider'"
        ).fetchone()[0] == _embed_spec().provider


def test_reindex_logs_from_to_for_all_three_fields(
    tmp_path, monkeypatch, caplog
) -> None:
    """reindex_started logs from/to by the provider, the model and the dimension
    (the acceptance criterion of pool 1)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    make_settings(monkeypatch, dim=4)
    settings = get_settings()
    init_db(settings)
    _insert_note_with_vector(settings, 1, [1.0, 0.0, 0.0, 0.0])

    monkeypatch.setenv("EMBED_PROVIDER", "openai")
    monkeypatch.setenv("EMBED_MODEL", "bge-m3:other")
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    with caplog.at_level(logging.WARNING, logger="app"):
        init_db(get_settings())
    record = next(r for r in caplog.records if r.event == "reindex_started")
    assert record.from_provider == "ollama"
    assert record.to_provider == "openai"
    assert record.from_model == "qwen3-embedding:8b"
    assert record.to_model == "bge-m3:other"
    assert record.from_dim == 4
    assert record.to_dim == 8


def test_notes_title_column_in_ddl(tmp_path, monkeypatch) -> None:
    """Phase 11 (decision №9): notes.title TEXT (nullable) in the schema."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    with session(settings) as conn:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(notes)")}
    assert "title" in cols


def test_notes_title_migrated_on_legacy_db(tmp_path, monkeypatch) -> None:
    """An inherited DB without the title column — a zero migration ALTER TABLE."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    with session(settings) as conn:
        # lsb-0001-01: the triggers notes_fts_* read new.title, and SQLite
        # forbids DROP COLUMN on a column referenced by a trigger. In a real
        # legacy DB (before Phase 11) the triggers are text-only — the emulation starts
        # with the removal of the current triggers.
        conn.execute("DROP TRIGGER IF EXISTS notes_fts_ai")
        conn.execute("DROP TRIGGER IF EXISTS notes_fts_au")
        conn.execute("ALTER TABLE notes DROP COLUMN title")
    init_db(settings)
    with session(settings) as conn:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(notes)")}
    assert "title" in cols


def test_init_db_idempotent_keeps_vectors(tmp_path, monkeypatch) -> None:
    """A repeated init_db does not recreate the table and does not touch the data."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, 1, [1.0, 0.0, 0.0, 0.0])
    init_db(settings)  # the second run
    with session(settings) as conn:
        assert vectors.count(conn) == 1


def test_existing_vec_dim_none_on_fresh_db(tmp_path, monkeypatch) -> None:
    """On an empty DB there is no dimension yet — None (the creation at the first start)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    with session(settings) as conn:
        assert vectors.existing_vec_dim(conn) is None


def test_session_loads_vec_extension(tmp_path, monkeypatch) -> None:
    """session() loads sqlite-vec: vec_version() is always available."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    with session(settings) as conn:
        version = conn.execute("SELECT vec_version()").fetchone()[0]
    assert version.startswith("v0.")


# --- the serialization ---------------------------------------------------------


def test_pack_unpack_roundtrip() -> None:
    vector = [1.5, -2.25, 0.125, -0.0]
    assert vectors.unpack(vectors.pack(vector)) == pytest.approx(vector)
    assert len(vectors.pack(vector)) == 4 * 4  # 4 bytes float32 × 4


# --- the operations -----------------------------------------------------------


@pytest.fixture
def dim4(tmp_path, monkeypatch):
    """An initialized DB with a 4-dimensional vec0 table."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    settings = make_settings(monkeypatch, dim=4)
    init_db(settings)
    return settings


def test_upsert_then_get_roundtrip(dim4) -> None:
    vector = [0.25, 0.5, 0.75, 1.0]
    with session(dim4) as conn, transaction(conn):
        vectors.upsert(conn, 10, vector)
    with session(dim4) as conn:
        assert vectors.get_vector(conn, 10) == pytest.approx(vector, rel=1e-6)


def test_upsert_replaces(dim4) -> None:
    with session(dim4) as conn, transaction(conn):
        vectors.upsert(conn, 10, [1.0, 0.0, 0.0, 0.0])
        vectors.upsert(conn, 10, [0.0, 1.0, 0.0, 0.0])
    with session(dim4) as conn:
        assert vectors.count(conn) == 1
        assert vectors.get_vector(conn, 10)[0] == pytest.approx(0.0)


def test_get_missing_returns_none(dim4) -> None:
    with session(dim4) as conn:
        assert vectors.get_vector(conn, 999) is None


def test_upsert_wrong_dim_raises_storage_error(dim4) -> None:
    """A mismatch of the dimension of the vector with the table — StorageError."""
    with pytest.raises(StorageError), session(dim4) as conn:
        vectors.upsert(conn, 1, [1.0, 2.0, 3.0])  # 3 ≠ 4


def test_knn_orders_by_cosine(dim4) -> None:
    with session(dim4) as conn, transaction(conn):
        vectors.upsert(conn, 1, [1.0, 0.0, 0.0, 0.0])
        vectors.upsert(conn, 2, [0.0, 1.0, 0.0, 0.0])
        vectors.upsert(conn, 3, [0.9, 0.1, 0.0, 0.0])
    with session(dim4) as conn:
        hits = vectors.knn(conn, [1.0, 0.05, 0.0, 0.0], k=3)
    assert [note_id for note_id, _ in hits] == [1, 3, 2]
    # the closest almost coincides with the query, the farthest is orthogonal
    assert hits[0][1] > 0.99
    assert hits[2][1] < 0.1


def test_knn_respects_k(dim4) -> None:
    with session(dim4) as conn, transaction(conn):
        for note_id in (1, 2, 3):
            vectors.upsert(conn, note_id, [float(note_id), 1.0, 0.0, 0.0])
    with session(dim4) as conn:
        assert len(vectors.knn(conn, [1.0, 1.0, 0.0, 0.0], k=2)) == 2


def test_knn_cosine_scale_invariant(dim4) -> None:
    """The cosine — without the norm: [2,0] and [1,0] have the closeness 1.0."""
    with session(dim4) as conn, transaction(conn):
        vectors.upsert(conn, 1, [2.0, 0.0, 0.0, 0.0])
    with session(dim4) as conn:
        (_, cosine) = vectors.knn(conn, [1.0, 0.0, 0.0, 0.0], k=1)[0]
    assert cosine == pytest.approx(1.0)


def test_trash_keeps_vector_row(dim4) -> None:
    """A soft delete: the row of the note goes to trash — the vector is physically alive."""
    with session(dim4) as conn, transaction(conn):
        conn.execute("INSERT INTO notes (id, text) VALUES (7, 'привет')")
        vectors.upsert(conn, 7, [1.0, 0.0, 0.0, 0.0])
        conn.execute(
            "UPDATE notes SET deleted_at = '2026-01-01T00:00:00Z' WHERE id = 7"
        )
    with session(dim4) as conn:
        assert vectors.get_vector(conn, 7) is not None
        assert vectors.count(conn) == 1