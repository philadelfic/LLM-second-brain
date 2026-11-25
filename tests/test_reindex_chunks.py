"""Re-chunking on auto-reindexing (Phase 7, step 6): brief §6.

A change of the chunk parameters or of the model/dimension over a live DB recomputes
the chunk texts of ALL the notes (including trash), drops notes_chunks_vec (all the
chunks → pending, the worker catches up) and updates meta. The vectors of the full text
on a purely chunk-related change stay valid (notes_vec is not touched), on a
model change they are dropped as before (b972386). The reuse of a single chunk
≤ CHUNK_SIZE is applied right at the re-chunking: the chunk vector is copied
from notes_vec without the encoding (on a model change notes_vec is empty — the reuse itself
does not fire). The consistency between the notes: the full-text dedup —
is not in the scope of the test (already covered by step 3).
"""

from __future__ import annotations

import asyncio
import logging

import pytest
from fakes import HashEmbedder, vectorize_notes
from test_notes_chunks import text_with_tokens

from app.config import get_settings
from app.services.notes import NoteService
from app.services.splitter import count_tokens, token_windows
from app.services.worker import BackgroundWorker
from app.storage import chunks, vectors
from app.storage.db import init_db, session

DEFS = {"chunk_size": 1024, "chunk_overlap": 180, "chunk_min_target": 200}


class NoDedup:
    """Disabled dedup: the long fixture texts are almost identical (the dedup
    is implemented and checked in step 3, it only adds noise to the worker/migration)."""

    def find_by_text(
        self,
        text: str,
        namespace: str | None = None,
        conn: object | None = None,
    ):
        return None


def make_notes(settings, embedder: HashEmbedder = HashEmbedder(8)) -> NoteService:
    return NoteService(settings, embedder, NoDedup())


def set_env(monkeypatch: pytest.MonkeyPatch, tmp_path, **overrides: str) -> None:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("MAX_NOTE_CHARS", "20000")
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    set_env(monkeypatch, tmp_path)
    settings = get_settings()
    init_db(settings)
    return settings


def test_chunk_size_change_rechunks_all_notes(settings, monkeypatch, caplog) -> None:
    """A change of CHUNK_SIZE: the re-chunking of ALL (incl. trash) by the new parameters,
    the chunk vectors are reset, notes_vec and the note statuses are untouched, meta
    is updated, the reindex_started/done events are in the log, the worker catches up."""
    notes = make_notes(settings)
    short_text = text_with_tokens(500)  # 1 chunk before and after the change (500 ≤ 512)
    long_text = text_with_tokens(2500)
    trash_text = text_with_tokens(1800)
    short_id = notes.save(short_text)["id"]
    long_id = notes.save(long_text)["id"]
    trash_id = notes.save(trash_text)["id"]
    # Phase 8: the full vector is built by the worker — BEFORE the deletion of trash (the queue
    # serves only the active ones), so that all three have a notes_vec.
    assert vectorize_notes(settings, HashEmbedder(8)) == 3
    notes.delete(trash_id)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        monkeypatch.setenv("CHUNK_SIZE", "512")
        get_settings.cache_clear()
        init_db(get_settings())

    new_defs = {
        "chunk_size": 512,
        "chunk_overlap": 180,
        "chunk_min_target": 200,
    }
    expected_long = len(token_windows(count_tokens(long_text), **new_defs))
    expected_trash = len(token_windows(count_tokens(trash_text), **new_defs))
    with session(get_settings()) as conn:
        assert len(chunks.get_note_chunks(conn, short_id)) == 1
        assert chunks.get_note_chunks(conn, short_id)[0][2] == short_text
        assert len(chunks.get_note_chunks(conn, long_id)) == expected_long
        assert len(chunks.get_note_chunks(conn, trash_id)) == expected_trash
        # the reuse on the re-chunking: the single chunk ≤ CHUNK_SIZE got
        # a copy of the full vector from notes_vec, without a call to the encoder
        assert chunks.count_vectors(conn) == 1
        assert chunks.get_vector(
            conn, chunks.get_note_chunks(conn, short_id)[0][0]
        ) == pytest.approx(HashEmbedder(8).embed(short_text), abs=1e-6)
        assert chunks.count_pending(conn) == expected_long + expected_trash
        # notes_vec and the note statuses are not touched (the text did not change)
        # notes_vec and the statuses of the active notes are untouched (the text did not change);
        # for trash the status is 'ok' too (it was like that: the vectors of trash are alive)
        assert conn.execute(
            "SELECT COUNT(*) FROM notes WHERE vector_status = 'ok'",
        ).fetchone()[0] == 3
        assert vectors.count(conn) == 3  # the full vectors are alive
        stored = {k: v for k, v in conn.execute("SELECT key, value FROM meta")}
        assert stored["chunk_size"] == "512"
    started = [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "reindex_started"
    ]
    done = [r for r in caplog.records if getattr(r, "event", None) == "reindex_done"]
    assert len(started) == len(done) == 1
    assert started[0].from_chunk_size == "1024"  # type: ignore[attr-defined]
    assert started[0].to_chunk_size == "512"  # type: ignore[attr-defined]
    assert done[0].notes_rechunked == 3  # type: ignore[attr-defined]

    # the worker catches up: only the chunks without a reuse vector
    worker = BackgroundWorker(get_settings(), HashEmbedder(8))
    assert asyncio.run(worker.process_pending_chunks()) == expected_long + expected_trash
    with session(get_settings()) as conn:
        assert chunks.count_pending(conn) == 0


def test_overlap_change_shifts_windows(settings, monkeypatch) -> None:
    """A change of CHUNK_OVERLAP: the windows shift, the number of chunks changes."""
    notes = make_notes(settings)
    note_id = notes.save(text_with_tokens(2100))["id"]  # 3 chunks at overlap 180
    with session(settings) as conn:
        assert chunks.count_chunks(conn) == 3
    monkeypatch.setenv("CHUNK_OVERLAP", "0")
    get_settings.cache_clear()
    init_db(get_settings())
    new_defs = {
        "chunk_size": 1024,
        "chunk_overlap": 0,
        "chunk_min_target": 200,
    }
    with session(get_settings()) as conn:
        rows = chunks.get_note_chunks(conn, note_id)
        pending, vectorized = chunks.count_pending(conn), chunks.count_vectors(conn)
    assert len(rows) == len(token_windows(count_tokens(text_with_tokens(2100)), **new_defs)) == 2
    assert pending == 2
    assert vectorized == 0  # 2100 > CHUNK_SIZE — the reuse is not applicable


def test_model_and_chunk_change_together(settings, monkeypatch, caplog) -> None:
    """A change of the model/dimension AND the chunk parameters in one restart: one
    reindex_started/done, BOTH indexes are recreated, all the notes are pending,
    the chunks are re-split, the reuse is not applicable (there are no full vectors)."""
    notes = make_notes(settings)
    note_id = notes.save(text_with_tokens(2500))["id"]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        monkeypatch.setenv("EMBEDDING_DIM", "16")
        monkeypatch.setenv("CHUNK_SIZE", "512")
        get_settings.cache_clear()
        init_db(get_settings())
    new_defs = {"chunk_size": 512, "chunk_overlap": 180, "chunk_min_target": 200}
    expected = len(token_windows(2500, **new_defs))
    with session(get_settings()) as conn:
        ddl = conn.execute("SELECT sql FROM sqlite_master WHERE name='notes_vec'").fetchone()[0]
        assert "float[16]" in ddl
        assert len(chunks.get_note_chunks(conn, note_id)) == expected
        assert chunks.count_vectors(conn) == 0  # the reuse is impossible: notes_vec is empty
        assert chunks.count_pending(conn) == expected
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()[0] == "pending"
        stored = {k: v for k, v in conn.execute("SELECT key, value FROM meta")}
        assert stored["chunk_size"] == "512"
        assert stored["embedding_dim"] == "16"
    assert [r for r in caplog.records if getattr(r, "event", None) == "reindex_started"]


def test_identity_restart_is_noop(settings, tmp_path, monkeypatch, caplog) -> None:
    """The idempotence: a restart with the same parameters does not re-chunk and
    does not write the reindex events, the caught-up vectors are not reset."""
    notes = make_notes(settings)
    note_id = notes.save(text_with_tokens(2500))["id"]
    assert vectorize_notes(settings, HashEmbedder(8)) == 1  # notes_vec: the worker
    worker = BackgroundWorker(settings, HashEmbedder(8))
    assert asyncio.run(worker.process_pending_chunks()) == 3  # 2500 → 3 chunks
    with session(settings) as conn:
        before = (chunks.count_chunks(conn), chunks.count_vectors(conn))
        pk_vector = vectors.get_vector(conn, note_id)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        init_db(settings)  # the same env — an early exit "everything matched"
    with session(settings) as conn:
        after = (chunks.count_chunks(conn), chunks.count_vectors(conn))
    assert before == after
    assert pk_vector is not None  # the full vector is not reset by the idempotent run
    assert pk_vector == pytest.approx(HashEmbedder(8).embed(text_with_tokens(2500)), abs=1e-6)
    assert not [r for r in caplog.records if getattr(r, "event", None) == "reindex_started"]


def test_legacy_note_gets_chunks_on_chunk_param_change(
    tmp_path, monkeypatch
) -> None:
    """A note of the pre-Phase-7 era (without chunks, with a full vector) on a change of
    the chunk parameters is chunked for the first time; for a multi-chunk one only the texts
    (the chunk vectors — pending for the worker)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("MAX_NOTE_CHARS", "20000")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    legacy_text = text_with_tokens(2500)  # 3 chunks at the default parameters
    with session(settings) as conn:
        conn.execute(
            "INSERT INTO notes (id, text, vector_status) VALUES (?, ?, 'ok')",
            (1, legacy_text),
        )
        vectors.upsert(conn, 1, HashEmbedder(8).embed(legacy_text))
        assert chunks.count_chunks(conn) == 0  # a legacy note without chunks
    # the re-chunking on a change of CHUNK_SIZE covers the legacy ones too
    monkeypatch.setenv("CHUNK_SIZE", "512")
    get_settings.cache_clear()
    init_db(get_settings())
    new_defs = {"chunk_size": 512, "chunk_overlap": 180, "chunk_min_target": 200}
    expected = len(token_windows(2500, **new_defs))
    with session(get_settings()) as conn:
        rows = chunks.get_note_chunks(conn, 1)
        vectorized = chunks.count_vectors(conn)
        pending = chunks.count_pending(conn)
        note_vector = vectors.get_vector(conn, 1)
    assert len(rows) == expected  # chunked for the first time, by the new parameters
    assert rows[0][2].startswith(legacy_text[:40])  # the texts — from the splitter
    assert vectorized == 0  # multi-chunk: the reuse is not applicable
    assert pending == expected  # the chunk queue will pick it up
    assert note_vector is not None  # the full vector of the legacy note is not touched
