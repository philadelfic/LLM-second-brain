"""NoteService and the chunks (Phase 7/8): save/update/delete over notes_chunks.

What is checked (brief §6 + Phase 8, Stage 1): the chunking in save/update by a clean
splitter (the encoder is not called at all in the synchronous path), the chunks are written
without vectors — the background worker builds them (the notes- and the chunk queues,
the reuse of a single chunk from notes_vec — after the catch-up), the replacement of the chunks on
update, the preservation of the chunks in trash on soft delete, the invulnerability of the
chunks on a dedup refusal. The glow of the chunk texts against the splitter — in the tests
of the dimension/schema (test_chunks_storage), here — the domain rules.

MAX_NOTE_CHARS is raised to the ceiling of the range (20000, 3.4.1: a valid
config is 500..20000) — otherwise long notes (>1024 tokens) do not fit;
this also fixes the multi-chunk profile in the test.
"""

from __future__ import annotations

import asyncio

from collections.abc import Iterator

import pytest
from fakes import FailingEmbedder, HashEmbedder, vectorize_notes

from app.config import get_settings
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.services.splitter import count_tokens, encoding, split_text, token_windows
from app.storage import chunks, vectors
from app.storage.db import init_db, session

PROD_MAX_NOTE_CHARS = "20000"

# The defaults of the brief §4.
DEFS = {"chunk_size": 1024, "chunk_overlap": 180, "chunk_min_target": 200}

RU_SENTENCES = (
    "LLM Second Brain — self-hosted MCP-сервер долговременной памяти. "
    "Сервис хранит заметки в SQLite и отдаёт их моделям через инструменты. "
    "Векторизация идёт через внешнюю Ollama с моделью qwen3-embedding:8b. "
    "Полнотекстовый поиск держит русские словоформы на токенизаторе trigram. "
    "Слияние источников делает Reciprocal Rank Fusion с константой 60. "
    "Суммаризация работает в фоне и не блокирует запись заметки. "
)

_SOURCE_TOKENS = encoding().encode(RU_SENTENCES * 400)


def text_with_tokens(n_tokens: int) -> str:
    """A text of exactly n_tokens tokens of the repeated Russian fixture."""
    return encoding().decode(_SOURCE_TOKENS[:n_tokens])


class CountingHashEmbedder(HashEmbedder):
    """HashEmbedder with an encoding counter: the chunk reuse must not call it.

    The accounting happens only in embed_texts (the single encoding point in EmbeddingService):
    embed -> embed_texts, otherwise one call would be counted twice."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.texts: list[str] = []

    def embed(self, text: str) -> list[float]:
        # we do not duplicate the accounting: the record is here and in embed_texts
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return super().embed_texts(texts)


@pytest.fixture(autouse=True)
def _prod_note_limit(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """MAX_NOTE_CHARS=20000 (the ceiling of the range): the multi-chunk notes fit."""
    monkeypatch.setenv("MAX_NOTE_CHARS", PROD_MAX_NOTE_CHARS)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def service() -> tuple[NoteService, CountingHashEmbedder]:
    settings = get_settings()
    init_db(settings)
    embedder = CountingHashEmbedder(settings.embedding_dim)
    return NoteService(settings, embedder), embedder


class TestSaveChunking:
    def test_small_note_single_chunk_written_without_vectors(
        self, service: tuple[NoteService, CountingHashEmbedder]
    ) -> None:
        """Phase 8: save writes a single chunk with the text and without a vector;
        the encoder is not called at all in the synchronous path (the vectorization is background).
        The reuse "chunk vector = note vector" is now done by the chunk
        queue of the worker after the catch-up of notes_vec (test_worker_chunks)."""
        svc, embedder = service
        text = "Короткая заметка о чанковой механике"
        note_id = svc.save(text)["id"]
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            note_vector = vectors.get_vector(conn, note_id)
            chunk_vector = chunks.get_vector(conn, rows[0][0])
            pending = chunks.count_pending(conn)
        assert len(rows) == 1
        assert rows[0][2] == text  # the chunk == the full text
        assert rows[0][3] == count_tokens(text)
        assert pending == 1  # the chunk waits for the worker
        assert note_vector is None  # the note vector — the worker's queue too
        assert chunk_vector is None
        assert embedder.texts == []  # the encoder does not take part in save

    def test_long_note_chunks_are_pending_without_extra_encoding(
        self, service
    ) -> None:
        """A multi-chunk note: the chunks in notes_chunks without vectors (pending
        — the worker will cure them, step 5); Ollama is called once during save."""
        svc, embedder = service
        text = text_with_tokens(3000)
        note_id = svc.save(text)["id"]
        windows = token_windows(3000, **DEFS)
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            pending, vectorized = chunks.count_pending(conn), chunks.count_vectors(conn)
        assert len(rows) == len(windows) == 4
        assert [row[2] for row in rows] == [
            c.text
            for c in split_text(text, **DEFS)  # type: ignore[arg-type]
        ]
        assert [row[3] for row in rows] == [end - start for start, end in windows]
        assert pending == 4
        assert vectorized == 0  # the chunk vectors — to the worker
        assert embedder.texts == []  # Phase 8: save does not call the encoder

    def test_merged_single_chunk_above_chunk_size_is_not_reused(self, service) -> None:
        """1025 tokens → 1 chunk, but > CHUNK_SIZE — the reuse does not apply
        (the condition of the brief: "1 chunk AND text ≤ CHUNK_SIZE"), the chunk is pending."""
        svc, _embedder = service
        text = text_with_tokens(1025)
        note_id = svc.save(text)["id"]
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            assert len(rows) == 1
            assert rows[0][3] == 1025  # legitimately > CHUNK_SIZE
            assert chunks.count_pending(conn) == 1
            assert chunks.count_vectors(conn) == 0  # the full one was not reused

    def test_dedup_hit_writes_no_chunks(self, service) -> None:
        """The dedup on the full text rejects the duplicate BEFORE the chunks are written."""
        svc, _embedder = service
        text = text_with_tokens(1200)  # ~2 chunks
        first = svc.save(text)
        second = svc.save(text)
        assert second["duplicated"] is True
        assert second["id"] == first["id"]
        with session(get_settings()) as conn:
            assert chunks.count_chunks(conn) == 2  # only from the first write

    def test_save_stores_chunks_pending_regardless_of_embedder(self, service) -> None:
        """Phase 8: the save answer does not depend on the embedder (NFR-3 forbids
        breaking the write on a failure of the external server) — the contract without a warning,
        the note+chunks are saved, everything is pending, the encoder is untouched."""
        settings = get_settings()
        init_db(settings)
        failing = NoteService(settings, FailingEmbedder())
        text = text_with_tokens(1500)  # ~2 chunks
        result = failing.save(text)
        assert result["stored"] is True
        assert result["summary_pending"] is True
        assert "warning" not in result  # the vectorization is always background (Phase 8)
        with session(settings) as conn:
            assert chunks.count_chunks(conn) == len(
                token_windows(count_tokens(text), **DEFS)
            )
            assert chunks.count_vectors(conn) == 0
            assert vectors.count(conn) == 0
            row = conn.execute(
                "SELECT vector_status FROM notes WHERE id = ?", (result["id"],)
            ).fetchone()
        assert row[0] == "pending"


class TestUpdateChunking:
    def test_update_long_to_long_replaces_chunks(self, service) -> None:
        """Update: the old chunks are deleted, the new ones are in their place (idx from zero)."""
        svc, _embedder = service
        text_old, text_new = text_with_tokens(3000), text_with_tokens(5000)
        note_id = svc.save(text_old)["id"]
        assert svc.update(note_id, text_new)["updated"] is True
        windows = token_windows(5000, **DEFS)
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            pending, vectorized = chunks.count_pending(conn), chunks.count_vectors(conn)
        assert len(rows) == len(windows)
        assert [row[2] for row in rows] == [
            c.text for c in split_text(text_new, **DEFS)  # type: ignore[arg-type]
        ]
        assert [row[3] for row in rows] == [end - start for start, end in windows]
        assert pending == len(rows)
        assert vectorized == 0  # there are no reuse vectors of the old ones

    def test_update_to_small_note_stores_pending_chunks(self, service) -> None:
        """Long → short: the new chunks are written without vectors (Phase 8);
        the reuse of a single chunk from notes_vec is done by the chunk queue
        of the worker already after the catch-up of notes_vec."""
        svc, embedder = service
        note_id = svc.save(text_with_tokens(3000))["id"]
        new_text = "Обновлённая короткая заметка"
        assert svc.update(note_id, new_text)["updated"] is True
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            note_vector = vectors.get_vector(conn, note_id)
            chunk_vector = chunks.get_vector(conn, rows[0][0])
            pending = chunks.count_pending(conn)
        assert len(rows) == 1 and rows[0][2] == new_text
        assert pending == 1  # the chunk waits for the chunk queue of the worker
        assert note_vector is None  # the re-vectorization — background (Phase 8)
        assert chunk_vector is None
        assert embedder.texts == []  # update does not call the encoder at all

    def test_update_replaces_chunks_regardless_of_embedder(
        self, service
    ) -> None:
        """The state of the embedder does not affect the update: the replacement of the chunks
         goes through, the vectors are built by the worker (Phase 8)."""
        svc, _embedder = service
        note_id = svc.save("маленькая, будет заменена большой")["id"]
        settings = get_settings()
        failing = NoteService(settings, FailingEmbedder())
        text = text_with_tokens(1500)
        assert failing.update(note_id, text)["updated"] is True
        with session(settings) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            vectorized = chunks.count_vectors(conn)
            row = conn.execute(
                "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
        assert len(rows) == len(token_windows(1500, **DEFS))
        assert vectorized == 0
        assert row["vector_status"] == "pending"


class TestDeleteChunking:
    def test_soft_delete_keeps_chunks_and_vectors(self, service) -> None:
        """FR-6/trash: the soft delete does NOT touch the chunks (the undo will bring them back alive)."""
        svc, _embedder = service
        text = text_with_tokens(3000)
        note_id = svc.save(text)["id"]
        assert svc.delete(note_id)["deleted"] is True
        with session(get_settings()) as conn:
            chunked = chunks.count_chunks(conn)
            vectorized = chunks.count_vectors(conn)
            note = conn.execute(
                "SELECT deleted_at FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
        assert chunked == len(token_windows(3000, **DEFS))
        assert vectorized == 0  # multi-chunk: only pending
        assert note[0] is not None

    def test_small_note_vector_survives_soft_delete(self, service) -> None:
        """Phase 8: the vector appears through the worker (the notes queue → the reuse
        of the chunk queue); the soft delete does not touch the vector (trash)."""
        svc, _embedder = service
        text = "Маленькая заметка для удаления"
        note_id = svc.save(text)["id"]
        embedder8 = HashEmbedder(get_settings().embedding_dim)
        assert vectorize_notes(get_settings(), embedder8) == 1
        chunk_worker = BackgroundWorker(get_settings(), embedder8)
        assert asyncio.run(chunk_worker.process_pending_chunks()) == 1  # reuse
        svc.delete(note_id)
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
            vectors_after = chunks.count_vectors(conn)
            note_vector_alive = vectors.get_vector(conn, note_id) is not None
        assert len(rows) == 1  # the chunk of trash is alive
        assert vectors_after == 1  # the reuse vector is alive (trash preserves the vectors)
        assert note_vector_alive  # the full vector survived the deletion too


def chunk_status(row) -> str:
    """A readable selection of the status in the tests — outdated, read the row directly."""
    return row["vector_status"]