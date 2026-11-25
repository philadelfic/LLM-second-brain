"""Background worker — chunk queue (Phase 7, step 5).

Checked (brief §6): reading out a batch of pending chunks, embeddings by
EMBEDDING_BATCH_SIZE (fake counter of batch sizes), concurrency up to
EMBEDDING_CONCURRENT_REQUESTS (threading barrier: three at once, the cap is
not exceeded), a failed embedding call does not spoil the others (NFR-3), reuse
of a single chunk ≤ CHUNK_SIZE from notes_vec without a second encoding,
protection against a race with memory_update (the vector of the old chunk is
not written to the replaced one — like `AND text = ?` in the summary), the
chunk loop in run (drains the queue, resets the interval, soft stop).

Deduplication of the text fixtures is disabled (NoDedup): equal long notes
here are working material, the dedup mechanics are covered by their own tests
(step 3).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import pytest
from fakes import FailingEmbedder, HashEmbedder, vectorize_notes
from test_notes_chunks import CountingHashEmbedder, text_with_tokens

from app.config import get_settings
from app.services.embedding import EmbeddingError
from app.services.notes import NoteService
from app.services.splitter import count_tokens, token_windows
from app.services.worker import BackgroundWorker
from app.storage import chunks, vectors
from app.storage.db import init_db, session

DEFS = {"chunk_size": 1024, "chunk_overlap": 180, "chunk_min_target": 200}


class NoDedup:
    """Deduplication disabled: the worker tests are not about duplicates (step 3)."""

    def find_by_text(
        self,
        text: str,
        namespace: str | None = None,
        conn: sqlite3.Connection | None = None,
    ):
        return None


def make_notes(settings, embedder) -> NoteService:
    return NoteService(settings, embedder, NoDedup())


class BatchRecordingEmbedder(HashEmbedder):
    """HashEmbedder that remembers the size of each embedding batch (fake batch-size counter)."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.batch_sizes: list[int] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        return super().embed_texts(texts)


class BarrierEmbedder(HashEmbedder):
    """Barrier encoder: a call waits until the concurrent parties gather.

    If the worker concurrency is lower than the parties, the barrier never
    completes: every call hits the timeout and fails with EmbeddingError
    (the queue does not move — the test sees zeros). The activity is tracked
    with a lock: the concurrency cap is checked as well.
    """

    def __init__(self, dim: int, parties: int, timeout: float = 5.0) -> None:
        super().__init__(dim)
        self.barrier = threading.Barrier(parties)
        self.timeout = timeout
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self._lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.barrier.wait(timeout=self.timeout)
        except threading.BrokenBarrierError as exc:  # did not match — an expected failure
            raise EmbeddingError("подъёмки не собрались: параллелизма мало") from exc
        finally:
            with self._lock:
                self.active -= 1
        return super().embed_texts(texts)


class FailingAfterN(HashEmbedder):
    """The first N embed_texts calls succeed, the rest raise EmbeddingError."""

    def __init__(self, dim: int, fail_after: int) -> None:
        super().__init__(dim)
        self._fail_after = fail_after
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls > self._fail_after:
            raise EmbeddingError("подъёмка не переживает этот прогон")
        return super().embed_texts(texts)


class MidFlightUpdateEmbedder(HashEmbedder):
    """Fake race: the note is updated while the encoding runs (ARCH §4.5)."""

    def __init__(self, dim: int, notes, note_id: int, new_text: str) -> None:
        super().__init__(dim)
        self._notes = notes
        self._note_id = note_id
        self._new_text = new_text
        self.triggered = False

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.triggered:
            self.triggered = True
            self._notes.update(self._note_id, self._new_text)
        return super().embed_texts(texts)


# --- fixtures ------------------------------------------------------------------


def set_env(monkeypatch: pytest.MonkeyPatch, tmp_path, **overrides: str) -> None:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("MAX_NOTE_CHARS", "20000")
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """compose defaults: batch 32, concurrent 3, interval 30."""
    set_env(monkeypatch, tmp_path)
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def batched(tmp_path, monkeypatch):
    """Embeddings of 2 chunks each, concurrency 2 — the read batch is 4."""
    set_env(
        monkeypatch,
        tmp_path,
        EMBEDDING_BATCH_SIZE="2",
        EMBEDDING_CONCURRENT_REQUESTS="2",
    )
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def single(tmp_path, monkeypatch):
    """Each embedding call = 1 chunk, up to 3 at once (the "3 at once" unit)."""
    set_env(
        monkeypatch,
        tmp_path,
        EMBEDDING_BATCH_SIZE="1",
        EMBEDDING_CONCURRENT_REQUESTS="3",
    )
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def chunk_fast(tmp_path, monkeypatch):
    """PENDING_RETRY_SEC=0 — the loop runs without pauses (asyncio loop tests)."""
    set_env(monkeypatch, tmp_path, PENDING_RETRY_SEC="0")
    settings = get_settings()
    init_db(settings)
    return settings


# --- batches and the read batch -------------------------------------------------


def test_long_note_chunks_vectorized_by_worker(settings) -> None:
    """Multi-chunk note: the worker embeds all the pending chunks."""
    notes = make_notes(settings, HashEmbedder(8))
    text = text_with_tokens(3000)
    note_id = notes.save(text)["id"]
    expected = len(token_windows(3000, **DEFS))
    worker = BackgroundWorker(settings, HashEmbedder(8))
    assert asyncio.run(worker.process_pending_chunks()) == expected
    hash_ = HashEmbedder(8)
    with session(settings) as conn:
        rows = chunks.get_note_chunks(conn, note_id)
        assert len(rows) == expected
        assert chunks.count_pending(conn) == 0
        for chunk_id, _idx, chunk_text, _tokens in rows:
            assert chunks.get_vector(conn, chunk_id) == pytest.approx(
                hash_.embed(chunk_text), abs=1e-6
            )


def test_chunks_encoded_from_pure_chunk_text_with_title(settings) -> None:
    """Decision D1 (lsb-0001 FR-1.1): the title is NOT part of the chunk vectors —
    the chunks (as before) are encoded from the plain chunk text; the title
    takes part only in the full notes_vec vector (a multi-chunk note — the
    reuse does not apply, the chunk queue has not changed)."""
    notes = make_notes(settings, HashEmbedder(8))
    text = text_with_tokens(3000)  # multi-chunk: the reuse does not apply
    title = "Название многочанковой заметки"
    note_id = notes.save(text, title=title)["id"]
    worker = BackgroundWorker(settings, HashEmbedder(8))
    expected = len(token_windows(3000, **DEFS))
    assert asyncio.run(worker.process_pending_chunks()) == expected
    hash_ = HashEmbedder(8)
    with session(settings) as conn:
        rows = chunks.get_note_chunks(conn, note_id)
        assert chunks.count_pending(conn) == 0
        for chunk_id, _idx, chunk_text, _tokens in rows:
            # the plain chunk text — as before lsb-0001-01 (decision D1)
            assert chunks.get_vector(conn, chunk_id) == pytest.approx(
                hash_.embed(chunk_text), abs=1e-6
            )
            # negative: title+text does not get into the chunk vector
            assert chunks.get_vector(conn, chunk_id) != pytest.approx(
                hash_.embed(f"{title}\n{chunk_text}"), abs=1e-6
            )


def test_batches_of_batch_size_by_fake_counter(settings) -> None:
    """The brief's "batches of 32" unit: 36 pending chunks → embedding batches [32, 4]."""
    notes = make_notes(settings, HashEmbedder(8))
    expected = 0
    for _number in range(9):  # 9 notes × 4 chunks = 36 (dedup disabled)
        expected += len(token_windows(3000, **DEFS))
        notes.save(text_with_tokens(3000))
    assert expected == 36
    recorder = BatchRecordingEmbedder(8)
    worker = BackgroundWorker(settings, recorder)
    assert asyncio.run(worker.process_pending_chunks()) == expected
    assert recorder.batch_sizes == [32, 4]
    with session(settings) as conn:
        assert chunks.count_pending(conn) == 0
        assert chunks.count_vectors(conn) == expected


def test_note_vector_queue_untouched_by_chunk_queue(settings) -> None:
    """The chunk loop does not touch the note statuses: the full vector is written
    by the notes queue only (Phase 8: after save it is still pending)."""
    notes = make_notes(settings, HashEmbedder(8))
    note_id = notes.save(text_with_tokens(3000))["id"]
    assert vectorize_notes(settings, HashEmbedder(8)) == 1  # Phase 8: the notes queue
    worker = BackgroundWorker(settings, HashEmbedder(8))
    assert asyncio.run(worker.process_pending_chunks()) == 4
    with session(settings) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
        assert vectors.count(conn) == 1  # the full vector is in place (from save)
        assert row["vector_status"] == "ok"  # not rewritten by the chunk loop


# --- concurrency ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_three_concurrent_requests(single) -> None:
    """The brief's "3 at once" unit: the barrier of three completes, the cap is 3."""
    notes = make_notes(single, HashEmbedder(8))
    for _ in range(3):
        notes.save(text_with_tokens(1500))  # 2 chunks each — 6 pending
    embedder = BarrierEmbedder(8, parties=3)
    worker = BackgroundWorker(single, embedder)
    # limit=6: the default read batch here is 3 (1×3) — we take everything at once.
    assert await worker.process_pending_chunks(limit=6) == 6
    assert embedder.calls == 6
    assert embedder.max_active <= 3  # the EMBEDDING_CONCURRENT_REQUESTS cap
    with session(single) as conn:
        assert chunks.count_pending(conn) == 0
        assert chunks.count_vectors(conn) == 6


@pytest.mark.asyncio
async def test_barrier_breaks_without_enough_concurrency(batched) -> None:
    """The concurrency of two is too low for a barrier of three: both embedding
    calls hang on the barrier, turn into EmbeddingError, the queue stays
    pending."""
    notes = make_notes(batched, HashEmbedder(8))
    for _ in range(2):
        notes.save(text_with_tokens(1500))  # 2+2 chunks
    embedder = BarrierEmbedder(8, parties=3, timeout=0.5)
    worker = BackgroundWorker(batched, embedder)
    assert await worker.process_pending_chunks() == 0
    with session(batched) as conn:
        assert chunks.count_pending(conn) == 4
        assert chunks.count_vectors(conn) == 0


def test_drain_rounds_of_batch_times_concurrency(batched) -> None:
    """The read batch = EMBEDDING_BATCH_SIZE × CONCURRENT_REQUESTS:
    6 pending chunks are drained in 4 + 2, then it is empty."""
    notes = make_notes(batched, HashEmbedder(8))
    for _ in range(3):
        notes.save(text_with_tokens(1500))
    worker = BackgroundWorker(batched, HashEmbedder(8))
    assert asyncio.run(worker.process_pending_chunks()) == 4
    assert asyncio.run(worker.process_pending_chunks()) == 2
    assert asyncio.run(worker.process_pending_chunks()) == 0


# --- failures, degradation ---------------------------------------------------------


def test_encoding_failure_keeps_chunk_queue_pending(settings) -> None:
    """Total encoding failure — 0 records, the chunks stay pending."""
    notes = NoteService(settings, FailingEmbedder())  # save: the note and the chunks are pending
    notes.save(text_with_tokens(1500))
    worker = BackgroundWorker(settings, FailingEmbedder())
    assert asyncio.run(worker.process_pending_chunks()) == 0
    with session(settings) as conn:
        assert chunks.count_pending(conn) == 2
        assert chunks.count_vectors(conn) == 0


def test_partial_failure_writes_success_batches(batched) -> None:
    """A failed embedding call does not cancel the others (NFR-3): the successful
    batch is written, the failed one is caught up by the next run."""
    notes = make_notes(batched, HashEmbedder(8))
    for _ in range(2):
        notes.save(text_with_tokens(1500))  # 2+2 chunks
    worker = BackgroundWorker(batched, FailingAfterN(8, fail_after=1))
    assert asyncio.run(worker.process_pending_chunks()) == 2  # the first embedding batch is ready
    with session(batched) as conn:
        assert chunks.count_vectors(conn) == 2
        assert chunks.count_pending(conn) == 2
    worker._embedding = HashEmbedder(8)
    assert asyncio.run(worker.process_pending_chunks()) == 2
    with session(batched) as conn:
        assert chunks.count_pending(conn) == 0
        assert chunks.count_vectors(conn) == 4


# --- reuse of a single chunk --------------------------------------------------------


def test_reuse_full_vector_for_single_chunk(settings) -> None:
    """Brief §6: 1 chunk ≤ CHUNK_SIZE and notes_vec is ready AFTER save (the reuse
    of step 3 did not trigger — there was no vector at the moment of writing)
    → the chunk vector is copied from the full one, the encoder is not
    called."""
    notes = NoteService(settings, FailingEmbedder())
    text = "Короткая заметка, векторизированная только в очереди полных векторов"
    note_id = notes.save(text)["id"]
    notes_queue = BackgroundWorker(settings, HashEmbedder(8))
    assert notes_queue.process_pending() == 1  # notes_vec became ok only after save
    chunker = CountingHashEmbedder(8)
    worker = BackgroundWorker(settings, chunker)
    assert asyncio.run(worker.process_pending_chunks()) == 1
    assert chunker.texts == []  # no encoding call — a copy from notes_vec
    with session(settings) as conn:
        rows = chunks.get_note_chunks(conn, note_id)
        assert chunks.count_pending(conn) == 0
        chunk_vector = chunks.get_vector(conn, rows[0][0])
        note_vector = vectors.get_vector(conn, note_id)
    assert chunk_vector == pytest.approx(note_vector, abs=1e-7)


def test_merged_single_chunk_above_chunk_size_is_encoded(settings) -> None:
    """1 chunk, but > CHUNK_SIZE (1025 tokens) — the reuse does NOT apply,
    the chunk is encoded by the worker like the others (the brief's
    "≤ CHUNK_SIZE" condition)."""
    notes = make_notes(settings, HashEmbedder(8))
    text = text_with_tokens(1025)
    note_id = notes.save(text)["id"]
    counter = CountingHashEmbedder(8)
    worker = BackgroundWorker(settings, counter)
    assert asyncio.run(worker.process_pending_chunks()) == 1
    with session(settings) as conn:
        rows = chunks.get_note_chunks(conn, note_id)
        assert len(rows) == 1
        assert chunks.count_pending(conn) == 0
    assert counter.texts == [rows[0][2]]  # the chunk was encoded, not copied


# --- race with memory_update ----------------------------------------------------------


def test_race_replaced_chunks_receive_no_stale_vector(settings) -> None:
    """Race with memory_update (ARCH §4.5): the update replaced the in-flight
    chunks with others (new id/text/tokens) — the vector of the processed
    text is not written (the `AND text = ?` analogue), no orphans are born;
    the new chunks are caught up by the next run."""
    notes = make_notes(settings, HashEmbedder(8))
    text = text_with_tokens(1500)
    note_id = notes.save(text)["id"]
    new_text = "Совершенно другой текст заметки для замены в фейк-гонке. " + text_with_tokens(1600)
    expected = len(token_windows(count_tokens(new_text), **DEFS))
    worker = BackgroundWorker(
        settings, MidFlightUpdateEmbedder(8, notes, note_id, new_text)
    )
    # the chunks were replaced during the encoding — no vector was written
    assert asyncio.run(worker.process_pending_chunks()) == 0
    with session(settings) as conn:
        assert chunks.count_vectors(conn) == 0  # the vector of the old text is not written
        assert chunks.count_chunks(conn) == expected  # the new chunks are in place
        assert chunks.count_pending(conn) == expected
    worker._embedding = HashEmbedder(8)
    assert asyncio.run(worker.process_pending_chunks()) == expected
    with session(settings) as conn:
        assert chunks.count_vectors(conn) == expected
        assert chunks.count_pending(conn) == 0


# --- the run() loop ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chunk_loop_drains_queue_and_resets_interval(chunk_fast) -> None:
    """The third worker loop drains the chunk queue and resets the interval."""
    notes = make_notes(chunk_fast, HashEmbedder(8))
    notes.save(text_with_tokens(1500))  # 2 pending chunks
    worker = BackgroundWorker(chunk_fast, HashEmbedder(8))
    task = asyncio.create_task(worker.run())
    vectorized = 0
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        with session(chunk_fast) as conn:
            vectorized = chunks.count_vectors(conn)
        if vectorized == 2:
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert vectorized == 2
    # the success reset the chunk queue interval to the initial one
    assert worker.chunk_interval == float(chunk_fast.pending_retry_sec)


def test_chunk_interval_starts_at_configured(settings) -> None:
    """Its own independent queue = its own back-off counter (ARCH §3.4)."""
    worker = BackgroundWorker(settings, HashEmbedder(8))
    assert worker.chunk_interval == float(settings.pending_retry_sec)