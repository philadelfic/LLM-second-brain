"""SearchService and the chunks (Phase 7, step 4): the aggregation, the fallback, the snippet.

The checked ones (the brief §6): the KNN over the chunks with the aggregation up to the notes (the best chunk
sets the cosine and the snippet), the fallback to the vector of the full text for the notes without
the ready chunks, the uniqueness of a note in the output (a small one with a reuse is not
duplicated), the filtering of the trash, the threshold is compared with the cosine of the BEST chunk.
The FTS side — test_search_service, the RRF mechanics — test_search_hybrid.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fakes import HashEmbedder, cosine, vectorize_notes

from app.config import get_settings
from app.services.notes import NoteService
from app.services.search import SearchService
from app.services.splitter import count_tokens, encoding, token_windows
from app.storage import chunks, vectors
from app.storage.db import init_db, session, transaction

PROD_MAX_NOTE_CHARS = "20000"

DEFS = {"chunk_size": 1024, "chunk_overlap": 180, "chunk_min_target": 200}

RU_SENTENCES = (
    "LLM Second Brain — self-hosted MCP-сервер долговременной памяти. "
    "Сервис хранит заметки в SQLite и отдаёт их моделям через инструменты. "
    "Векторизация идёт через внешнюю Ollama с моделью qwen3-embedding:8b. "
    "Полнотекстовый поиск держит русские словоформы на токенизаторе trigram. "
    "Слияние источников делает Reciprocal Rank Fusion с константой 60. "
    "Суммаризация работает в фоне и не блокирует запись заметки. "
)

_FACT = (
    "Зарплатный реестр за август 2026 хранится на сервере appsrv "
    "в каталоге /srv/payroll-reports. "
)

_SOURCE_TOKENS: list[int] | None = None


def _source_tokens() -> list[int]:
    """The token cache of the fixture (the tiktoken tokenization — not for every test)."""
    global _SOURCE_TOKENS
    if _SOURCE_TOKENS is None:
        _SOURCE_TOKENS = encoding().encode(RU_SENTENCES * 400)
    return _SOURCE_TOKENS


def text_with_tokens(n_tokens: int) -> str:
    """A text of exactly n_tokens tokens of the repeated Russian fixture."""
    return encoding().decode(_source_tokens()[:n_tokens])


def long_note_with_fact() -> str:
    """A multi-chunk note (~2700 tokens) with a unique fact at
    the token position ~1500 — inside the window of the chunk 2 (it does not get into the chunk 1/3)."""
    return text_with_tokens(1500) + _FACT + text_with_tokens(1200)


@pytest.fixture(autouse=True)
def _prod_limits(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """MAX_NOTE_CHARS=20000 (the ceiling of the range) — the multi-chunk notes in the tests."""
    monkeypatch.setenv("MAX_NOTE_CHARS", PROD_MAX_NOTE_CHARS)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _make_services(embedder: HashEmbedder) -> tuple[NoteService, SearchService]:
    settings = get_settings()
    return NoteService(settings, embedder), SearchService(settings, embedder)


@pytest.fixture
def services() -> tuple[NoteService, SearchService, HashEmbedder]:
    init_db(get_settings())
    embedder = HashEmbedder(get_settings().embedding_dim)
    notes, searcher = _make_services(embedder)
    return notes, searcher, embedder


def _vectorize_pending_chunks(embedder: HashEmbedder) -> int:
    """Vectorize the pending chunks (as the worker will do it, step 5)."""
    with session(get_settings()) as conn, transaction(conn):
        pending = chunks.pending_chunk_rows(conn, 10_000)
        for row in pending:
            chunks.upsert_vector(conn, row[0], embedder.embed(row[1]))
    return len(pending)


def _insert_legacy_note(text: str) -> int:
    """A note of the era before Phase 7: there is notes_vec, there are no rows in notes_chunks."""
    embedder = HashEmbedder(get_settings().embedding_dim)
    with session(get_settings()) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (text, author, vector_status) VALUES (?, 'x', 'ok')",
            (text,),
        )
        note_id = int(cursor.lastrowid or 0)
        vectors.upsert(conn, note_id, embedder.embed(text))
    return note_id


class TestAggregation:
    def test_fact_in_middle_found_via_best_chunk(
        self, monkeypatch
    ) -> None:
        """The scenario of the brief §1: a query by a fact from the middle of a long note
        finds it; the cosine — from the best chunk, the snippet — from it as well.
        The threshold is lowered (the HashEmbedder on a substring does not give 0.35 — it is the zone
        of the live Ollama, step 7); the aggregation mechanics — the same."""
        monkeypatch.setenv("MAX_NOTE_CHARS", PROD_MAX_NOTE_CHARS)
        monkeypatch.setenv("SCORE_THRESHOLD", "0.0")
        get_settings.cache_clear()
        init_db(get_settings())
        embedder = HashEmbedder(get_settings().embedding_dim)
        notes, searcher = _make_services(embedder)
        text = long_note_with_fact()
        note_id = notes.save(text)["id"]
        expected_chunks = len(token_windows(count_tokens(text), **DEFS))
        assert _vectorize_pending_chunks(embedder) == expected_chunks
        results = searcher.search("зарплатный реестр appsrv")["results"]
        assert [r["id"] for r in results][:1] == [note_id]
        hit = results[0]
        with session(get_settings()) as conn:
            rows = chunks.get_note_chunks(conn, note_id)
        query_vector = embedder.embed("зарплатный реестр appsrv")
        scored = sorted(
            (
                (
                    cosine(query_vector, embedder.embed(row_text)),
                    row_text,
                )
                for _row_id, _idx, row_text, _tokens in rows
            ),
            reverse=True,
        )
        best_cosine, best_chunk_text = scored[0]
        assert "appsrv" in best_chunk_text  # the fact is whole in the best chunk
        assert hit["cosine"] == pytest.approx(best_cosine, abs=1e-4)  # the float32 in vec0
        assert hit["snippet"] == best_chunk_text[: get_settings().snippet_chars]
        assert hit["snippet"] != text[: get_settings().snippet_chars]

    def test_rank_by_best_chunk_cosine_dim8(self, monkeypatch) -> None:
        """The vector source is ranked by the cosine of the best chunk: A (0.6)
        is in the output, B (the maximum 0.3 < the threshold) has no vector hit."""
        monkeypatch.setenv("EMBEDDING_DIM", "8")
        get_settings.cache_clear()
        init_db(get_settings())
        note_a, note_b = _notes_with_chunk_vectors_dim8(monkeypatch)
        query = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        searcher = SearchService(get_settings(), ScriptedEmbedder(8, [query]))
        results = searcher.search("Fundamentalt neuprofilieren", top_k=5)["results"]
        assert [r["id"] for r in results] == [note_a]
        assert results[0]["cosine"] == pytest.approx(0.6, abs=1e-6)
        assert results[0]["snippet"] == "а-два: лучший чанк с высокой близостью"[
            : get_settings().snippet_chars
        ]
        assert note_b not in [r["id"] for r in results]


class TestFallback:
    def test_legacy_note_without_chunks_found_by_full_vector(
        self, services
    ) -> None:
        """A note before Phase 7 (no notes_chunks) — a fallback to notes_vec:
        it is found, the cosine of the full text (1.0 on an identical query),
        the snippet from the beginning of the full text."""
        notes, searcher, _embedder = services
        text = "Легаси-заметка про ТаскФлоу: деплой прошёл 2026-08-29 без инцидентов"
        note_id = _insert_legacy_note(text)
        results = searcher.search(text)["results"]
        assert results[0]["id"] == note_id
        assert results[0]["cosine"] == pytest.approx(1.0, abs=1e-4)
        assert results[0]["snippet"] == text[: get_settings().snippet_chars]

    def test_pending_chunks_fall_back_to_full_vector(
        self, monkeypatch
    ) -> None:
        """A multi-chunk note with the pending chunks is searched by the full vector:
        the cosine equals the closeness of the query to the FULL vector, the snippet — from the beginning
        of the text (not of a chunk). We lower the threshold, because a substring is shorter than the note."""
        monkeypatch.setenv("MAX_NOTE_CHARS", PROD_MAX_NOTE_CHARS)
        monkeypatch.setenv("SCORE_THRESHOLD", "0.0")
        get_settings.cache_clear()
        init_db(get_settings())
        embedder = HashEmbedder(get_settings().embedding_dim)
        notes, searcher = _make_services(embedder)
        text = text_with_tokens(3000)
        note_id = notes.save(text)["id"]  # Phase 8: the chunks are pending at the worker
        # the full vector is completed by the worker (the notes queue) — we catch up:
        assert vectorize_notes(get_settings(), embedder) == 1
        with session(get_settings()) as conn:
            assert chunks.count_pending(conn) == len(
                token_windows(count_tokens(text), **DEFS)
            )
        query = "Полнотекстовый поиск держит русские словоформы"
        results = searcher.search(query)["results"]
        hit = next(r for r in results if r["id"] == note_id)
        # the vector candidates: a note without the ready chunks → the cosine of the FULL vector
        assert hit["cosine"] == pytest.approx(
            cosine(embedder.embed(query), embedder.embed(text)), abs=1e-4
        )
        assert hit["snippet"] == text[: get_settings().snippet_chars]

    def test_small_note_reuse_not_duplicated(self, services) -> None:
        """A small note (a reuse: the chunk vector == the full one) gets into the output
        ONLY once — both sources do not duplicate it."""
        notes, searcher, _embedder = services
        text = "Единственная маленькая заметка про чанки"
        note_id = notes.save(text)["id"]
        # Phase 8: the vector appears after the catch-up by the worker (the chunks are pending →
        # the search goes by the fallback over notes_vec).
        assert vectorize_notes(get_settings(), _embedder) == 1
        results = searcher.search(text, top_k=5)["results"]
        assert [r["id"] for r in results].count(note_id) == 1
        assert results[0]["cosine"] == pytest.approx(1.0, abs=1e-4)
        assert results[0]["snippet"] == text[: get_settings().snippet_chars]

    def test_trash_note_chunks_filtered(self, services) -> None:
        """A soft delete hides the note from the chunk search as well (the vectors are alive)."""
        notes, searcher, embedder = services
        note_id = notes.save(long_note_with_fact())["id"]
        _vectorize_pending_chunks(embedder)
        notes.delete(note_id)
        results = searcher.search("зарплатный реестр appsrv")["results"]
        assert [r["id"] for r in results] == []


# --- the helpers of dimension 8 (the scenario vectors, as in test_search_hybrid) --------


def _notes_with_chunk_vectors_dim8(monkeypatch: pytest.MonkeyPatch) -> tuple[int, int]:
    """A deterministic vector landscape: A — the best chunk 0.6 by the query E1,
    B — the maximum 0.3 (below the threshold 0.35) — has no vector source."""
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.35")
    get_settings.cache_clear()
    settings = get_settings()

    e1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    orthogonal = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # cosine(E1) = 0
    high = [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 0.6 ≥ 0.35
    low = [0.3, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 0.3 < 0.35

    def add_note(text: str, chunk_rows: list[tuple[str, list[float]]]) -> int:
        with session(settings) as conn, transaction(conn):
            cursor = conn.execute(
                "INSERT INTO notes (text, vector_status) VALUES (?, 'ok')", (text,)
            )
            note_id = int(cursor.lastrowid or 0)
            chunk_ids = chunks.replace_note_chunks(
                conn, note_id, [(chunk_text, 5) for chunk_text, _v in chunk_rows]
            )
            for chunk_id, (_chunk_text, vector) in zip(
                chunk_ids, chunk_rows, strict=True
            ):
                chunks.upsert_vector(conn, chunk_id, vector)
        return note_id

    note_a = add_note(
        "Первая заметка: два чанка рукописных",
        [
            ("а-один: ортогональный чанк", orthogonal),
            ("а-два: лучший чанк с высокой близостью", high),
        ],
    )
    note_b = add_note(
        "Вторая заметка: слабые чанки рукописные",
        [
            ("б-один: слабый чанк", low),
            ("б-два: слабее чанк", orthogonal),
        ],
    )
    return note_a, note_b


class ScriptedEmbedder:
    """A scenario embedder: the ready vectors in order (the query dim=8)."""

    def __init__(self, dim: int, queue: list[list[float]]) -> None:
        self.dim = dim
        self._queue = list(queue)

    def embed(self, _text: str) -> list[float]:
        if not self._queue:
            return [0.0] * self.dim
        return self._queue.pop(0) if len(self._queue) > 1 else self._queue[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def close(self) -> None:
        return None