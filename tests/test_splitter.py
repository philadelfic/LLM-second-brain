"""The unit tests of the token splitter of the chunks (Phase 7, step 1).

The checked ones: the arithmetic of the sliding windows (including the pure cases without tiktoken),
the merging of a short tail with the previous chunk, the junctions (overlap) between the neighbouring
chunks, the honesty of the chunks as the token slices (rus/eng), the validation of the parameters.
On the English fixture we check the junctions also at the level of the decoded text —
the single-byte characters exclude the U+FFFD at the window boundaries; for the Russian prose
the window boundaries are checked at the token level (the byte-fallback bugs of the boundary —
a documented defect of the splitter, it does not distort the full text).
The restrictions of the chunk parameters of Settings are in test_config_limits.py.
"""

from __future__ import annotations

import pytest

from app.services.splitter import (
    Chunk,
    count_tokens,
    encoding,
    split_text,
    token_windows,
)

# The defaults of the brief §4.
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 180
CHUNK_MIN_TARGET = 200

DEFAULTS: dict[str, int] = {
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "chunk_min_target": CHUNK_MIN_TARGET,
}

RU_SENTENCES = (
    "LLM Second Brain — self-hosted MCP-сервер долговременной памяти. "
    "Сервис хранит заметки в SQLite и отдаёт их моделям через инструменты. "
    "Векторизация идёт через внешнюю Ollama с моделью qwen3-embedding:8b. "
    "Полнотекстовый поиск держит русские словоформы на токенизаторе trigram. "
    "Слияние источников делает Reciprocal Rank Fusion с константой 60. "
    "Суммаризация работает в фоне и не блокирует запись заметки. "
)

ENG_SENTENCES = (
    "The second brain stores notes in SQLite and serves them to models. "
    "Vector search runs on an external Ollama embedding service. "
    "Full text search keeps word forms on a trigram tokenizer. "
    "Reciprocal Rank Fusion merges both sources with constant 60. "
    "Summarization runs in background and never blocks writes. "
)


def text_with_tokens(n_tokens: int) -> str:
    """A text of exactly n_tokens tokens of the repeated Russian fixture."""
    tokens = encoding().encode(RU_SENTENCES * 400)
    return encoding().decode(tokens[:n_tokens])


class TestTokenWindowsArithmetic:
    """The pure arithmetic of the windows — the exact starts/ends without tiktoken."""

    def test_empty_and_negative_range_gives_no_windows(self) -> None:
        assert token_windows(0, **DEFAULTS) == []
        assert token_windows(-10, **DEFAULTS) == []

    def test_single_window_when_fits_chunk_size(self) -> None:
        assert token_windows(1, **DEFAULTS) == [(0, 1)]
        assert token_windows(CHUNK_SIZE, **DEFAULTS) == [(0, CHUNK_SIZE)]

    def test_stride_and_seams_at_brief_defaults(self) -> None:
        """7500 tokens → 9 windows (the brief §4: 20 000 chars ≈ ≤9 chunks)."""
        windows = token_windows(7500, **DEFAULTS)
        assert len(windows) == 9
        assert windows[0] == (0, CHUNK_SIZE)
        stride = CHUNK_SIZE - CHUNK_OVERLAP
        for first, second in zip(windows, windows[1:]):
            assert second[0] - first[0] == stride
            assert first[1] - second[0] == CHUNK_OVERLAP  # the junction: the overlap of the windows
            assert first[1] - first[0] == CHUNK_SIZE  # the full windows
        assert windows[-1] == (6752, 7500)

    def test_coverage_is_contiguous(self) -> None:
        """The windows cover [0, total) without holes, the last one reaches the end."""
        total = 7500
        windows = token_windows(total, **DEFAULTS)
        assert windows[0][0] == 0
        for first, second in zip(windows, windows[1:]):
            assert second[0] < first[1]  # an overlap, not a gap
        assert windows[-1][1] == total

    def test_short_tail_merged_into_previous(self) -> None:
        """1025 tokens: the tail 181 < CHUNK_MIN_TARGET=200 → merged, 1 window."""
        assert token_windows(1025, **DEFAULTS) == [(0, 1025)]

    def test_tail_at_min_target_not_merged(self) -> None:
        """A tail of exactly 200 tokens — is not a «cut» any more, it stays its own."""
        windows = token_windows(1025 + 19, **DEFAULTS)
        assert windows == [(0, CHUNK_SIZE), (844, 1025 + 19)]

    def test_small_params_window_count_and_merge(self) -> None:
        """Small numbers — a verifiable arithmetic: size=50, overlap=10, min=20."""
        params = {"chunk_size": 50, "chunk_overlap": 10, "chunk_min_target": 20}
        # The tail 40 ≥ 20: three windows, the junctions by stride=40.
        assert token_windows(120, **params) == [(0, 50), (40, 90), (80, 120)]
        # The tail 15 < 20 → merged with the previous one (55 > 50 — legitimately).
        assert token_windows(55, **params) == [(0, 55)]
        # The merged tail is limited: ≤ size + (min_target − overlap − 1) = 59.
        assert token_windows(93, **params) == [(0, 50), (40, 93)]

    def test_invalid_overlap_is_fatal(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            token_windows(10, chunk_size=50, chunk_overlap=50, chunk_min_target=5)
        with pytest.raises(ValueError, match="chunk_overlap"):
            token_windows(10, chunk_size=50, chunk_overlap=60, chunk_min_target=5)

    def test_invalid_min_target_is_fatal(self) -> None:
        with pytest.raises(ValueError, match="chunk_min_target"):
            token_windows(10, chunk_size=50, chunk_overlap=5, chunk_min_target=0)
        with pytest.raises(ValueError, match="chunk_min_target"):
            token_windows(10, chunk_size=50, chunk_overlap=5, chunk_min_target=51)

    def test_min_target_equal_to_size_is_degenerate_but_legal(self) -> None:
        # Degenerate, but legal: the merging when the tail is strictly less than size.
        # tail 45 < 50 → merged; tail 50 == min_target → it stays its own.
        params: dict[str, int] = {
            "chunk_size": 50,
            "chunk_overlap": 10,
            "chunk_min_target": 50,
        }
        assert token_windows(85, **params) == [(0, 85)]
        assert token_windows(90, **params) == [(0, 50), (40, 90)]


class TestSplitText:
    """The chunks as the decoded token slices: rus/eng, the junctions, the tails."""

    def test_empty_text_gives_no_chunks(self) -> None:
        assert split_text("", **DEFAULTS) == []

    def test_short_russian_text_is_single_chunk_roundtrip(self) -> None:
        text = RU_SENTENCES
        chunks = split_text(text, **DEFAULTS)
        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert chunks[0].text == text  # decode∘encode without losses
        assert chunks[0].tokens == count_tokens(text)

    def test_short_english_text_is_single_chunk_roundtrip(self) -> None:
        text = ENG_SENTENCES
        chunks = split_text(text, **DEFAULTS)
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].tokens == count_tokens(text)

    def test_long_russian_text_chunk_count_matches_windows(self) -> None:
        text = text_with_tokens(3000)
        windows = token_windows(3000, **DEFAULTS)
        chunks = split_text(text, **DEFAULTS)
        assert len(chunks) == len(windows)
        assert [c.tokens for c in chunks] == [end - start for start, end in windows]
        assert all(c.tokens > 0 for c in chunks)

    def test_chunks_are_exact_token_slices(self) -> None:
        """Each chunk — an honest decode of its window (not a reassembled string)."""
        text = text_with_tokens(2500)
        tokens = encoding().encode(text)
        windows = token_windows(len(tokens), **DEFAULTS)
        chunks = split_text(text, **DEFAULTS)
        for (start, end), chunk in zip(windows, chunks, strict=True):
            assert chunk.text == encoding().decode(tokens[start:end])

    def test_merged_tail_chunk_is_exact_full_text(self) -> None:
        text = text_with_tokens(1025)  # the tail 181 < 200 → is merged
        chunks = split_text(text, **DEFAULTS)
        assert len(chunks) == 1
        assert chunks[0].tokens == 1025  # legitimately > CHUNK_SIZE
        assert chunks[0].text == text

    def test_all_full_windows_carry_chunk_size_tokens(self) -> None:
        """All the windows, except the last one, are exactly CHUNK_SIZE tokens."""
        chunks = split_text(text_with_tokens(3000), **DEFAULTS)
        assert all(c.tokens == CHUNK_SIZE for c in chunks[:-1])

    def test_first_and_last_windows_span_whole_text(self) -> None:
        windows = token_windows(3000, **DEFAULTS)
        assert windows[0][0] == 0  # the first chunk from the beginning of the text
        assert windows[-1][1] == 3000  # the last one — up to the end of the text


def _english_text_with_tokens(n_tokens: int) -> str:
    """A text of exactly n_tokens tokens of the English fixture (without U+FFFD)."""
    tokens = encoding().encode(ENG_SENTENCES * 400)
    return encoding().decode(tokens[:n_tokens])


class TestSeamsInDecodedText:
    """The junctions at the TEXT level — on the single-byte English fixture."""

    def test_overlap_tail_of_prev_equals_head_of_next(self) -> None:
        """The tail of the previous chunk (the overlap of the tokens) == the head of the next one:
        a fact that crossed the window boundary is whole in both chunks."""
        text = _english_text_with_tokens(3000)
        tokens = encoding().encode(text)
        windows = token_windows(len(tokens), **DEFAULTS)
        chunks = split_text(text, **DEFAULTS)
        for (prev_start, prev_end), (next_start, next_end), prev_c, next_c in zip(
            windows[:-1],
            windows[1:],
            chunks[:-1],
            chunks[1:],
            strict=True,
        ):
            overlap = encoding().decode(tokens[next_start:prev_end])
            assert len(overlap) > 0
            assert prev_c.text.endswith(overlap)
            assert next_c.text.startswith(overlap)

    def test_no_replacement_chars_on_ascii_fixture(self) -> None:
        """On the single-byte fixture the window boundaries do not give the replacement characters."""
        chunks = split_text(_english_text_with_tokens(3000), **DEFAULTS)
        assert all("\ufffd" not in c.text for c in chunks)