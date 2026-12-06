"""Tests of SearchService (Phase 3, step 3.3): the FTS side, BM25, the snippet, the hint.

The base of the hybrid (the vector side — the orthogonal criteria of vec0, the degradation,
the RRF merge — tests/test_search_hybrid.py). Here is the trigram contract of FTS:
the substrings/word forms, the OR match of any word (BUG-001), the quotes, the output
without the full text.
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.search import MAX_TOP_K, SearchService, SearchValidationError
from app.storage.db import init_db, session, transaction


def _searcher(settings=None) -> SearchService:
    """SearchService with a deterministic HashEmbedder (no network, ARCH §7)."""
    settings = settings or get_settings()
    return SearchService(settings, HashEmbedder(settings.embedding_dim))


@pytest.fixture
def service() -> tuple[SearchService, NoteService]:
    settings = get_settings()
    init_db(settings)
    return _searcher(settings), NoteService(settings)


def unique(text: str) -> str:
    """A unique text: the HashEmbedder will not take the numbered siblings for duplicates.

    The dedup (Phase 3) cuts off the close texts — the counter/pagination tests need
    guaranteed "different" notes; we add a uuid tail to the text.
    """
    import uuid

    return f"{text} [{uuid.uuid4().hex[:8]}]"


def long_text(n_chars: int) -> str:
    word = "слово "
    return (word * (n_chars // len(word) + 1))[:n_chars]


class TestMatching:
    def test_substring_and_wordforms(self, service) -> None:
        """The trigram contract (REQUIREMENTS §5.4): the substrings ≥3 chars.,
        including the Russian word forms and the IP/tokens."""
        searcher, notes_service = service
        notes_service.save("Развёртывание TaskFlow выполнено на 192.168.1.50")
        assert searcher.search("развёртыван")["results"][0]["id"] == 1
        assert searcher.search("192.168.1.50")["results"][0]["id"] == 1
        # the case-independence of the tokenizer:
        assert searcher.search("TASKFLOW")["results"][0]["id"] == 1

    def test_multi_word_is_or_of_substrings(self, service) -> None:
        """BUG-001: the words ≥3 chars. — an OR of the substrings, not an AND. The note with all
        the words is above by BM25, but the note with a part of the words is found too:
        the AND lost the relevant notes, if one word of the query occurs nowhere
        ("openwebui chat_id" past the note about chat_id)."""
        searcher, notes_service = service
        notes_service.save("Сервис TaskFlow развёрнут на сервере")  # both words
        notes_service.save("TaskFlow — это сервис задач")  # only TaskFlow
        notes_service.save("Заметка про котиков")  # neither
        notes_service.save("Рецепт борща на вечер")
        notes_service.save("Прогулка по парку")
        hits = searcher.search("TaskFlow сервер")["results"]
        assert [r["id"] for r in hits] == [1, 2]  # both words — above by BM25
        # "deploy" occurs nowhere — the relevant ones are still found:
        deployed = searcher.search("TaskFlow deploy")["results"]
        assert {r["id"] for r in deployed} == {1, 2}

    def test_compound_token_parts_searched(self, service) -> None:
        """BUG-001: a compound query token is searched also by its ≥3-character
        parts: "open-webui" finds "Open WebUI" (the spelling in the text
        may differ from the spelling in the query)."""
        searcher, notes_service = service
        notes_service.save("Контейнер Open WebUI слушает порт 3000")
        result = searcher.search("open-webui контейнер")["results"]
        assert [r["id"] for r in result] == [1]

    def test_short_words_dropped_from_expression(self, service) -> None:
        """The words of 1–2 characters are dropped (the trigram does not see them at all);
        the three-character ones are already searched as ordinary words."""
        searcher, notes_service = service
        notes_service.save("Долгосрочная память работает")
        result = searcher.search("ре память")  # the two-letter word is dropped, we search the three-letter one
        assert [r["id"] for r in result["results"]] == [1]
        notes_service.save("Или память, или диск")  # now the three-letter word can be searched
        assert searcher.search("или память")["results"][0]["id"] == 2

    def test_punctuation_query_is_safe(self, service) -> None:
        """`AND`/the quotes/the parentheses in the query — not the FTS5 syntax, but the substrings:
        the query does not break MATCH and is searched literally."""
        searcher, notes_service = service
        notes_service.save('Вызов fts("x") AND (y) * готов')
        result = searcher.search('fts AND (y)')
        assert [r["id"] for r in result["results"]] == [1]  # both words are there
        # The FTS operators in the quotes — ordinary characters:
        assert [r["id"] for r in searcher.search('"пусто" OR "хлам"')["results"]] == []

    def test_bm25_ranking_more_hits_first(self, service) -> None:
        """More occurrences of the term — higher in the output."""
        _, notes_service = service
        notes_service.save("TaskFlow в начале и не упоминается больше")  # id=1
        notes_service.save(
            "TaskFlow помянут. TaskFlow снова. TaskFlow в конце"
        )  # id=2, three occurrences
        results = _searcher().search("TaskFlow")
        assert [r["id"] for r in results["results"]] == [2, 1]

    def test_deleted_notes_not_searchable(self, service) -> None:
        """The soft delete hides the note from the search too (the FTS index in trash)."""
        searcher, notes_service = service
        notes_service.save("Секрет про TaskFlow")
        notes_service.save("Ещё TaskFlow вариант")
        notes_service.delete(1)
        hits = searcher.search("TaskFlow")["results"]
        assert [r["id"] for r in hits] == [2]


class TestOutput:
    def _first(self, searcher: SearchService, note_id: int) -> dict:
        hits = searcher.search("TaskFlow")["results"]
        return next(r for r in hits if r["id"] == note_id)

    def test_element_contract(self, service) -> None:
        """Exactly the keys of FR-1 + title (decision №9); there is no full text in the output
        (memory_get is addressable)."""
        searcher, notes_service = service
        notes_service.save("Сервис TaskFlow общается", author="gpt")
        hit = self._first(searcher, 1)
        assert set(hit) == {
            "id", "title", "summary", "snippet", "summary_status", "rrf_score",
            "cosine", "created_at", "updated_at", "author", "namespace",  # Phase 10 + title (Phase 11)
            "chars",  # lsb-0010-04 (FR-4.1): the volume of the full text in characters
        }
        assert hit["chars"] == len("Сервис TaskFlow общается")  # not a snippet/summary
        assert hit["title"] is None  # the legacy save path without a title (decision №9)
        assert hit["author"] == "gpt"
        assert hit["namespace"] == "default"  # Phase 10: save without a namespace → default
        assert hit["cosine"] is None  # Phase 2 without vectors
        assert hit["summary_status"] == "pending"

    def test_title_carries_real_value(self, service) -> None:
        """Phase 11 (decision №9, follow-up 5b): the title in the output — the real
        value of notes.title (not a None reserve under the contract)."""
        searcher, notes_service = service
        notes_service.save(
            "Сервис TaskFlow обновился до 2.1", title="Обновление TaskFlow"
        )
        hit = self._first(searcher, 1)
        assert hit["title"] == "Обновление TaskFlow"

    def test_snippet_head_of_text(self, service) -> None:
        """The snippet — the first SNIPPET_CHARS=120 characters of the text (ARCH §4.2)."""
        searcher, notes_service = service
        notes_service.save("Сервис TaskFlow " + long_text(300))
        hit = self._first(searcher, 1)
        assert len(hit["snippet"]) == 120
        assert hit["snippet"] == ("Сервис TaskFlow " + long_text(300))[:120]
        notes_service.save("TaskFlow")  # shorter than the limit — the snippet = the whole text
        assert searcher.search("TaskFlow")["results"][0]["snippet"] == "TaskFlow"

    def test_summary_fallback_truncated(self, service) -> None:
        searcher, notes_service = service
        notes_service.save("Сервис TaskFlow " + long_text(250))
        hit = self._first(searcher, 1)
        expected = ("Сервис TaskFlow " + long_text(250))[:150]
        assert hit["summary"] == expected
        assert hit["summary_status"] == "pending"

    def test_rrf_score_single_source_formula(self, service) -> None:
        """rrf_score = 1/(RRF_K + rank), the rank starts from 1; there is no cosine."""
        searcher, notes_service = service
        notes_service.save("TaskFlow один")
        notes_service.save("TaskFlow TaskFlow TaskFlow")  # above by BM25
        result = searcher.search("TaskFlow")
        scores = [r["rrf_score"] for r in result["results"]]
        assert scores[0] == 1 / (get_settings().rrf_k + 1)
        assert scores[1] == 1 / (get_settings().rrf_k + 2)
        assert all(score > 0 and score <= 1 / 61 for score in scores)

    def test_no_warning_when_semantics_alive(self, service) -> None:
        """Phase 3: the warning only on a degradation (a failure of the query encoding);
        with a live vectorization the warning is absent."""
        _, notes_service = service
        notes_service.save("TaskFlow заметка")
        result = _searcher().search("TaskFlow")
        assert result["warning"] is None


class TestEmptyAndValidation:
    def test_no_results_hint(self, service) -> None:
        """§5.3: the models are not afraid to search — a hint instead of an error."""
        searcher, _notes_service = service
        result = searcher.search("нетакогослова")
        assert result["results"] == []
        assert "rephrase" in result["hint"]

    def test_all_words_too_short_hint(self, service) -> None:
        """A separate hint: every word is <3 chars."""
        searcher, _notes_service = service
        result = searcher.search("и а б")
        assert result["results"] == []
        assert "3 characters" in result["hint"]

    def test_query_length_validated(self, service) -> None:
        searcher, _ = service
        with pytest.raises(SearchValidationError):
            searcher.search("")
        with pytest.raises(SearchValidationError):
            searcher.search("х" * 513)  # > MAX_QUERY_CHARS

    def test_top_k_validation(self, service) -> None:
        searcher, _ = service
        with pytest.raises(SearchValidationError):
            searcher.search("слово", top_k=0)
        with pytest.raises(SearchValidationError):
            searcher.search("слово", top_k=MAX_TOP_K + 1)

    def test_top_k_limits_output(self, service) -> None:
        _, notes_service = service
        for i in range(1, 8):  # 7 matching notes
            notes_service.save(unique(f"TaskFlow догма номер {i}"))
        searcher = _searcher()
        assert len(searcher.search("TaskFlow")["results"]) == 5  # DEFAULT_TOP_K
        assert len(searcher.search("TaskFlow", top_k=3)["results"]) == 3

    def test_default_top_k_from_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEFAULT_TOP_K", "2")
        get_settings.cache_clear()
        init_db(get_settings())
        from app.services.notes import NoteService as NS

        notes_service = NS(get_settings())
        for i in range(1, 5):
            notes_service.save(unique(f"TaskFlow число {i}"))
        result = _searcher().search("TaskFlow")
        assert len(result["results"]) == 2


class TestSearchFreshness:
    """no29-01: the inclusive freshness boundary in the hybrid search."""

    @staticmethod
    def _set_updated_at(note_id: int, stamp: str) -> None:
        """A direct edit of updated_at (the FTS trigger — UPDATE OF text,title — does not fire)."""
        with session(get_settings()) as conn, transaction(conn):
            conn.execute(
                "UPDATE notes SET updated_at = ? WHERE id = ?", (stamp, note_id)
            )

    def test_search_updated_after_excludes_older(self, service) -> None:
        """A relevant but old note does not pass the freshness filter."""
        searcher, notes_service = service
        notes_service.save(unique("TaskFlow деплой на свежем сервере"))
        notes_service.save(unique("TaskFlow деплой на старом сервере"))
        self._set_updated_at(1, "2026-01-01T00:00:00Z")
        self._set_updated_at(2, "2026-03-01T00:00:00Z")
        hits = searcher.search(
            "TaskFlow деплой", updated_after="2026-02-01T00:00:00Z"
        )["results"]
        assert [r["id"] for r in hits] == [2]

    def test_search_updated_after_inclusive_and_namespace(self, service) -> None:
        """The boundary is inclusive; the filter combines with namespace/namespace_exact."""
        searcher, notes_service = service
        NamespaceService(get_settings()).create("work", "Work notes.")
        notes_service.save(unique("TaskFlow деплой в рабочем узле"), namespace="work")
        notes_service.save(unique("TaskFlow деплой в корневом узле"))
        self._set_updated_at(1, "2026-02-01T00:00:00Z")
        self._set_updated_at(2, "2026-02-01T00:00:00Z")
        hits = searcher.search(
            "TaskFlow деплой",
            namespace="work",
            namespace_exact=True,
            updated_after="2026-02-01T00:00:00Z",
        )["results"]
        assert [r["id"] for r in hits] == [1]


class TestCommentIsolation:
    """no24-02 (3.2.0): a note — NOT in the semantic index `notes_fts`."""

    def test_notes_fts_unchanged(self, service) -> None:
        """A word only from a comment: the ordinary search does not find it (the isolation).

        The comments are searched by a separate search (`comment_search`/`memory_comment_search`),
        the semantic `search` looks only at the title/text — the comment is not
        mixed in (§13.6).
        """
        searcher, notes_service = service
        saved = notes_service.save(
            unique("Заметка без ключевого слова в тексте"), title="Изоляция"
        )
        notes_service.update(saved["id"], comment="уникальноепометка слово")
        assert searcher.search("уникальноепометка")["results"] == []