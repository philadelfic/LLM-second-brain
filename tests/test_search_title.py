"""Tests of the title search mode (lsb-0001-01, Step 3): SearchService.search_title.

The contract (FR-2.1/FR-2.2 + the owner's decisions D2/D3): strictly by the titles
(a substring in the text does not match — D3), a compact output of exactly five fields,
the score steps (1.0 — the title matched the query as a whole, 0.5 — a substring;
D2), the order (the exact ones above; among the partial ones — the occurrence closer to the beginning is above;
a tie — updated_at DESC → id DESC), the case-insensitivity for the Cyrillic AND
the Latin; the trash and title=NULL are excluded; the ns-filter — as in search(); the trigram-
rule "words ≥3 chars." is not applied (this is not FTS). The bm25 weights (FR-1.2):
a substring match in the title is above the same match in the text.
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services.namespaces import NamespaceError, NamespaceService
from app.services.notes import NoteService
from app.services.search import (
    HINT_NO_RESULTS_TITLE,
    MAX_TOP_K,
    SearchService,
    SearchValidationError,
)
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


def set_meta(
    note_id: int,
    *,
    updated_at: str | None = None,
    summary: str | None = None,
) -> None:
    """A direct edit of notes: a deterministic updated_at / a ready summary.

    updated_at is edited only in notes (the FTS trigger — UPDATE OF text, title —
    does not fire, the index is untouched); summary + summary_status='ok' —
    an imitation of a worked summarizer.
    """
    fields: list[str] = []
    params: list[object] = []
    if updated_at is not None:
        fields.append("updated_at = ?")
        params.append(updated_at)
    if summary is not None:
        fields.append("summary = ?, summary_status = 'ok'")
        params.append(summary)
    with session(get_settings()) as conn, transaction(conn):
        conn.execute(
            f"UPDATE notes SET {', '.join(fields)} WHERE id = ?",
            (*params, note_id),
        )


class TestMatching:
    def test_substring_in_title_found(self, service) -> None:
        """A substring of the title is found (the Cyrillic and the Latin)."""
        searcher, notes_service = service
        notes_service.save("План работ по кластеру", title="Развёртывание TaskFlow")
        hits = searcher.search_title("развёртыван")["results"]
        assert [hit["id"] for hit in hits] == [1]

    def test_case_insensitive_both_directions(self, service) -> None:
        """The case-insensitivity in both directions: an UPPERCASE query against
        a lowercase title and vice versa (SQLite lower() does not lower the Cyrillic —
        that is why the comparison is in Python)."""
        searcher, notes_service = service
        notes_service.save("Текст раз", title="Обновление сервера")
        notes_service.save("Текст два", title="open webui настройка")
        hit = searcher.search_title("ОБНОВЛЕНИЕ СЕРВЕРА")["results"][0]
        assert hit["id"] == 1 and hit["score"] == 1.0
        # the title entirely in another case — also an exact match:
        hit = searcher.search_title("OPEN WEBUI НАСТРОЙКА")["results"][0]
        assert hit["id"] == 2 and hit["score"] == 1.0
        # an UPPERCASE query as a substring of a lowercase title — 0.5:
        hit = searcher.search_title("OPEN WEBUI")["results"][0]
        assert hit["id"] == 2 and hit["score"] == 0.5
        # a partial match is also case-insensitive (0.5, not exact)
        assert searcher.search_title("СЕРВЕРА")["results"][0]["score"] == 0.5

    def test_no_trigram_rule(self, service) -> None:
        """The trigram rule "words ≥3 chars." is NOT applied here — this is not FTS:
        a two-character substring of the title is searched."""
        searcher, notes_service = service
        notes_service.save("Текст про реактор", title="Реакторный зал")
        assert [hit["id"] for hit in searcher.search_title("ре")["results"]] == [1]

    def test_text_only_substring_not_matched_d3(self, service) -> None:
        """Decision D3: a substring that occurs ONLY in the text does not match
        the title mode; the ordinary hybrid search() finds it."""
        searcher, notes_service = service
        notes_service.save(
            "Заметка про TaskFlow и его настройки", title="Список покупок"
        )
        empty = searcher.search_title("taskflow")
        assert empty["results"] == []
        assert empty["hint"] == HINT_NO_RESULTS_TITLE
        assert [hit["id"] for hit in searcher.search("TaskFlow")["results"]] == [1]

    def test_title_null_excluded(self, service) -> None:
        """The notes without a title (the legacy save path) do not take part in the title mode."""
        searcher, notes_service = service
        notes_service.save("TaskFlow упоминается только в тексте легаси")
        assert searcher.search_title("taskflow")["results"] == []
        notes_service.save("Свежая заметка с названием", title="TaskFlow")
        hits = searcher.search_title("taskflow")["results"]
        assert [hit["id"] for hit in hits] == [2]
        assert hits[0]["score"] == 1.0  # the title matched the query as a whole

    def test_trash_excluded(self, service) -> None:
        """A soft delete (trash) hides the note from the title mode too."""
        searcher, notes_service = service
        notes_service.save("Текст один", title="Дежурство Халпи")
        notes_service.save("Текст два", title="Дежурство Олега")
        notes_service.delete(1)
        assert [hit["id"] for hit in searcher.search_title("дежурство")["results"]] == [2]


class TestScoringAndOrder:
    def test_exact_beats_substring(self, service) -> None:
        """The steps of D2: the exact title match (1.0) is above the substring (0.5)."""
        searcher, notes_service = service
        notes_service.save("Текст про планировщик", title="Планировщик задач TaskFlow")
        notes_service.save("Ещё про планировщик", title="TaskFlow")
        hits = searcher.search_title("taskflow")["results"]
        assert [hit["id"] for hit in hits] == [2, 1]
        assert [hit["score"] for hit in hits] == [1.0, 0.5]

    def test_earlier_occurrence_first(self, service) -> None:
        """Among the partial ones (an equal score 0.5): the occurrence closer to the beginning
        of the title is above (updated_at is aligned — only the position decides)."""
        searcher, notes_service = service
        notes_service.save("Текст раз", title="Планировщик задач TaskFlow")
        notes_service.save("Текст два", title="TaskFlow — планировщик задач")
        set_meta(1, updated_at="2026-01-01T00:00:00Z")
        set_meta(2, updated_at="2026-01-01T00:00:00Z")
        hits = searcher.search_title("taskflow")["results"]
        assert [hit["id"] for hit in hits] == [2, 1]  # the position 0 against 17
        assert all(hit["score"] == 0.5 for hit in hits)

    def test_tie_updated_at_desc_then_id_desc(self, service) -> None:
        """A tie (equal scores and position): updated_at DESC; with an equal
        updated_at — id DESC."""
        searcher, notes_service = service
        notes_service.save("Текст один", title="Дежурство Халпи")
        notes_service.save("Текст два", title="Дежурство Халпи")
        set_meta(1, updated_at="2026-01-01T00:00:00Z")
        set_meta(2, updated_at="2026-02-01T00:00:00Z")
        hits = searcher.search_title("дежурство")["results"]
        assert [hit["id"] for hit in hits] == [2, 1]
        # an equal updated_at → id DESC (the note id=3 was inserted later)
        notes_service.save("Текст три", title="Дежурство Халпи")
        set_meta(3, updated_at="2026-02-01T00:00:00Z")
        hits = searcher.search_title("дежурство")["results"]
        assert [hit["id"] for hit in hits] == [3, 2, 1]

    def test_top_k_slice(self, service) -> None:
        """The top_k slice; the order with equal scores/positions — updated_at DESC."""
        searcher, notes_service = service
        for i in range(1, 4):
            notes_service.save(f"Текст дежурства номер {i}", title="Дежурство Халпи")
            set_meta(i, updated_at=f"2026-01-0{i}T00:00:00Z")
        assert len(searcher.search_title("дежурство")["results"]) == 3
        hits = searcher.search_title("дежурство", top_k=2)["results"]
        assert [hit["id"] for hit in hits] == [3, 2]


class TestValidation:
    def test_empty_query_rejected(self, service) -> None:
        searcher, _ = service
        with pytest.raises(SearchValidationError):
            searcher.search_title("")

    def test_too_long_query_rejected(self, service) -> None:
        """The same ceiling as in the semantic mode: max_query_chars=512."""
        searcher, _ = service
        with pytest.raises(SearchValidationError):
            searcher.search_title("х" * 513)

    def test_top_k_validation(self, service) -> None:
        """The range of top_k 1..MAX_TOP_K — SearchValidationError, as in search()."""
        searcher, _ = service
        with pytest.raises(SearchValidationError):
            searcher.search_title("слово", top_k=0)
        with pytest.raises(SearchValidationError):
            searcher.search_title("слово", top_k=MAX_TOP_K + 1)
        assert searcher.search_title("слово", top_k=1)["results"] == []


class TestOutput:
    def test_element_contract_exact_keys(self, service) -> None:
        """The compact contract of FR-2.2: exactly five fields — without a snippet,
        the full text, rrf_score/cosine/author/dates."""
        searcher, notes_service = service
        notes_service.save("Сервис TaskFlow общается", title="Обновление TaskFlow")
        hit = searcher.search_title("обновление")["results"][0]
        assert set(hit.keys()) == {"id", "title", "namespace", "summary", "score"}
        assert hit["title"] == "Обновление TaskFlow"
        assert hit["namespace"] == "default"
        assert hit["score"] == 0.5  # the query word — a substring, not the whole title

    def test_summary_pending_fallback_like_semantic(self, service) -> None:
        """summary_status='pending' → summary_of returns the first
        MAX_SUMMARY_CHARS of the text — as in the semantic output (§5.5)."""
        searcher, notes_service = service
        text = "Сервис TaskFlow общается через Ollama " + "слово " * 40
        notes_service.save(text, title="Обновление TaskFlow")
        hit = searcher.search_title("обновление")["results"][0]
        assert hit["summary"] == text[: get_settings().max_summary_chars]

    def test_summary_ready_returned_as_is(self, service) -> None:
        """A ready summary (summary_status='ok') is returned as is."""
        searcher, notes_service = service
        notes_service.save("Текст заметки про обновление", title="Обновление TaskFlow")
        set_meta(1, summary="Готовое суммари от суммаризатора")
        hit = searcher.search_title("обновление")["results"][0]
        assert hit["summary"] == "Готовое суммари от суммаризатора"

    def test_envelope_no_warning_and_hint_on_empty(self, service) -> None:
        """The envelope: there is no warning in the title mode (the embedding is not
        used); an empty result — {"results": [], "hint": ...}."""
        searcher, notes_service = service
        notes_service.save("Текст", title="Обновление TaskFlow")
        result = searcher.search_title("обновление")
        assert set(result.keys()) == {"results"}
        empty = searcher.search_title("несуществующее название")
        assert set(empty.keys()) == {"results", "hint"}
        assert empty["results"] == []
        assert empty["hint"] == HINT_NO_RESULTS_TITLE


class TestNamespaceFilter:
    """The ns-filter — as in search() (§5.7): a subtree / an exact node / an error."""

    @pytest.fixture
    def seeded_ns(self) -> SearchService:
        settings = get_settings()
        init_db(settings)
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки. Подпроекты — в листьях.")
        ns.create("work/sbos2020", "СУБО 2020: сервисы HR.")
        ns.create("projects", "Личные проекты.")
        notes = NoteService(settings)
        notes.save(
            "Реестр зарплат на сервере",
            title="Реестр зарплат СУБО",
            namespace="work/sbos2020",
        )
        notes.save(
            "Общие процессы работы",
            title="Общие процессы work",
            namespace="work",
        )
        notes.save(
            "Резюме и портфолио",
            title="Портфолио resume",
            namespace="projects",
        )
        return _searcher(settings)

    def test_subtree_filter(self, seeded_ns: SearchService) -> None:
        """work → work + work/sbos2020; a foreign node is not returned."""
        hits = seeded_ns.search_title("реестр", namespace="work")["results"]
        assert [hit["id"] for hit in hits] == [1]
        assert hits[0]["namespace"] == "work/sbos2020"

    def test_exact_filter(self, seeded_ns: SearchService) -> None:
        """namespace_exact=True — only the node itself; the leaf is excluded."""
        empty = seeded_ns.search_title("реестр", namespace="work", namespace_exact=True)
        assert empty["results"] == []
        hits = seeded_ns.search_title(
            "процессы", namespace="work", namespace_exact=True
        )["results"]
        assert [hit["id"] for hit in hits] == [2]

    def test_other_branch_excluded(self, seeded_ns: SearchService) -> None:
        """A note in a foreign node (a subtree) is not returned in either direction."""
        assert seeded_ns.search_title("реестр", namespace="projects")["results"] == []
        assert seeded_ns.search_title("портфолио", namespace="work")["results"] == []

    def test_unknown_namespace_is_error(self, seeded_ns: SearchService) -> None:
        with pytest.raises(NamespaceError):
            seeded_ns.search_title("реестр", namespace="unknown")


class TestBm25TitleWeight:
    """FR-1.2: a match in the title is ranked above the same match in the text."""

    @pytest.fixture
    def titled_pair(self) -> SearchService:
        """A pair of notes with the SAME substring in different columns of notes_fts:
        A (id=1) — in the title, B (id=2) — in the text. There is no vector side
        (save without vectorization): only FTS defines the ranking."""
        settings = get_settings()
        init_db(settings)
        notes = NoteService(settings)
        notes.save("Планировка встречи в переговорке", title="TaskFlow деплой")
        notes.save("Обсуждение TaskFlow в переговорке офиса", title="Общая заметка")
        return _searcher(settings)

    def test_fts_candidates_title_above_text(self, titled_pair: SearchService) -> None:
        """A direct test of _fts_candidates (internal, sorted by badness):
        the note with a substring in the title is before the note with a substring in the text."""
        expression = titled_pair._match_expression("taskflow")
        with session(get_settings()) as conn:
            rows = titled_pair._fts_candidates(conn, expression, None)
        assert [row["id"] for row in rows] == [1, 2]

    def test_search_ranks_title_match_above_text_match(
        self, titled_pair: SearchService
    ) -> None:
        """Through the hybrid search(): the vector side is empty (there are no vectors),
        the bm25 weights define the ranking — A is above B."""
        hits = titled_pair.search("taskflow")["results"]
        assert [hit["id"] for hit in hits] == [1, 2]


class TestFreshnessFilter:
    """no29-01: `updated_after` filters the title mode too (the boundary is inclusive)."""

    def test_search_title_updated_after(self, service) -> None:
        """An old title does not pass the freshness filter; the output does not change."""
        searcher, notes_service = service
        notes_service.save("Текст один", title="Дежурство Халпи")
        notes_service.save("Текст два", title="Дежурство Халпи")
        set_meta(1, updated_at="2026-01-01T00:00:00Z")
        set_meta(2, updated_at="2026-02-01T00:00:00Z")
        hits = searcher.search_title(
            "дежурство", updated_after="2026-02-01T00:00:00Z"
        )["results"]
        # the note exactly on the boundary is included; the old one is cut off
        assert [hit["id"] for hit in hits] == [2]
        assert set(hits[0]) == {"id", "title", "namespace", "summary", "score"}