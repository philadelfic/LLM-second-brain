"""lsb-0010-02: the note links, level 1 — the `links` table, the calculation without LLM.

The calculation mechanics are checked (the job/backfill — statement 8, the
issuance — statement 10): three link kinds (`cosine`/`entities`/`mention`),
the kind priority for a pair, the idempotent recalculation of a single note,
the canonical order of the pair (`note_a < note_b`) and the `notes.links_at`
marker, the exclusions during the calculation (the note itself, soft-deleted;
"its own namespace" is NOT excluded here), the marker resets in `NoteService`,
`purge_orphans`.

Not a single model call: the vectors are set explicitly
(`app.storage.vectors`) — the cosines are deterministic; the
`entities`/`mention` kinds work even on a note without a vector
(`vector_status='pending'`), because their pool is FTS.
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder

from app.config import Settings, get_settings
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.search import SearchService
from app.storage import vectors
from app.storage.db import init_db, session

DIM = 8  # a small dimension: the cosines are set by the vector explicitly
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _vec(cosine: float) -> list[float]:
    """A unit vector with a given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def dim8(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The schema in the test DB; the dimension is 8 — the vectors are set literally."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _seed(settings: Settings, rows: list[tuple]) -> None:
    """The notes by direct SQL: (id, title, text, summary, vector, deleted_at)."""
    with session(settings) as conn:
        for note_id, title, text, summary, vector, deleted in rows:
            conn.execute(
                "INSERT INTO notes "
                "(id, title, text, summary, namespace, vector_status, deleted_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    note_id,
                    title,
                    text,
                    summary,
                    "work" if note_id % 2 == 0 else "default",
                    "ok" if vector is not None else "pending",
                    deleted,
                ),
            )
            if vector is not None:
                vectors.upsert(conn, note_id, vector)


def _links(monkeypatch: pytest.MonkeyPatch, **env: str) -> LinksService:
    """LinksService on the overridden environment (thresholds/pool)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    return LinksService(settings, search=SearchService(settings))


def _rows() -> list[tuple[int, int, str, float | None]]:
    """The `links` rows — (note_a, note_b, kind, score), in the canonical order."""
    with session(get_settings()) as conn:
        return [
            (row["note_a"], row["note_b"], row["kind"], row["score"])
            for row in conn.execute("SELECT * FROM links ORDER BY note_a, note_b")
        ]


def _pairs() -> set[tuple[int, int]]:
    return {(note_a, note_b) for note_a, note_b, _, _ in _rows()}


def _set_links_at(note_id: int, stamp: str | None) -> None:
    with session(get_settings()) as conn:
        conn.execute(
            "UPDATE notes SET links_at = ? WHERE id = ?", (stamp, note_id)
        )


def _links_at(note_id: int) -> str | None:
    with session(get_settings()) as conn:
        return conn.execute(
            "SELECT links_at FROM notes WHERE id = ?", (note_id,)
        ).fetchone()[0]


def _clear_links() -> None:
    """Clear the `links` table and reset the markers — a clean calculation run."""
    with session(get_settings()) as conn:
        conn.execute("DELETE FROM links")
        conn.execute("UPDATE notes SET links_at = NULL")


class TestCosine:
    """The `cosine` kind: the KNN by the note vector, the LINK_COSINE_THRESHOLD threshold."""

    def test_close_candidate_makes_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A candidate above the threshold (0.70) — a link, `score` = the cosine."""
        _seed(
            dim8,
            [
                (1, "Источник", "исходный текст", "", SOURCE, None),
                (2, "Близкая", "второй текст", "", _vec(0.75), None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "cosine", pytest.approx(0.75, abs=1e-4))]

    def test_threshold_boundary_is_inclusive(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The threshold is inclusive: a candidate exactly at the threshold stays.

        The threshold is taken measured (`similar_notes`), not the literal
        0.70: vec0 stores a float32, and 0.70 on the way back gives
        0.6999999881.
        """
        _seed(
            dim8,
            [
                (1, "Источник", "исходный текст", "", SOURCE, None),
                (2, "Близкая", "второй текст", "", _vec(0.70), None),
            ],
        )
        _, cosine = _links(monkeypatch)._search.similar_notes(1, 20, 0.0)[0]
        service = _links(monkeypatch, LINK_COSINE_THRESHOLD=str(cosine))
        assert service.compute_for_note(1) == 1
        assert _rows() == [(1, 2, "cosine", cosine)]

    def test_below_threshold_is_not_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A candidate below the threshold (0.69) — no link (the lazy threshold 0.50 is lower)."""
        _seed(
            dim8,
            [
                (1, "Источник", "исходный текст", "", SOURCE, None),
                (2, "Ниже порога", "второй текст", "", _vec(0.69), None),
            ],
        )
        service = _links(monkeypatch)
        _, cosine = service._search.similar_notes(1, 20, 0.0)[0]
        assert service.compute_for_note(1) == 0
        assert _rows() == []
        # The candidate is visible to the lazy level — the link threshold is stricter than the search one.
        assert service._search.similar_notes(1, 20, 0.50)[0][0] == 2
        assert cosine < 0.70


class TestEntities:
    """The `entities` kind: the common significant words of title+summary."""

    def test_two_shared_words_make_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2 common significant words → a link; `score` = common / max(words_a, words_b)."""
        _seed(
            dim8,
            [
                # No vector: the `entities` pool is FTS, the KNN is not needed.
                (1, "Архитектура решений", "исходный текст", "", None, None),
                (2, "Архитектура системы", "второй текст", "решений", None, None),
                (3, "Архитектура системы", "третий текст", "сводка", None, None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        # Common: "архитектура" + "решений" (2 of the 3 words of the candidate).
        assert _rows() == [(1, 2, "entities", pytest.approx(2 / 3, abs=1e-6))]

    def test_one_shared_word_is_not_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """1 common word < LINK_ENTITIES_MIN_COMMON (2) — no link."""
        _seed(
            dim8,
            [
                (1, "Архитектура решений", "исходный текст", "", None, None),
                (3, "Архитектура системы", "третий текст", "сводка", None, None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []

    def test_short_and_stop_words_do_not_participate(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The words shorter than LINK_ENTITIES_MIN_WORD_CHARS and the stop words are not counted as common.

        The source and the candidate share 5 short/stop words and 2
        significant ones: the link arises exactly by the significant words
        (score = 1.0), and the short and stop words do not change the count —
        otherwise the third candidate (only those) would also give a link.
        """
        _seed(
            dim8,
            [
                (
                    1,
                    "Архитектура сервера",
                    "первый текст",
                    "полностью механически этот план тут",
                    None,
                    None,
                ),
                (
                    2,
                    "Сводка решений",
                    "второй текст",
                    "полностью механически только можно",
                    None,
                    None,
                ),
                (
                    3,
                    "Отдельная сводка",
                    "третий текст",
                    "сводка этот план тут только можно",
                    None,
                    None,
                ),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        # Common significant: "полностью" + "механически" (2 of 4); the short
        # ("этот", "план", "тут") and the stop words ("только", "можно") are not counted.
        assert _rows() == [(1, 2, "entities", pytest.approx(0.5, abs=1e-6))]


class TestMention:
    """The `mention` kind: the title of another note occurs in the title/text of this one."""

    def test_title_in_text_makes_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The title of another note in the text → a link, `score` = NULL."""
        _seed(
            dim8,
            [
                (
                    1,
                    "Обзорная заметка",
                    "смотри Проект Альфа и аб, а ещё #4",
                    "",
                    None,
                    None,
                ),
                (2, "Проект Альфа", "посторонний текст", "", None, None),
                (3, "аб", "короткое название", "", None, None),
                (4, "Отдельная заметка", "четвёртый текст", "", None, None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]

    def test_short_title_is_not_a_candidate(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A title shorter than 3 chars (the trigram limit) does not become a link."""
        _seed(
            dim8,
            [
                (1, "Обзорная заметка", "смотри аб", "", None, None),
                (3, "аб", "короткое название", "", None, None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []

    def test_id_reference_is_not_a_link(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mention by `id` (#4) does not become a link — the rule is about the title."""
        _seed(
            dim8,
            [
                (1, "Обзорная заметка", "смотри заметку #4 и номер 4", "", None, None),
                (4, "Отдельная заметка", "четвёртый текст", "", None, None),
            ],
        )
        # The candidate is in the pool (the common word "заметка"), but its title is
        # not in the text: `mention` does not fire, `entities` — only 1 common word.
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []


class TestKindPriority:
    """The kind priority for a pair: mention > entities > cosine, one row per pair."""

    def test_mention_wins_over_cosine(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both links exist — `mention` is stored with a NULL score, one row."""
        _seed(
            dim8,
            [
                (1, "Источник", "см. Проект Альфа", "", SOURCE, None),
                (2, "Проект Альфа", "второй текст", "", _vec(0.95), None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]

    def test_entities_wins_over_cosine(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The entities and the cosine coincide — entities wins (the score ≠ the cosine)."""
        _seed(
            dim8,
            [
                (1, "Отчёт", "первый текст", "архитектуры сервера", SOURCE, None),
                (2, "Сводка", "второй текст", "архитектуры сервера", _vec(0.90), None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "entities", pytest.approx(2 / 3, abs=1e-6))]

    def test_all_three_rules_give_one_row(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All three rules coincide — exactly one row, the kind `mention`."""
        _seed(
            dim8,
            [
                (
                    1,
                    "Источник",
                    "см. Проект Альфа",
                    "архитектуры сервера",
                    SOURCE,
                    None,
                ),
                (
                    2,
                    "Проект Альфа",
                    "второй текст",
                    "архитектуры сервера",
                    _vec(0.95),
                    None,
                ),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]


class TestStorage:
    """Storage: the canonical order, the idempotency, the exclusions, the marker."""

    def test_pair_is_stored_in_canonical_order(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The pair is stored as note_a < note_b, even when the calculation goes by the larger one."""
        _seed(
            dim8,
            [
                (3, "Малая", "первый текст", "", _vec(0.90), None),
                (5, "Исходная", "второй текст", "", SOURCE, None),
            ],
        )
        assert _links(monkeypatch).compute_for_note(5) == 1
        assert _pairs() == {(3, 5)}

    def test_recompute_is_idempotent_and_refreshes_marker(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A repeated calculation does not spawn rows and rewrites the `links_at` marker."""
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Близкая", "второй текст", "", _vec(0.90), None),
            ],
        )
        service = _links(monkeypatch)
        assert service.compute_for_note(1) == 1
        first_rows = _rows()
        first_stamp = _links_at(1)
        assert first_stamp is not None

        _set_links_at(1, "2000-01-01T00:00:00Z")
        assert service.compute_for_note(1) == 1
        assert _rows() == first_rows  # neither new rows nor duplicates
        assert _links_at(1) != "2000-01-01T00:00:00Z"

    def test_stale_rows_are_replaced(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rows of the note are overwritten completely: the stale pair disappears.

        The neighbour is already calculated (the `links_at` marker is set) —
        the fate of the pair is decided by the recalculation of this note. A
        waiting neighbour (`links_at IS NULL`) would have saved the pair (the
        2A gate decision) — that is a separate scenario, see below.
        """
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Прочее", "второй текст", "", _vec(0.10), None),
            ],
        )
        _set_links_at(2, "2026-01-01T00:00:00Z")
        with session(dim8) as conn:
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) "
                "VALUES (1, 2, 'cosine', 0.99)"
            )
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []

    def test_soft_deleted_candidate_is_excluded(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A soft-deleted note (even with a close vector) does not go into a link."""
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Корзина", "второй текст", "", _vec(0.99), "2026-01-01T00:00:00Z"),
            ],
        )
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []

    def test_own_namespace_is_not_cut_off_at_compute(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exclusion of the "own" node happens at the issuance (arch §3.5), not at the calculation."""
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Сосед", "второй текст", "", _vec(0.90), None),
            ],
        )
        with session(dim8) as conn:  # one pair — one node
            conn.execute("UPDATE notes SET namespace = 'work' WHERE id IN (1, 2)")
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _pairs() == {(1, 2)}

    def test_trashed_source_keeps_rows(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The calculation over a trash note — 0 and without changes: the link rows stay alive."""
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Близкая", "второй текст", "", _vec(0.90), None),
            ],
        )
        service = _links(monkeypatch)
        assert service.compute_for_note(1) == 1
        with session(dim8) as conn:
            conn.execute(
                "UPDATE notes SET deleted_at = '2026-01-01T00:00:00Z' WHERE id = 1"
            )
        assert service.compute_for_note(1) == 0
        assert _pairs() == {(1, 2)}

    def test_unknown_note_gives_zero(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-existent id — 0 without an error and without rows."""
        assert _links(monkeypatch).compute_for_note(999) == 0
        assert _rows() == []


class TestDeterministicPairs:
    """The 2A gate decision: the kind of the pair is merged by the priority, the pair is not lost.

    The kind of the pair is not the "last recalculation" but the maximum by
    the priority (mention > entities > cosine); a pair that the note itself no
    longer finds, but the second side confirms (or the neighbour waits for its
    own recalculation), is not deleted by the recalculation. The result does
    not depend on the order of the queue traversal.
    """

    def test_kind_is_not_downgraded_on_neighbour_recompute(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The kind of the pair is not downgraded by the recalculation of the second note.

        Note 1 finds the neighbour as `mention` (the highest priority), while
        the recalculation of note 2 would give only `entities` — the merge
        keeps `mention`.
        """
        _seed(
            dim8,
            [
                (1, "Источник", "см. Проект Альфа", "архитектуры сервера", None, None),
                (2, "Проект Альфа", "второй текст", "архитектуры сервера", None, None),
            ],
        )
        service = _links(monkeypatch)
        assert service.compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]
        assert service.compute_for_note(2) == 1
        assert _rows() == [(1, 2, "mention", None)]  # not downgraded to entities

    def test_pair_confirmed_by_second_side_survives(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pair confirmed by the second side is not lost by the recalculation of the first one.

        The pair is created by note 2 (`mention`: its text contains the title
        of note 1); note 1 does not find such a link by itself (the vectors are
        far, there are no common words), but the neighbour confirms it — the
        pair stays.
        """
        _seed(
            dim8,
            [
                (1, "Заметка A", "обычный текст про сервер", "", SOURCE, None),
                (2, "Заметка B", "смотри Заметка A — подробности", "", _vec(0.10), None),
            ],
        )
        service = _links(monkeypatch)
        assert service.compute_for_note(2) == 1  # the second side creates the pair
        assert _rows() == [(1, 2, "mention", None)]
        assert service.compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]  # the neighbour confirmation kept it

    def test_pair_confirmed_by_nobody_is_deleted(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stale pair not confirmed by either side is deleted."""
        _seed(
            dim8,
            [
                (1, "Заметка A", "первый отдельный текст", "", SOURCE, None),
                (2, "Заметка B", "второй отдельный текст", "", _vec(0.10), None),
            ],
        )
        _set_links_at(1, "2026-01-01T00:00:00Z")
        _set_links_at(2, "2026-01-01T00:00:00Z")  # the neighbour is already calculated, it does not wait
        with session(dim8) as conn:
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) "
                "VALUES (1, 2, 'mention', NULL)"
            )
        assert _links(monkeypatch).compute_for_note(1) == 0
        assert _rows() == []

    def test_pair_is_kept_while_neighbour_waits(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """We keep the pair while the neighbour waits for its recalculation (`links_at IS NULL`).

        The fate of such a pair will be decided by the recalculation of the
        neighbour; it must not be lost now.
        """
        _seed(
            dim8,
            [
                (1, "Заметка A", "первый отдельный текст", "", SOURCE, None),
                (2, "Заметка B", "второй отдельный текст", "", _vec(0.10), None),
            ],
        )
        _set_links_at(1, "2026-01-01T00:00:00Z")  # the marker of the neighbour 2 is empty
        with session(dim8) as conn:
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) "
                "VALUES (1, 2, 'mention', NULL)"
            )
        assert _links(monkeypatch).compute_for_note(1) == 1
        assert _rows() == [(1, 2, "mention", None)]

    def test_outcome_is_independent_of_recompute_order(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The recalculation in two orders gives the same kind of the pair (determinism)."""
        _seed(
            dim8,
            [
                (1, "Источник", "см. Проект Альфа", "архитектуры сервера", None, None),
                (2, "Проект Альфа", "второй текст", "архитектуры сервера", None, None),
            ],
        )
        service = _links(monkeypatch)
        service.compute_for_note(1)
        service.compute_for_note(2)
        first = _rows()
        assert [row[2] for row in first] == ["mention"]

        _clear_links()
        service.compute_for_note(2)
        service.compute_for_note(1)
        assert _rows() == first  # the order of the queue traversal does not affect the result

    def test_repeated_recompute_keeps_a_single_row(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The idempotency is kept: a repeated recalculation does not spawn rows.

        A pair passes both through its own finding and through the
        confirmation of the neighbour.
        """
        _seed(
            dim8,
            [
                (1, "Заметка A", "обычный текст про сервер", "", SOURCE, None),
                (2, "Заметка B", "смотри Заметка A — подробности", "", _vec(0.10), None),
            ],
        )
        service = _links(monkeypatch)
        for _ in range(2):
            service.compute_for_note(1)
            service.compute_for_note(2)
        assert _rows() == [(1, 2, "mention", None)]


class TestPurgeOrphans:
    """`purge_orphans` — the hygiene of the rows of the physically deleted notes."""

    def test_orphan_row_is_deleted_and_normal_rows_kept(
        self, dim8: Settings, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed(
            dim8,
            [
                (1, "Источник", "первый текст", "", SOURCE, None),
                (2, "Близкая", "второй текст", "", _vec(0.90), None),
            ],
        )
        with session(dim8) as conn:
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) "
                "VALUES (1, 2, 'cosine', 0.9)"
            )
            conn.execute(
                "INSERT INTO links (note_a, note_b, kind, score) "
                "VALUES (1, 999, 'cosine', 0.9)"
            )
        assert _links(monkeypatch).purge_orphans() == 1
        assert _pairs() == {(1, 2)}


class TestMarkerResets:
    """The reset of `links_at` in `NoteService` returns the note to the calculation queue."""

    @pytest.fixture
    def notes(self, dim8: Settings) -> NoteService:
        return NoteService(dim8, HashEmbedder(dim8.embedding_dim))

    def test_compute_sets_marker(
        self, dim8: Settings, notes: NoteService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The calculation sets the marker (even when no links were found)."""
        note_id = notes.save("заметка про сервер и реестр")["id"]
        assert _links_at(note_id) is None
        assert _links(monkeypatch).compute_for_note(note_id) == 0
        assert _links_at(note_id) is not None

    def test_text_update_resets_marker(
        self, dim8: Settings, notes: NoteService
    ) -> None:
        note_id = notes.save("заметка про сервер и реестр")["id"]
        _set_links_at(note_id, "2026-01-01T00:00:00Z")
        notes.update(note_id, text="правленый текст заметки про реестр")
        assert _links_at(note_id) is None

    def test_title_update_resets_marker(
        self, dim8: Settings, notes: NoteService
    ) -> None:
        """The title changes both the vector and the entities/mention rules — the marker is reset."""
        note_id = notes.save("заметка про сервер и реестр")["id"]
        _set_links_at(note_id, "2026-01-01T00:00:00Z")
        notes.update(note_id, title="Новое название заметки")
        assert _links_at(note_id) is None

    def test_summary_update_keeps_marker(
        self, dim8: Settings, notes: NoteService
    ) -> None:
        note_id = notes.save("заметка про сервер и реестр")["id"]
        _set_links_at(note_id, "2026-01-01T00:00:00Z")
        notes.update(note_id, summary="краткая сводка заметки")
        assert _links_at(note_id) == "2026-01-01T00:00:00Z"

    def test_namespace_move_keeps_marker(
        self, dim8: Settings, notes: NoteService
    ) -> None:
        """A move between the nodes does not reset the marker: the links do not depend on the node."""
        NamespaceService(dim8).create("work", "Рабочие заметки.")
        note_id = notes.save("заметка про сервер и реестр")["id"]
        _set_links_at(note_id, "2026-01-01T00:00:00Z")
        notes.update(note_id, namespace="work")
        assert _links_at(note_id) == "2026-01-01T00:00:00Z"

    def test_merge_pair_resets_marker(
        self, dim8: Settings, notes: NoteService
    ) -> None:
        older = notes.save("заметка про сервер и реестр")["id"]
        newer = notes.save("вторая заметка про реестр сервера")["id"]
        _set_links_at(older, "2026-01-01T00:00:00Z")
        _set_links_at(newer, "2026-01-01T00:00:00Z")
        notes.merge_pair(older, "объединённый текст заметки", newer)
        assert _links_at(older) is None
