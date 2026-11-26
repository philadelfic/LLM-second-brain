"""Tests of TermsService (lsb-0008-01): the key (`term` + `context`), the ambiguity
without an overwrite, the hints on write, the two-step search of "all the senses", the isolation,
the soft delete and the release of the key.

ARCH lsb-0008 §3.1–3.5, §3.7: `term` ≤100, `context` ≤40 (ALWAYS required),
`definition` ≤350 — the refusals with the verbatim hints; the key matched → UPDATE,
a close context (the trigram similarity ≥ `term_context_similarity` = 0.75) →
a soft refusal WITHOUT a write, otherwise → a new sense; a successful answer carries `senses` and
`contexts`; the search: an exact normalized lookup (`exact: true`, ALL the senses) →
the hybrid of the area (`exact: false` + a hint) → empty + a hint. Embedding is NOT called at
write time; the deletion is soft, the key is released (a partial UNIQUE).
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import Settings, get_settings
from app.services.areas import normalize_key
from app.services.embedding import EmbeddingError
from app.services.notes import NoteService
from app.services.search import SearchService
from app.services.skills import SkillsService
from app.services.terms import (
    HINT_CONTEXT_CLOSE,
    HINT_CONTEXT_LIMIT,
    HINT_CONTEXT_REQUIRED,
    HINT_DEFINITION_LIMIT,
    HINT_NOT_FOUND,
    HINT_NO_EXACT,
    HINT_TERM_LIMIT,
    HINT_TERM_REQUIRED,
    TermValidationError,
    TermsService,
)
from app.services.user_facts import UserFactsService
from app.storage.db import init_db, session

DIM = 8

# Canon §3.7 — the verbatim texts (we check the constants against the literals: the text
# may only be changed in the arch doc).
CANON_HINT_NO_EXACT = (
    "no exact term — the senses above are the closest by meaning, not an "
    "exact match: check them against the context of the conversation"
)
CANON_HINT_NOT_FOUND = (
    "term not found — there is no such term in this memory; save it via "
    "terms_save(term, context, definition) if it is worth keeping"
)
CANON_HINT_CONTEXT_CLOSE = (
    "not saved: context '{given}' is too close to the existing one "
    "'{existing}' (id={id}) — reuse that context wording, or make the new "
    "context clearly different"
)
CANON_HINT_TERM_LIMIT = "not saved: term limit is 100 characters — shorten it"
CANON_HINT_CONTEXT_LIMIT = (
    "not saved: context limit is 40 characters — shorten it"
)
CANON_HINT_DEFINITION_LIMIT = (
    "not saved: definition limit is 350 characters — shorten it"
)
CANON_HINT_CONTEXT_REQUIRED = (
    "not saved: context is required — specify the context in which the term "
    "is used (≤40 characters)"
)

# The case of one term in different contexts (§3.2/§3.5) — different records.
TERM = "ГЗ"
CONTEXT_STUDENTS = "студенты МГУ"
DEFINITION_STUDENTS = "государственное задание у студентов"
CONTEXT_ACCOUNTING = "бухгалтерия"
DEFINITION_ACCOUNTING = "государственное задание в бухгалтерии"


class RecordingEmbedder:
    """Fake embedder with a call log: writing a term does NOT call the encoder.

    Any call is a test failure: the closeness of the context is computed with trigrams,
    the write vector is caught up by the worker's `areas` loop (§3.5, substrate §3.3).
    """

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        raise EmbeddingError(
            "эмбеддер не должен вызываться при записи термина"
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def close(self) -> None:  # interface compatibility with EmbeddingService
        return None


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB of dimension 8 + the settings (the vector — HashEmbedder, no network).

    The skill-creator seed (lsb-0007-04) is removed: the terms area does not read it, but
    we check the isolation on an empty registry.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


@pytest.fixture
def service(settings: Settings) -> TermsService:
    """TermsService over an initialized DB (the DI embedder — HashEmbedder)."""
    return TermsService(settings, HashEmbedder(DIM))


def _row(term_id: int) -> dict | None:
    """A direct row read (checks of "the row is alive", the statuses, the key forms)."""
    with session(get_settings()) as conn:
        row = conn.execute(
            "SELECT * FROM terms WHERE id = ?", (term_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def _active_ids() -> list[int]:
    """The ids of the active records of the area (only the active ones — deleted_at IS NULL)."""
    with session(get_settings()) as conn:
        rows = conn.execute(
            "SELECT id FROM terms WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
    return [int(row["id"]) for row in rows]


class TestCanonAndFormLimits:
    """The canon §3.7 verbatim and the form limits: the boundary — ok, boundary+1 — a refusal."""

    def test_canon_texts_verbatim(self) -> None:
        assert HINT_NO_EXACT == CANON_HINT_NO_EXACT
        assert HINT_NOT_FOUND == CANON_HINT_NOT_FOUND
        assert HINT_CONTEXT_CLOSE == CANON_HINT_CONTEXT_CLOSE
        assert HINT_TERM_LIMIT == CANON_HINT_TERM_LIMIT
        assert HINT_CONTEXT_LIMIT == CANON_HINT_CONTEXT_LIMIT
        assert HINT_DEFINITION_LIMIT == CANON_HINT_DEFINITION_LIMIT
        assert HINT_CONTEXT_REQUIRED == CANON_HINT_CONTEXT_REQUIRED

    def test_term_100_ok_101_rejected(
        self, service: TermsService, settings: Settings
    ) -> None:
        limit = settings.term_max_chars
        assert limit == 100
        assert service.save("t" * limit, "контекст", "def")["created"] is True
        with pytest.raises(TermValidationError) as exc:
            service.save("t" * (limit + 1), "контекст", "def")
        assert str(exc.value) == CANON_HINT_TERM_LIMIT
        assert len(_active_ids()) == 1  # the refused write creates nothing

    def test_context_40_ok_41_rejected(
        self, service: TermsService, settings: Settings
    ) -> None:
        limit = settings.term_context_max_chars
        assert limit == 40
        assert service.save("term", "c" * limit, "def")["created"] is True
        with pytest.raises(TermValidationError) as exc:
            service.save("term", "c" * (limit + 1), "def")
        assert str(exc.value) == CANON_HINT_CONTEXT_LIMIT
        assert len(_active_ids()) == 1

    def test_definition_350_ok_351_rejected(
        self, service: TermsService, settings: Settings
    ) -> None:
        limit = settings.term_definition_max_chars
        assert limit == 350
        assert service.save("term", "контекст", "d" * limit)["created"] is True
        with pytest.raises(TermValidationError) as exc:
            service.save("term", "контекст", "d" * (limit + 1))
        assert str(exc.value) == CANON_HINT_DEFINITION_LIMIT
        assert len(_active_ids()) == 1

    @pytest.mark.parametrize(
        ("term", "context", "hint"),
        [
            ("term", "   ", HINT_CONTEXT_REQUIRED),  # the context is required
            ("   ", "контекст", HINT_TERM_REQUIRED),
        ],
    )
    def test_empty_mandatory_rejected(
        self, service: TermsService, term: str, context: str, hint: str
    ) -> None:
        with pytest.raises(TermValidationError) as exc:
            service.save(term, context, "def")
        assert str(exc.value) == hint
        assert _active_ids() == []


class TestKey:
    """The key: an edit by a match, a new sense, a refusal by closeness."""

    def test_same_key_updates_original_forms_not_duplicate(
        self, service: TermsService
    ) -> None:
        created = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        # The same key after the normalization (case/yo/spaces) — it is an UPDATE.
        updated = service.save(
            "  гз ", "Студенты   МГУ", "новое определение (обновлено)"
        )
        assert updated["updated"] is True
        assert updated["id"] == created["id"]
        assert "created" not in updated
        assert _active_ids() == [created["id"]]  # there is no duplicate
        row = _row(created["id"])
        assert row is not None
        assert (row["term"], row["context"]) == ("гз", "Студенты   МГУ")
        assert row["term_norm"] == normalize_key("ГЗ")
        assert row["context_norm"] == normalize_key(CONTEXT_STUDENTS)
        assert row["definition"] == "новое определение (обновлено)"
        assert row["vector_status"] == "pending"  # the areas loop catches up

    def test_other_context_creates_new_sense_without_overwriting(
        self, service: TermsService
    ) -> None:
        """The case of one term in two contexts: another context — a new sense, the first one is not overwritten."""
        first = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        second = service.save(TERM, CONTEXT_ACCOUNTING, DEFINITION_ACCOUNTING)
        assert second["created"] is True
        assert second["id"] != first["id"]
        assert sorted(_active_ids()) == sorted([first["id"], second["id"]])
        assert service.get(first["id"])["definition"] == DEFINITION_STUDENTS
        assert service.get(first["id"])["context"] == CONTEXT_STUDENTS
        # senses — both senses of the term (by ascending id).
        assert second["senses"] == [
            {"id": first["id"], "context": CONTEXT_STUDENTS},
            {"id": second["id"], "context": CONTEXT_ACCOUNTING},
        ]

    def test_close_context_soft_refusal_with_hint(
        self, service: TermsService
    ) -> None:
        """The short context vs the full one: the similarity 1.0 ≥ 0.75 — no record (§3.5)."""
        first = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        refused = service.save(TERM, "МГУ", "университет")
        assert refused["created"] is False
        assert refused["existing"] == {
            "id": first["id"],
            "context": CONTEXT_STUDENTS,
        }
        assert refused["hint"] == CANON_HINT_CONTEXT_CLOSE.format(
            given="МГУ", existing=CONTEXT_STUDENTS, id=first["id"]
        )
        assert _active_ids() == [first["id"]]  # no record
        # The closeness is checked only inside THIS term: another term with the same
        # context is written freely.
        assert service.save("Аббревиатура", "МГУ", "другой термин")["created"]

    def test_senses_and_contexts_in_both_success_outcomes(
        self, service: TermsService
    ) -> None:
        created = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        assert created["contexts"] == [CONTEXT_STUDENTS]
        assert created["senses"] == [
            {"id": created["id"], "context": CONTEXT_STUDENTS}
        ]
        updated = service.save(TERM, CONTEXT_STUDENTS, "уточнено")
        assert updated["senses"] == [
            {"id": created["id"], "context": CONTEXT_STUDENTS}
        ]
        assert updated["contexts"] == [CONTEXT_STUDENTS]

    def test_contexts_top_limit_by_frequency_without_norm_duplicates(
        self, service: TermsService, settings: Settings
    ) -> None:
        """`contexts` — the top-30 by frequency, without duplicates by normalization."""
        assert settings.term_contexts_hint_limit == 30
        reused = "переиспользуемый"
        for index in range(31):  # 31 contexts, one each
            service.save(f"Термин {index}", f"контекст {index}", "def")
        answer = service.save("Термин A", reused, "первый")
        answer = service.save("Термин B", reused, "второй")
        contexts = answer["contexts"]
        assert len(contexts) == 30  # the limit is respected
        assert contexts[0] == reused  # the most frequent — the first
        norms = [normalize_key(item) for item in contexts]
        assert len(set(norms)) == len(norms)  # there are no duplicates by normalization

    def test_contexts_representative_form_is_latest(
        self, service: TermsService
    ) -> None:
        """A match of the normalized: the form of the latest record."""
        service.save("Термин A", "МГУ", "def")
        answer = service.save("Термин B", "  мгу  ", "def")
        assert answer["contexts"] == ["мгу"]  # one record, the actual form


class TestSearch:
    """The two-step search (§3.4): all the senses → the hybrid of the area → empty + a hint."""

    def test_exact_returns_all_senses_with_normalization(
        self, service: TermsService
    ) -> None:
        first = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        second = service.save(TERM, CONTEXT_ACCOUNTING, DEFINITION_ACCOUNTING)
        service.save("Ёж", "лес", "колючий зверь")
        found = service.search("  гз ")  # the case/spaces are normalized
        assert found["exact"] is True
        assert found["senses"] == [
            {
                "id": first["id"],
                "context": CONTEXT_STUDENTS,
                "definition": DEFINITION_STUDENTS,
            },
            {
                "id": second["id"],
                "context": CONTEXT_ACCOUNTING,
                "definition": DEFINITION_ACCOUNTING,
            },
        ]
        hedgehog = service.search("ЕЖ")  # the "yo" and the "e" letters — the same letter
        assert hedgehog["exact"] is True
        assert len(hedgehog["senses"]) == 1
        assert hedgehog["senses"][0]["context"] == "лес"
        assert hedgehog["senses"][0]["definition"] == "колючий зверь"

    def test_no_exact_returns_closest_with_canon_hint(
        self, service: TermsService
    ) -> None:
        term_id = service.save(
            TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS
        )["id"]
        found = service.search("задание студент")
        assert found["exact"] is False
        assert found["hint"] == CANON_HINT_NO_EXACT
        assert found["warning"] is None  # the embedder works — no degradation
        hit = found["senses"][0]
        assert hit["id"] == term_id
        assert set(hit) == {"id", "term", "context", "definition", "score"}
        assert (hit["term"], hit["context"]) == (TERM, CONTEXT_STUDENTS)

    def test_nothing_found_soft_answer_with_hint(
        self, service: TermsService
    ) -> None:
        service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        found = service.search("квантовое садоводство")
        assert found["senses"] == []
        assert found["exact"] is False
        assert found["hint"] == CANON_HINT_NOT_FOUND

    def test_isolated_from_notes_skills_and_user_facts(
        self, service: TermsService, settings: Settings
    ) -> None:
        """The search does not return notes/skills/facts; the other side too."""
        term_id = service.save(
            "МГУ", CONTEXT_STUDENTS, "Московский государственный университет"
        )["id"]
        note = NoteService(settings, HashEmbedder(DIM)).save(
            text="МГУ — университет", title="МГУ note"
        )
        skill = SkillsService(settings, HashEmbedder(DIM)).save(
            name="МГУ",
            description="university lookups",
            steps="1) look up; 2) report",
            text="Look up МГУ in the university registry.",
        )
        fact_id = UserFactsService(settings, HashEmbedder(DIM)).save(
            name="МГУ fact", body="Oleg studies at МГУ"
        )["id"]
        found = service.search("МГУ")
        assert found["exact"] is True
        assert [sense["id"] for sense in found["senses"]] == [term_id]
        assert [
            hit["id"]
            for hit in SearchService(settings, HashEmbedder(DIM))
            .search("МГУ")["results"]
        ] == [note["id"]]
        assert [
            hit["id"]
            for hit in SkillsService(settings, HashEmbedder(DIM))
            .search("МГУ")["results"]
        ] == [skill["id"]]
        assert [
            hit["id"]
            for hit in UserFactsService(settings, HashEmbedder(DIM))
            .search("МГУ")["results"]
        ] == [fact_id]


class TestGetDeleteAndLifecycle:
    """Reading/soft delete, the release of the key, the absence of an embedding."""

    def test_get_and_delete_soft_answers(self, service: TermsService) -> None:
        term_id = service.save(
            TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS
        )["id"]
        assert service.get(term_id) == {
            "id": term_id,
            "term": TERM,
            "context": CONTEXT_STUDENTS,
            "definition": DEFINITION_STUDENTS,
        }
        assert service.delete(term_id) == {"id": term_id, "deleted": True}
        assert service.get(term_id) == {
            "id": term_id,
            "hint": CANON_HINT_NOT_FOUND,
        }
        assert service.get(999) == {"id": 999, "hint": CANON_HINT_NOT_FOUND}
        assert service.delete(999) == {
            "id": 999,
            "deleted": False,
            "hint": CANON_HINT_NOT_FOUND,
        }
        row = _row(term_id)
        assert row is not None and row["deleted_at"] is not None  # soft: alive

    def test_soft_delete_frees_key(self, service: TermsService) -> None:
        """A partial UNIQUE: the deleted key can be taken again (§3.3)."""
        first = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        assert service.delete(first["id"]) == {
            "id": first["id"],
            "deleted": True,
        }
        again = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        assert again["created"] is True
        assert again["id"] != first["id"]
        # The deleted sense is not in senses (only the active ones).
        assert again["senses"] == [
            {"id": again["id"], "context": CONTEXT_STUDENTS}
        ]

    def test_save_update_delete_never_call_embedder(
        self, settings: Settings
    ) -> None:
        embedder = RecordingEmbedder()
        service = TermsService(settings, embedder)
        first = service.save(TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS)
        service.save(TERM, CONTEXT_STUDENTS, "уточнено")  # an edit
        service.save(TERM, CONTEXT_ACCOUNTING, DEFINITION_ACCOUNTING)  # a new one
        service.save(TERM, "МГУ", "отказ")  # a soft refusal
        service.delete(first["id"])
        assert embedder.calls == []  # not a single call at write time

    def test_changes_wake_areas_loop(self, settings: Settings) -> None:
        service = TermsService(settings, HashEmbedder(DIM))
        signals: list[int] = []
        service.set_areas_notifier(lambda: signals.append(1))
        term_id = service.save(
            TERM, CONTEXT_STUDENTS, DEFINITION_STUDENTS
        )["id"]
        service.save(TERM, CONTEXT_STUDENTS, "уточнено")  # an edit by the key
        service.save(TERM, "МГУ", "отказ")  # a refusal gives no signal
        service.delete(term_id)
        assert len(signals) == 3  # a creation / an edit / a deletion
