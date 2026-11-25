"""UserFactsService tests (lsb-0009-01): the form, the dedup hint without embedding,
edit/delete, the isolated search, the area vector.

ARCH lsb-0009 §3.1–3.4, §3.7: `name` ≤5 words (the title contract), `body` ≤1200;
the dedup happens BEFORE the write (FTS5 trigram top-3 + trigram similarity; a strong match
≥ `user_similar_strong` — a soft refusal, the middle zone ≥ `user_similar_weak` —
a write + `related`); every successful `save` carries the permanent atomicity hint;
"not passed" = keep (the sentinels); an edit invalidates the vector (pending);
the deletion is soft; `search` returns an excerpt ≤300 (the full body — `get`) and is isolated
from notes/skills/terms. Embedding is NOT called at write time.
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import Settings, get_settings
from app.services.embedding import EmbeddingError
from app.services.notes import NoteService
from app.services.search import SearchService
from app.services.skills import SkillsService
from app.services.user_facts import (
    HINT_ATOMIC,
    HINT_BODY_LIMIT,
    HINT_BODY_REQUIRED,
    HINT_NAME_LIMIT,
    HINT_NAME_REQUIRED,
    HINT_NOT_FOUND,
    HINT_REQUIRED_UNSET,
    HINT_SEARCH_EMPTY,
    HINT_SIMILAR_FACT,
    UserFactValidationError,
    UserFactsService,
    _UNSET_BODY,
    _UNSET_NAME,
)
from app.storage.db import init_db, session, transaction

DIM = 8

# Canon §3.7 — verbatim texts (we check the constants against the literals:
# the text may only be changed in the arch doc).
CANON_HINT_ATOMIC = (
    "one fact = one record — several facts mean several separate calls"
)
CANON_HINT_SIMILAR = (
    "similar fact already exists: {id} — {name}; the same fact? update it via "
    "user_update(id={id}); a new fact — save it as a separate record"
)
CANON_HINT_BODY_LIMIT = (
    "not saved: looks like several facts in one record — split them and save "
    "one fact per call (body limit is 1200 characters)"
)
CANON_HINT_NAME_LIMIT = "not saved: name must be ≤5 words (like a note title)"
CANON_HINT_NOT_FOUND = (
    "fact not found (possibly deleted); search the user area via user_search"
)
CANON_HINT_SEARCH_EMPTY = (
    "nothing found in the user area — no fact matching this request is stored"
)

FACT_NAME = "Moscow timezone"
FACT_BODY = "Oleg is in Moscow, Europe/Moscow is the default for weather and time"
# Trigram similarity with FACT ≈ 0.71 — the middle zone (≥ weak, < strong).
RELATED_NAME = "Working timezone"
RELATED_BODY = "Oleg works in Europe/Moscow timezone"
# Similarity with FACT ≈ 0.15 — below the threshold: the write happens without a hint.
OTHER_NAME = "Coffee preference"
OTHER_BODY = "prefers espresso in the morning"


class RecordingEmbedder:
    """Fake embedder with a call log: writing a fact does NOT call the encoder.

    Any call is a test failure: the dedup hint is computed with trigrams, the write
    vector is caught up by the worker's `areas` loop (FR-3.5, substrate §3.3).
    """

    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        raise EmbeddingError("эмбеддер не должен вызываться при записи факта")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def close(self) -> None:  # interface compatibility with EmbeddingService
        return None


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB of dimension 8 + the settings (the vector — HashEmbedder, no network).

    The skill-creator seed (lsb-0007-04) is removed: the user area neither reads
    nor changes it, but we check the isolation on an empty registry.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


@pytest.fixture
def service(settings: Settings) -> UserFactsService:
    """UserFactsService over an initialized DB (the DI embedder — HashEmbedder)."""
    return UserFactsService(settings, HashEmbedder(DIM))


def _row(fact_id: int) -> dict | None:
    """A direct row read (checks of "the row is alive", the statuses, the marks)."""
    with session(get_settings()) as conn:
        row = conn.execute(
            "SELECT * FROM user_facts WHERE id = ?", (fact_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def _active_ids() -> list[int]:
    """The ids of the active records of the area (the entries in the user area)."""
    with session(get_settings()) as conn:
        rows = conn.execute(
            "SELECT id FROM user_facts WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
    return [int(row["id"]) for row in rows]


class TestFormLimits:
    """The form limits (canon §3.7): the boundary — ok, boundary+1 — a refusal with a hint."""

    def test_name_five_words_ok_six_rejected(
        self, service: UserFactsService, settings: Settings
    ) -> None:
        assert settings.user_name_max_words == 5  # the title contract of the notes
        saved = service.save(name="one two three four five", body="atomic body")
        assert saved["stored"] is True
        with pytest.raises(UserFactValidationError) as exc:
            service.save(name="one two three four five six", body="atomic body")
        assert str(exc.value) == CANON_HINT_NAME_LIMIT
        assert len(_active_ids()) == 1  # the refused write creates nothing

    def test_body_1200_ok_1201_rejected(
        self, service: UserFactsService, settings: Settings
    ) -> None:
        limit = settings.user_body_max_chars
        assert limit == 1200
        assert service.save(name="Body boundary", body="x" * limit)["stored"] is True
        with pytest.raises(UserFactValidationError) as exc:
            service.save(name="Body boundary", body="x" * (limit + 1))
        assert str(exc.value) == CANON_HINT_BODY_LIMIT
        assert len(_active_ids()) == 1

    @pytest.mark.parametrize(
        ("field", "hint"),
        [("name", HINT_NAME_REQUIRED), ("body", HINT_BODY_REQUIRED)],
    )
    def test_empty_mandatory_rejected(
        self, service: UserFactsService, field: str, hint: str
    ) -> None:
        payload = {"name": "Valid name", "body": "valid body"}
        payload[field] = "   "
        with pytest.raises(UserFactValidationError) as exc:
            service.save(**payload)
        assert str(exc.value) == hint
        assert _active_ids() == []

    def test_canon_texts_verbatim(self) -> None:
        """The service constants match the canon §3.7 verbatim."""
        assert HINT_ATOMIC == CANON_HINT_ATOMIC
        assert HINT_SIMILAR_FACT == CANON_HINT_SIMILAR
        assert HINT_BODY_LIMIT == CANON_HINT_BODY_LIMIT
        assert HINT_NAME_LIMIT == CANON_HINT_NAME_LIMIT
        assert HINT_NOT_FOUND == CANON_HINT_NOT_FOUND
        assert HINT_SEARCH_EMPTY == CANON_HINT_SEARCH_EMPTY


class TestDedup:
    """The dedup hint BEFORE the write (arch §3.4): the FTS candidates + the trigrams."""

    def test_near_duplicate_soft_refusal(self, service: UserFactsService) -> None:
        first = service.save(name=FACT_NAME, body=FACT_BODY)
        again = service.save(
            name=FACT_NAME,
            body=FACT_BODY.replace("and time", "and tasks"),  # almost verbatim
        )
        assert again["stored"] is False
        assert again["similar"] == {"id": first["id"], "name": FACT_NAME}
        assert again["hint"] == CANON_HINT_SIMILAR.format(
            id=first["id"], name=FACT_NAME
        )
        assert _active_ids() == [first["id"]]  # no record was written

    def test_partial_overlap_writes_with_related(
        self, service: UserFactsService
    ) -> None:
        first = service.save(name=FACT_NAME, body=FACT_BODY)
        saved = service.save(name=RELATED_NAME, body=RELATED_BODY)
        assert saved["stored"] is True
        assert saved["related"] == [{"id": first["id"], "name": FACT_NAME}]
        # The permanent atomicity hint stays in the answer verbatim (FR-7.2).
        assert HINT_ATOMIC in saved["hint"]
        assert f"possibly related facts: {first['id']} — {FACT_NAME}" in saved["hint"]
        assert sorted(_active_ids()) == sorted([first["id"], saved["id"]])

    def test_unrelated_writes_without_hint(self, service: UserFactsService) -> None:
        service.save(name=FACT_NAME, body=FACT_BODY)
        saved = service.save(name=OTHER_NAME, body=OTHER_BODY)
        assert saved["stored"] is True
        assert saved["hint"] == CANON_HINT_ATOMIC
        assert "related" not in saved

    def test_atomic_hint_in_every_successful_save(
        self, service: UserFactsService
    ) -> None:
        for name, body in (
            (FACT_NAME, FACT_BODY),
            (OTHER_NAME, OTHER_BODY),
            (RELATED_NAME, RELATED_BODY),
        ):
            assert HINT_ATOMIC in service.save(name=name, body=body)["hint"]

    def test_deleted_fact_is_no_candidate(self, service: UserFactsService) -> None:
        """A deleted record is never a dedup candidate (deleted_at IS NULL)."""
        first = service.save(name=FACT_NAME, body=FACT_BODY)
        service.delete(first["id"])
        saved = service.save(name=FACT_NAME, body=FACT_BODY)
        assert saved["stored"] is True  # a duplicate of a deleted one — not a refusal


class TestUpdate:
    """An edit: "not passed" = keep, null → a refusal, a pending vector."""

    def test_not_passed_keeps_values(self, service: UserFactsService) -> None:
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        # Both parameters are "not passed" — no edit.
        assert service.update(fact_id) == {"id": fact_id, "changed": False}
        assert service.get(fact_id)["name"] == FACT_NAME
        # name not passed → the body is edited, the name stays.
        assert service.update(fact_id, body="new body text")["changed"] is True
        assert service.get(fact_id) == {
            "id": fact_id,
            "name": FACT_NAME,
            "body": "new body text",
        }
        # body not passed (an explicit transport sentinel) → the name is edited.
        assert (
            service.update(fact_id, name="Timezone fact", body=_UNSET_BODY)[
                "changed"
            ]
            is True
        )
        assert service.get(fact_id) == {
            "id": fact_id,
            "name": "Timezone fact",
            "body": "new body text",
        }

    @pytest.mark.parametrize("field", ["name", "body"])
    def test_null_in_mandatory_rejected(
        self, service: UserFactsService, field: str
    ) -> None:
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        with pytest.raises(UserFactValidationError) as exc:
            service.update(fact_id, **{field: None})
        assert str(exc.value) == HINT_REQUIRED_UNSET.format(field=field)
        # A required field was not cleared: the record stays intact.
        assert service.get(fact_id)["body"] == FACT_BODY

    def test_update_invalidates_vector_and_bumps_updated_at(
        self, service: UserFactsService
    ) -> None:
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        with session(get_settings()) as conn, transaction(conn):
            conn.execute(
                "UPDATE user_facts SET vector_status = 'ok', "
                "updated_at = '2020-01-01T00:00:00Z' WHERE id = ?",
                (fact_id,),
            )
        assert service.update(fact_id, name="Timezone fact")["changed"] is True
        row = _row(fact_id)
        assert row is not None
        assert row["vector_status"] == "pending"  # the areas loop catches up the vector
        assert row["updated_at"] > "2020-01-01T00:00:00Z"

    def test_update_missing_id_soft_answer(self, service: UserFactsService) -> None:
        assert service.update(999, name="Some fact") == {
            "id": 999,
            "changed": False,
            "hint": CANON_HINT_NOT_FOUND,
        }
        # "not passed" in both — also a soft answer with a hint: a PUT on a deleted
        # or a non-existent id must report "not found" (transport → 404),
        # otherwise an empty PUT would mask the absence of the fact.
        assert service.update(999, name=_UNSET_NAME, body=_UNSET_BODY) == {
            "id": 999,
            "changed": False,
            "hint": CANON_HINT_NOT_FOUND,
        }

    def test_empty_update_of_existing_fact_is_noop(self, service: UserFactsService) -> None:
        """An empty PUT of an existing fact: no hint, no row change."""
        fact_id = service.save(name="Timezone fact", body="Europe/Moscow")["id"]
        before = _row(fact_id)
        assert service.update(fact_id, name=_UNSET_NAME, body=_UNSET_BODY) == {
            "id": fact_id,
            "changed": False,
        }
        after = _row(fact_id)
        assert after is not None and before is not None
        assert after["updated_at"] == before["updated_at"]
        assert after["vector_status"] == before["vector_status"]


class TestGetAndDelete:
    """Reading and soft deletion (arch §3.3–3.4)."""

    def test_soft_delete_hides_from_all_outputs(
        self, service: UserFactsService
    ) -> None:
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        assert service.delete(fact_id) == {"id": fact_id, "deleted": True}
        assert service.get(fact_id) == {"id": fact_id, "hint": CANON_HINT_NOT_FOUND}
        found = service.search("Moscow timezone")
        assert found["results"] == []
        assert found["hint"] == CANON_HINT_SEARCH_EMPTY
        row = _row(fact_id)
        assert row is not None and row["deleted_at"] is not None  # soft: the row is alive

    def test_repeat_delete_soft_answer(self, service: UserFactsService) -> None:
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        service.delete(fact_id)
        assert service.delete(fact_id) == {
            "id": fact_id,
            "deleted": False,
            "hint": CANON_HINT_NOT_FOUND,
        }
        assert service.delete(999)["hint"] == CANON_HINT_NOT_FOUND

    def test_get_missing_soft_answer(self, service: UserFactsService) -> None:
        assert service.get(999) == {"id": 999, "hint": CANON_HINT_NOT_FOUND}


class TestSearch:
    """The search of the area: an excerpt instead of the body, empty — a hint, isolation."""

    def test_excerpt_truncated_full_body_only_in_get(
        self, service: UserFactsService, settings: Settings
    ) -> None:
        # > 300 characters; the body without the edge spaces (the service trims them)
        body = "Oleg prefers short answers in work. " * 11 + "Short."
        fact_id = service.save(name="Answer style", body=body)["id"]
        hit = service.search("prefers short answers")["results"][0]
        assert hit["id"] == fact_id
        assert set(hit) == {"id", "name", "excerpt"}
        assert len(hit["excerpt"]) == settings.user_search_excerpt_chars == 300
        assert hit["excerpt"] == body[:300]
        assert service.get(fact_id)["body"] == body  # the full body — only via get

    def test_empty_search_soft_answer_with_hint(
        self, service: UserFactsService
    ) -> None:
        service.save(name=OTHER_NAME, body=OTHER_BODY)
        found = service.search("quantum gardening habits")  # not a single common word
        assert found["results"] == []
        assert found["hint"] == CANON_HINT_SEARCH_EMPTY
        assert found["warning"] is None  # the embedder works — no degradation

    def test_user_search_isolated_from_other_areas(
        self, service: UserFactsService, settings: Settings
    ) -> None:
        """user_search does not return notes/skills/terms; the other side too."""
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        note = NoteService(settings, HashEmbedder(DIM)).save(
            text=FACT_BODY, title="Isolation note"
        )
        skill = SkillsService(settings, HashEmbedder(DIM)).save(
            name="Moscow timezone",
            description=FACT_BODY,
            steps="1) check; 2) report",
            text="Keep the timezone fact in the user area.",
        )
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO terms (term, term_norm, context, context_norm, "
                "definition) VALUES (?, ?, ?, ?, ?)",
                (FACT_NAME, FACT_NAME, FACT_BODY, FACT_BODY, FACT_BODY),
            )
        # Only the ids of the user area (there are no notes/skills/terms here).
        assert [hit["id"] for hit in service.search(FACT_NAME)["results"]] == [
            fact_id
        ]
        # The other side: the search for notes and skills does not return the fact of the area.
        notes_hits = SearchService(settings, HashEmbedder(DIM)).search(FACT_NAME)
        assert [hit["id"] for hit in notes_hits["results"]] == [note["id"]]
        skills_hits = SkillsService(settings, HashEmbedder(DIM)).search(FACT_NAME)
        assert [hit["id"] for hit in skills_hits["results"]] == [skill["id"]]


class TestNoEmbeddingOnWriteAndNotifier:
    """Writing does not call the encoder (FR-3.5); the areas loop wakes up on the changes."""

    def test_save_update_delete_never_call_embedder(
        self, settings: Settings
    ) -> None:
        embedder = RecordingEmbedder()
        service = UserFactsService(settings, embedder)
        first = service.save(name=FACT_NAME, body=FACT_BODY)
        service.save(name=FACT_NAME, body=FACT_BODY.replace("and time", "and tasks"))
        service.save(name=RELATED_NAME, body=RELATED_BODY)
        service.update(first["id"], body="new body text")
        service.delete(first["id"])
        assert embedder.calls == []  # not a single call at write time

    def test_changes_wake_areas_loop(self, settings: Settings) -> None:
        service = UserFactsService(settings, HashEmbedder(DIM))
        signals: list[int] = []
        service.set_areas_notifier(lambda: signals.append(1))
        fact_id = service.save(name=FACT_NAME, body=FACT_BODY)["id"]
        service.update(fact_id, body="new body text")
        service.delete(fact_id)
        assert len(signals) == 3  # a pending appeared / an edit / a deletion
