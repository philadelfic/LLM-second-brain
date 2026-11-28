"""The skill search and listing (lsb-0007-02): the area hybrid, a probe, the isolation.

ARCH lsb-0007 §3.3 + the substrate §3.5: `SkillsService.search` — the area
hybrid through `AreaSearch` (vec0-KNN over `skills_vec`, the vector =
`name + description`; FTS5/BM25 over `skills_fts` —
`name`/`description`/`steps`/`text` → RRF), the `deleted_at IS NULL` filter,
the results without bodies, empty — a soft answer with the verbatim hint of
the canon §3.8 (the probe: no skill — a valid outcome). An embedder failure —
FTS-only + a warning (NFR-3). The isolation is checked in both directions:
the skill search does not return notes/terms/facts, the note search does not
return skills.
"""

from __future__ import annotations

import pytest
from fakes import FailingEmbedder, HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services.notes import NoteService
from app.services.search import MAX_TOP_K, WARNING_FTS_ONLY, SearchService
from app.services.skills import (
    HINT_SEARCH_EMPTY,
    HINT_SKILLS_BODY,
    SkillValidationError,
    SkillsService,
)
from app.services.worker import BackgroundWorker
from app.storage import area_vectors
from app.storage.db import init_db, session, transaction

DIM = 8

# The canon §3.8 — the verbatim text of the empty `skills_search` hint (the
# constant is checked against the literal: the text may only be edited in the
# arch doc).
CANON_HINT_SEARCH_EMPTY = (
    "no skill found for this task — do the task as usual; if you worked out a "
    "repeatable procedure, save it via skills_save"
)

# No. 38: the verbatim short hint of a non-empty search — "bodies are read
# only via `skills_get`" (EN, ≤120 chars; edited only in the arch doc §7.4).
CANON_HINT_SKILLS_BODY = "skill bodies are read only via skills_get"


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A DB of dimension 8 + settings (the vectors — HashEmbedder, no network).

    The skill-creator seed (lsb-0007-04) is removed: pool 02 checks the search
    and the listing on an empty registry.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


@pytest.fixture
def service(settings) -> SkillsService:
    """SkillsService over an initialized DB (the DI embedder — HashEmbedder)."""
    return SkillsService(settings, HashEmbedder(DIM))


def form(**overrides: object) -> dict[str, object]:
    """A valid skill form; the overrides edit individual fields."""
    payload: dict[str, object] = {
        "name": "Deploy the service",
        "description": "How to deploy this service",
        "steps": "1) build; 2) ship; 3) verify",
        "text": "Run make deploy, then check /health.",
    }
    payload.update(overrides)
    return payload


def _skill_row(skill_id: int) -> dict:
    """A direct read of the skill row (the vector status checks)."""
    with session(get_settings()) as conn:
        return dict(
            conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,)).fetchone()
        )


def _vectors_count() -> int:
    with session(get_settings()) as conn:
        return area_vectors.count(conn, "skills_vec")


# --- the area hybrid ----------------------------------------------------------


class TestSearchHybrid:
    """vec0-KNN + FTS5/BM25 → RRF; the results are compact, no bodies (§3.3)."""

    def test_found_by_fts_right_after_save(self, service: SkillsService) -> None:
        """The save is instant: the FTS side works before the vectorization (pending)."""
        created = service.save(**form())
        assert created["created"] is True
        assert _skill_row(created["id"])["vector_status"] == "pending"
        assert _vectors_count() == 0  # no vector yet — the areas loop has not run

        result = service.search("deploy the service")
        assert [hit["id"] for hit in result["results"]] == [created["id"]]
        assert result["warning"] is None
        # No. 38: there is a hint, but exactly one — at the top level of the answer.
        assert result["hint"] == HINT_SKILLS_BODY
        hit = result["results"][0]
        # The area projection + score: only id/name/description (no bodies).
        assert set(hit) == {"id", "name", "description", "score"}
        assert hit["name"] == "Deploy the service"
        assert hit["description"] == "How to deploy this service"
        assert hit["score"] > 0.0

    def test_found_by_vector_after_areas_loop(self, settings) -> None:
        """The areas loop makes the vector = `name + description`, and it gives a hit."""
        service = SkillsService(settings, HashEmbedder(DIM))
        skill_id = service.save(**form())["id"]
        # A second skill — so the vector hit is a choice, not the only item.
        other_id = service.save(
            **form(name="Rotate the API key", description="Key rotation routine")
        )["id"]

        assert BackgroundWorker(settings, HashEmbedder(DIM)).process_pending_areas() == 2
        assert _skill_row(skill_id)["vector_status"] == "ok"
        with session(settings) as conn:
            stored = area_vectors.get_vector(conn, "skills_vec", "skill_id", skill_id)
        # The vector is exactly over `name + description` (the substrate §3.3), not over the body.
        assert stored == pytest.approx(
            HashEmbedder(DIM).embed("Deploy the service\nHow to deploy this service"),
            abs=1e-6,
        )

        # A query without an FTS match (no substring of the skill text) but
        # with common trigrams: "ployser" — the trigrams plo/loy/ser are in
        # the text, the whole substring is not. So a hit is possible only via
        # the vector side; the vector source returns all candidates (no
        # threshold), so we check the first one — the strongest KNN hit.
        query = "ployser"
        result = service.search(query)
        assert result["results"][0]["id"] == skill_id
        # top_k=1: the trigram-close skill ranks above the unrelated one (the KNN rank).
        assert [hit["id"] for hit in service.search(query, top_k=1)["results"]] == [
            skill_id
        ]
        assert result["warning"] is None
        # The control: the same probe without an embedder (FTS-only) finds
        # nothing — so the hit above came exactly from the vector.
        fts_only = SkillsService(settings, FailingEmbedder()).search(query)
        assert fts_only["results"] == []
        assert fts_only["hint"] == HINT_SEARCH_EMPTY
        assert other_id != skill_id  # the second skill exists — the choice is meaningful

    def test_top_k_default_and_truncation(self, service: SkillsService) -> None:
        # The descriptions differ: with the creation anti-synonymy
        # (lsb-0007-03) three skills with one description would be duplicates
        # and only the first would be created.
        routines = [
            "Publish nightly package",
            "Roll out production release",
            "Ship the beta build",
        ]
        for index, description in enumerate(routines):
            service.save(
                **form(name=f"Deploy routine {index}", description=description)
            )
        assert len(service.search("deploy routine")["results"]) == 3
        assert len(service.search("deploy routine", top_k=2)["results"]) == 2
        assert len(service.search("deploy routine", top_k=1)["results"]) == 1
        assert (
            len(service.search("deploy routine", top_k=MAX_TOP_K)["results"]) == 3
        )

    def test_deleted_skill_not_found(self, service: SkillsService) -> None:
        skill_id = service.save(**form())["id"]
        assert service.delete(skill_id)["deleted"] is True
        result = service.search("deploy the service")
        assert result["results"] == []
        assert result["hint"] == HINT_SEARCH_EMPTY

    def test_deleted_after_areas_loop_not_found(self, settings) -> None:
        """A deleted skill is invisible on the vector side too (KNN → deleted_at)."""
        service = SkillsService(settings, HashEmbedder(DIM))
        skill_id = service.save(**form())["id"]
        assert BackgroundWorker(
            settings, HashEmbedder(DIM)
        ).process_pending_areas() == 1
        assert _vectors_count() == 1  # the vector is in the index
        assert service.delete(skill_id)["deleted"] is True
        result = service.search("deploy the service")
        assert result["results"] == []
        assert result["hint"] == HINT_SEARCH_EMPTY
        assert _vectors_count() == 1  # the vector is physically alive (trash, §3.2)


# --- the empty result and the hints --------------------------------------------


class TestSearchEmpty:
    """Empty — a soft answer with the verbatim hint of the canon §3.8, not an exception."""

    def test_canon_hint_is_verbatim(self) -> None:
        assert HINT_SEARCH_EMPTY == CANON_HINT_SEARCH_EMPTY

    def test_empty_skills_area_is_soft_answer(self, service: SkillsService) -> None:
        result = service.search("deploy the service")
        assert result == {
            "results": [],
            "warning": None,
            "hint": CANON_HINT_SEARCH_EMPTY,
        }

    def test_no_match_is_soft_answer(self, service: SkillsService) -> None:
        service.save(**form())
        result = service.search("нетакогонавыка")
        assert result["results"] == []
        assert result["warning"] is None
        assert result["hint"] == CANON_HINT_SEARCH_EMPTY


# --- one hint for the whole search (no. 38, arch §7.1/§7.4) -------------------
# The canon §3.8: `skills_search` has EXACTLY one hint and only at the top
# level of the answer (not in the `results` items): a non-empty search →
# `HINT_SKILLS_BODY` ("bodies are read only via `skills_get`"), an empty one →
# `HINT_SEARCH_EMPTY`. A soft refusal (`fail + hint` on the transport) is not
# substituted — the check happens BEFORE the search.


class TestSearchSingleHint:
    """No. 38: one hint per answer; the result items have none."""

    def test_nonempty_search_has_one_hint(self, service: SkillsService) -> None:
        service.save(**form())
        result = service.search("deploy the service")
        assert result["results"]
        assert result["hint"] == CANON_HINT_SKILLS_BODY

    def test_empty_search_has_one_hint(self, service: SkillsService) -> None:
        """An empty search — the same single `HINT_SEARCH_EMPTY`, not two."""
        result = service.search("deploy the service")
        assert result["results"] == []
        assert result["hint"] == CANON_HINT_SEARCH_EMPTY
        assert result["hint"] != CANON_HINT_SKILLS_BODY

    def test_items_have_no_hint(self, service: SkillsService) -> None:
        service.save(**form())
        result = service.search("deploy the service")
        assert result["results"]
        assert all("hint" not in hit for hit in result["results"])

    def test_soft_refusal_keeps_fail_hint(self, service: SkillsService) -> None:
        """An invalid `top_k`/an empty query — a service refusal (the transport
        returns it as `fail + hint`): the text is the same, not substituted
        with the search hint."""
        with pytest.raises(SkillValidationError) as bad_top_k:
            service.search("deploy", top_k=0)
        with pytest.raises(SkillValidationError) as bad_query:
            service.search("")
        for exc in (bad_top_k.value, bad_query.value):
            assert str(exc) != CANON_HINT_SKILLS_BODY
        assert "top_k" in str(bad_top_k.value)
        assert "query" in str(bad_query.value)

    def test_canon_hint_is_verbatim(self) -> None:
        assert HINT_SKILLS_BODY == CANON_HINT_SKILLS_BODY
        assert len(HINT_SKILLS_BODY) <= 120  # the budget of the inlined text (F-11)


# --- validation ----------------------------------------------------------------


class TestSearchValidation:
    """`top_k` — the bounds are those of the note search; a violation — a soft refusal."""

    @pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1, 999])
    def test_invalid_top_k_rejected(self, service: SkillsService, top_k: int) -> None:
        with pytest.raises(SkillValidationError, match="top_k"):
            service.search("deploy", top_k=top_k)

    @pytest.mark.parametrize("top_k", [1, MAX_TOP_K])
    def test_boundary_top_k_ok(self, service: SkillsService, top_k: int) -> None:
        service.save(**form())
        assert len(service.search("deploy", top_k=top_k)["results"]) == 1

    def test_query_length_violations_are_service_errors(
        self, service: SkillsService
    ) -> None:
        """A query length outside the area domain → the same service refusal type."""
        with pytest.raises(SkillValidationError, match="query"):
            service.search("")
        with pytest.raises(SkillValidationError, match="query"):
            service.search("x" * (get_settings().max_query_chars + 1))


# --- degradation ----------------------------------------------------------------


class TestSearchDegradation:
    """An embedder failure: FTS-only + a warning in the service answer (NFR-3)."""

    def test_fts_only_finds_and_keeps_warning(self, settings) -> None:
        service = SkillsService(settings, HashEmbedder(DIM))
        skill_id = service.save(**form())["id"]
        degraded = SkillsService(settings, FailingEmbedder())
        result = degraded.search("deploy the service")
        assert [hit["id"] for hit in result["results"]] == [skill_id]
        assert result["warning"] == WARNING_FTS_ONLY
        # The degradation does not change the hint rule: one, at the top level.
        assert result["hint"] == HINT_SKILLS_BODY

    def test_fts_only_empty_keeps_warning_and_hint(self, settings) -> None:
        degraded = SkillsService(settings, FailingEmbedder())
        result = degraded.search("нетакогонавыка")
        assert result["results"] == []
        assert result["warning"] == WARNING_FTS_ONLY
        assert result["hint"] == CANON_HINT_SEARCH_EMPTY


# --- isolation ------------------------------------------------------------------

# Words no skill has: only a note/term/fact.
OTHER_WORDING = "zanzibar pipeline"


def _seed_other_areas() -> tuple[int, int]:
    """User term/fact records about a SEPARATE topic (the isolation)."""
    with session(get_settings()) as conn, transaction(conn):
        term_id = int(
            conn.execute(
                "INSERT INTO terms (term, term_norm, context, context_norm, "
                "definition) VALUES ('zanzibar', 'zanzibar', 'pipeline runbook', "
                "'pipeline runbook', 'how to run the zanzibar pipeline')"
            ).lastrowid
        )
        fact_id = int(
            conn.execute(
                "INSERT INTO user_facts (name, body) VALUES "
                "('Zanzibar pipeline', 'how to run the zanzibar pipeline')"
            ).lastrowid
        )
    return term_id, fact_id


class TestIsolation:
    """The isolation in both directions: skills ↔ notes and the other areas (§3.2)."""

    def test_skills_search_ignores_notes_and_other_areas(self, settings) -> None:
        service = SkillsService(settings, HashEmbedder(DIM))
        skill_id = service.save(**form())["id"]
        term_id, fact_id = _seed_other_areas()
        note_id = NoteService(settings, FailingEmbedder()).save(
            "zanzibar pipeline runbook", title="Pipeline notes"
        )["id"]

        # The words of the note/term/fact are not found in the skills area at all.
        leaked = service.search(OTHER_WORDING)
        assert leaked["results"] == []
        assert leaked["hint"] == HINT_SEARCH_EMPTY

        # Over its own words the area returns only the skill — one record,
        # the skill projection (no note/term/fact fields).
        result = service.search("deploy the service")
        assert [hit["name"] for hit in result["results"]] == ["Deploy the service"]
        assert result["results"][0]["id"] == skill_id
        assert set(result["results"][0]) == {"id", "name", "description", "score"}
        # Sanity: the records of the other sources are really created (their
        # texts above were not found in the skills area).
        assert all(row_id > 0 for row_id in (term_id, fact_id, note_id))
        assert service.list()["total"] == 1  # notes/terms/facts are not skills

    def test_memory_search_ignores_skills(self, settings) -> None:
        service = SkillsService(settings, HashEmbedder(DIM))
        service.save(**form())
        note_id = NoteService(settings, FailingEmbedder()).save(
            "deploy the service release", title="Deploy notes"
        )["id"]

        results = SearchService(settings, HashEmbedder(DIM)).search(
            "deploy the service"
        )["results"]
        assert [hit["title"] for hit in results] == ["Deploy notes"]
        assert note_id == results[0]["id"]
        # The note results are the note projection: no skill fields (name/description).
        assert all("name" not in hit and "description" not in hit for hit in results)
        # The words only the skill has (absent from the note) are not found.
        assert SearchService(settings, HashEmbedder(DIM)).search(
            "verify ship build"
        )["results"] == []


# --- listing --------------------------------------------------------------------


class TestList:
    """The listing is compact (§3.3): no bodies, no version archives, only active."""

    def test_items_without_bodies_and_archive(self, service: SkillsService) -> None:
        first = service.save(**form())["id"]
        second = service.save(**form(name="Rotate the API key"))["id"]
        # An edit writes a version into the common history — the listing has none.
        service.save(**form(id=first, name="Deploy the service v2"))

        listed = service.list()
        assert listed["total"] == 2
        assert {item["name"] for item in listed["items"]} == {
            "Deploy the service v2",  # the edit: the active version is in the results
            "Rotate the API key",
        }
        assert {item["id"] for item in listed["items"]} == {first, second}
        for item in listed["items"]:
            assert set(item) == {"id", "name", "description"}  # no bodies
        assert len(listed["items"]) == 2  # the archived version does not multiply records

    def test_deleted_skill_hidden_and_total_correct(
        self, service: SkillsService
    ) -> None:
        first = service.save(**form())["id"]
        second = service.save(**form(name="Rotate the API key"))["id"]
        assert service.delete(first)["deleted"] is True
        listed = service.list()
        assert listed["total"] == 1
        assert [item["id"] for item in listed["items"]] == [second]
        assert [item["name"] for item in listed["items"]] == ["Rotate the API key"]
