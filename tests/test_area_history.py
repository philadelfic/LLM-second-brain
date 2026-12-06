"""The history of the area records (№41, statement no41-03).

The versions of the skills (including the class fields `extra`), the global skill template
(`skills_meta.instruction_template`, the entity `skill_template`, id 0), the terms
and the user facts are written by the SAME history layer as the notes
(`record_initial`/`record_change`/`record_event`), and in the SAME transaction as
the edit itself (FR-3.2…FR-3.6, FR-2.4, §13.5). `skills.version` — the mirror
of the head version, it is kept by the history layer (§13.7). The service fields of the areas
(`vector_status`, `term_norm`, `context_norm`) create no versions (FR-4.2),
and the auto-vectorization by the worker even less. The second versioning mechanics
(`skill_versions`) is removed: the code does not fill it, the table is left as a legacy snapshot
(§13.7).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services import history
from app.services.history import (
    ENTITY_SKILL,
    ENTITY_SKILL_TEMPLATE,
    ENTITY_TERM,
    ENTITY_USER_FACT,
    reconstruct,
)
from app.services.skills import SkillsService
from app.services.terms import TermsService
from app.services.user_facts import UserFactsService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session


@pytest.fixture
def services() -> tuple[SkillsService, TermsService, UserFactsService]:
    """Three area services over a clean DB and a deterministic encoder."""
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)  # an empty skill registry (the first id = 1)
    return (
        SkillsService(settings, HashEmbedder(settings.embedding_dim)),
        TermsService(settings, HashEmbedder(settings.embedding_dim)),
        UserFactsService(settings, HashEmbedder(settings.embedding_dim)),
    )


def _skill_form(**overrides: Any) -> dict[str, Any]:
    """A valid skill form (as in tests/test_skills_service)."""
    payload: dict[str, Any] = {
        "name": "Deploy the service",
        "description": "How to deploy this service",
        "steps": "1) build; 2) ship; 3) verify",
        "text": "Run make deploy, then check /health.",
    }
    payload.update(overrides)
    return payload


def _versions(entity: str, entity_id: int) -> list[sqlite3.Row]:
    """All the versions of a record in the ascending order of the number."""
    with session(get_settings()) as conn:
        return list(
            conn.execute(
                "SELECT * FROM record_versions WHERE entity = ? AND entity_id = ? "
                "ORDER BY version",
                (entity, entity_id),
            )
        )


def _fields(entity: str, entity_id: int, version: int) -> dict[str, Any] | None:
    """The reconstruction of the content of the version (the delta chain, §5.2)."""
    with session(get_settings()) as conn:
        return reconstruct(
            conn,
            entity,
            entity_id,
            version,
            inline_max=get_settings().history_delta_inline_max,
        )


def _live(entity: str, entity_id: int) -> dict[str, Any]:
    """The projection of the live row of the area — the reference of the invariant `current == last version`."""
    with session(get_settings()) as conn:
        if entity == ENTITY_SKILL:
            row = conn.execute(
                "SELECT name, description, example, steps, text, extra "
                "FROM skills WHERE id = ?",
                (entity_id,),
            ).fetchone()
            return history.skill_projection(row)
        if entity == ENTITY_TERM:
            row = conn.execute(
                "SELECT term, context, definition FROM terms WHERE id = ?",
                (entity_id,),
            ).fetchone()
            return history.term_projection(row)
        row = conn.execute(
            "SELECT name, body FROM user_facts WHERE id = ?", (entity_id,)
        ).fetchone()
        return history.user_fact_projection(row)


def _skill_version(skill_id: int) -> int:
    """`skills.version` — the mirror of the head version (§13.7)."""
    with session(get_settings()) as conn:
        return int(
            conn.execute(
                "SELECT version FROM skills WHERE id = ?", (skill_id,)
            ).fetchone()["version"]
        )


def _legacy_archive_count(skill_id: int) -> int:
    """The number of rows in the legacy table `skill_versions` for the skill (we expect 0)."""
    with session(get_settings()) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM skill_versions WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()[0]
        )


# --- skills -----------------------------------------------------------------


def test_skill_create_baseline(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """The creation of a skill → v1 `baseline` with the full projection (including `extra`)."""
    skills, _, _ = services
    extra = {"mode": "collaborative", "trigger": "on release"}
    created = skills.save(**_skill_form(extra=extra))
    skill_id = int(created["id"])
    assert created == {"id": skill_id, "created": True, "version": 1}
    rows = _versions(ENTITY_SKILL, skill_id)
    assert len(rows) == 1
    row = rows[0]
    assert int(row["version"]) == 1 and row["event"] == "baseline"
    assert json.loads(row["changed"]) == []
    assert json.loads(row["snapshot"]) == {
        "name": "Deploy the service",
        "description": "How to deploy this service",
        "example": None,
        "steps": "1) build; 2) ship; 3) verify",
        "text": "Run make deploy, then check /health.",
        "extra": extra,  # the class fields — as a parsed object (§13.3)
    }


def test_skill_update_delta_and_version_mirror(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """An edit of a skill → a delta; `skills.version` == head; `changed` — the real fields."""
    skills, _, _ = services
    skill_id = int(skills.save(**_skill_form())["id"])
    result = skills.save(**_skill_form(id=skill_id, name="Deploy the service v2"))
    assert result == {"id": skill_id, "updated": True, "version": 2}
    rows = _versions(ENTITY_SKILL, skill_id)
    assert [int(row["version"]) for row in rows] == [1, 2]
    assert rows[1]["event"] == "content"
    assert json.loads(rows[1]["changed"]) == ["name"]  # only what really changed
    assert rows[1]["snapshot"] is None and rows[1]["delta"] is not None
    head = int(rows[-1]["version"])
    assert _skill_version(skill_id) == head == 2  # the mirror of the head version
    assert _fields(ENTITY_SKILL, skill_id, head) == _live(ENTITY_SKILL, skill_id)


def test_skill_extra_removed_is_null(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """The cleanup of `extra` → `null` in the delta; the restore gives `None`."""
    skills, _, _ = services
    extra = {"mode": "autonomous", "fallbacks": "stop and report"}
    skill_id = int(skills.save(**_skill_form(extra=extra))["id"])
    skills.save(**_skill_form(id=skill_id))  # extra is not passed → the field is removed
    rows = _versions(ENTITY_SKILL, skill_id)
    assert json.loads(rows[1]["changed"]) == ["extra"]
    assert json.loads(rows[1]["delta"]) == {"extra": None}
    assert _fields(ENTITY_SKILL, skill_id, 1)["extra"] == extra
    assert _fields(ENTITY_SKILL, skill_id, 2)["extra"] is None


def test_skill_delete_event(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """A soft deletion of the skill → a `delete` version-event (a repeat — no version)."""
    skills, _, _ = services
    skill_id = int(skills.save(**_skill_form())["id"])
    assert skills.delete(skill_id)["deleted"] is True
    rows = _versions(ENTITY_SKILL, skill_id)
    assert rows[-1]["event"] == "delete"
    assert rows[-1]["delta"] is None and json.loads(rows[-1]["changed"]) == []
    assert skills.delete(skill_id)["deleted"] is False
    assert len(_versions(ENTITY_SKILL, skill_id)) == 2


def test_instruction_template_history(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """Two edits of the template → baseline + deltas; the former wording is restorable."""
    skills, _, _ = services
    before = _versions(ENTITY_SKILL_TEMPLATE, 0)
    assert len(before) == 1 and before[0]["event"] == "baseline"  # the init_db seed
    skills.set_instruction_template("First wording of the template.")
    skills.set_instruction_template("Second wording of the template.")
    rows = _versions(ENTITY_SKILL_TEMPLATE, 0)
    assert [row["event"] for row in rows] == ["baseline", "content", "content"]
    assert _fields(ENTITY_SKILL_TEMPLATE, 0, 2) == {
        "instruction_template": "First wording of the template."
    }
    assert _fields(ENTITY_SKILL_TEMPLATE, 0, 3) == {
        "instruction_template": "Second wording of the template."
    }
    assert skills.instruction_template()["instruction_template"] == (
        "Second wording of the template."
    )


# --- terms ----------------------------------------------------------------


def test_term_create_update_delete(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """A term: baseline on INSERT, a delta on "the key matched", an event on the deletion."""
    _, terms, _ = services
    created = terms.save("LSB", "проект", "LLM Second Brain — проект памяти.")
    term_id = int(created["id"])
    assert created["created"] is True
    rows = _versions(ENTITY_TERM, term_id)
    assert len(rows) == 1 and rows[0]["event"] == "baseline"
    assert json.loads(rows[0]["snapshot"]) == {
        "term": "LSB",
        "context": "проект",
        "definition": "LLM Second Brain — проект памяти.",
    }
    # The key matched: this is an edit of the meaning, not a duplicate → a delta.
    updated = terms.save("LSB", "проект", "LLM Second Brain, редакция 2.")
    assert updated["updated"] is True and updated["id"] == term_id
    rows = _versions(ENTITY_TERM, term_id)
    assert [int(row["version"]) for row in rows] == [1, 2]
    changed = json.loads(rows[1]["changed"])
    assert changed == ["definition"]
    assert "term_norm" not in changed and "context_norm" not in changed
    assert _fields(ENTITY_TERM, term_id, 2) == _live(ENTITY_TERM, term_id)
    assert terms.delete(term_id)["deleted"] is True
    assert _versions(ENTITY_TERM, term_id)[-1]["event"] == "delete"


def test_term_near_context_refusal_no_version(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """A soft refusal "too close context" creates no versions (there is no record)."""
    _, terms, _ = services
    term_id = int(terms.save("МГУ", "студенты", "Университет.")["id"])
    assert len(_versions(ENTITY_TERM, term_id)) == 1
    refused = terms.save("МГУ", "студентам", "Другое определение.")
    assert refused["created"] is False and "too close" in refused["hint"]
    assert len(_versions(ENTITY_TERM, term_id)) == 1  # the versions did not grow


# --- user facts ---------------------------------------------------


def test_user_fact_create_update_delete(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """A fact: baseline/delta/event; an empty PUT creates no version."""
    _, _, facts = services
    created = facts.save(
        name="Олег любит краткость", body="Краткие ответы без воды."
    )
    fact_id = int(created["id"])
    assert created["stored"] is True
    rows = _versions(ENTITY_USER_FACT, fact_id)
    assert len(rows) == 1 and rows[0]["event"] == "baseline"
    assert json.loads(rows[0]["snapshot"]) == {
        "name": "Олег любит краткость",
        "body": "Краткие ответы без воды.",
    }
    facts.update(fact_id, body="Краткие ответы без воды, но с деталями.")
    rows = _versions(ENTITY_USER_FACT, fact_id)
    assert [int(row["version"]) for row in rows] == [1, 2]
    assert json.loads(rows[1]["changed"]) == ["body"]
    assert _fields(ENTITY_USER_FACT, fact_id, 2) == _live(
        ENTITY_USER_FACT, fact_id
    )
    facts.update(fact_id)  # an empty PUT (both params "not passed")
    assert len(_versions(ENTITY_USER_FACT, fact_id)) == 2
    assert facts.delete(fact_id)["deleted"] is True
    assert _versions(ENTITY_USER_FACT, fact_id)[-1]["event"] == "delete"


# --- the service fields and the common invariant ---------------------------------------


def test_area_service_fields_do_not_create_versions(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """`vector_status='pending'` and the vectorization by the worker create no versions (§13.3)."""
    skills, terms, facts = services
    settings = get_settings()
    skill_id = int(skills.save(**_skill_form())["id"])
    term_id = int(terms.save("LSB", "проект", "Память.")["id"])
    fact_id = int(
        facts.save(name="Олег любит краткость", body="Кратко.")["id"]
    )
    before = (
        len(_versions(ENTITY_SKILL, skill_id)),
        len(_versions(ENTITY_TERM, term_id)),
        len(_versions(ENTITY_USER_FACT, fact_id)),
    )
    assert before == (1, 1, 1)  # only the baseline
    worker = BackgroundWorker(settings, HashEmbedder(settings.embedding_dim))
    assert worker.process_pending_areas() >= 3  # all three records are vectorized
    with session(settings) as conn:
        for table, row_id in (
            ("skills", skill_id),
            ("terms", term_id),
            ("user_facts", fact_id),
        ):
            status = conn.execute(
                f"SELECT vector_status FROM {table} WHERE id = ?", (row_id,)
            ).fetchone()["vector_status"]
            assert status == "ok"
    after = (
        len(_versions(ENTITY_SKILL, skill_id)),
        len(_versions(ENTITY_TERM, term_id)),
        len(_versions(ENTITY_USER_FACT, fact_id)),
    )
    assert after == before  # the service changes create no versions


def test_areas_chain_equals_live(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """The invariant §13.3: `reconstruct(head)` == the projection of the live row (≥3 edits)."""
    skills, terms, facts = services
    skill_id = int(skills.save(**_skill_form())["id"])
    for attempt in range(3):
        skills.save(
            **_skill_form(id=skill_id, name=f"Deploy the service v{attempt + 2}")
        )
    term_id = int(terms.save("LSB", "проект", "Версия 1.")["id"])
    for attempt in range(3):
        terms.update(term_id, "LSB", "проект", f"Версия {attempt + 2}.")
    fact_id = int(facts.save(name="Олег любит краткость", body="Версия 1.")["id"])
    for attempt in range(3):
        facts.update(fact_id, body=f"Версия {attempt + 2}.")
    for entity, entity_id in (
        (ENTITY_SKILL, skill_id),
        (ENTITY_TERM, term_id),
        (ENTITY_USER_FACT, fact_id),
    ):
        rows = _versions(entity, entity_id)
        assert len(rows) == 4  # the baseline + three deltas
        head = int(rows[-1]["version"])
        assert _fields(entity, entity_id, head) == _live(entity, entity_id)


def test_old_skill_versions_not_written(
    services: tuple[SkillsService, TermsService, UserFactsService]
) -> None:
    """§13.7: the second versioning mechanics is removed — `skill_versions` is not written.

    The table is left as a legacy snapshot (the owner's decision — it is not
    deleted in this release), but the code does not fill it: a skill edit writes only the common history.
    """
    skills, _, _ = services
    skill_id = int(skills.save(**_skill_form())["id"])
    skills.save(**_skill_form(id=skill_id, name="Deploy the service v2"))
    skills.save(**_skill_form(id=skill_id, name="Deploy the service v3"))
    skills.delete(skill_id)
    assert _legacy_archive_count(skill_id) == 0
    assert len(_versions(ENTITY_SKILL, skill_id)) == 4  # the baseline + 2 deltas + delete
