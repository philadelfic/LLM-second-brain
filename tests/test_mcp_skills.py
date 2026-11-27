"""Tests of the MCP surface of the skills area (lsb-0007-03): 5 tools,
compact outputs, the hints of soft refusals, the creation anti-synonymy.

ARCH lsb-0007 §3.3-3.4, §3.8: the tool descriptions and the hints are the
verbatim canon (checked against the literals), the outputs are compact (the
skill body — only via `skills_get`) — no. 38 (3.2.0): the search hint is one
per answer, the `results` items have none; the creation anti-synonymy lives
in the service layer (REST POST /skills must call it too) and is checked
here through the MCP surface. The surface is an in-process MCP (a live
uvicorn — tests/test_mcp.py): caplog sees the degradation event, the
embedder is replaced with a deterministic fake.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid

import pytest
from fakes import FailingEmbedder, HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services import Services, build_services
from app.services.namespaces import NamespaceService
from app.services.skills import SkillsService
from app.services.terms import TermsService
from app.services.user_facts import UserFactsService
from app.storage.db import init_db
from app.transport.mcp import (
    server_instructions,
    tool_descriptions,
    TOOL_NAMES,
    build_instructions,
    build_mcp,
)


# 3.4.1 (LSBN-T-26): the texts carrying the limit number are assembled by
# the functions over the settings — here the assembly is over the test
# environment values (the role of the former constants; the number comes
# from Settings, not a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

DIM = 64

# --- Verbatim literals of the canon arch lsb-0007 §3.8 (edit only in the arch doc) -

CANON_TOOL_DESCRIPTIONS = {
    "skills_search": (
        "Search the skills area BEFORE doing a routine or repeatable task: "
        "skills are stored procedures (how-to), kept separately from notes. "
        "Empty result = there is no such skill — do not browse skills without "
        "reason. Returns short hits (id, name, description); the full "
        "procedure — only via `skills_get`."
    ),
    "skills_list": (
        "List available skills (id, name, description) — compact, without "
        "bodies. Use it to see which routines this memory already has; many "
        "conversations need no skills at all."
    ),
    "skills_get": (
        "Read a full skill by id: description, example (if any), steps (the "
        "order) and text (what exactly each step does), composed over the "
        "global instruction_template. Follow it as a procedure when the task "
        "matches its description; if a step cannot be executed, stop and "
        "report what is missing instead of skipping it."
    ),
    "skills_save": (
        "Create a new skill or update an existing one by id. A skill is a "
        "stored procedure: name (short, ≤5 words recommended), description "
        "(what it does), steps (the order: what after what), text (what "
        "exactly each step does), plus optional example and class fields (see "
        "the `extra` field) — only when this skill class needs them. Run "
        "`skills_search` first: a similar skill is edited, not duplicated (a "
        "too-similar creation is refused). Read the skill via `skills_get` "
        "before editing; every update keeps the previous version as a copy."
    ),
    "skills_delete": (
        "Delete a skill by id (soft delete: it disappears from search, list "
        "and the announce; restoring is the operator's job). Delete only a "
        "skill that is factually wrong, fully duplicates another one or was "
        "created by mistake."
    ),
}

# The field descriptions of the parameters (EN; the canon §3.8 sets the tool
# texts and the hints, the form field list — in §3.1/§3.4 of the `skills_save`
# description).
CANON_FIELD_DESCRIPTIONS = {
    "skills_search": {
        "query": "Task wording: what you are about to do",
        "top_k": "Number of results",
    },
    "skills_list": {
        # lsb-0013-02: the page parameters — as in memory_list (the 02 brief).
        "limit": "Page size (1..20)",
        "offset": "Page offset",
    },
    "skills_get": {"id": "Skill id"},
    "skills_save": {
        "name": "Skill name: ≤65 characters (≤5 words recommended)",
        "description": "What it does: ≤400 characters",
        "steps": "The order: what after what: ≤1000 characters",
        "text": "What exactly each step does: ≤7500 characters",
        "id": "Skill id to update; omitted — create a new skill",
        "example": "Optional example: ≤2000 characters",
        "extra": (
            "Optional class fields (trigger, mode, preconditions, fallbacks, "
            "invariant, exceptions, guardrails, references, output_contract, "
            "behavior_contract; each ≤1000 characters, together ≤4000) — only "
            "when this skill class needs them"
        ),
    },
    "skills_delete": {"id": "Skill id"},
}

# The soft refusal hints of the canon §3.8 (verbatim).
CANON_HINT_NAME_LIMIT = (
    "skill not saved: name limit is 65 characters (≤5 words recommended)"
)
CANON_HINT_DESCRIPTION_LIMIT = (
    "skill not saved: description limit is 400 characters — shorten it"
)
CANON_HINT_STEPS_LIMIT = "skill not saved: steps limit is 1000 characters — shorten it"
CANON_HINT_TEXT_LIMIT = "skill not saved: text limit is 7500 characters — shorten it"
CANON_HINT_EXAMPLE_LIMIT = (
    "skill not saved: example limit is 2000 characters — shorten it"
)
CANON_HINT_NOT_FOUND = (
    "skill not found (possibly deleted); the actual list — skills_list"
)
CANON_HINT_SEARCH_EMPTY = (
    "no skill found for this task — do the task as usual; if you worked out a "
    "repeatable procedure, save it via skills_save"
)
CANON_HINT_SKILLS_BODY = "skill bodies are read only via skills_get"
CANON_HINT_SIMILAR_SKILL = (
    "there is a similar skill: {id} — {name}; reuse or update it "
    "(skills_save with id=…) or make this skill clearly different"
)

# The 8 tools of v2.2.1 (lsb-0006): the names and the outputs are not changed in this pool.
MEMORY_TOOL_NAMES = frozenset(
    {
        "memory_search",
        "memory_list",
        "memory_get",
        "memory_save",
        "memory_update",
        "memory_delete",
        "memory_namespaces",
        "memory_namespace_create",
        "memory_comment_search",
    }
)

# The 5 tools of the "user" area (lsb-0009-02) — the release 3.0.0 surface
# grows: this pool only checks that the note/node tools are untouched (the
# output regression — tests/test_mcp_user_facts.py).
USER_TOOL_NAMES = frozenset(
    {"user_search", "user_save", "user_update", "user_delete", "user_get"}
)

# The 3 tools of the terms area (lsb-0008-02) — the release 3.0.0 surface grows.
TERMS_TOOL_NAMES = frozenset({"terms_search", "terms_save", "terms_get"})
# No. 41 (3.2.0): the pair of the common history reading tools (§13.14).
HISTORY_TOOL_NAMES = frozenset({"history_list", "history_get"})
# No. 12 (no12-02): one warnings reading point — the surface core.
WARNINGS_TOOL_NAMES = frozenset({"warnings_list"})
# LSBN-F-37: the tuning tools — the core (independent of the area flags).
TUNING_TOOL_NAMES = frozenset({"tuning_list", "tuning_get"})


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


def _services(settings, embedding) -> Services:
    """The in-process MCP services: the skills area + the DI embedder (the rest — None)."""
    return Services(
        notes=None,
        search=None,
        embedding=embedding,
        dedup=None,
        summary=None,
        judge=None,
        backup=None,
        namespaces=NamespaceService(settings),
        classifier=None,
        promotion=None,
        skills=SkillsService(settings, embedding=embedding),
        user_facts=UserFactsService(settings, embedding=embedding),
        terms=TermsService(settings, embedding=embedding),
        links=None,
    )


@pytest.fixture
def mcp_skills(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """An in-process MCP with a deterministic embedder (the prefilter works).

    The skill-creator seed (lsb-0007-04) is removed: pool 03 checks its tools
    on an empty registry (the seed — in tests/test_skills_announce.py).
    """
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


@pytest.fixture
def mcp_fail(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """An in-process MCP with a failed embedder (the prefilter degradation, NFR-3)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, _services(settings, FailingEmbedder()))


@pytest.fixture
def mcp_notes(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """An in-process MCP on the full assembly: the note output regression."""
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, build_services(settings))


async def _tool_schemas(mcp) -> dict[str, dict]:
    """The argument schemas of all the surface tools (the in-process MCP)."""
    return {tool.name: tool.input_schema for tool in await mcp.list_tools()}


async def _save(mcp, **overrides: object) -> dict:
    """Call skills_save and return the structured output."""
    result = await mcp.call_tool("skills_save", form(**overrides))
    return result.structured_content


class TestToolRegistry:
    """The registration of the 5 skills area tools: the descriptions and the field descriptions are the canon."""

    @pytest.mark.asyncio
    async def test_five_skill_tools_added_without_touching_memory_tools(
        self, mcp_skills
    ) -> None:
        names = {tool.name for tool in await mcp_skills.list_tools()}
        assert set(CANON_TOOL_DESCRIPTIONS) <= names
        assert names - set(CANON_TOOL_DESCRIPTIONS) == (
            MEMORY_TOOL_NAMES | USER_TOOL_NAMES | TERMS_TOOL_NAMES
            | HISTORY_TOOL_NAMES | WARNINGS_TOOL_NAMES | TUNING_TOOL_NAMES
        )
        # The logs (f10-02/03) are not assembled in this DI assembly
        # (`services.logs is None`): their tools are not in the surface, the
        # rest matches the TOOL_NAMES dict.
        assert set(TOOL_NAMES) - {
            "logs_save",
            "logs_get",
            "logs_update",
            "logs_delete",
            "logs_search",
            "logs_list",
            "logs_export",
        } == names
        assert len(names) == 27

    @pytest.mark.asyncio
    async def test_tool_descriptions_are_canon_verbatim(self, mcp_skills) -> None:
        tools = {tool.name: tool for tool in await mcp_skills.list_tools()}
        for name, canon in CANON_TOOL_DESCRIPTIONS.items():
            assert TOOL_DESCRIPTIONS[name] == canon
            assert tools[name].description == canon

    @pytest.mark.asyncio
    async def test_field_descriptions_are_canon_verbatim(self, mcp_skills) -> None:
        schemas = await _tool_schemas(mcp_skills)
        for tool_name, expected in CANON_FIELD_DESCRIPTIONS.items():
            props = schemas[tool_name]["properties"]
            assert set(props) == set(expected), tool_name
            for param, description in expected.items():
                assert props[param]["description"] == description, (tool_name, param)

    @pytest.mark.asyncio
    async def test_field_descriptions_carry_new_limits(self, mcp_skills) -> None:
        """The skill form numbers in the schema are the new ones (the canon §6).

        The verbatim mirror test above is edited together with the schema and
        so does not catch "both places stale"; here the numbers are given by
        literals: description 400, steps 1000, text 7500, example 2000, the
        class field 1000 / the sum 4000. `name` (65) and the announce budget
        (2000) were not touched.
        """
        schemas = await _tool_schemas(mcp_skills)
        props = schemas["skills_save"]["properties"]
        assert "≤65 characters" in props["name"]["description"]
        assert "≤400 characters" in props["description"]["description"]
        assert "≤1000 characters" in props["steps"]["description"]
        assert "≤7500 characters" in props["text"]["description"]
        assert "≤2000 characters" in props["example"]["description"]
        assert "each ≤1000 characters, together ≤4000" in props["extra"]["description"]

    @pytest.mark.asyncio
    async def test_required_params_and_bounds(self, mcp_skills) -> None:
        """The form contract: the required fields, the top_k limits — as in the search."""
        schemas = await _tool_schemas(mcp_skills)
        assert schemas["skills_save"]["required"] == [
            "name",
            "description",
            "steps",
            "text",
        ]
        for tool_name in ("skills_get", "skills_delete"):
            assert schemas[tool_name]["required"] == ["id"]
        assert schemas["skills_search"]["required"] == ["query"]
        top_k = schemas["skills_search"]["properties"]["top_k"]
        assert top_k["default"] == get_settings().default_top_k
        assert top_k["minimum"] == 1 and top_k["maximum"] == 20
        # The form limits are validated by the service (not the schema) — otherwise there is no hint.
        for param in ("name", "description", "steps", "text", "example"):
            assert "maxLength" not in schemas["skills_save"]["properties"][param]

    def test_safety_rule_present_in_descriptions(self) -> None:
        """A guard for the announce: before a routine — search/list, the body — only get."""
        search = CANON_TOOL_DESCRIPTIONS["skills_search"]
        assert "BEFORE doing a routine or repeatable task" in search
        assert "the full procedure — only via `skills_get`" in search
        assert "do not browse skills without reason" in search
        # save requires a search before creating and a read before editing.
        save = CANON_TOOL_DESCRIPTIONS["skills_save"]
        assert "Run `skills_search` first" in save
        assert "Read the skill via `skills_get` before editing" in save
        assert "skills_search" in TOOL_DESCRIPTIONS["skills_save"]

    def test_instructions_not_changed_by_this_pool(self, test_env: dict[str, str]) -> None:
        """The skills announce — a tail: the base is rewritten by the F-11 core (f11-02), the map is the same.

        lsb-0007-04 fixed that that pool did not touch the base; LSBN-F-11
        (f11-02) REWROTE the base into a short core — now it carries the area
        pointers (including the skills one), and the manifest and the node
        map stay in place.
        """
        settings = get_settings()
        init_db(settings)
        services = _services(settings, HashEmbedder(DIM))
        instructions = build_instructions(services)
        assert instructions.startswith(SERVER_INSTRUCTIONS)
        assert "Node map (path: description)" in instructions
        assert "`skills_get`" in SERVER_INSTRUCTIONS
        assert "`history_list`" in SERVER_INSTRUCTIONS
        # The announce block — the tail of pool 7-04 (its regression — test_skills_announce.py).
        assert "Available skills (id — name: description):" in instructions


class TestCompactOutputs:
    """The output whitelists: only the allowed fields, the bodies — only in skills_get."""

    @pytest.mark.asyncio
    async def test_save_returns_id_version_and_marker(self, mcp_skills) -> None:
        assert await _save(mcp_skills) == {"id": 1, "version": 1, "created": True}

    @pytest.mark.asyncio
    async def test_update_returns_id_version_and_marker(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        result = await _save(mcp_skills, id=skill_id, name="Deploy v2")
        assert result == {"id": skill_id, "version": 2, "updated": True}

    @pytest.mark.asyncio
    async def test_get_is_composite_without_service_fields(self, mcp_skills) -> None:
        """The §3.1 composite: no id/extra (the full record — REST), + the template."""
        skill_id = (await _save(mcp_skills))["id"]
        got = (
            await mcp_skills.call_tool("skills_get", {"id": skill_id})
        ).structured_content
        assert set(got) == {
            "name",
            "description",
            "steps",
            "text",
            "instruction_template",
        }
        assert got["name"] == "Deploy the service"
        assert got["steps"] == "1) build; 2) ship; 3) verify"
        assert got["text"] == "Run make deploy, then check /health."
        assert got["instruction_template"]  # the seed of the "how to execute the steps" template
        assert "id" not in got and "extra" not in got

    @pytest.mark.asyncio
    async def test_get_shows_example_only_when_set(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills, example="make deploy"))["id"]
        got = (
            await mcp_skills.call_tool("skills_get", {"id": skill_id})
        ).structured_content
        assert got["example"] == "make deploy"
        assert set(got) == {
            "name",
            "description",
            "example",
            "steps",
            "text",
            "instruction_template",
        }

    @pytest.mark.asyncio
    async def test_list_is_compact(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        got = (await mcp_skills.call_tool("skills_list", {})).structured_content
        assert got["total"] == 1
        # lsb-0013-02: the page fields appeared, no hint at one page.
        assert set(got) == {
            "items", "total", "has_more", "next_offset", "next_cursor"
        }
        assert got["has_more"] is False
        assert got["next_offset"] is None and got["next_cursor"] is None
        assert got["items"] == [
            {
                "id": skill_id,
                "name": "Deploy the service",
                "description": "How to deploy this service",
            }
        ]

    @pytest.mark.asyncio
    async def test_search_hits_are_compact(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        got = (
            await mcp_skills.call_tool("skills_search", {"query": "deploy the service"})
        ).structured_content
        assert set(got) == {"results", "hint"}  # the service warning is cut off
        hit = got["results"][0]
        assert hit["id"] == skill_id
        assert set(hit) == {"id", "name", "description", "score"}
        assert "text" not in hit and "steps" not in hit  # no body in the result

    @pytest.mark.asyncio
    async def test_compact_search_single_hint(self, mcp_skills) -> None:
        """No. 38: the search hint is one per answer (the top level), not in the items;

        non-empty → `HINT_SKILLS_BODY` (≤120 chars), empty → exactly one
        `HINT_SEARCH_EMPTY` (no second hint).
        """
        assert (await _save(mcp_skills))["created"] is True
        got = (
            await mcp_skills.call_tool("skills_search", {"query": "deploy the service"})
        ).structured_content
        assert got["results"]
        assert got["hint"] == CANON_HINT_SKILLS_BODY
        assert len(got["hint"]) <= 120  # the budget of the inlined text (F-11)
        assert all("hint" not in hit for hit in got["results"])

        empty = (
            await mcp_skills.call_tool("skills_search", {"query": "нет такого навыка"})
        ).structured_content
        assert empty == {"results": [], "hint": CANON_HINT_SEARCH_EMPTY}

    @pytest.mark.asyncio
    async def test_delete_is_compact(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        got = (
            await mcp_skills.call_tool("skills_delete", {"id": skill_id})
        ).structured_content
        assert got == {"id": skill_id, "deleted": True}

    @pytest.mark.asyncio
    async def test_note_outputs_unchanged(self, mcp_notes) -> None:
        """A regression: the compact note outputs are the same as before the pool (Phase 9)."""
        saved = (
            await mcp_notes.call_tool(
                "memory_save", {"text": "регресс выдач заметок", "title": "Регресс"}
            )
        ).structured_content
        # No. 28: save without `namespace` adds `namespace_hint` — the skeleton fields are the same.
        assert {"id", "stored", "summary_pending"} <= set(saved)
        note_id = saved["id"]
        got = (
            await mcp_notes.call_tool("memory_get", {"ids": [note_id]})
        ).structured_content
        assert set(got["notes"][0]) == {
            "id",
            "text",
            "chars",
            "created_at",
            "updated_at",
            "namespace",
            "expires_at",
            "comment",  # no24-01 (3.2.0)
        }
        listed = (await mcp_notes.call_tool("memory_list", {})).structured_content
        # F-13 (3.4.0): the default listing detail — titles.
        assert set(listed["items"][0]) == {"id", "title", "namespace"}


class TestFormLimits:
    """The form limits (§3.8): a soft refusal + a verbatim hint per field."""

    @pytest.mark.parametrize(
        ("field", "setting", "hint"),
        [
            ("name", "skill_name_max_chars", CANON_HINT_NAME_LIMIT),
            ("description", "skill_description_max_chars", CANON_HINT_DESCRIPTION_LIMIT),
            ("steps", "skill_steps_max_chars", CANON_HINT_STEPS_LIMIT),
            ("text", "skill_text_max_chars", CANON_HINT_TEXT_LIMIT),
            ("example", "skill_example_max_chars", CANON_HINT_EXAMPLE_LIMIT),
        ],
    )
    @pytest.mark.asyncio
    async def test_creation_over_limit_fails_with_canon_hint(
        self, mcp_skills, field: str, setting: str, hint: str
    ) -> None:
        limit = getattr(get_settings(), setting)
        result = await _save(mcp_skills, **{field: "x" * (limit + 1)})
        assert result == {"created": False, "hint": hint}
        # The refusal saved nothing.
        listed = (await mcp_skills.call_tool("skills_list", {})).structured_content
        assert listed["total"] == 0

    @pytest.mark.asyncio
    async def test_update_over_limit_fails_with_canon_hint(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        limit = get_settings().skill_name_max_chars
        result = await _save(
            mcp_skills, id=skill_id, name="x" * (limit + 1)
        )
        assert result == {
            "id": skill_id,
            "updated": False,
            "hint": CANON_HINT_NAME_LIMIT,
        }

    @pytest.mark.asyncio
    async def test_update_of_missing_id_hint(self, mcp_skills) -> None:
        result = await _save(mcp_skills, id=999)
        assert result == {"id": 999, "updated": False, "hint": CANON_HINT_NOT_FOUND}


class TestAntiseonymy:
    """The creation anti-synonymy (FR-5.2) through the MCP: the service layer, not the transport."""

    marker = f"mcpanti-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_similar_creation_refused_with_hint(self, mcp_skills) -> None:
        first = await _save(mcp_skills, name=f"{self.marker} deploy")
        assert first["created"] is True
        # The candidate is a verbatim copy of the first one's `name + description` text.
        second = await _save(mcp_skills, name=f"{self.marker} deploy")
        assert second["created"] is False
        assert second["hint"] == CANON_HINT_SIMILAR_SKILL.format(
            id=first["id"], name=f"{self.marker} deploy"
        )
        # The duplicate is not saved: one skill in the listing.
        listed = (await mcp_skills.call_tool("skills_list", {})).structured_content
        assert listed["total"] == 1

    @pytest.mark.asyncio
    async def test_distinct_creation_succeeds(self, mcp_skills) -> None:
        assert (await _save(mcp_skills, name=f"{self.marker} deploy"))["created"] is True
        other = await _save(
            mcp_skills,
            name=f"{self.marker} rotate keys",
            description="Rotate the API key and restart nothing",
        )
        assert other["created"] is True
        listed = (await mcp_skills.call_tool("skills_list", {})).structured_content
        assert listed["total"] == 2

    @pytest.mark.asyncio
    async def test_update_by_id_skips_prefilter(self, mcp_skills) -> None:
        """An edit by id does not run the prefilter (otherwise a skill could not be renamed)."""
        first = await _save(mcp_skills, name=f"{self.marker} deploy")
        second = await _save(
            mcp_skills,
            name=f"{self.marker} rotate keys",
            description="Rotate the API key and restart nothing",
        )
        # The edit makes the second's text equal to the first's — no refusal must happen.
        updated = await _save(
            mcp_skills,
            id=second["id"],
            name=f"{self.marker} deploy",
            description="How to deploy this service",
        )
        assert updated == {
            "id": second["id"],
            "version": 2,
            "updated": True,
        }
        assert updated["id"] != first["id"]

    @pytest.mark.asyncio
    async def test_embedding_failure_still_creates_and_logs(
        self, mcp_fail, test_env: dict[str, str], caplog
    ) -> None:
        """An embedder failure → the prefilter is skipped: a creation + a log event."""
        settings = get_settings()
        # An active skill in the DB: otherwise the prefilter would exit before the encoder call.
        with sqlite3.connect(settings.db_path) as conn:
            conn.execute(
                "INSERT INTO skills (name, description, steps, text, version, "
                "vector_status) VALUES (?, ?, ?, ?, 1, 'pending')",
                (
                    f"{self.marker} deploy",
                    "How to deploy this service",
                    "1) build",
                    "Run make deploy.",
                ),
            )
        with caplog.at_level(logging.WARNING, logger="app"):
            result = await _save(
                mcp_fail,
                name=f"{self.marker} deploy",
                description="How to deploy this service",
            )
        assert result["created"] is True  # the degradation: the creation passes
        events = [
            record
            for record in caplog.records
            if getattr(record, "event", None) == "skills_antiseonymy_skipped"
        ]
        assert events


class TestSearchEmptyAndDelete:
    """An empty search — the canon hint; delete — a soft delete, a repeat → "not found"."""

    @pytest.mark.asyncio
    async def test_empty_search_returns_canon_hint(self, mcp_skills) -> None:
        got = (
            await mcp_skills.call_tool("skills_search", {"query": "нет такого навыка"})
        ).structured_content
        assert got == {"results": [], "hint": CANON_HINT_SEARCH_EMPTY}

    @pytest.mark.asyncio
    async def test_delete_then_repeat_hint(self, mcp_skills) -> None:
        skill_id = (await _save(mcp_skills))["id"]
        first = (
            await mcp_skills.call_tool("skills_delete", {"id": skill_id})
        ).structured_content
        assert first == {"id": skill_id, "deleted": True}
        # The skill is gone from the outputs (a soft delete).
        assert (
            await mcp_skills.call_tool("skills_list", {})
        ).structured_content["total"] == 0
        got = (
            await mcp_skills.call_tool("skills_get", {"id": skill_id})
        ).structured_content
        assert got == {"hint": CANON_HINT_NOT_FOUND}
        # A repeated delete — a soft refusal with the "not found" hint.
        again = (
            await mcp_skills.call_tool("skills_delete", {"id": skill_id})
        ).structured_content
        assert again == {"id": skill_id, "deleted": False, "hint": CANON_HINT_NOT_FOUND}
