"""Tests of the MCP surface of the "user" area (lsb-0009-02): 5 tools,
compact outputs and all the four channels of the atomicity hints; there is no injection.

ARCH lsb-0009 §3.3, §3.5, §3.7: the tool descriptions and the hints are a verbatim
canon (we check them against the literals), the outputs are compact (`excerpt` instead of the body; the full
body — only via `user_get`), a successful `user_save` ALWAYS carries the permanent hint of
atomicity (FR-7.2), the dedup/the hint of the middle zone/the `body` limit/"not found"/an empty
search — soft answers with a hint. No injection at initialize (arch §2): the
"user" block does not appear in the instructions, the text does not change relative to the previous state
(the skills announcement existed before too, lsb-0007-04). The surface —
in-process MCP, the embedder is replaced with a deterministic fake.
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services import Services, build_services
from app.services.namespaces import NamespaceService
from app.services.terms import TermsService
from app.services.user_facts import (
    HINT_NOT_FOUND,
    HINT_RELATED_FACTS,
    HINT_REQUIRED_UNSET,
    UserFactsService,
)
from app.storage.db import init_db, session
from app.transport.mcp import (
    server_instructions,
    tool_descriptions,
    TOOL_NAMES,
    _NS_RULES,
    _logs_section,
    _namespace_map,
    _note_lifetime_section,
    _skills_announce,
    build_instructions,
    build_mcp,
)


# 3.4.1 (LSBN-T-26): the texts with a limit number are assembled by the functions from
# the settings — here the assembly from the values of the test environment (the role of the former
# constants; the number comes from Settings, not a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

DIM = 64

# --- Verbatim literals of the canon arch lsb-0009 §3.7 (edit only in the arch doc) -

CANON_TOOL_DESCRIPTIONS = {
    "user_search": (
        "Search the user area: atomic facts about the user (tastes and "
        "preferences, hobbies, monthly spending and subscriptions with amounts, "
        "working habits, agreements — ONE FACT PER RECORD, never a list). Returns "
        "{id, name, excerpt}; the full body — via `user_get`. Questions about the "
        "person himself — likes, money, habits — start here, before notes or chat "
        "history: do not invent what might be stored."
    ),
    "user_save": (
        "Save ONE atomic durable fact about the user: a short name plus a compact "
        "body. ONE FACT = ONE RECORD: never pack a list of facts into one record "
        "and never repeat a fact that is already stored — several facts mean "
        "several separate calls. A strong overlap with an existing fact is refused "
        "with a hint pointing to it: refine that fact via `user_update`; a new one "
        "is saved separately. Never store secrets (passwords, tokens, keys)."
    ),
    "user_update": (
        "Update a fact by id: name and/or body; a value that is not passed keeps "
        "the current one. Run `user_get` first so no details are lost. This is the "
        "tool to call when `user_save` hinted that a similar fact already exists."
    ),
    "user_delete": (
        "Delete a fact by id (soft delete: it disappears from all outputs; "
        "restoring is the operator's job). Delete only a fact that is wrong or "
        "fully duplicates another one."
    ),
    "user_get": (
        "Read one fact by id: name + body."
    ),
}

# The field descriptions of the parameters (EN): the canon §3.7 defines the texts of the tools and
# the hints; the field descriptions are assembled from the same canonical wording of §3.1/§3.3
# («name ≤5 words (like a note title)», «body ≤1200 characters», «not passed —
# keep the current one») — as in the pool of the skills area.
CANON_FIELD_DESCRIPTIONS = {
    "user_search": {
        "query": (
            "Topic wording: the user's preferences or arrangements the answer "
            "depends on"
        ),
        "top_k": "Number of results",
    },
    "user_save": {
        "name": "Fact name: ≤5 words (like a note title)",
        "body": "Fact body: ≤1200 characters; one fact per record",
    },
    "user_update": {
        "id": "Fact id",
        "name": (
            "New name: ≤5 words (like a note title); not passed — the current "
            "one stays"
        ),
        "body": "New body: ≤1200 characters; not passed — the current one stays",
    },
    "user_delete": {"id": "Fact id"},
    "user_get": {"id": "Fact id"},
}

# The hints of the canon §3.7 (verbatim) — the four channels of FR-7.
CANON_HINT_ATOMIC = "one fact = one record — several facts mean several separate calls"
CANON_HINT_SIMILAR = (
    "similar fact already exists: {id} — {name}; the same fact? update it via "
    "user_update(id={id}); a new fact — save it as a separate record"
)
CANON_HINT_BODY_LIMIT = (
    "not saved: looks like several facts in one record — split them and save "
    "one fact per call (body limit is 1200 characters)"
)
CANON_HINT_SEARCH_EMPTY = (
    "nothing found in the user area — no fact matching this request is stored"
)

# 8 handles of notes/nodes and 5 handles of skills (lsb-0006/lsb-0007-03): in this pool
# their names and outputs do not change.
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
SKILL_TOOL_NAMES = frozenset(
    {"skills_search", "skills_list", "skills_get", "skills_save", "skills_delete"}
)
# 3 handles of the terms area (lsb-0008-02) — the surface of release 3.0.0 grows.
TERMS_TOOL_NAMES = frozenset({"terms_search", "terms_save", "terms_get"})
# №41 (3.2.0): a pair of common tools for reading the history (§13.14).
HISTORY_TOOL_NAMES = frozenset({"history_list", "history_get"})
# №12 (no12-02): a single point of reading the warnings — the core of the surface.
WARNINGS_TOOL_NAMES = frozenset({"warnings_list"})
# LSBN-F-37: the tuning handles — the core (they do not depend on the flags of the area).
TUNING_TOOL_NAMES = frozenset({"tuning_list", "tuning_get"})

FACT_NAME = "Moscow timezone"
FACT_BODY = "Oleg is in Moscow, Europe/Moscow is the default for weather and time"
# Trigram similarity with FACT ≈ 0.71 — the middle zone (≥ weak, < strong).
RELATED_NAME = "Working timezone"
RELATED_BODY = "Oleg works in Europe/Moscow timezone"


def _services(settings, embedding) -> Services:
    """In-process MCP services: the "user" area + the DI embedder (the rest — None)."""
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
        user_facts=UserFactsService(settings, embedding=embedding),
        terms=TermsService(settings, embedding=embedding),
        links=None,
    )


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The test DB: the skill-creator seed is removed (the user area does not read it)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


@pytest.fixture
def mcp_user(settings) -> object:
    """In-process MCP of the "user" area with a deterministic embedder."""
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


@pytest.fixture
def mcp_full(settings) -> object:
    """In-process MCP on the full assembly: a regression of the outputs of notes and skills."""
    return build_mcp(settings, build_services(settings))


def _active_count(settings) -> int:
    """The number of the active facts of the area (there is nothing to check on a refused write)."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM user_facts WHERE deleted_at IS NULL"
        ).fetchone()
    return int(row["n"])


async def _schemas(mcp) -> dict[str, dict]:
    """The argument schemas of all the tools of the surface (in-process MCP)."""
    return {tool.name: tool.input_schema for tool in await mcp.list_tools()}


async def _call(mcp, name: str, arguments: dict) -> dict:
    """Call a tool and return the structured (compact) output."""
    result = await mcp.call_tool(name, arguments)
    return result.structured_content


class TestToolRegistry:
    """The registration of the 5 handles of the "user" area: the descriptions and the field descriptions — the canon."""

    @pytest.mark.asyncio
    async def test_five_user_tools_added_without_touching_others(
        self, mcp_user
    ) -> None:
        names = {tool.name for tool in await mcp_user.list_tools()}
        assert set(CANON_TOOL_DESCRIPTIONS) <= names
        assert names - set(CANON_TOOL_DESCRIPTIONS) == (
            MEMORY_TOOL_NAMES | SKILL_TOOL_NAMES | TERMS_TOOL_NAMES
            | HISTORY_TOOL_NAMES | WARNINGS_TOOL_NAMES | TUNING_TOOL_NAMES
        )
        # The logs (f10-02/03) are not assembled in this DI build (`services.logs is None`):
        # their handles are not in the surface, the rest matches the TOOL_NAMES dict.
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
    async def test_tool_descriptions_are_canon_verbatim(self, mcp_user) -> None:
        tools = {tool.name: tool for tool in await mcp_user.list_tools()}
        for name, canon in CANON_TOOL_DESCRIPTIONS.items():
            assert TOOL_DESCRIPTIONS[name] == canon
            assert tools[name].description == canon

    @pytest.mark.asyncio
    async def test_field_descriptions_are_canon_verbatim(self, mcp_user) -> None:
        schemas = await _schemas(mcp_user)
        for tool_name, expected in CANON_FIELD_DESCRIPTIONS.items():
            props = schemas[tool_name]["properties"]
            assert set(props) == set(expected), tool_name
            for param, description in expected.items():
                assert props[param]["description"] == description, (tool_name, param)

    @pytest.mark.asyncio
    async def test_required_params_bounds_and_no_schema_limits(
        self, mcp_user
    ) -> None:
        """The contract of the form: the required fields, the top_k bounds — as in the search.

        The `name`/`body` limits are validated by the SERVICE (not by the schema) — otherwise there would be
        no verbatim hint of the canon (FR-7.4); the "not passed" of an edit — a sentinel,
        shown in the schema as null (the memory_update precedent).
        """
        schemas = await _schemas(mcp_user)
        assert schemas["user_save"]["required"] == ["name", "body"]
        assert schemas["user_search"]["required"] == ["query"]
        for tool_name in ("user_get", "user_delete"):
            assert schemas[tool_name]["required"] == ["id"]
        assert schemas["user_update"]["required"] == ["id"]
        top_k = schemas["user_search"]["properties"]["top_k"]
        assert top_k["default"] == get_settings().default_top_k
        assert top_k["minimum"] == 1 and top_k["maximum"] == 20
        for param in ("name", "body"):
            assert "maxLength" not in schemas["user_save"]["properties"][param]
            assert schemas["user_update"]["properties"][param]["default"] is None

    def test_instructions_have_no_user_block_and_unchanged(self, settings) -> None:
        """There is no injection (arch §2): the "user" block is absent and the text is unchanged.

        The tail of the skills announcement — the existing one (lsb-0007-04), after it — the static
        section of the logs area (f10-04 §10); everything else — the base + the rule of
        namespaces + the map, as before this pool.
        """
        services = _services(settings, HashEmbedder(DIM))
        expected = (
            SERVER_INSTRUCTIONS
            + _NS_RULES
            + _namespace_map(services)
            + _skills_announce(services)
            + _logs_section(services, settings)
            + _note_lifetime_section(services, settings)
        )
        text = build_instructions(services)
        assert text == expected
        for needle in (
            "user_search",
            "user_save",
            "user area",
            "atomic facts about the user",
        ):
            assert needle not in text
        # The instructions of the handshake (initialize) are assembled from the same text.
        assert build_mcp(settings, services).instructions == text


class TestSaveHints:
    """The channels of FR-7: the permanent hint, the dedup, the `body` limit, the middle zone."""

    @pytest.mark.asyncio
    async def test_successful_save_always_carries_atomic_hint(
        self, mcp_user, settings
    ) -> None:
        first = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        assert first == {"id": first["id"], "stored": True, "hint": CANON_HINT_ATOMIC}
        second = await _call(
            mcp_user,
            "user_save",
            {"name": "Coffee preference", "body": "prefers espresso in the morning"},
        )
        assert second["stored"] is True
        assert second["hint"] == CANON_HINT_ATOMIC  # in EVERY successful save
        assert _active_count(settings) == 2

    @pytest.mark.asyncio
    async def test_strong_overlap_refused_with_dedup_hint(
        self, mcp_user, settings
    ) -> None:
        first = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        again = await _call(
            mcp_user,
            "user_save",
            {"name": FACT_NAME, "body": FACT_BODY.replace("and time", "and tasks")},
        )
        assert again == {
            "stored": False,
            "hint": CANON_HINT_SIMILAR.format(id=first["id"], name=FACT_NAME),
        }
        assert _active_count(settings) == 1  # the refused write creates nothing

    @pytest.mark.asyncio
    async def test_body_over_limit_soft_refusal_with_split_hint(
        self, mcp_user, settings
    ) -> None:
        result = await _call(
            mcp_user, "user_save", {"name": "Too long fact", "body": "x" * 1201}
        )
        assert result == {"stored": False, "hint": CANON_HINT_BODY_LIMIT}
        assert _active_count(settings) == 0

    @pytest.mark.asyncio
    async def test_middle_zone_writes_with_related_and_hint(
        self, mcp_user, settings
    ) -> None:
        related = await _call(
            mcp_user, "user_save", {"name": RELATED_NAME, "body": RELATED_BODY}
        )
        result = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        assert result["stored"] is True
        assert result["related"] == [{"id": related["id"], "name": RELATED_NAME}]
        assert result["hint"] == (
            f"{CANON_HINT_ATOMIC}; "
            + HINT_RELATED_FACTS.format(
                related=f"{related['id']} — {RELATED_NAME}"
            )
        )
        assert _active_count(settings) == 2  # the record was written


class TestUpdateSemantics:
    """The "not passed" case = keep (arch §3.3); null — a soft refusal."""

    @pytest.mark.asyncio
    async def test_not_passed_keeps_values_on_two_params(
        self, mcp_user, settings
    ) -> None:
        saved = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        renamed = await _call(
            mcp_user, "user_update", {"id": saved["id"], "name": "Timezone fact"}
        )
        assert renamed == {"id": saved["id"], "changed": True}
        after_name = await _call(mcp_user, "user_get", {"id": saved["id"]})
        assert after_name == {
            "id": saved["id"],
            "name": "Timezone fact",
            "body": FACT_BODY,  # body not passed — it stayed the same
        }
        rebodied = await _call(
            mcp_user, "user_update", {"id": saved["id"], "body": "Moscow, MSK."}
        )
        assert rebodied == {"id": saved["id"], "changed": True}
        after_body = await _call(mcp_user, "user_get", {"id": saved["id"]})
        assert after_body == {
            "id": saved["id"],
            "name": "Timezone fact",  # name not passed — it stayed the same
            "body": "Moscow, MSK.",
        }

    @pytest.mark.asyncio
    async def test_null_in_mandatory_field_soft_refusal(self, mcp_user) -> None:
        saved = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        result = await _call(
            mcp_user, "user_update", {"id": saved["id"], "name": None}
        )
        assert result == {
            "id": saved["id"],
            "changed": False,
            "hint": HINT_REQUIRED_UNSET.format(field="name"),
        }
        assert (await _call(mcp_user, "user_get", {"id": saved["id"]}))[
            "name"
        ] == FACT_NAME

    @pytest.mark.asyncio
    async def test_update_missing_id_hint(self, mcp_user) -> None:
        assert await _call(
            mcp_user, "user_update", {"id": 999, "body": "new body text"}
        ) == {"id": 999, "changed": False, "hint": HINT_NOT_FOUND}


class TestSearchGetDelete:
    """The search returns an excerpt; empty/not found — soft answers with a hint."""

    @pytest.mark.asyncio
    async def test_search_returns_excerpt_and_body_only_via_get(
        self, mcp_user, settings
    ) -> None:
        body = "Oleg prefers short answers in work. " * 11 + "Short."
        saved = await _call(mcp_user, "user_save", {"name": "Answer style", "body": body})
        found = await _call(mcp_user, "user_search", {"query": "prefers short answers"})
        hit = found["results"][0]
        assert hit == {
            "id": saved["id"],
            "name": "Answer style",
            "excerpt": body[: settings.user_search_excerpt_chars],
        }
        assert hit["excerpt"] != body  # the body is truncated (not the whole excerpt)
        assert await _call(mcp_user, "user_get", {"id": saved["id"]}) == {
            "id": saved["id"],
            "name": "Answer style",
            "body": body,  # the full body — only via user_get
        }

    @pytest.mark.asyncio
    async def test_empty_search_soft_answer_with_hint(self, mcp_user) -> None:
        assert await _call(
            mcp_user, "user_search", {"query": "quantum gardening habits"}
        ) == {"results": [], "hint": CANON_HINT_SEARCH_EMPTY}

    @pytest.mark.asyncio
    async def test_delete_repeat_and_get_missing_hints(self, mcp_user) -> None:
        saved = await _call(
            mcp_user, "user_save", {"name": FACT_NAME, "body": FACT_BODY}
        )
        assert await _call(mcp_user, "user_delete", {"id": saved["id"]}) == {
            "id": saved["id"],
            "deleted": True,
        }
        assert await _call(mcp_user, "user_delete", {"id": saved["id"]}) == {
            "id": saved["id"],
            "deleted": False,
            "hint": HINT_NOT_FOUND,
        }
        assert await _call(mcp_user, "user_get", {"id": saved["id"]}) == {
            "id": saved["id"],
            "hint": HINT_NOT_FOUND,
        }
        assert await _call(mcp_user, "user_search", {"query": FACT_NAME}) == {
            "results": [],
            "hint": CANON_HINT_SEARCH_EMPTY,
        }


class TestOtherOutputsRegression:
    """The outputs of notes and of the skills area did not change with this pool."""

    @pytest.mark.asyncio
    async def test_notes_and_skills_outputs_unchanged(self, mcp_full) -> None:
        note = await _call(
            mcp_full,
            "memory_save",
            {"text": "Regression note for the user-area pool.", "title": "Regression note"},
        )
        assert {"id", "stored", "summary_pending"} <= set(note)  # №28: + namespace_hint
        found = await _call(mcp_full, "memory_search", {"query": "regression"})
        # F-13 (3.4.0): the default semantic search — the headers with score.
        assert set(found["results"][0]) == {
            "id",
            "title",
            "namespace",
            "chars",
            "score",
        }
        skill = await _call(
            mcp_full,
            "skills_save",
            {
                "name": "Deploy the service",
                "description": "How to deploy this service",
                "steps": "1) build; 2) ship; 3) verify",
                "text": "Run make deploy, then check /health.",
            },
        )
        assert set(skill) == {"id", "version", "created"}
        # The "user" area does not appear in these outputs (the isolation of the channels).

        assert "user_facts" not in {tool.name for tool in await mcp_full.list_tools()}
