"""Tests of the MCP surface of the terms area (lsb-0008-02): 3 tools, compact
outputs, all the hint channels; there is no listing, there is no injection into the instructions.

ARCH lsb-0008 §3.4–3.5, §3.7: the tool descriptions and the hints are a verbatim canon
(we check them against the literals), the outputs are compact (the allowlists; the internal normalized
columns do not leak), `terms_search` returns ALL the senses of a term (`exact:
true`), the inexact branch — the closest by meaning `+term/score` and the hint "not an exact
match", `terms_save` by the key (term + context) updates the record, a new
context creates a sense without erasing the old one, a close context — a soft refusal BEFORE
the write with a hint at the existing context, the limits/the empty context — the verbatim
hints. No injection at initialize (arch §2): the "terms" block does not appear in the
instructions; the text of the instructions is the previous one (the skills announcement existed before too).
The surface — in-process MCP, the embedder is replaced with a deterministic fake.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services import Services, build_services
from app.services.namespaces import NamespaceService
from app.services.terms import (
    HINT_CONTEXT_CLOSE,
    HINT_CONTEXT_LIMIT,
    HINT_CONTEXT_REQUIRED,
    HINT_DEFINITION_LIMIT,
    HINT_NO_EXACT,
    HINT_NOT_FOUND,
    HINT_TERM_LIMIT,
    TermsService,
)
from app.services.user_facts import UserFactsService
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


from fakes import HashEmbedder


# 3.4.1 (LSBN-T-26): the texts with a limit number are assembled by the functions from
# the settings — here the assembly from the values of the test environment (the role of the former
# constants; the number comes from Settings, not a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

DIM = 64

# --- Verbatim literals of the canon arch lsb-0008 §3.7 (edit only in the arch doc) -

CANON_TOOL_DESCRIPTIONS = {
    "terms_search": (
        "Look up a term or an abbreviation in the terms area. Returns ALL "
        "senses of the term together with their contexts: one term means "
        "different things in different contexts — never pick a single sense "
        "silently, choose by the context of the conversation, and if it is "
        "unclear, ask the user instead of guessing. Without an exact term "
        "the closest senses by meaning are returned. There is no listing — "
        "search is the only way to a definition."
    ),
    "terms_save": (
        "Save a term with a MANDATORY context (always filled in — even when "
        "the term has a single sense). The key is (term + context): the same "
        "key updates the record; the same term with a new context creates a "
        "NEW sense and never overwrites the old one. Reuse one of the "
        "contexts already used in this memory (the response lists them) "
        "instead of inventing a near-duplicate wording — a too-close context "
        "is refused with a hint pointing to the existing context."
    ),
    "terms_get": (
        "Read one term record by id: term, context, definition."
    ),
}

# The field descriptions of the parameters (EN): the canon §3.7 defines the texts of the tools and
# the hints; the field descriptions are assembled from the same canonical wording of §3.1
# (the limits 100/40/350, «always filled in — even when the term has a single
# sense») — as in the pools of the skills and "user" areas.
CANON_FIELD_DESCRIPTIONS = {
    "terms_search": {
        "query": "Term or abbreviation to look up; all senses are returned",
        "top_k": "Number of results",
    },
    "terms_save": {
        "term": "Term: ≤100 characters",
        "context": (
            "Context: ≤40 characters; always required — even for a single sense"
        ),
        "definition": "Definition: ≤350 characters",
    },
    "terms_get": {"id": "Term record id"},
}

# The hints of the canon §3.7 soft refusals (verbatim).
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
CANON_HINT_CONTEXT_LIMIT = "not saved: context limit is 40 characters — shorten it"
CANON_HINT_DEFINITION_LIMIT = (
    "not saved: definition limit is 350 characters — shorten it"
)
CANON_HINT_CONTEXT_REQUIRED = (
    "not saved: context is required — specify the context in which the term "
    "is used (≤40 characters)"
)

# 8 handles of notes/nodes, 5 skills and 5 "user" (lsb-0006/lsb-0007-03/lsb-0009-02):
# in this pool their names and outputs do not change.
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
USER_TOOL_NAMES = frozenset(
    {"user_search", "user_save", "user_update", "user_delete", "user_get"}
)
# №41 (3.2.0): a pair of common tools for reading the history (§13.14).
HISTORY_TOOL_NAMES = frozenset({"history_list", "history_get"})
# №12 (no12-02): a single point of reading the warnings — the core of the surface.
WARNINGS_TOOL_NAMES = frozenset({"warnings_list"})
# LSBN-F-37: the tuning handles — the core (they do not depend on the flags of the area).
TUNING_TOOL_NAMES = frozenset({"tuning_list", "tuning_get"})

TERM = "ГЗ"
CONTEXT_A = "студенты МГУ"
CONTEXT_B = "бухгалтерия"


def _services(settings, embedding) -> Services:
    """In-process MCP services: the terms area + the DI embedder (the rest — None)."""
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
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def mcp_terms(settings) -> object:
    """In-process MCP of the terms area with a deterministic embedder."""
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


@pytest.fixture
def mcp_full(settings) -> object:
    """In-process MCP on the full assembly: a regression of the outputs of notes/skills/user."""
    return build_mcp(settings, build_services(settings))


def _active_count(settings) -> int:
    """The number of the active records of the area (there is nothing to check on a refused write)."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM terms WHERE deleted_at IS NULL"
        ).fetchone()
    return int(row["n"])


async def _schemas(mcp) -> dict[str, dict]:
    """The argument schemas of all the tools of the surface (in-process MCP)."""
    return {tool.name: tool.input_schema for tool in await mcp.list_tools()}


async def _call(mcp, name: str, arguments: dict) -> dict:
    """Call a tool and return the structured (compact) output."""
    result = await mcp.call_tool(name, arguments)
    return result.structured_content


async def _save(mcp, term=TERM, context=CONTEXT_A, definition="госэкзамен") -> dict:
    return await _call(
        mcp, "terms_save", {"term": term, "context": context, "definition": definition}
    )


class TestToolRegistry:
    """The registration of the 3 handles of the terms area: the descriptions and the field descriptions — the canon."""

    @pytest.mark.asyncio
    async def test_three_terms_tools_added_without_touching_others(
        self, mcp_terms
    ) -> None:
        names = {tool.name for tool in await mcp_terms.list_tools()}
        assert set(CANON_TOOL_DESCRIPTIONS) <= names
        assert names - set(CANON_TOOL_DESCRIPTIONS) == (
            MEMORY_TOOL_NAMES | SKILL_TOOL_NAMES | USER_TOOL_NAMES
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
        assert len(names) == 27  # there is no terms listing: only search/save/get

    @pytest.mark.asyncio
    async def test_tool_descriptions_are_canon_verbatim(self, mcp_terms) -> None:
        tools = {tool.name: tool for tool in await mcp_terms.list_tools()}
        for name, canon in CANON_TOOL_DESCRIPTIONS.items():
            assert TOOL_DESCRIPTIONS[name] == canon
            assert tools[name].description == canon

    @pytest.mark.asyncio
    async def test_field_descriptions_are_canon_verbatim(self, mcp_terms) -> None:
        schemas = await _schemas(mcp_terms)
        for tool_name, expected in CANON_FIELD_DESCRIPTIONS.items():
            props = schemas[tool_name]["properties"]
            assert set(props) == set(expected), tool_name
            for param, description in expected.items():
                assert props[param]["description"] == description, (tool_name, param)

    @pytest.mark.asyncio
    async def test_required_params_bounds_and_no_schema_limits(
        self, mcp_terms
    ) -> None:
        """The contract of the form: the required fields, the top_k bounds — as in the search.

        The term/context/definition limits are validated by the SERVICE (not by the schema) —
        otherwise there would be no verbatim hint of the canon §3.7.
        """
        schemas = await _schemas(mcp_terms)
        assert schemas["terms_save"]["required"] == ["term", "context", "definition"]
        assert schemas["terms_search"]["required"] == ["query"]
        assert schemas["terms_get"]["required"] == ["id"]
        assert set(schemas["terms_search"]["properties"]) == {"query", "top_k"}
        top_k = schemas["terms_search"]["properties"]["top_k"]
        assert top_k["default"] == get_settings().default_top_k
        assert top_k["minimum"] == 1 and top_k["maximum"] == 20
        for param in ("term", "context", "definition"):
            assert "maxLength" not in schemas["terms_save"]["properties"][param]

    def test_hint_constants_are_canon_verbatim(self) -> None:
        assert HINT_NO_EXACT == CANON_HINT_NO_EXACT
        assert HINT_NOT_FOUND == CANON_HINT_NOT_FOUND
        assert HINT_TERM_LIMIT == CANON_HINT_TERM_LIMIT
        assert HINT_CONTEXT_LIMIT == CANON_HINT_CONTEXT_LIMIT
        assert HINT_DEFINITION_LIMIT == CANON_HINT_DEFINITION_LIMIT
        assert HINT_CONTEXT_REQUIRED == CANON_HINT_CONTEXT_REQUIRED
        filled = {"given": "g", "existing": "e", "id": 1}
        assert HINT_CONTEXT_CLOSE.format(**filled) == (
            CANON_HINT_CONTEXT_CLOSE.format(**filled)
        )

    def test_instructions_have_no_terms_block_and_unchanged(self, settings) -> None:
        """There is no injection (arch §2): the "terms" block is absent and the text is unchanged.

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
        for needle in ("terms_search", "terms_save", "terms_get", "terms area"):
            assert needle not in text
        assert build_mcp(settings, services).instructions == text


class TestSearch:
    """The search: all the senses (exact), the closest ones (not exact), the hints of §3.7."""

    @pytest.mark.asyncio
    async def test_exact_search_returns_all_senses_without_internal_fields(
        self, mcp_terms
    ) -> None:
        first = await _save(mcp_terms)
        second = await _save(mcp_terms, context=CONTEXT_B, definition="годовой отчёт")
        found = await _call(mcp_terms, "terms_search", {"query": TERM})
        assert found == {
            "senses": [
                {"id": first["id"], "context": CONTEXT_A, "definition": "госэкзамен"},
                {
                    "id": second["id"],
                    "context": CONTEXT_B,
                    "definition": "годовой отчёт",
                },
            ],
            "exact": True,
        }
        for sense in found["senses"]:
            # The internal normalized columns and term/score in the exact branch
            # are not output: the sense is recognized by the term.
            assert set(sense) == {"id", "context", "definition"}

    @pytest.mark.asyncio
    async def test_near_search_returns_closest_with_term_score_and_hint(
        self, mcp_terms
    ) -> None:
        saved = await _save(mcp_terms)
        found = await _call(mcp_terms, "terms_search", {"query": "госэкзамен"})
        assert found["exact"] is False
        assert found["hint"] == CANON_HINT_NO_EXACT
        assert "warning" not in found  # the degradation stays in REST/the log
        sense = found["senses"][0]
        assert sense["id"] == saved["id"]
        assert sense["term"] == TERM
        assert sense["context"] == CONTEXT_A
        assert sense["definition"] == "госэкзамен"
        assert sense["score"] > 0  # the RRF merge of the area
        assert set(sense) == {"id", "term", "context", "definition", "score"}

    @pytest.mark.asyncio
    async def test_no_match_soft_answer_with_not_found_hint(self, mcp_terms) -> None:
        assert await _call(
            mcp_terms, "terms_search", {"query": "quantum gardening"}
        ) == {"senses": [], "exact": False, "hint": CANON_HINT_NOT_FOUND}


class TestSave:
    """The write by the key (term + context): creating a sense, editing, the refusals of §3.5."""

    @pytest.mark.asyncio
    async def test_new_context_creates_sense_and_lists_senses_and_contexts(
        self, mcp_terms, settings
    ) -> None:
        first = await _save(mcp_terms)
        assert first == {
            "created": True,
            "id": first["id"],
            "senses": [{"id": first["id"], "context": CONTEXT_A}],
            "contexts": [CONTEXT_A],
        }
        second = await _save(mcp_terms, context=CONTEXT_B, definition="годовой отчёт")
        assert second["created"] is True
        assert second["id"] != first["id"]  # a new sense, not an overwrite
        assert second["senses"] == [
            {"id": first["id"], "context": CONTEXT_A},
            {"id": second["id"], "context": CONTEXT_B},
        ]
        assert set(second["contexts"]) == {CONTEXT_A, CONTEXT_B}
        assert all(isinstance(item, str) for item in second["contexts"])
        assert _active_count(settings) == 2

    @pytest.mark.asyncio
    async def test_same_key_updates_record_without_new_sense(
        self, mcp_terms, settings
    ) -> None:
        first = await _save(mcp_terms)
        again = await _save(mcp_terms, definition="государственный экзамен")
        assert again == {
            "updated": True,
            "id": first["id"],
            "senses": [{"id": first["id"], "context": CONTEXT_A}],
            "contexts": [CONTEXT_A],
        }
        assert _active_count(settings) == 1  # there is no duplicate of the key
        assert await _call(mcp_terms, "terms_get", {"id": first["id"]}) == {
            "id": first["id"],
            "term": TERM,
            "context": CONTEXT_A,
            "definition": "государственный экзамен",
        }

    @pytest.mark.asyncio
    async def test_close_context_soft_refusal_with_existing_context_hint(
        self, mcp_terms, settings
    ) -> None:
        first = await _save(mcp_terms)
        # The trigram similarity with CONTEXT_A = 1.0 (>= the threshold 0.75), the keys differ.
        given = "студенты МГУ в вузе"
        result = await _save(mcp_terms, context=given)
        assert result == {
            "created": False,
            "hint": CANON_HINT_CONTEXT_CLOSE.format(
                given=given, existing=CONTEXT_A, id=first["id"]
            ),
        }
        assert _active_count(settings) == 1  # no record: the hint comes BEFORE the write

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "hint"),
        [
            (
                {"term": "x" * 101, "context": "c", "definition": "d"},
                CANON_HINT_TERM_LIMIT,
            ),
            (
                {"term": "t", "context": "c" * 41, "definition": "d"},
                CANON_HINT_CONTEXT_LIMIT,
            ),
            (
                {"term": "t", "context": "c", "definition": "d" * 351},
                CANON_HINT_DEFINITION_LIMIT,
            ),
            (
                {"term": "t", "context": "", "definition": "d"},
                CANON_HINT_CONTEXT_REQUIRED,
            ),
            (
                {"term": "t", "context": "   ", "definition": "d"},
                CANON_HINT_CONTEXT_REQUIRED,
            ),
        ],
    )
    async def test_limits_and_empty_context_soft_refusals(
        self, mcp_terms, settings, payload: dict, hint: str
    ) -> None:
        assert await _call(mcp_terms, "terms_save", payload) == {
            "created": False,
            "hint": hint,
        }
        assert _active_count(settings) == 0


class TestGet:
    """Reading a record by id; not found — a soft answer with the hint of the canon §3.7."""

    @pytest.mark.asyncio
    async def test_get_found_returns_record_and_missing_gives_hint(
        self, mcp_terms
    ) -> None:
        saved = await _save(mcp_terms)
        assert await _call(mcp_terms, "terms_get", {"id": saved["id"]}) == {
            "id": saved["id"],
            "term": TERM,
            "context": CONTEXT_A,
            "definition": "госэкзамен",
        }
        assert await _call(mcp_terms, "terms_get", {"id": 999}) == {
            "hint": CANON_HINT_NOT_FOUND
        }


class TestOtherOutputsRegression:
    """The outputs of notes, skills and the "user" area did not change with this pool."""

    @pytest.mark.asyncio
    async def test_notes_skills_user_outputs_unchanged_and_areas_isolated(
        self, mcp_full
    ) -> None:
        note = await _call(
            mcp_full,
            "memory_save",
            {"text": "Regression note for the terms-area pool.", "title": "Regression note"},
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
        fact = await _call(
            mcp_full, "user_save", {"name": "Answer style", "body": "prefers brevity"}
        )
        assert set(fact) == {"id", "stored", "hint"}
        # The isolation in both directions: the term is not visible in the notes, the note — in terms.
        await _save(mcp_full)
        assert (await _call(mcp_full, "memory_search", {"query": TERM}))[
            "results"
        ] == []
        assert await _call(mcp_full, "terms_search", {"query": "regression"}) == {
            "senses": [],
            "exact": False,
            "hint": CANON_HINT_NOT_FOUND,
        }
