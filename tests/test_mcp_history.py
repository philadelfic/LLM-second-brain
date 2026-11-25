"""Reading the history from MCP (№41, statement no41-04, §7.1/§13.14).

The history is served to the agent by EXACTLY TWO common tools —
`history_list` (a list of the versions without the bodies, FR-5.1) and `history_get` (the content of
one version, FR-5.2); there are no per-area history handles (the surface 21 → 23,
the budget F-11). The history is not mixed into the regular outputs
(`memory_get`/`skills_get`/`terms_get`/`user_get`, FR-5.5), the `session` of a version is
not exposed in MCP (§13.4), the model rollback is not given (§13.6). An unknown
entity/version — a soft `{…, hint}`, without an exception.

Addition to the statement: with `HISTORY_ENABLED=false` (§8) the versions are not written and
both tools return empty with the hint "history is off".
"""

from __future__ import annotations

import uuid

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services import Services
from app.services.history import HINT_HISTORY_OFF
from app.services.logs import LogsService
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.skills import SkillsService
from app.services.terms import TermsService
from app.services.user_facts import UserFactsService
from app.storage.db import init_db, session
from app.transport.mcp import TOOL_NAMES, build_mcp, tool_descriptions


# 3.4.1 (LSBN-T-26): the texts with the char limit are collected by the functions from
# the settings — here the collection from the values of the test environment (the role of
# the former constants; the number comes from Settings, not from a literal).
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

DIM = 64

SKILL_FORM = {
    "name": "Deploy the service",
    "description": "How to deploy this service",
    "steps": "1) build; 2) ship; 3) verify",
    "text": "Run make deploy, then check /health.",
}


def unique(text: str) -> str:
    """A unique text: the verbatim dedup must not block the write."""
    return f"{text} [{uuid.uuid4().hex[:8]}]"


def _services(settings, embedding) -> Services:
    """In-process MCP with a deterministic embedder (without external LLMs)."""
    return Services(
        notes=NoteService(settings, embedding),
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
        skills=SkillsService(settings, embedding),
    )


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The test DB: the skill registry is empty (the skill-creator seed is removed)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


@pytest.fixture
def mcp_history(settings):
    """In-process MCP with the history layer enabled (the default)."""
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


@pytest.fixture
def mcp_history_off(monkeypatch: pytest.MonkeyPatch):
    """In-process MCP with `HISTORY_ENABLED=false` (§8)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("HISTORY_ENABLED", "false")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


async def _call(mcp, name: str, arguments: dict) -> dict:
    """Call the tool and return the structured (compact) output."""
    return (await mcp.call_tool(name, arguments)).structured_content


async def _save_note(mcp, text: str, title: str = "History note") -> int:
    body = await _call(mcp, "memory_save", {"text": text, "title": title})
    assert body["stored"] is True, body
    return int(body["id"])


class TestHistoryTools:
    @pytest.mark.asyncio
    async def test_history_pair_registered(self, mcp_history) -> None:
        """A pair of common history tools; the surface 21 → 23 (FR-5.3)."""
        names = {tool.name for tool in await mcp_history.list_tools()}
        assert {"history_list", "history_get"} <= names
        # The logs (f10-02/03) are not collected in this DI build (`services.logs is None`):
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
        assert TOOL_DESCRIPTIONS["history_list"]
        assert TOOL_DESCRIPTIONS["history_get"]

    @pytest.mark.asyncio
    async def test_history_list_tool(self, mcp_history) -> None:
        """`history_list` is compact (no bodies); `has_more`/`total` are correct."""
        note_id = await _save_note(mcp_history, unique("first text"))
        await _call(
            mcp_history, "memory_update", {"id": note_id, "text": unique("second text")}
        )
        body = await _call(mcp_history, "history_list", {"entity": "note", "id": note_id})
        assert body["entity"] == "note" and body["id"] == note_id
        assert body["total"] == 2 and body["has_more"] is False
        assert [item["version"] for item in body["versions"]] == [2, 1]
        for item in body["versions"]:
            assert set(item) == {"version", "created_at", "event", "source", "changed"}
            # An in-process call does not go through the source HTTP middleware (§13.4):
            # the version carries the source of a live server edit (`mcp`) or the default.
            assert item["source"] in {"mcp", "unknown"}
            assert "text" not in item and "session" not in item  # no bodies and no session
        assert body["versions"][0]["changed"] == ["text"]
        assert body["versions"][1]["event"] == "baseline"
        page = await _call(
            mcp_history,
            "history_list",
            {"entity": "note", "id": note_id, "limit": 1},
        )
        assert len(page["versions"]) == 1 and page["has_more"] is True
        unknown = await _call(mcp_history, "history_list", {"entity": "nope", "id": 1})
        assert unknown["versions"] == [] and "hint" in unknown

    @pytest.mark.asyncio
    async def test_history_get_tool_content(self, mcp_history) -> None:
        """`history_get` returns the fields of the version; no entity/version — a soft hint."""
        first = unique("first text")
        note_id = await _save_note(mcp_history, first)
        await _call(
            mcp_history, "memory_update", {"id": note_id, "text": unique("second text")}
        )
        body = await _call(
            mcp_history, "history_get", {"entity": "note", "id": note_id, "version": 1}
        )
        assert body["version"] == 1 and body["event"] == "baseline"
        assert body["text"] == first
        assert body["title"] == "History note"
        assert body["namespace"] == "default"
        assert body["changed"] == []
        missing = await _call(
            mcp_history, "history_get", {"entity": "note", "id": note_id, "version": 99}
        )
        assert "fields" not in missing and "hint" in missing
        unknown = await _call(
            mcp_history, "history_get", {"entity": "nope", "id": 1, "version": 1}
        )
        assert "hint" in unknown and "fields" not in unknown

    @pytest.mark.asyncio
    async def test_history_not_in_normal_reads(self, mcp_history) -> None:
        """The regular outputs do not carry the history (FR-5.5/FR-9.2)."""
        note_id = await _save_note(mcp_history, unique("read text"))
        skill_id = (await _call(mcp_history, "skills_save", SKILL_FORM))["id"]
        term_id = (
            await _call(
                mcp_history,
                "terms_save",
                {"term": "LSB", "context": "проект", "definition": "Память."},
            )
        )["id"]
        fact_id = (
            await _call(
                mcp_history,
                "user_save",
                {"name": "Moscow timezone", "body": "Oleg is in Moscow."},
            )
        )["id"]
        reads = [
            await _call(mcp_history, "memory_get", {"id": note_id}),
            await _call(mcp_history, "skills_get", {"id": skill_id}),
            await _call(mcp_history, "terms_get", {"id": term_id}),
            await _call(mcp_history, "user_get", {"id": fact_id}),
        ]
        for out in reads:
            for forbidden in ("versions", "history", "changed", "event", "restore_from"):
                assert forbidden not in out


class TestHistoryGate:
    @pytest.mark.asyncio
    async def test_history_off_writes_nothing(self, mcp_history_off) -> None:
        """With the gate off the MCP edit creates no versions (§8)."""
        note_id = await _save_note(mcp_history_off, unique("gate text"))
        await _call(
            mcp_history_off,
            "memory_update",
            {"id": note_id, "text": unique("gate text 2")},
        )
        with session(get_settings()) as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM record_versions WHERE entity = 'note' "
                "AND entity_id = ?",
                (note_id,),
            ).fetchone()[0]
        assert count == 0

    @pytest.mark.asyncio
    async def test_history_off_reads_empty_with_hint(self, mcp_history_off) -> None:
        """With the gate off both tools return empty + a hint (§8)."""
        note_id = await _save_note(mcp_history_off, unique("gate text"))
        listing = await _call(
            mcp_history_off, "history_list", {"entity": "note", "id": note_id}
        )
        assert listing["versions"] == [] and listing["total"] == 0
        assert listing["hint"] == HINT_HISTORY_OFF
        single = await _call(
            mcp_history_off,
            "history_get",
            {"entity": "note", "id": note_id, "version": 1},
        )
        assert "fields" not in single and single["hint"] == HINT_HISTORY_OFF


def _mcp_with_areas(monkeypatch: pytest.MonkeyPatch, **flags: str):
    """In-process MCP with the given area flags (env → settings)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


@pytest.mark.asyncio
async def test_history_tool_entity_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    """№40 (§7.1/§13.10): an entity of a disabled area — "unknown".

    The allowed `entity` dict is derived from the flags: `note` — always,
    `skill`/`term`/`user_fact` — by the flag of their area. A request for an entity
    of a disabled area is indistinguishable from a typo: a soft `{…, hint}`, and the hint
    does NOT reveal the disabled area. The core `memory_*` gates are not subject to it.
    """
    mcp = _mcp_with_areas(monkeypatch, AREA_TERMS_ENABLED="false")
    # A core entity works under any flags.
    note_id = await _save_note(mcp, unique("gated note"))
    listing = await _call(mcp, "history_list", {"entity": "note", "id": note_id})
    assert listing["total"] == 1 and "hint" not in listing

    # An entity of a disabled area — like an unknown one: a hint without a disclosure.
    for name, args in (
        ("history_list", {"entity": "term", "id": 1}),
        ("history_get", {"entity": "term", "id": 1, "version": 1}),
    ):
        out = await _call(mcp, name, args)
        assert "hint" in out, out
        assert out.get("versions", []) == [] and "fields" not in out
        assert "term" not in out["hint"]

    # The enabled areas are not affected: their entities are "known" (an empty output without
    # a hint about an unknown entity; there is no record for id=1).
    for entity in ("skill", "user_fact"):
        out = await _call(mcp, "history_list", {"entity": entity, "id": 1})
        assert out["versions"] == [] and "hint" not in out, out

    # The `entity` schema is also collected from the flags — the disabled area is not in it.
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    props = tools["history_list"].input_schema["properties"]
    description = props["entity"]["description"]
    assert "note" in description and "skill" in description
    assert "term" not in description


@pytest.mark.asyncio
async def test_history_entity_assistant_log_gated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LSBN-F-10 (f10-04, §10/§13.10): `assistant_log` — under the flag of the logs area.

    The enabled area returns the history of a log entry with the common pair
    (`history_list`/`history_get`); the disabled one — the entity for the agent
    is indistinguishable from a typo: a soft `{…, hint}` without a disclosure of the area.
    """
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    saved = LogsService(settings, embedding=HashEmbedder(DIM)).save(
        "Перенёс слот эмбеддингов", "замер показал вдвое быстрее"
    )
    log_id = int(saved["id"])

    mcp = build_mcp(settings, _services(settings, HashEmbedder(DIM)))
    listing = await _call(
        mcp, "history_list", {"entity": "assistant_log", "id": log_id}
    )
    assert listing["total"] == 1 and "hint" not in listing, listing
    assert [item["version"] for item in listing["versions"]] == [1]

    off = _mcp_with_areas(monkeypatch, AREA_LOGS_ENABLED="false")
    gated = await _call(
        off, "history_list", {"entity": "assistant_log", "id": log_id}
    )
    assert gated["versions"] == [] and "hint" in gated, gated
    assert "assistant_log" not in gated["hint"]
    single = await _call(
        off, "history_get", {"entity": "assistant_log", "id": log_id, "version": 1}
    )
    assert "fields" not in single and "hint" in single, single
