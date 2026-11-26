"""The tests of the MCP surface of the «Assistant logs» area (LSBN-F-10, f10-02/f10-03).

Arch assistant-logs §7.1: the six handles `logs_save`/`logs_get`/`logs_update`/
`logs_delete` + `logs_search`/`logs_list` appear ONLY with
`AREA_LOGS_ENABLED=true` (a disabled area gives the agent not a single handle),
the outputs are compact (the white lists, the body of a record is given in full only by `logs_get`,
the `action` in the search/listing is cut to `logs_search_excerpt_chars`), the `hint`
comes only with a soft refusal. The short EN section of the area appears in
the instructions together with the flag (f10-04, §10), and the logs do not get into the node map (§13.13).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.config import Settings, get_settings
from app.services import Services
from app.services.areas import HINT_SHORT_QUERY
from app.services.logs import (
    HINT_ACTION_REQUIRED,
    HINT_DATE_ABSOLUTE,
    HINT_NOT_FOUND,
    HINT_UPDATE_EMPTY,
    LogsService,
)
from app.services.namespaces import NamespaceService
from app.services.worker import BackgroundWorker
from app.transport.mcp import (
    tool_descriptions,
    TOOL_NAMES,
    _NOTE_LIFETIME_SECTION,
    _namespace_map,
    build_instructions,
    build_mcp,
)


from app.storage.db import init_db
from fakes import HashEmbedder


# 3.4.1 (LSBN-T-26): the texts with the limit number are composed by the functions from
# the settings — here the composition from the values of the test environment (the role of the previous
# constants; the number comes from Settings, not a literal).
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

DIM = 8

LOGS_TOOL_NAMES = frozenset(
    {
        "logs_save",
        "logs_get",
        "logs_update",
        "logs_delete",
        "logs_search",
        "logs_list",
        "logs_export",
    }
)

ACTION = "записал замер эмбеддингов"
REASON = "нужно было решить про слот"


def _services(settings: Settings, embedding) -> Services:
    """The in-process MCP services: only the logs area (a DI embedder, the rest is None)."""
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
        user_facts=None,
        terms=None,
        links=None,
        logs=LogsService(settings, embedding=embedding),
    )


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def mcp_logs(settings: Settings):
    """The in-process MCP with the logs area (a deterministic embedder)."""
    return build_mcp(settings, _services(settings, HashEmbedder(DIM)))


def _tool_names(mcp) -> set[str]:
    async def _list() -> set[str]:
        return {tool.name for tool in await mcp.list_tools()}

    return asyncio.run(_list())


async def _call(mcp, name: str, arguments: dict) -> dict[str, Any]:
    """Call a tool and return the structured (compact) output."""
    result = await mcp.call_tool(name, arguments)
    return result.structured_content


async def _save(mcp, **extra) -> dict:
    arguments = {"action": ACTION, "reason": REASON, **extra}
    return await _call(mcp, "logs_save", arguments)


class TestToolRegistry:
    def test_logs_tools_registered(self, settings: Settings, mcp_logs) -> None:
        """With the flag enabled the area handles of §7.1 are in the registry (seven with LSBN-F-26)."""
        names = _tool_names(mcp_logs)
        assert LOGS_TOOL_NAMES <= names
        assert set(TOOL_NAMES) == names
        for name in LOGS_TOOL_NAMES:
            assert TOOL_DESCRIPTIONS[name]

    def test_logs_write_tools_absent_when_disabled(
        self,
        settings: Settings,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`AREA_LOGS_ENABLED=false` removes all the handles of the area from the registry."""
        monkeypatch.setenv("AREA_LOGS_ENABLED", "false")
        get_settings.cache_clear()
        disabled = get_settings()
        names = _tool_names(
            build_mcp(disabled, _services(disabled, HashEmbedder(DIM)))
        )
        assert not (LOGS_TOOL_NAMES & names)
        # The core of the surface is not subject to the area gate; the other areas are in place.
        assert {"memory_search", "memory_get", "history_list"} <= names
        assert "skills_save" in names

    def test_logs_section_present_when_enabled(self, settings: Settings) -> None:
        """`build_instructions` carries the short EN section of the area (f10-04, §10)."""
        text = build_instructions(_services(settings, HashEmbedder(DIM)))
        assert "Assistant logs are a separate area" in text
        assert "logs_save" in text and "logs_search" in text and "logs_get" in text
        # The section — depersonalized and without the registry of the records: neither the names nor the «operator»,
        # nor a list of the concrete logs.
        assert "operator" not in text.lower()
        assert "assistant-logs" not in text

    def test_logs_section_absent_when_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`AREA_LOGS_ENABLED=false` — there is no section of the area in the instructions."""
        monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
        monkeypatch.setenv("AREA_LOGS_ENABLED", "false")
        get_settings.cache_clear()
        off = get_settings()
        init_db(off)
        text = build_instructions(_services(off, HashEmbedder(DIM)))
        assert "Assistant logs" not in text
        assert "logs_save" not in text
        # no46-02: the line about the lifetime does not depend on the logs area — it stays.
        assert _NOTE_LIFETIME_SECTION in text

    def test_logs_not_in_namespace_map(self, settings: Settings) -> None:
        """The node map — about the note namespaces: the logs do not get into it (§13.13)."""
        NamespaceService(settings).create("work", "Рабочие заметки. Подпроекты — в листьях.")
        text = _namespace_map(_services(settings, HashEmbedder(DIM)))
        assert "- work: Рабочие заметки. Подпроекты — в листьях." in text
        assert "logs" not in text


class TestCompactAnswers:
    @pytest.mark.asyncio
    async def test_logs_save_compact(self, settings: Settings, mcp_logs) -> None:
        """`logs_save`: exactly {id, created, version}; a refusal — {created, hint}."""
        saved = await _save(mcp_logs)
        assert set(saved) == {"id", "created", "version"}
        assert saved["created"] is True and saved["version"] == 1
        assert "hint" not in saved
        # The service validates the limits: a violation → a soft refusal with a hint §7.3.
        refused = await _call(
            mcp_logs, "logs_save", {"action": " ", "reason": REASON}
        )
        assert refused == {"created": False, "hint": HINT_ACTION_REQUIRED}

    @pytest.mark.asyncio
    async def test_logs_get_compact_and_hint(
        self, settings: Settings, mcp_logs
    ) -> None:
        """`logs_get`: the white list of the record fields; no/deleted → id + hint."""
        saved = await _save(
            mcp_logs, entity="note", entity_id=41, entity_version=3
        )
        record = await _call(mcp_logs, "logs_get", {"id": saved["id"]})
        assert set(record) == {
            "id",
            "action",
            "reason",
            "entity",
            "entity_id",
            "entity_version",
            "entity_ref",
            "outcome",
            "verified",
            "source",
            "session",
            "created_at",
            "updated_at",
            # f10-04 (§11): the state of the link object (there is no note id=41).
            "entity_state",
        }
        assert record["action"] == ACTION and record["reason"] == REASON
        assert record["entity_id"] == 41 and record["entity_version"] == 3
        assert "hint" not in record
        missing = await _call(mcp_logs, "logs_get", {"id": 404})
        assert missing == {"id": 404, "hint": HINT_NOT_FOUND}

    @pytest.mark.asyncio
    async def test_logs_update_and_delete_compact(
        self, settings: Settings, mcp_logs
    ) -> None:
        """`logs_update`/`logs_delete`: the compact outputs and the soft refusals."""
        saved = await _save(mcp_logs)
        updated = await _call(
            mcp_logs, "logs_update", {"id": saved["id"], "outcome": "готово"}
        )
        assert updated == {"id": saved["id"], "updated": True}
        # «Nothing is passed» — a soft refusal, not an exception.
        empty = await _call(mcp_logs, "logs_update", {"id": saved["id"]})
        assert empty == {
            "id": saved["id"],
            "updated": False,
            "hint": HINT_UPDATE_EMPTY,
        }
        deleted = await _call(mcp_logs, "logs_delete", {"id": saved["id"]})
        assert deleted == {"id": saved["id"], "deleted": True}
        again = await _call(mcp_logs, "logs_delete", {"id": saved["id"]})
        assert again == {
            "id": saved["id"],
            "deleted": False,
            "hint": HINT_NOT_FOUND,
        }
        gone = await _call(mcp_logs, "logs_get", {"id": saved["id"]})
        assert gone["hint"] == HINT_NOT_FOUND

    @pytest.mark.asyncio
    async def test_logs_search_compact(self, settings: Settings, mcp_logs) -> None:
        """`logs_search`: the white list of a hit, the `action` slice, the hint only with a refusal."""
        long_action = "обрезать " + "х" * 400
        saved = await _save(mcp_logs, action=long_action, entity="note", entity_id=5)
        BackgroundWorker(settings, HashEmbedder(DIM)).process_pending_areas()

        found = await _call(mcp_logs, "logs_search", {"query": "обрезать"})
        assert set(found) == {"results"}, found  # no warning/hint — not a refusal
        hit = found["results"][0]
        assert set(hit) == {
            "id",
            "action",
            "created_at",
            "entity",
            "entity_id",
            "entity_state",
            "score",
        }
        assert hit["id"] == saved["id"]
        assert hit["action"] == long_action[: settings.logs_search_excerpt_chars]
        assert len(hit["action"]) == settings.logs_search_excerpt_chars

        # An empty query and a query outside the top_k limit — the soft refusals, not the exceptions.
        empty = await _call(mcp_logs, "logs_search", {"query": "   "})
        assert empty == {"results": [], "hint": HINT_SHORT_QUERY}
        # The slice by a relative date — a soft refusal (only the absolute days, §13.12).
        relative = await _call(
            mcp_logs, "logs_search", {"query": "обрезать", "date_from": "вчера"}
        )
        assert relative == {"results": [], "hint": HINT_DATE_ABSOLUTE}

    @pytest.mark.asyncio
    async def test_logs_list_compact(self, settings: Settings, mcp_logs) -> None:
        """`logs_list`: a page without `next_cursor`, the `action` slice, the slices work."""
        long_action = "обрезать " + "х" * 400
        first = await _save(mcp_logs, action=long_action, entity="note", entity_id=5)
        second = await _save(mcp_logs)

        page = await _call(mcp_logs, "logs_list", {})
        assert set(page) == {"items", "total", "has_more", "next_offset"}
        assert [item["id"] for item in page["items"]] == [second["id"], first["id"]]
        assert page["total"] == 2 and page["has_more"] is False
        assert page["next_offset"] is None
        # A reverse query «why did the object change» — a slice by the object and its id.
        sliced = await _call(
            mcp_logs, "logs_list", {"entity": "note", "entity_id": 5}
        )
        assert [item["id"] for item in sliced["items"]] == [first["id"]]
        assert sliced["total"] == 1
        item = sliced["items"][0]
        assert set(item) == {
            "id",
            "action",
            "created_at",
            "entity",
            "entity_id",
            "entity_state",
        }
        assert item["action"] == long_action[: settings.logs_search_excerpt_chars]
        # The MCP ceiling — its own, smaller than the operator's (list_max_limit_rest).
        over = await _call(
            mcp_logs, "logs_list", {"limit": settings.list_max_limit_mcp + 1}
        )
        assert over == {
            "items": [],
            "hint": f"limit: expected 1..{settings.list_max_limit_mcp}, "
            f"got {settings.list_max_limit_mcp + 1}",
        }
