"""The transport of the listings (lsb-0013-02, release 3.1.0): MCP and REST.

Arch lsb-0013 §3.3–3.4 + statement 02: for both MCP listings (`memory_list`,
`skills_list`) the default and the hard cap of 20 records, `limit=50` — a soft refusal
with a single service text (not a schema error of the transport); the outputs carry the fields
of the page (`total`/`has_more`/`next_offset`/`next_cursor`) and exactly one
hint "there is more" — `+N more — offset=K` when `has_more`. The former hints
`memory is empty` / `page beyond the memory` are kept verbatim and are not
supplemented with "+N more". The operator's REST (`GET /notes`, `GET /skills`) goes with the cap
50 and the same fields of the page, but without a textual paging hint.
`memory_search` and the composition of the surface (21 tools) do not change.

The surface is the in-process MCP and the TestClient of the app: the external LLMs are unavailable
(the standard degradation, NFR-3), therefore the outputs are deterministic. The full contract
of the page at the service layer — tests/test_listing_service.py (statement 01);
here the transport is checked.
"""

from __future__ import annotations

import uuid

import pytest
from fakes import clear_seeded_skills

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.storage.db import init_db
from app.transport.mcp import TOOL_NAMES, build_mcp

DIM = 64

NOT_FOUND_QUERY = "неттакогословафффф"  # a query without matches (a soft answer)
HINT_BEYOND = "page beyond the memory: offset ≥ total; reduce offset"


@pytest.fixture
def settings_and_services(
    test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Settings, Services]:
    """A fresh DB + a full build of the services (an empty skill registry)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)  # an empty registry: we count the listings exactly
    return settings, build_services(settings)


@pytest.fixture
def mcp_server(settings_and_services: tuple[Settings, Services]):
    """In-process MCP over the same services (one code with REST)."""
    settings, services = settings_and_services
    return build_mcp(settings, services)


def unique(text: str) -> str:
    """A unique text: the verbatim dedup must not collapse the records."""
    return f"{text} [{uuid.uuid4().hex[:8]}]"


def seed_notes(services: Services, count: int) -> None:
    """Active notes through the service — the pages of the listing, not the save path."""
    for i in range(count):
        services.notes.save(unique(f"страница {i}"), title=f"Заметка {i}")


def seed_skills(services: Services, count: int) -> None:
    """Active skills through the service (the antisynonymy degrades — the embedder is off)."""
    for i in range(count):
        services.skills.save(
            name=f"Листинг навык {i}",
            description="How to page a listing",
            steps="1) call the listing; 2) read the page fields",
            text="Call the listing, then pass next_offset to reach the next page.",
        )


class TestMCPNotesListing:
    """`memory_list`: the default/the cap of 20, the fields of the page, the hint "there is more"."""

    @pytest.mark.asyncio
    async def test_default_page_is_capped_with_more_hint(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The default — 20 records (the MCP cap), the rest is visible in the hint."""
        settings, services = settings_and_services
        seed_notes(services, 21)
        got = (
            await mcp_server.call_tool("memory_list", {})
        ).structured_content
        assert len(got["items"]) == settings.list_max_limit_mcp == 20
        assert got["total"] == 21
        assert got["has_more"] is True
        assert got["next_offset"] == settings.list_max_limit_mcp
        assert got["next_cursor"] is None  # a pledge of the keyset (FR-3.2)
        assert got["hint"] == "+1 more — offset=20"

    @pytest.mark.asyncio
    async def test_last_page_has_no_hint(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The last page: the fields of the page are enough, there is no hint."""
        settings, services = settings_and_services
        seed_notes(services, 21)
        got = (
            await mcp_server.call_tool("memory_list", {"offset": 20})
        ).structured_content
        assert len(got["items"]) == 1
        assert got["has_more"] is False
        assert got["next_offset"] is None and got["next_cursor"] is None
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_limit_50_is_soft_refusal_not_schema_error(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """limit=50 — a soft refusal with a single service text (the acceptance requirement)."""
        settings, _ = settings_and_services
        call = await mcp_server.call_tool("memory_list", {"limit": 50})
        assert call.is_error is False  # not a transport error
        got = call.structured_content
        assert got["items"] == [] and got["total"] == 0
        assert got["hint"] == (
            f"limit: expected 1..{settings.list_max_limit_mcp}, got 50"
        )

    @pytest.mark.asyncio
    async def test_titles_detail_carries_page_fields(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The `titles` detail: the same fields of the page, and `chars` — not hers (lsb-0010)."""
        _, services = settings_and_services
        seed_notes(services, 3)
        got = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 2, "detail": "titles"}
            )
        ).structured_content
        assert set(got["items"][0]) == {"id", "title", "namespace"}
        assert got["total"] == 3
        assert got["has_more"] is True and got["next_offset"] == 2
        assert got["next_cursor"] is None
        assert got["hint"] == "+1 more — offset=2"
        assert all("chars" not in item for item in got["items"])

    @pytest.mark.asyncio
    async def test_empty_memory_hint_kept_without_more(
        self, mcp_server
    ) -> None:
        """An empty memory: the former hint verbatim, the fields of the page are zero."""
        got = (
            await mcp_server.call_tool("memory_list", {})
        ).structured_content
        assert got["items"] == [] and got["total"] == 0
        assert got["has_more"] is False and got["next_offset"] is None
        assert got["hint"] == "memory is empty"  # without "+N more"

    @pytest.mark.asyncio
    async def test_page_beyond_hint_kept_without_more(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """offset ≥ total: the former hint verbatim and without "+N more"."""
        _, services = settings_and_services
        seed_notes(services, 3)
        got = (
            await mcp_server.call_tool("memory_list", {"limit": 1, "offset": 10})
        ).structured_content
        assert got["items"] == [] and got["has_more"] is False
        assert got["hint"] == HINT_BEYOND  # verbatim, without "+N more"

    @pytest.mark.asyncio
    async def test_exactly_one_hint_per_page(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The hint "there is more" — one per output, not per record."""
        _, services = settings_and_services
        seed_notes(services, 5)
        got = (
            await mcp_server.call_tool("memory_list", {"limit": 2})
        ).structured_content
        assert got["hint"] == "+3 more — offset=2"
        assert all("hint" not in item for item in got["items"])


class TestMCPSkillsListing:
    """`skills_list(limit, offset)`: it pages exactly like `memory_list`."""

    @pytest.mark.asyncio
    async def test_default_page_is_capped_with_more_hint(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The default/the cap are the same as for the notes; the output is a compact slice."""
        settings, services = settings_and_services
        seed_skills(services, 21)
        got = (
            await mcp_server.call_tool("skills_list", {})
        ).structured_content
        assert len(got["items"]) == settings.list_max_limit_mcp == 20
        assert set(got["items"][0]) == {"id", "name", "description"}
        assert got["total"] == 21 and got["has_more"] is True
        assert got["next_offset"] == settings.list_max_limit_mcp
        assert got["next_cursor"] is None
        assert got["hint"] == "+1 more — offset=20"

    @pytest.mark.asyncio
    async def test_pages_like_memory_list(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The offset pages the skill registry exactly like the listing of the notes."""
        _, services = settings_and_services
        seed_skills(services, 21)
        got = (
            await mcp_server.call_tool("skills_list", {"offset": 20})
        ).structured_content
        assert len(got["items"]) == 1
        assert got["has_more"] is False and got["next_offset"] is None
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_limit_50_is_soft_refusal(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """limit=50 on the skills — the same soft refusal with a single text."""
        settings, _ = settings_and_services
        call = await mcp_server.call_tool("skills_list", {"limit": 50})
        assert call.is_error is False
        got = call.structured_content
        assert got["items"] == [] and got["total"] == 0
        assert got["hint"] == (
            f"limit: expected 1..{settings.list_max_limit_mcp}, got 50"
        )

    @pytest.mark.asyncio
    async def test_schema_has_page_params(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The paging parameters appeared; the schema does not declare the upper bound."""
        settings, _ = settings_and_services
        schemas = {
            tool.name: tool.input_schema for tool in await mcp_server.list_tools()
        }
        props = schemas["skills_list"]["properties"]
        assert set(props) == {"limit", "offset"}
        assert props["limit"]["default"] == settings.default_list_limit == 20
        assert props["limit"]["minimum"] == 1
        assert "maximum" not in props["limit"]  # the cap is checked by the service
        assert props["limit"]["description"] == "Page size (1..20)"
        assert props["offset"]["default"] == 0
        assert props["offset"]["minimum"] == 0
        assert props["offset"]["description"] == "Page offset"


class TestMCPUnchanged:
    """The statement does not touch the search, the registry of the nodes and the composition of the surface."""

    @pytest.mark.asyncio
    async def test_surface_is_still_31_tools(self, mcp_server) -> None:
        """A regression of the surface: 31 tools (+ the history pair/№41 and warnings/№12, + the marks no24-02, + 6 log handles LSBN-F-10: 4 in f10-02, 2 more in f10-03)."""
        names = {tool.name for tool in await mcp_server.list_tools()}
        assert len(names) == 34
        assert names == TOOL_NAMES

    @pytest.mark.asyncio
    async def test_memory_search_has_no_page_fields(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The search has its own semantics: there are no paging fields in the output (FR-5.1)."""
        _, services = settings_and_services
        seed_notes(services, 3)
        got = (
            await mcp_server.call_tool(
                "memory_search", {"query": NOT_FOUND_QUERY}
            )
        ).structured_content
        assert set(got) <= {"results", "hint"}  # the warning is cut off, there are no fields
        assert not ({"has_more", "next_offset", "next_cursor"} & set(got))

    @pytest.mark.asyncio
    async def test_memory_search_schema_unchanged(self, mcp_server) -> None:
        """The inputs of the search: the same parameters and the top_k cap; F-13 (3.4.0)
        adds `budget_chars` — the rest of the contract is not touched."""
        schemas = {
            tool.name: tool.input_schema for tool in await mcp_server.list_tools()
        }
        props = schemas["memory_search"]["properties"]
        assert set(props) == {
            "query", "top_k", "namespace", "namespace_exact", "mode",
            "updated_after", "budget_chars",
        }
        assert props["top_k"]["maximum"] == 20


class TestRESTListing:
    """`GET /notes` and `GET /skills`: the cap of 50 and the same fields of the page."""

    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_notes_page_fields(self, client, token: str) -> None:
        """One page: the same pagination fields as in MCP."""
        for i in range(2):
            client.post(
                "/notes",
                json={"text": unique(f"рест-страница {i}"), "title": f"Рест {i}"},
                headers=self._headers(token),
            )
        body = client.get("/notes", headers=self._headers(token)).json()
        assert body["total"] == 2 and len(body["items"]) == 2
        assert body["has_more"] is False
        assert body["next_offset"] is None and body["next_cursor"] is None

    def test_notes_rest_ceiling_is_50_without_more_hint(
        self, client, token: str
    ) -> None:
        """Up to 50 records per page, the default is 20; there is no "+N more" hint."""
        settings = get_settings()
        notes = client.app.state.services.notes  # type: ignore[attr-defined]
        for i in range(settings.list_max_limit_rest + 1):
            notes.save(unique(f"рест-потолок {i}"), title=f"Потолок {i}")
        default_page = client.get("/notes", headers=self._headers(token)).json()
        assert len(default_page["items"]) == settings.default_list_limit == 20
        assert default_page["has_more"] is True
        assert default_page["next_offset"] == settings.default_list_limit
        assert "hint" not in default_page  # REST — without the textual hints
        full = client.get(
            "/notes",
            params={"limit": settings.list_max_limit_rest},
            headers=self._headers(token),
        ).json()
        assert len(full["items"]) == settings.list_max_limit_rest == 50
        assert full["total"] == settings.list_max_limit_rest + 1
        assert full["has_more"] is True
        assert full["next_offset"] == settings.list_max_limit_rest
        assert full["next_cursor"] is None
        over = client.get(
            "/notes",
            params={"limit": settings.list_max_limit_rest + 1},
            headers=self._headers(token),
        )
        assert over.status_code == 422  # above the cap of the surface — a refusal

    def test_skills_page_fields(self, client, token: str) -> None:
        """The skill registry: the full records + the same fields of the page, without a hint."""
        settings = get_settings()
        skills = client.app.state.services.skills  # type: ignore[attr-defined]
        for i in range(settings.list_max_limit_rest + 1):
            skills.save(
                name=f"Рест навык {i}",
                description="How to page a listing",
                steps="1) call the listing; 2) read the page fields",
                text="Call the listing, then pass next_offset to reach the next page.",
            )
        body = client.get(
            "/skills",
            params={"limit": settings.list_max_limit_rest},
            headers=self._headers(token),
        ).json()
        assert len(body["items"]) == settings.list_max_limit_rest == 50
        assert body["total"] == settings.list_max_limit_rest + 1
        assert body["has_more"] is True
        assert body["next_offset"] == settings.list_max_limit_rest
        assert body["next_cursor"] is None
        assert "hint" not in body  # the paging hint — only in MCP
        item = body["items"][0]  # a full record, not an MCP slice
        assert {
            "id", "name", "description", "steps", "text", "instruction_template"
        } <= set(item)
