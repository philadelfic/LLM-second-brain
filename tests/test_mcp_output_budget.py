"""LSBN-F-13: the output budget and the two-level reading (release 3.4.0).

The default of 3.4.0 (the decision of 21.10.2026) — the reduction of the output BY DEFAULT,
and not an option: the agent first sees the headers/the map, the full text is read point-wise
by id. The transport assembly is checked (`build_mcp` + `call_tool`,
one code with REST):

* `memory_search` (semantic): the headers are exactly `{id, title, namespace, chars,
  score}`, the score = `rrf_score` with 4 digits; there are no summaries and no dates in the output;
* a small `budget_chars` — an element that does not fit degrades to the header
  `{id, title, namespace}` + `"truncated": true`, the truncation hint is one
  per answer and names the id ("read point-wise by id"); an empty result —
  the hint of the service, the truncation is not mixed into it;
* `budget_chars` outside 100..100000 — a soft refusal `HINT_INVALID_BUDGET`
  at all three handles (search/list/get);
* `memory_list`: the default detail — `titles`; the explicit `detail=summaries`
  is also within the budget; without a truncation the "+N more — offset=K" is preserved;
* `memory_get`: a single `id` and `ids` of one element — the full text
  without a budget + `links`; a batch (ids > 1) — the headers `{id, title, namespace,
  chars}` without `text`;
* the volume guard: the sum of the elements of the default answer does not exceed
  the default budget of the surface (the sum of `len(json.dumps(item))` of the elements,
  not the whole envelope).

Nobody calls the models: the notes are saved via `NoteService` with a
deterministic `HashEmbedder`, the search lives on the FTS branch.
"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.services.notes import NoteService
from app.services.output_budget import (
    GET_BUDGET_CHARS_DEFAULT,
    HINT_INVALID_BUDGET,
    LIST_BUDGET_CHARS_DEFAULT,
    SEARCH_BUDGET_CHARS_DEFAULT,
    item_chars,
)
from app.storage.db import init_db
from app.transport.mcp import build_mcp
from fakes import HashEmbedder

DIM = 8
# A unique search token: the trigram-FTS finds only the notes of the test.
MARKER = "budgetmarker"


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB in a temporary folder, a small embedding dimension."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def services(settings: Settings) -> Services:
    """A full assembly of the services over the test DB."""
    return build_services(settings)


@pytest.fixture
def mcp_server(settings: Settings, services: Services):
    """In-process MCP over the same services (one code with REST)."""
    return build_mcp(settings, services)


def _note(settings: Settings, text: str, title: str) -> int:
    """Save a note with a deterministic embedder (no models)."""
    return NoteService(settings, HashEmbedder(DIM)).save(text, title=title)["id"]


def _sum_chars(items: list[dict]) -> int:
    """The sum of the elements in characters — as it goes into the JSON of the output (the volume guard)."""
    return sum(item_chars(item) for item in items)


def _budget_for_degradation(items: list[dict], full_count: int) -> int:
    """The budget at which exactly `full_count` elements fit as a whole.

    The tail element degrades to the header: its header fits into the remainder,
    and the next full element — already not (the degradation window). The sizes are taken
    actual (item_chars), so the test does not depend on the length of the fields.
    """
    used = sum(item_chars(item) for item in items[:full_count])
    header = {key: items[full_count][key] for key in ("id", "title", "namespace")}
    header["truncated"] = True
    return used + item_chars(header) + 2


class TestSearchHeaders:
    """The default of the semantic search: the headers `{id, title, namespace, chars, score}`."""

    @pytest.fixture
    def seeded(self, settings: Settings) -> list[int]:
        """Four notes under a common search marker (the texts are unique)."""
        return [
            _note(settings, f"{MARKER}: текст находки номер {index}", f"Находка{index}")
            for index in range(1, 5)
        ]

    @pytest.mark.asyncio
    async def test_default_hits_are_scored_headers(
        self, seeded: list[int], services: Services, mcp_server
    ) -> None:
        """An element — exactly a header with the score = rrf_score (4 digits), without the summaries/dates."""
        got = (
            await mcp_server.call_tool("memory_search", {"query": MARKER})
        ).structured_content
        assert got["results"]
        reference = {
            hit["id"]: round(float(hit["rrf_score"]), 4)
            for hit in services.search.search(MARKER, top_k=20)["results"]
        }
        for hit in got["results"]:
            assert set(hit) == {"id", "title", "namespace", "chars", "score"}
            assert hit["id"] in reference
            assert hit["score"] == reference[hit["id"]]
        assert set(hit["id"] for hit in got["results"]) <= set(seeded)
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_small_budget_degrades_to_headers(
        self, seeded: list[int], services: Services, mcp_server
    ) -> None:
        """A small budget: the tail degrades to the headers with `truncated: true`.

        The budget is chosen by the actual sizes of the headers: two fit
        as a whole, the third — only as a header, the ids that did not fit — in the hint.
        """
        full = (
            await mcp_server.call_tool(
                "memory_search", {"query": MARKER, "budget_chars": 100_000}
            )
        ).structured_content["results"]
        budget = _budget_for_degradation(full, 2)

        got = (
            await mcp_server.call_tool(
                "memory_search", {"query": MARKER, "budget_chars": budget}
            )
        ).structured_content
        assert [set(hit) for hit in got["results"][:2]] == [
            {"id", "title", "namespace", "chars", "score"},
        ] * 2
        degraded = got["results"][2]
        assert set(degraded) == {"id", "title", "namespace", "truncated"}
        assert degraded["truncated"] is True
        hint = got["hint"]
        assert "read point-wise" in hint
        assert str(degraded["id"]) in hint  # the id of the degraded one — in the hint
        assert len(got["results"]) < len(full)  # the rest is beyond the budget

    @pytest.mark.asyncio
    async def test_empty_result_keeps_service_hint(
        self, settings: Settings, mcp_server
    ) -> None:
        """An empty result — the hint of the service (not of a truncation), there is nothing to cut."""
        got = (
            await mcp_server.call_tool("memory_search", {"query": "неттакогослова"})
        ).structured_content
        assert got["results"] == []
        assert "hint" in got
        assert "read point-wise" not in got["hint"]


@pytest.mark.parametrize("budget_chars", [99, 100_001])
class TestInvalidBudget:
    """`budget_chars` outside 100..100000 — a soft refusal at all three handles."""

    @pytest.mark.asyncio
    async def test_search_soft_refusal(self, settings: Settings, mcp_server, budget_chars: int) -> None:
        got = (
            await mcp_server.call_tool(
                "memory_search",
                {"query": MARKER, "budget_chars": budget_chars},
            )
        ).structured_content
        assert got == {"results": [], "hint": HINT_INVALID_BUDGET}

    @pytest.mark.asyncio
    async def test_list_soft_refusal(self, settings: Settings, mcp_server, budget_chars: int) -> None:
        got = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 5, "budget_chars": budget_chars}
            )
        ).structured_content
        assert got == {"items": [], "total": 0, "hint": HINT_INVALID_BUDGET}

    @pytest.mark.asyncio
    async def test_get_soft_refusal(self, settings: Settings, mcp_server, budget_chars: int) -> None:
        got = (
            await mcp_server.call_tool(
                "memory_get", {"ids": [1], "budget_chars": budget_chars}
            )
        ).structured_content
        assert got == {"notes": [], "hint": HINT_INVALID_BUDGET}


class TestListForms:
    """The default of the listing — titles; summaries — an explicit detail within the budget."""

    @pytest.fixture
    def seeded(self, settings: Settings) -> list[int]:
        """Three notes: the page of limit=2 leaves a "+1 more"."""
        return [
            _note(
                settings,
                f"{MARKER}-list: заметка номер {index} с уникальным текстом",
                f"Список{index}",
            )
            for index in range(1, 4)
        ]

    @pytest.mark.asyncio
    async def test_default_detail_is_titles(
        self, seeded: list[int], mcp_server
    ) -> None:
        """Without detail — the form of titles: exactly {id, title, namespace} + the page."""
        got = (
            await mcp_server.call_tool("memory_list", {"limit": 2})
        ).structured_content
        assert len(got["items"]) == 2
        for item in got["items"]:
            assert set(item) == {"id", "title", "namespace"}
        assert got["total"] == 3
        assert got["has_more"] is True
        assert got["hint"] == "+1 more — offset=2"  # without a truncation — a hint
        assert "summary" not in got["items"][0]

    @pytest.mark.asyncio
    async def test_summaries_within_budget_keep_more_hint(
        self, seeded: list[int], mcp_server
    ) -> None:
        """detail=summaries within the default budget: the elements as a whole, the hint "+N more"."""
        got = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 2, "detail": "summaries"}
            )
        ).structured_content
        assert len(got["items"]) == 2
        assert all("summary" in item for item in got["items"])
        assert all("truncated" not in item for item in got["items"])
        assert got["hint"] == "+1 more — offset=2"

    @pytest.mark.asyncio
    async def test_summaries_small_budget_degrades_to_headers(
        self, seeded: list[int], services: Services, mcp_server
    ) -> None:
        """detail=summaries with a small budget: the one that does not fit — a header + truncated."""
        full = (
            await mcp_server.call_tool(
                "memory_list",
                {"limit": 10, "detail": "summaries", "budget_chars": 100_000},
            )
        ).structured_content["items"]
        budget = _budget_for_degradation(full, 1)

        got = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 10, "detail": "summaries", "budget_chars": budget}
            )
        ).structured_content
        first = got["items"][0]
        assert "summary" in first and "truncated" not in first  # it fit as a whole
        degraded = got["items"][1]
        assert set(degraded) == {"id", "title", "namespace", "truncated"}
        assert degraded["truncated"] is True
        assert "read point-wise" in got["hint"]
        assert str(degraded["id"]) in got["hint"]
        # The page is preserved: the truncation did not eat the pagination fields.
        assert got["total"] == 3


class TestGetLevels:
    """A single read — level 2 (the full text), a batch — the headers."""

    @pytest.fixture
    def seeded(self, settings: Settings) -> list[int]:
        return [
            _note(
                settings,
                f"{MARKER}-get: полный текст заметки номер {index} "
                "с деталями и датой 2026-10-26",
                f"Чтение{index}",
            )
            for index in range(1, 4)
        ]

    @pytest.mark.asyncio
    async def test_single_id_returns_full_text_and_links(
        self, seeded: list[int], settings: Settings, mcp_server
    ) -> None:
        """A single `id` — the full text without distortions + `links`."""
        text = f"{MARKER}-single: вычитанный целиком текст заметки"
        note_id = _note(settings, text, "Одиночка")
        got = (
            await mcp_server.call_tool("memory_get", {"id": note_id})
        ).structured_content
        assert got["notes"][0]["text"] == text  # the text is not distorted
        assert got["notes"][0]["chars"] == len(text)
        assert got["links"] == []

    @pytest.mark.asyncio
    async def test_one_item_list_is_full_text_alias(
        self, seeded: list[int], settings: Settings, mcp_server
    ) -> None:
        """`ids` of one element — an alias of the single one: the full text + links."""
        text = f"{MARKER}-alias: текст вторым способом"
        note_id = _note(settings, text, "Алиас")
        got = (
            await mcp_server.call_tool("memory_get", {"ids": [note_id]})
        ).structured_content
        assert got["notes"][0]["text"] == text
        assert "links" in got

    @pytest.mark.asyncio
    async def test_batch_returns_headers_without_text(
        self, seeded: list[int], mcp_server
    ) -> None:
        """A batch (ids > 1) — the headers {id, title, namespace, chars}, without text/links."""
        got = (
            await mcp_server.call_tool("memory_get", {"ids": seeded})
        ).structured_content
        assert len(got["notes"]) == 3
        for item in got["notes"]:
            assert set(item) == {"id", "title", "namespace", "chars"}
            assert "text" not in item
        assert "links" not in got
        assert "hint" not in got  # the headers fit into the default 2000

    @pytest.mark.asyncio
    async def test_batch_small_budget_hints_cut_ids(
        self, seeded: list[int], mcp_server
    ) -> None:
        """A batch with a small budget: the truncation hint names the id of the point-wise read."""
        full = (
            await mcp_server.call_tool(
                "memory_get", {"ids": seeded, "budget_chars": 100_000}
            )
        ).structured_content["notes"]
        budget = _budget_for_degradation(full, 1)

        got = (
            await mcp_server.call_tool(
                "memory_get", {"ids": seeded, "budget_chars": budget}
            )
        ).structured_content
        first = got["notes"][0]
        assert set(first) == {"id", "title", "namespace", "chars"}  # it fit as a whole
        assert len(got["notes"]) < len(full)
        assert "read point-wise" in got["hint"]
        for note_id in seeded[1:]:
            assert str(note_id) in got["hint"]


class TestVolumeGuard:
    """The volume guard: the sum of the elements of the default answer ≤ the default budget."""

    @pytest.fixture
    def many(self, settings: Settings) -> list[int]:
        """Twenty notes: the boundaries of the search/listing and the batch-get."""
        return [
            _note(
                settings,
                f"{MARKER}-guard: объёмная заметка номер {index} про бюджет выдачи "
                "и двухуровневое чтение с уникальным хвостом текста",
                f"Объём{index}",
            )
            for index in range(1, 21)
        ]

    @pytest.mark.asyncio
    async def test_search_within_default_budget(self, many: list[int], mcp_server) -> None:
        got = (
            await mcp_server.call_tool("memory_search", {"query": MARKER})
        ).structured_content
        assert got["results"]
        assert _sum_chars(got["results"]) <= SEARCH_BUDGET_CHARS_DEFAULT

    @pytest.mark.asyncio
    async def test_list_titles_within_default_budget(self, many: list[int], mcp_server) -> None:
        got = (
            await mcp_server.call_tool("memory_list", {"limit": 20})
        ).structured_content
        assert len(got["items"]) == 20
        assert _sum_chars(got["items"]) <= LIST_BUDGET_CHARS_DEFAULT

    @pytest.mark.asyncio
    async def test_list_summaries_within_default_budget(
        self, many: list[int], mcp_server
    ) -> None:
        """The summaries detail on a page of 20 does not fit — the degradation keeps the budget."""
        got = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 20, "detail": "summaries"}
            )
        ).structured_content
        assert _sum_chars(got["items"]) <= LIST_BUDGET_CHARS_DEFAULT
        assert "hint" in got  # a part of the elements degraded

    @pytest.mark.asyncio
    async def test_get_batch_within_default_budget(self, many: list[int], mcp_server) -> None:
        got = (
            await mcp_server.call_tool("memory_get", {"ids": many})
        ).structured_content
        assert len(got["notes"]) == 20
        assert _sum_chars(got["notes"]) <= GET_BUDGET_CHARS_DEFAULT
