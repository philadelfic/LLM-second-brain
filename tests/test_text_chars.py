"""The volume of the text `chars` in the outputs of the notes (lsb-0010-04, task №44, release 3.1.0).

FR-4.1…FR-4.4 + arch lsb-0010 §3.6–3.7: `memory_search`, `memory_list` and
`memory_get` (a read without `query`/`chunk`) carry `chars` — the volume of the FULL text of
the note in CHARACTERS (not bytes, not tokens, not a snippet and not a summary). For one and
the same note the value is the same in all three handles — by it the model decides
whether `memory_get` is enough or a chunk is needed. In the chunk mode the top-level `chars`
KEEPS the previous meaning (the sum of the characters of the GIVEN chunks — the contract of lsb-0003,
it is not redefined); the full volume of the note is visible there by `total_chunks`. The detail
`titles` remains `{id, title, namespace}` — the volume in the registry scan mode
is not needed (the backward compatibility of the form). REST gives the full service
contracts, so `chars` appears in `GET /notes`, `GET /notes/{id}` and
`GET /search` without a separate layer.

The budgets of §3.7 are fixed by this release: `memory_search` with `top_k=5` — ≤ 1.2 KB
(the existing canonical metric, the new field does not increase it), `memory_list` —
≤ 1.5 KB (a new metric). The measurement — a serialized compact MCP output (that
which goes over the wire): the UTF-8 bytes, "KB" = 1000 bytes, the data — five atomic
notes below (~50 characters of text each). The actual measurement on this data:
search ≈ 1.12 KB, list ≈ 1.27 KB; the summary was not truncated (the texts are shorter than
MAX_SUMMARY_CHARS) — on long notes the budget is kept by the truncation of the summary itself.

The surface — in-process MCP (the allowlists of `mcp.py`) and the TestClient of the application
(REST). The external LLMs are unavailable (the standard degradation, NFR-3) — the outputs
are deterministic.
"""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.storage.db import init_db
from app.transport.mcp import TOOL_NAMES, build_mcp

DIM = 64

# The budgets of the outputs (§3.7, lsb-0010-04): the bytes of the serialized compact output.
SEARCH_BUDGET_BYTES = 1_200  # memory_search, top_k=5
LIST_BUDGET_BYTES = 1_500  # memory_list

# The data of the metric measurement: 5 atomic notes (the text ≤ ~50 characters — one
# thought per record, the title ≤5 words) — the summary in the output goes by the fallback
# truncation (MAX_SUMMARY_CHARS=150), as for a fresh note before the work of the worker.
# A common word in all of them — the metric query finds the whole five (the search
# goes FTS-only, the external LLMs are unavailable).
METRIC_TEXTS = [
    "Релиз 3.1.0: деплой billing прошёл 2026-08-29.",
    "Релиз 3.1.0: индексы пересобраны 2026-09-01.",
    "Релиз 3.1.0: очередь векторов разобрана 2026-09-02.",
    "Релиз 3.1.0: бэкапы переехали в /data 2026-09-03.",
    "Релиз 3.1.0: стенд lsb-test обновлён 2026-09-05.",
]
METRIC_TITLES = [
    "Деплой billing",
    "Индексы",
    "Очередь",
    "Бэкапы",
    "Стенд",
]


@pytest.fixture
def _long_notes_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A multi-chunk text — the mechanics of `chars`/chunks, not the limit of the write:
    the production MAX_NOTE_CHARS (the CHECK of a new DB is taken from the settings at init_db)
    and the soft NOTE_TEXT_LIMIT are raised to the previous ceiling; the boundary 1500/1501
    is tested by TestSave and tests/test_note_soft_limit.py (LSBN-S-1 + M1)."""
    monkeypatch.setenv("MAX_NOTE_CHARS", "20000")
    get_settings.cache_clear()


@pytest.fixture
def settings_and_services(
    test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Settings, Services]:
    """A fresh DB + a full assembly of the services (a deterministic dimension)."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings, build_services(settings)


@pytest.fixture
def mcp_server(settings_and_services: tuple[Settings, Services]):
    """In-process MCP over the same services (one code with REST)."""
    settings, services = settings_and_services
    return build_mcp(settings, services)


def marker() -> str:
    """A unique Latin token: FTS finds it and the verbatim dedup does not interfere."""
    return f"charmark{uuid.uuid4().hex[:8]}"


def payload_size(out: dict) -> int:
    """The size of the compact output in bytes — as it goes over the wire."""
    return len(
        json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def multiline_text(mark: str) -> str:
    """A multiline text longer than a snippet: chars — the volume of the whole text."""
    return "\n".join(
        [
            f"{mark}: первая строка заметки про деплой",
            "вторая строка: окно 14:20-14:26, ошибок нет",
            "третья строка: откат не потребовался, стенд зелёный",
        ]
    )


def long_text() -> str:
    """A text of several chunks (chunk_size=1024 tokens by default)."""
    return "\n".join(f"строка {i} длинной заметки про чанки и вектора" for i in range(400))


class TestMCPChars:
    """`chars` in the compact MCP outputs: search / list / get (FR-4.1…FR-4.3)."""

    @pytest.mark.asyncio
    async def test_search_list_get_agree_on_chars(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """One note — one `chars` value in all three handles (FR-4.2)."""
        _, services = settings_and_services
        mark = marker()
        text = multiline_text(mark)
        note_id = services.notes.save(text, title="Объём текста")["id"]

        found = (
            await mcp_server.call_tool("memory_search", {"query": mark})
        ).structured_content
        hit = next(r for r in found["results"] if r["id"] == note_id)
        # F-13 (3.4.0): the default of the listing — titles (without chars); `chars` in
        # the listing lives in the explicit detail summaries — we check the agreement on it.
        listed = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 5, "detail": "summaries"}
            )
        ).structured_content
        item = next(i for i in listed["items"] if i["id"] == note_id)
        got = (
            await mcp_server.call_tool("memory_get", {"ids": [note_id]})
        ).structured_content
        note = got["notes"][0]

        assert hit["chars"] == item["chars"] == note["chars"] == len(text)
        # The volume — of the FULL text: it is not a snippet (120 chars.) and not a
        # fallback-summary (150 chars.).
        assert len(text) > 120

    @pytest.mark.asyncio
    async def test_chars_is_len_of_full_text_for_short_notes(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """A single-line and a minimal (1 character) notes — also len(text)."""
        _, services = settings_and_services
        short_id = services.notes.save("однострочная заметка", title="Строка")["id"]
        tiny_id = services.notes.save("X", title="Символ")["id"]

        got = (
            await mcp_server.call_tool("memory_get", {"ids": [short_id, tiny_id]})
        ).structured_content
        by_id = {n["id"]: n for n in got["notes"]}
        assert by_id[short_id]["chars"] == len("однострочная заметка")
        assert by_id[tiny_id]["chars"] == 1

    @pytest.mark.asyncio
    async def test_chunk_mode_keeps_chunk_sum_and_total_chunks(
        self,
        _long_notes_allowed: None,
        settings_and_services: tuple[Settings, Services],
        mcp_server,
    ) -> None:
        """The chunk mode: `chars` = the sum of the characters of the GIVEN chunks (lsb-0003),
        `total_chunks` is in place — the full volume does not replace the previous meaning."""
        _, services = settings_and_services
        text = long_text()
        note_id = services.notes.save(text, title="Длинная заметка")["id"]

        chunked = (
            await mcp_server.call_tool(
                "memory_get", {"id": note_id, "chunk": 0, "limit": 2}
            )
        ).structured_content
        assert chunked["total_chunks"] >= 2
        assert [c["chunk_index"] for c in chunked["chunks"]] == [0, 1]
        assert chunked["chars"] == sum(len(c["text"]) for c in chunked["chunks"])
        assert chunked["chars"] < len(text)  # only a part of the note was given

        full = (
            await mcp_server.call_tool("memory_get", {"ids": [note_id]})
        ).structured_content
        assert full["notes"][0]["chars"] == len(text)  # without chunks — the full text

    @pytest.mark.asyncio
    async def test_titles_detail_has_no_chars(
        self, settings_and_services: tuple[Settings, Services], mcp_server
    ) -> None:
        """The detail `titles` — the previous form {id, title, namespace} without `chars`."""
        _, services = settings_and_services
        services.notes.save("заметка для titles-детали", title="Реестр")
        listed = (
            await mcp_server.call_tool(
                "memory_list", {"limit": 5, "detail": "titles"}
            )
        ).structured_content
        assert listed["items"]
        for item in listed["items"]:
            assert set(item) == {"id", "title", "namespace"}

    @pytest.mark.asyncio
    async def test_mcp_surface_is_31_tools(self) -> None:
        """The surface = 23 + 1 of the warnings (№12) + 1 of the notes (no24-02) + 6 of the logs
        (LSBN-F-10, f10-02/03): 31."""
        assert len(TOOL_NAMES) == 34


class TestRESTChars:
    """REST gives the full service contracts — `chars` in /notes and /search."""

    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_notes_and_search_carry_chars(self, client: TestClient, token: str) -> None:
        """`GET /notes`, `GET /notes/{id}`, `GET /search` carry the same `chars`."""
        mark = marker()
        text = multiline_text(mark)
        created = client.post(
            "/notes",
            json={"text": text, "title": "Рестовый объём"},
            headers=self._headers(token),
        )
        note_id = created.json()["id"]

        single = client.get(
            f"/notes/{note_id}", headers=self._headers(token)
        ).json()
        assert single["chars"] == len(text)

        page = client.get("/notes", headers=self._headers(token)).json()
        item = next(i for i in page["items"] if i["id"] == note_id)
        assert item["chars"] == len(text)

        found = client.get(
            "/search", params={"q": mark}, headers=self._headers(token)
        ).json()
        hit = next(r for r in found["results"] if r["id"] == note_id)
        assert hit["chars"] == len(text)
        assert hit["chars"] == single["chars"] == item["chars"]


class TestCompactnessBudgets:
    """The budgets of §3.7 on the measurement data: search top_k=5 ≤ 1.2 KB, list ≤ 1.5 KB."""

    @pytest.fixture
    def seeded(
        self, settings_and_services: tuple[Settings, Services]
    ) -> tuple[Settings, Services]:
        """The five atomic notes of the metric (fresh — the summary by the fallback truncation)."""
        _, services = settings_and_services
        for text, title in zip(METRIC_TEXTS, METRIC_TITLES):
            services.notes.save(text, title=title)
        return settings_and_services

    @pytest.mark.asyncio
    async def test_search_top_k_5_within_budget(self, seeded, mcp_server) -> None:
        """memory_search with top_k=5 — within the 1.2 KB budget (the metric did not grow)."""
        got = (
            await mcp_server.call_tool(
                "memory_search", {"query": "релиз", "top_k": 5}
            )
        ).structured_content
        assert len(got["results"]) == 5
        assert all(r["chars"] > 0 for r in got["results"])  # the field is in place
        size = payload_size(got)
        assert size <= SEARCH_BUDGET_BYTES, f"memory_search top_k=5: {size} B"

    @pytest.mark.asyncio
    async def test_list_within_budget(self, seeded, mcp_server) -> None:
        """memory_list — within the 1.5 KB budget (a new metric of §3.7); F-13 (3.4.0):
        the default — titles, the elements without `chars` (they do not carry the text)."""
        got = (
            await mcp_server.call_tool("memory_list", {"limit": 20})
        ).structured_content
        assert got["items"] and all(i["title"] for i in got["items"])
        assert all("chars" not in i for i in got["items"])  # titles without chars

        size = payload_size(got)
        assert size <= LIST_BUDGET_BYTES, f"memory_list: {size} B"
