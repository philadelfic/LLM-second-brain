"""LSBN-F-16: the map of the note's neighborhood — `memory_get(map=true)` (release 3.4.0).

What is checked is `LinksService.neighborhood` (the source `auto`/`1`/`0`, the page
`limit`/`offset` + `total`, the direction `mention`) and its output by the transport:
the `map` flag of the single read `memory_get` replaces the list of `links` with the map:

* a row of the map — exactly `{id, title, namespace, kind}`; the `direction` — only
  for `mention` ("out": the title of the neighbor in the text of the note, "in" — the other way),
  for `entities`/`cosine` there is no direction;
* `map_level`: `auto` — level 1 with a fallback to 0 (as `related`), `1` —
  only the stored links (without a fallback; the decision of the gate 4A — with the marker
  `links_at`), `0` — only level 0 (`kind="cosine"`); the source is visible in
  `map_level_used`;
* the pagination `map_limit`/`map_offset` + `total` (the same filter without a page);
* an empty map (no links) — `neighbors: []` without an error and without a `hint`;
* a batch + map — there is no map (a soft refusal: the map lives with a single read,
  where `links` also live);
* the budget: the rows of the map fit into `MAP_BUDGET_CHARS_DEFAULT` (1500 characters),
  the ones that do not fit degrade to the header `"truncated": true` + the hint "read
  point-wise" (as F-13);
* the list of `links` without `map` does not change (tests/test_links_output.py —
  green without edits).

Nobody calls the models: the vectors are set explicitly (`app.storage.vectors`), the rows
of `links` in the units are put by a direct SQL — the kind/score/order are deterministic.
"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.output_budget import (
    MAP_BUDGET_CHARS_DEFAULT,
    item_chars,
)
from app.services.search import SearchService
from app.storage import vectors
from app.storage.db import init_db, session, transaction
from app.transport.mcp import build_mcp

DIM = 8  # a small dimension: the cosines are set explicitly by the vector
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _vec(cosine: float) -> list[float]:
    """A unit vector with a given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


# (id, title, namespace, text, vector | None, deleted_at) — as in
# test_links_output.py, but the text of the note 1 carries "Closest" (the mention "out"),
# the text of the note 3 — "Source" (the mention "in"), and the note 1 does NOT mention "Mid".
NOTES = [
    (
        1,
        "Source",
        "default",
        "план релиза: сначала спросить Closest, потом остальное",
        SOURCE,
        None,
    ),
    (2, "Closest", "work", "ближайшая заметка", _vec(1.0), None),
    (3, "Mid", "projects", "встреча по Source и смежным темам", _vec(0.8), None),
    (4, "Low", "work", "низкая близость", _vec(0.6), None),
    (5, "SameNode", "default", "заметка того же узла", _vec(1.0), None),
    (6, "GhostNode", "ghost", "заметка удалённого узла", _vec(1.0), None),
    (7, "Trashed", "work", "заметка в корзине", _vec(1.0), "2026-01-01T00:00:00Z"),
    (8, "Pending", "default", "заметка без вектора", None, None),
    (9, "Fourth", "work", "четвёртая заметка", _vec(0.5), None),
    (10, "Fifth", "projects", "пятая заметка", _vec(0.4), None),
]

# The full pool of level 0 for the note 1 (KNN ≥ LINK_LAZY_THRESHOLD=0.5, after
# the cutoffs): 2 (1.0) → 3 (0.8) → 4 (0.6) → 9 (0.5). The map of LINK_TOP=3 does NOT cut
# ("above the ceiling" for `related` the note 9) — the map has its own ceiling `map_limit`;
# 5 — its own node, 6 — a deleted node, 7 — the trash, 8 — without a vector, 10 — below
# the threshold.
MAP_LEVEL0_IDS = [2, 3, 4, 9]


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB with the nodes work/projects and the notes with explicit vectors."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("projects", "Личные проекты.")
    with session(settings) as conn:
        for note_id, title, namespace, text, vector, deleted in NOTES:
            conn.execute(
                "INSERT INTO notes "
                "(id, title, text, namespace, vector_status, deleted_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    note_id,
                    title,
                    text,
                    namespace,
                    "ok" if vector is not None else "pending",
                    deleted,
                ),
            )
            if vector is not None:
                vectors.upsert(conn, note_id, vector, namespace)
    return settings


def _links_service(settings: Settings) -> LinksService:
    """LinksService over the explicit vectors (the KNN is deterministic)."""
    return LinksService(settings, search=SearchService(settings))


def _add_link(
    settings: Settings, note_a: int, note_b: int, kind: str, score: float | None = None
) -> None:
    """A row of `links` by a direct SQL + the marker `links_at` (as in test_links_output)."""
    first, second = sorted((note_a, note_b))  # the canonical order of the pair
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) VALUES (?, ?, ?, ?)",
            (first, second, kind, score),
        )
        conn.execute(
            "UPDATE notes SET links_at = '2026-01-01T00:00:00Z' "
            "WHERE id IN (?, ?)",
            (first, second),
        )


def _reset_links_at(settings: Settings, note_id: int) -> None:
    """Reset the marker of a note — as an edit of `text`/`title` (the links are stale)."""
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET links_at = NULL WHERE id = ?", (note_id,))


def _touch(settings: Settings, note_id: int, updated_at: str) -> None:
    """The freshness of a note — the tie-break of the order of the links (`n.updated_at` in the SQL)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET updated_at = ? WHERE id = ?", (updated_at, note_id)
        )


def _neighbor_ids(data: dict) -> list[int]:
    return [item["id"] for item in data["neighbors"]]


class TestNeighborhoodService:
    """`LinksService.neighborhood` — the source, the page, the direction."""

    def test_shape_and_directions(self, settings: Settings) -> None:
        """A row — {id, title, namespace, kind}; the direction — only for a mention."""
        _add_link(settings, 1, 2, "mention")  # "Closest" in the text of the note 1 → out
        _add_link(settings, 1, 3, "mention")  # "Mid" is NOT in the text of the note 1 → in
        _add_link(settings, 1, 9, "entities", 0.5)
        _add_link(settings, 1, 4, "cosine", 0.5)
        _touch(settings, 3, "2026-01-01T00:00:00Z")  # 2 (fresher) is above 3
        data = _links_service(settings).neighborhood(1, "auto", 8, 0)
        assert data["level_used"] == 1
        assert data["total"] == 4
        assert data["neighbors"] == [
            {
                "id": 2,
                "title": "Closest",
                "namespace": "work",
                "kind": "mention",
                "direction": "out",
            },
            {
                "id": 3,
                "title": "Mid",
                "namespace": "projects",
                "kind": "mention",
                "direction": "in",
            },
            {"id": 9, "title": "Fourth", "namespace": "work", "kind": "entities"},
            {"id": 4, "title": "Low", "namespace": "work", "kind": "cosine"},
        ]

    def test_level_zero_forced_gives_cosine_kind(self, settings: Settings) -> None:
        """`level="0"` — the KNN pool: kind="cosine", there are no directions."""
        _add_link(settings, 1, 2, "mention")  # level 1 is ignored
        data = _links_service(settings).neighborhood(1, "0", 8, 0)
        assert data["level_used"] == 0
        assert data["total"] == len(MAP_LEVEL0_IDS)
        assert _neighbor_ids(data) == MAP_LEVEL0_IDS
        assert all(
            item.keys() == {"id", "title", "namespace", "kind"}
            and item["kind"] == "cosine"
            for item in data["neighbors"]
        )

    def test_level_one_strict_never_falls_back(self, settings: Settings) -> None:
        """`level="1"` — only the stored links: empty stays empty."""
        _add_link(settings, 1, 9, "mention")  # 9 does not get into level 0
        assert _neighbor_ids(
            _links_service(settings).neighborhood(1, "1", 8, 0)
        ) == [9]
        _reset_links_at(settings, 1)  # the marker is reset — the rows are stale (4A)
        data = _links_service(settings).neighborhood(1, "1", 8, 0)
        assert data == {"neighbors": [], "level_used": 1, "total": 0}

    def test_auto_falls_back_to_level_zero(self, settings: Settings) -> None:
        """`auto`: the links of level 1 are cut off (its own node) → level 0."""
        _add_link(settings, 1, 5, "cosine", 0.99)  # the same default node
        data = _links_service(settings).neighborhood(1, "auto", 8, 0)
        assert data["level_used"] == 0
        assert _neighbor_ids(data) == MAP_LEVEL0_IDS
        assert data["total"] == len(MAP_LEVEL0_IDS)  # total — the filter of level 0

    def test_pagination_limit_offset_total(self, settings: Settings) -> None:
        """A page of `limit`/`offset` in the same order; `total` does not depend on it."""
        _add_link(settings, 1, 2, "mention")
        _add_link(settings, 1, 3, "entities", 0.5)
        _add_link(settings, 1, 9, "entities", 0.2)
        _add_link(settings, 1, 4, "cosine", 0.5)
        _touch(settings, 3, "2026-01-01T00:00:00Z")  # the order: 2, 3, 9, 4
        service = _links_service(settings)
        page_one = service.neighborhood(1, "auto", 2, 0)
        page_two = service.neighborhood(1, "auto", 2, 2)
        whole = service.neighborhood(1, "auto", 20, 0)
        assert _neighbor_ids(page_one) == [2, 3]
        assert _neighbor_ids(page_two) == [9, 4]
        assert _neighbor_ids(whole) == [2, 3, 9, 4]
        assert page_one["total"] == page_two["total"] == whole["total"] == 4

    def test_missing_note_gives_empty_map(self, settings: Settings) -> None:
        """There is no active note — an empty map, level_used 0, without an error."""
        data = _links_service(settings).neighborhood(999, "auto", 8, 0)
        assert data == {"neighbors": [], "level_used": 0, "total": 0}

    def test_unknown_level_raises(self, settings: Settings) -> None:
        """An unknown level — loudly (the range is checked by the transport)."""
        with pytest.raises(ValueError):
            _links_service(settings).neighborhood(1, "2", 8, 0)


@pytest.fixture
def services(settings: Settings) -> Services:
    """A full assembly of the services over the test DB."""
    return build_services(settings)


@pytest.fixture
def mcp_server(settings: Settings, services: Services):
    """In-process MCP over the same services (one code with REST)."""
    return build_mcp(settings, services)


class TestMCPMap:
    """The `map` flag of the single read `memory_get` (LSBN-F-16)."""

    @pytest.fixture
    def linked(self, settings: Settings) -> Settings:
        """Four links of the note 1: mention out, mention in, entities, cosine."""
        _add_link(settings, 1, 2, "mention")
        _add_link(settings, 1, 3, "mention")
        _add_link(settings, 1, 9, "entities", 0.5)
        _add_link(settings, 1, 4, "cosine", 0.5)
        _touch(settings, 3, "2026-01-01T00:00:00Z")  # 2 (fresher) is above 3
        return settings

    @pytest.mark.asyncio
    async def test_map_flag_replaces_links_with_rows(
        self, linked: Settings, mcp_server
    ) -> None:
        """`map=true`: the rows {id, title, namespace, kind(, direction)}; without the links."""
        got = (
            await mcp_server.call_tool("memory_get", {"id": 1, "map": True})
        ).structured_content
        assert got["neighbors"] == [
            {
                "id": 2,
                "title": "Closest",
                "namespace": "work",
                "kind": "mention",
                "direction": "out",
            },
            {
                "id": 3,
                "title": "Mid",
                "namespace": "projects",
                "kind": "mention",
                "direction": "in",
            },
            {"id": 9, "title": "Fourth", "namespace": "work", "kind": "entities"},
            {"id": 4, "title": "Low", "namespace": "work", "kind": "cosine"},
        ]
        assert got["map_level_used"] == 1
        assert got["total"] == 4
        assert "links" not in got  # the map REPLACES the list
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_map_level_zero_over_mcp(
        self, linked: Settings, mcp_server
    ) -> None:
        """`map_level="0"`: kind="cosine" at all of them, map_level_used=0."""
        got = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_level": "0"}
            )
        ).structured_content
        assert _neighbor_ids(got) == MAP_LEVEL0_IDS
        assert all(item["kind"] == "cosine" for item in got["neighbors"])
        assert all("direction" not in item for item in got["neighbors"])
        assert got["map_level_used"] == 0
        assert got["total"] == len(MAP_LEVEL0_IDS)

    @pytest.mark.asyncio
    async def test_map_pagination_over_mcp(
        self, linked: Settings, mcp_server
    ) -> None:
        """`map_limit`/`map_offset` paginate the map, `total` is constant."""
        first = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_limit": 2}
            )
        ).structured_content
        second = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_limit": 2, "map_offset": 2}
            )
        ).structured_content
        assert _neighbor_ids(first) == [2, 3]
        assert _neighbor_ids(second) == [9, 4]
        assert first["total"] == second["total"] == 4

    @pytest.mark.asyncio
    async def test_empty_map_is_normal_answer(
        self, settings: Settings, mcp_server
    ) -> None:
        """There are no links (the note 8 without a vector) — an empty map without an error/hint."""
        got = (
            await mcp_server.call_tool("memory_get", {"id": 8, "map": True})
        ).structured_content
        assert got["neighbors"] == []
        assert got["map_level_used"] == 0
        assert got["total"] == 0
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_batch_with_map_is_soft_rejected(
        self, linked: Settings, mcp_server
    ) -> None:
        """A batch + map — there is no map: a soft refusal (the map lives with one id)."""
        from app.transport.mcp import HINT_MAP_SINGLE_ID

        got = (
            await mcp_server.call_tool("memory_get", {"ids": [1, 2], "map": True})
        ).structured_content
        assert got == {"notes": [], "hint": HINT_MAP_SINGLE_ID}
        assert "neighbors" not in got

    @pytest.mark.asyncio
    async def test_map_parameter_ranges_are_soft_rejected(
        self, linked: Settings, mcp_server
    ) -> None:
        """The ranges of map* — the soft refusals (as budget_chars/mode/detail)."""
        from app.transport.mcp import (
            HINT_INVALID_MAP_LEVEL,
            HINT_INVALID_MAP_LIMIT,
            HINT_INVALID_MAP_OFFSET,
        )

        bad_level = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_level": "2"}
            )
        ).structured_content
        assert bad_level == {"notes": [], "hint": HINT_INVALID_MAP_LEVEL}
        bad_limit = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_limit": 0}
            )
        ).structured_content
        assert bad_limit == {"notes": [], "hint": HINT_INVALID_MAP_LIMIT}
        bad_offset = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_offset": -1}
            )
        ).structured_content
        assert bad_offset == {"notes": [], "hint": HINT_INVALID_MAP_OFFSET}

    @pytest.mark.asyncio
    async def test_map_rows_fit_char_budget_with_truncation_hint(
        self, settings: Settings, services: Services, mcp_server
    ) -> None:
        """The budget: 40 neighbors with long titles — the output is within the ceiling of 1500,
        the ones that do not fit degrade with the hint "read point-wise" (as F-13)."""
        with session(settings) as conn, transaction(conn):
            for index in range(40):
                note_id = 100 + index
                title = f"Регламент пересборки поисковых индексов памяти {index:02d}"
                conn.execute(
                    "INSERT INTO notes (id, title, text, namespace, vector_status) "
                    "VALUES (?, ?, ?, 'work', 'ok')",
                    (note_id, title, f"сосед {index} для бюджета карты"),
                )
            conn.execute(
                "UPDATE notes SET links_at = '2026-01-01T00:00:00Z' WHERE id = 1"
            )
            for index in range(40):
                conn.execute(
                    "INSERT INTO links (note_a, note_b, kind, score) "
                    "VALUES (1, ?, 'cosine', 0.5)",
                    (100 + index,),
                )

        got = (
            await mcp_server.call_tool(
                "memory_get", {"id": 1, "map": True, "map_limit": 20}
            )
        ).structured_content
        assert got["map_level_used"] == 1
        assert got["total"] == 40
        assert 0 < len(got["neighbors"]) < 20  # the ceiling of the characters fired earlier
        assert (
            sum(item_chars(item) for item in got["neighbors"])
            <= MAP_BUDGET_CHARS_DEFAULT
        )
        assert "hint" in got
        assert "read point-wise" in got["hint"]

    @pytest.mark.asyncio
    async def test_links_without_map_are_unchanged(
        self, linked: Settings, mcp_server
    ) -> None:
        """Without `map` the list of `links` is the previous one (test_links_output did not change):
        LINK_TOP=3 cuts the fourth link (the ceiling of the list, not of the map)."""
        got = (
            await mcp_server.call_tool("memory_get", {"id": 1})
        ).structured_content
        assert [item["id"] for item in got["links"]] == [2, 3, 9]
        assert all(set(item) == {"id", "title", "namespace", "chars"} for item in got["links"])
        assert "neighbors" not in got
