"""lsb-0010-05: the issuance of the note links in MCP and REST (the release 3.1.0).

The full form of `LinksService.related` is checked (level 1 with a fallback to
level 0, arch §3.5) and its issuance by the transports: `memory_get` on a
single read (including the chunk mode) and REST `GET /notes/{id}`
(FR-3.1…FR-3.5):

* level 1 has the priority over level 0; the fallback happens ONLY if after
  the exclusions of level 1 not a single link is left;
* the exclusions at the issuance: its own namespace, soft-deleted, the notes
  of the deleted nodes;
* the order: the kind priority (mention → entities → cosine) → `score` DESC →
  the freshness (`updated_at`) → id DESC; the cap `LINK_TOP` (3);
* a link element is exactly `{id, title, namespace, chars}`, `chars` = len(the
  full text of the linked note);
* `memory_get`: `links` is present with a single `id` and with `ids` of one
  element, with `ids` longer than 1 the `links` field is not there at all; in
  the chunk mode the top-level `chars` (the sum of the given chunks) is not
  overridden;
* empty links — a normal answer: no error and no `hint`;
* the budget: the overhead of the links in `memory_get` (3 links, titles ≤ 60
  chars) ≤ 0.5 KB; the MCP surface — the same 21 tools, no new REST routes.

Nobody calls the models: the vectors are set explicitly
(`app.storage.vectors`), the `links` rows in the units are put by direct SQL —
the kind/score/order are deterministic.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.services.links import LinksService
from app.services.namespaces import NamespaceService
from app.services.search import SearchService
from app.storage import vectors
from app.storage.db import init_db, session, transaction
from app.transport.mcp import TOOL_NAMES, build_mcp

DIM = 8  # a small dimension: the cosines are set by the vector explicitly
SOURCE = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# The budget §3.7: the overhead of the links in memory_get (3 links, titles ≤ 60 chars).
LINK_OVERHEAD_BUDGET_BYTES = 500


def _vec(cosine: float) -> list[float]:
    """A unit vector with a given cosine to SOURCE (the second dimension)."""
    return [cosine, (1.0 - cosine * cosine) ** 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


# (id, title, namespace, text, vector | None, deleted_at)
NOTES = [
    (1, "Source", "default", "исходная заметка про реестр", SOURCE, None),
    (2, "Closest", "work", "ближайшая заметка", _vec(1.0), None),
    (3, "Mid", "projects", "средняя заметка", _vec(0.8), None),
    (4, "Low", "work", "низкая близость", _vec(0.6), None),
    (5, "SameNode", "default", "заметка того же узла", _vec(1.0), None),
    (6, "GhostNode", "ghost", "заметка удалённого узла", _vec(1.0), None),
    (7, "Trashed", "work", "заметка в корзине", _vec(1.0), "2026-01-01T00:00:00Z"),
    (8, "Pending", "default", "заметка без вектора", None, None),
    (9, "Fourth", "work", "четвёртая заметка", _vec(0.5), None),
    (10, "Fifth", "projects", "пятая заметка", _vec(0.4), None),
]

# Level 0 for note 1 (the KNN ≥ LINK_LAZY_THRESHOLD=0.5, without the node filter):
# 2 (1.0) → 3 (0.8) → 4 (0.6) → 9 (0.5, over the cap); 5 — its own node, 6 —
# a deleted node, 7 — the trash, 8 — without a vector, 10 — below the threshold.
LEVEL0_IDS = [2, 3, 4]

TITLE_MAX_CHARS = 60


@pytest.fixture
def _long_notes_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A multi-chunk text — the `links`/chunks mechanics, not the write limit:
    the production MAX_NOTE_CHARS (the CHECK of a new DB is taken from the
    settings at init_db) and the soft NOTE_TEXT_LIMIT are raised to the
    former cap; the boundary of 1500/1501 is tested by TestSave and
    tests/test_note_soft_limit.py (LSBN-S-1 + M1)."""
    monkeypatch.setenv("MAX_NOTE_CHARS", "20000")
    get_settings.cache_clear()


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """A DB with the work/projects nodes and the notes with explicit vectors."""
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
    """A `links` row by direct SQL: the kind/score are set by the test (no models).

    A pair is the result of a recalculation, so both participants get the
    `links_at` marker: without it the note does not give level 1 (the decision
    of the 4A gate).
    """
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
    """Reset the marker of the note — like an edit of `text`/`title` (the note waits for the calculation)."""
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET links_at = NULL WHERE id = ?", (note_id,))


def _touch(settings: Settings, note_id: int, updated_at: str) -> None:
    """The freshness of the note — the tie-break of the links order (`n.updated_at` in SQL)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET updated_at = ? WHERE id = ?", (updated_at, note_id)
        )


def _ids(settings: Settings, note_id: int, limit: int | None = None) -> list[int]:
    """The ids of the links of the note in the order of the issuance."""
    return [item["id"] for item in _links_service(settings).related(note_id, limit)]


class TestRelatedLevel1:
    """`LinksService.related` — level 1 with a fallback to level 0 (arch §3.5)."""

    def test_kind_priority_orders_mention_entities_cosine(self, settings: Settings) -> None:
        """The order: the kind priority — mention → entities → cosine (a lower score)."""
        _add_link(settings, 1, 2, "cosine", 0.99)  # the closest one, but the lowest kind
        _add_link(settings, 1, 3, "entities", 0.5)
        _add_link(settings, 1, 4, "mention", None)
        assert _ids(settings, 1) == [4, 3, 2]

    def test_level1_wins_over_closer_level0(self, settings: Settings) -> None:
        """Level 1 has the priority: the links of level 0 are not mixed in."""
        _add_link(settings, 1, 4, "mention")  # 4 — far by the vector
        assert _ids(settings, 1, limit=10) == [4]  # 2 (a cosine of 1.0) did not appear

    def test_ceiling_is_three(self, settings: Settings) -> None:
        """The cap LINK_TOP (3) cuts both branches; the extra links are not given."""
        _add_link(settings, 1, 2, "cosine", 0.9)
        _add_link(settings, 1, 3, "entities", 0.5)
        _add_link(settings, 1, 9, "entities", 0.2)
        _add_link(settings, 1, 4, "mention")
        assert _ids(settings, 1, limit=10) == [4, 3, 9]

    def test_score_desc_within_one_kind(self, settings: Settings) -> None:
        """Inside a kind — `score` DESC (the freshness/the id are equal for all)."""
        _add_link(settings, 1, 2, "cosine", 0.4)
        _add_link(settings, 1, 3, "cosine", 0.8)
        _add_link(settings, 1, 4, "cosine", 0.6)
        assert _ids(settings, 1) == [3, 4, 2]

    def test_freshness_then_id_desc(self, settings: Settings) -> None:
        """The equal kind and score: the freshness (`updated_at` DESC), then id DESC."""
        _add_link(settings, 1, 2, "entities", 0.5)
        _add_link(settings, 1, 3, "entities", 0.5)
        _touch(settings, 2, "2026-03-01T00:00:00Z")
        _touch(settings, 3, "2026-01-01T00:00:00Z")
        assert _ids(settings, 1) == [2, 3]  # the fresher one — higher
        _touch(settings, 2, "2026-01-01T00:00:00Z")  # the freshness is equalized
        assert _ids(settings, 1) == [3, 2]  # tie-break — id DESC

    def test_own_namespace_trash_and_deleted_node_are_cut(
        self, settings: Settings
    ) -> None:
        """The exclusions at the issuance: its own namespace, soft-deleted, a deleted node."""
        _add_link(settings, 1, 5, "cosine", 0.99)  # the same default node
        _add_link(settings, 1, 7, "mention")  # soft-deleted (trash)
        _add_link(settings, 1, 6, "mention")  # the ghost node is not in the registry
        _add_link(settings, 1, 2, "cosine", 0.5)  # the only valid one
        assert _ids(settings, 1, limit=10) == [2]

    def test_fallback_only_when_level1_fully_cut(self, settings: Settings) -> None:
        """All the rows of level 1 are excluded → level 0 comes."""
        _add_link(settings, 1, 5, "cosine", 0.99)
        _add_link(settings, 1, 7, "mention")
        _add_link(settings, 1, 6, "mention")
        assert _ids(settings, 1) == LEVEL0_IDS

    def test_empty_table_falls_back_to_level0(self, settings: Settings) -> None:
        """An empty links table — level 0 (the previous behaviour, FR-1)."""
        assert _ids(settings, 1) == LEVEL0_IDS

    def test_level1_item_shape_and_chars(self, settings: Settings) -> None:
        """A level 1 element — exactly {id, title, namespace, chars} (FR-3.1)."""
        _add_link(settings, 1, 2, "mention")
        related = _links_service(settings).related(1)
        assert related == [
            {
                "id": 2,
                "title": "Closest",
                "namespace": "work",
                "chars": len("ближайшая заметка"),
            }
        ]

    def test_missing_or_trashed_note_gives_empty(self, settings: Settings) -> None:
        """No active note (an unknown id / trash) — `[]` without an error."""
        _add_link(settings, 1, 2, "mention")
        assert _ids(settings, 999) == []
        assert _ids(settings, 7) == []

    def test_limit_lowers_but_never_raises_ceiling(self, settings: Settings) -> None:
        """The `limit` lowers the cap of both branches, it does not raise it above LINK_TOP."""
        _add_link(settings, 1, 2, "mention")
        _add_link(settings, 1, 3, "entities", 0.5)
        _add_link(settings, 1, 4, "cosine", 0.5)
        assert _ids(settings, 1, limit=2) == [2, 3]
        assert len(_ids(settings, 1, limit=10)) == 3


class TestRelatedWaitsForRecompute:
    """The decision of the 4A gate: a note without the `links_at` marker does not give level 1.

    The marker is reset by an edit of `text`/`title` (the vector is pending, the
    job has not taken it yet): the stored `links` rows describe the old text —
    they cannot be given to the model even if they are there. The fallback to
    level 0 is the usual path.
    """

    def test_note_without_marker_skips_level1_to_fallback(
        self, settings: Settings
    ) -> None:
        """The marker is there — level 1; the marker is reset — level 1 is not given."""
        # 9 does not belong to level 0 (a cosine of 0.5 is over the cap) — the result is unambiguous.
        _add_link(settings, 1, 9, "mention")
        assert _ids(settings, 1, limit=10) == [9]  # level 1 as before

        _reset_links_at(settings, 1)  # an edit of text/title reset the marker
        assert _ids(settings, 1, limit=10) == LEVEL0_IDS  # the fallback, without the row 9

    def test_pending_note_without_marker_gives_empty(
        self, settings: Settings
    ) -> None:
        """A pending vector and a reset marker: the fallback is empty — `[]`, without an error/hint."""
        _add_link(settings, 8, 2, "mention")
        assert _ids(settings, 8, limit=10) == [2]  # the marker is there — the link is visible

        _reset_links_at(settings, 8)
        assert _ids(settings, 8, limit=10) == []  # a pending vector — the fallback is empty


@pytest.fixture
def services(settings: Settings) -> Services:
    """The full assembly of the services over the test DB."""
    return build_services(settings)


@pytest.fixture
def mcp_server(settings: Settings, services: Services):
    """The in-process MCP over the same services (one code with REST)."""
    return build_mcp(settings, services)


def payload_size(out: dict) -> int:
    """The size of the issuance in bytes — as it goes over the wire (UTF-8, "KB" = 1000)."""
    return len(
        json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


class TestMCPLinks:
    """`links` in the compact MCP issuance of `memory_get` (FR-3.1…FR-3.5)."""

    @pytest.fixture
    def linked(self, settings: Settings) -> Settings:
        """Three links of level 1 of note 1 — one kind per link."""
        _add_link(settings, 1, 2, "mention")
        _add_link(settings, 1, 3, "entities", 0.5)
        _add_link(settings, 1, 4, "cosine", 0.9)
        return settings

    @staticmethod
    def _expected() -> list[dict]:
        """The expected compact list: the order by the kind priority."""
        return [
            {
                "id": 2,
                "title": "Closest",
                "namespace": "work",
                "chars": len("ближайшая заметка"),
            },
            {
                "id": 3,
                "title": "Mid",
                "namespace": "projects",
                "chars": len("средняя заметка"),
            },
            {
                "id": 4,
                "title": "Low",
                "namespace": "work",
                "chars": len("низкая близость"),
            },
        ]

    @pytest.mark.asyncio
    async def test_single_id_and_one_item_list_carry_links(
        self, linked: Settings, mcp_server
    ) -> None:
        """A single `id` and `ids` of one element — `links` is present (FR-3.1)."""
        by_alias = (
            await mcp_server.call_tool("memory_get", {"id": 1})
        ).structured_content
        by_list = (
            await mcp_server.call_tool("memory_get", {"ids": [1]})
        ).structured_content
        assert by_alias["links"] == self._expected()
        assert by_list["links"] == self._expected()
        # The top level of the issuance is not substituted: the note is still one.
        assert len(by_alias["notes"]) == 1 and by_alias["notes"][0]["id"] == 1

    @pytest.mark.asyncio
    async def test_batch_read_has_no_links_field(
        self, linked: Settings, mcp_server
    ) -> None:
        """`ids` longer than 1 — the `links` field is NOT there AT ALL (a saving of the context)."""
        got = (
            await mcp_server.call_tool("memory_get", {"ids": [1, 2]})
        ).structured_content
        assert len(got["notes"]) == 2
        assert "links" not in got

    @pytest.mark.asyncio
    async def test_chunk_mode_adds_links_without_touching_chars(
        self, _long_notes_allowed: None, settings: Settings, services: Services,
        mcp_server,
    ) -> None:
        """The chunk mode: `links` next to the chunks, the top `chars` is not substituted."""
        text = "\n".join(
            f"строка {i} длинной заметки про чанки и вектора" for i in range(400)
        )
        note_id = services.notes.save(text, title="Длинная заметка")["id"]
        _add_link(settings, note_id, 2, "cosine", 0.5)

        got = (
            await mcp_server.call_tool(
                "memory_get", {"id": note_id, "chunk": 0, "limit": 2}
            )
        ).structured_content
        assert got["total_chunks"] >= 2
        # lsb-0003 is not overridden: the top `chars` — the sum of the GIVEN chunks.
        assert got["chars"] == sum(len(chunk["text"]) for chunk in got["chunks"])
        assert got["chars"] < len(text)  # only a part of the note is given
        assert got["links"] == [
            {
                "id": 2,
                "title": "Closest",
                "namespace": "work",
                "chars": len("ближайшая заметка"),
            }
        ]

    @pytest.mark.asyncio
    async def test_empty_links_is_normal_answer(
        self, settings: Settings, mcp_server
    ) -> None:
        """Empty links (including a note without a vector) — an empty field, without `hint`."""
        got = (
            await mcp_server.call_tool("memory_get", {"ids": [8]})
        ).structured_content
        assert got["notes"][0]["id"] == 8
        assert got["links"] == []
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_note_awaiting_recompute_has_no_stale_links(
        self, settings: Settings, mcp_server
    ) -> None:
        """4A: for a note without the marker the stale links are not given to the model."""
        _add_link(settings, 8, 2, "mention")
        got = (
            await mcp_server.call_tool("memory_get", {"id": 8})
        ).structured_content
        assert [item["id"] for item in got["links"]] == [2]

        _reset_links_at(settings, 8)  # an edit of the note — the links wait for the recalculation
        got = (
            await mcp_server.call_tool("memory_get", {"id": 8})
        ).structured_content
        assert got["links"] == []  # the old rows did not leak into the issuance
        assert "hint" not in got

    @pytest.mark.asyncio
    async def test_links_overhead_within_budget(
        self, settings: Settings, services: Services, mcp_server
    ) -> None:
        """The budget §3.7: the overhead of 3 links with titles ≤ 60 chars ≤ 0.5 KB."""
        titles = [
            "Регламент ретроспективного анализа инцидентов биллинга",
            "Порядок пересборки поисковых индексов памяти",
            "Схема выдачи связей заметок разделов",
        ]
        for title in titles:
            note_id = services.notes.save(
                f"заметка метрики про {title}", title=title, namespace="work"
            )["id"]
            _add_link(settings, 1, note_id, "cosine", 0.5)

        got = (
            await mcp_server.call_tool("memory_get", {"id": 1})
        ).structured_content
        assert len(got["links"]) == 3
        assert all(len(item["title"]) <= TITLE_MAX_CHARS for item in got["links"])
        without = {key: value for key, value in got.items() if key != "links"}
        overhead = payload_size(got) - payload_size(without)
        assert overhead <= LINK_OVERHEAD_BUDGET_BYTES, f"overhead связей: {overhead} B"

    def test_mcp_surface_is_31_tools(self) -> None:
        """The surface = 23 + 1 warning (№12) + 1 mark (no24-02) + 6 logs
        (LSBN-F-10, f10-02/03): 31."""
        assert len(TOOL_NAMES) == 34


class TestRESTLinks:
    """REST `GET /notes/{id}`: the full contract + the links (FR-3.2, arch §3.5)."""

    @staticmethod
    def _headers(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_note_read_carries_links_and_chars(
        self, client: TestClient, token: str
    ) -> None:
        """`GET /notes/{id}` carries `chars` and `links` (an element of the same kind)."""
        services = client.app.state.services
        services.namespaces.create("work", "Рабочие заметки.")
        text_default = "релиз 3.1.0: деплой billing прошёл 2026-08-29"
        text_work = "инцидент billing разобран 2026-09-01"
        # POST /notes of a node is not accepted (a NoteCreate without a namespace) — the
        # second note is put through the service layer (as the MCP writes into a node).
        first = services.notes.save(text_default, title="Деплой billing")["id"]
        second = services.notes.save(
            text_work, title="Инцидент billing", namespace="work"
        )["id"]
        _add_link(get_settings(), first, second, "mention")

        got = client.get(
            f"/notes/{first}", headers=self._headers(token)
        ).json()
        assert got["chars"] == len(text_default)  # the full contract of the read
        assert got["links"] == [
            {
                "id": second,
                "title": "Инцидент billing",
                "namespace": "work",
                "chars": len(text_work),
            }
        ]

    def test_no_links_endpoint_appeared(self, client: TestClient) -> None:
        """There is NO separate route for viewing the links (the decision of 2026-09-17)."""
        paths = {getattr(route, "path", "") for route in client.app.routes}
        assert not any("link" in path for path in paths)
