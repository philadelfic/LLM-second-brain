"""LSBN-F-28 P-5: the `conflict` hint of `memory_get` (FR-28.10).

On a single read (and in the chunk mode) of either side of a conflict pair
the answer carries `conflict` = `{id, title, hint}` of the OTHER side - the
id, its title and the short agent-facing phrase; the note text never enters
the hint. Without a conflict the key is absent. A batch read has no
`conflict` key (the headers contract); at `map=true` there is none either -
the map rows carry kind='conflict' themselves. The chunk mode's `hint` key
keeps its soft-failure marker role (empty string on success) - the conflict
text rides the separate key only.

The conflict row goes in by direct SQL (no models): the MCP is exercised
over the real services assembly.
"""

from __future__ import annotations

import pytest

from app.config import Settings, get_settings
from app.services import Services, build_services
from app.storage.db import init_db, session, transaction
from app.transport.mcp import CONFLICT_HINT_TEXT, build_mcp

TITLE_A = "Раннее: слот на .113"
TITLE_B = "Позднее: слот на .109"
TEXT_A = "слот на .113 занят до вечера, релиз собрать не успеем"
TEXT_B = "слот на .109 занят до вечера, релиз собрать не успеем"


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Two conflicting notes in one namespace + a clean third one."""
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    with session(settings) as conn, transaction(conn):
        for note_id, title, text in (
            (1, TITLE_A, TEXT_A),
            (2, TITLE_B, TEXT_B),
            (3, "Нейтральная", "заметка без конфликтов"),
        ):
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, vector_status) "
                "VALUES (?, ?, ?, 'default', 'pending')",
                (note_id, title, text),
            )
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) "
            "VALUES (1, 2, 'conflict', 0.81)"
        )
        conn.execute(
            "UPDATE notes SET links_at = '2026-01-01T00:00:00Z' WHERE id IN (1, 2)"
        )
    return settings


@pytest.fixture
def services(settings: Settings) -> Services:
    return build_services(settings)


@pytest.fixture
def mcp_server(settings: Settings, services: Services):
    return build_mcp(settings, services)


@pytest.mark.asyncio
async def test_single_read_carries_conflict_object(mcp_server) -> None:
    """Reading A: `conflict` = {id: 2, title: B's title, hint: the phrase}."""
    got = (await mcp_server.call_tool("memory_get", {"id": 1})).structured_content
    conflict = got["conflict"]
    assert conflict["id"] == 2
    assert conflict["title"] == TITLE_B
    assert conflict["hint"] == CONFLICT_HINT_TEXT
    assert 0 < len(conflict["hint"]) <= 160  # the NFR §8.4 ceiling
    # No note text in the hint (FR-28.10's rule): id/title only; the OTHER
    # note's body does not leak into the answer anywhere (the read note's own
    # body is served by `notes` as usual).
    assert TEXT_A not in conflict["hint"]
    assert TEXT_B not in conflict["hint"]
    assert TEXT_B not in json_dumps(got)


@pytest.mark.asyncio
async def test_other_side_reads_the_mirror_hint(mcp_server) -> None:
    """Reading B: `conflict.id` == A."""
    got = (await mcp_server.call_tool("memory_get", {"id": 2})).structured_content
    assert got["conflict"]["id"] == 1
    assert got["conflict"]["title"] == TITLE_A


@pytest.mark.asyncio
async def test_no_conflict_no_key(mcp_server) -> None:
    """A note without a conflict: the `conflict` key is absent (a normal
    answer, no hint noise)."""
    got = (await mcp_server.call_tool("memory_get", {"id": 3})).structured_content
    assert "conflict" not in got
    assert got["notes"][0]["id"] == 3


@pytest.mark.asyncio
async def test_batch_has_no_conflict_key(mcp_server) -> None:
    """A batch read (ids longer than 1): the headers contract stays intact -
    no `conflict` key anywhere."""
    got = (
        await mcp_server.call_tool("memory_get", {"ids": [1, 2]})
    ).structured_content
    assert "conflict" not in got
    assert "notes" in got


@pytest.mark.asyncio
async def test_chunk_mode_carries_conflict_hint_marker_intact(mcp_server) -> None:
    """The chunk mode: `conflict` rides the separate key; the `hint` key stays
    the soft-failure marker (the empty string on success). The chunk is taken
    by index (`chunk=0`): no query vector needed, no model call."""
    got = (
        await mcp_server.call_tool("memory_get", {"id": 1, "chunk": 0})
    ).structured_content
    assert got.get("hint") == ""  # the success marker, NOT the conflict text
    assert got["conflict"]["id"] == 2
    assert got["conflict"]["hint"] == CONFLICT_HINT_TEXT
    assert "chunks" in got


@pytest.mark.asyncio
async def test_map_read_has_no_conflict_key(mcp_server) -> None:
    """`map=true`: no `conflict` key - the map rows carry kind='conflict'
    themselves (one channel per surface). The strict map level serves the
    conflict row (the `auto` level falls back to the level-0 pool when the
    level-1 filter holds conflicts alone - the F-28 review fix, F-16's
    "like related" contract)."""
    got = (
        await mcp_server.call_tool(
            "memory_get", {"id": 1, "map": True, "map_level": "1"}
        )
    ).structured_content
    assert "conflict" not in got
    assert got["total"] == 1
    assert got["neighbors"][0]["kind"] == "conflict"


@pytest.mark.asyncio
async def test_conflict_hint_degrades_on_failure(
    settings: Settings, services: Services, mcp_server, monkeypatch
) -> None:
    """NFR §8.5: a hint failure never breaks the read - the read returns the
    note as usual, the `conflict` key is silently absent."""

    def boom(note_id):
        raise RuntimeError("links storage is down")

    monkeypatch.setattr(services.links, "conflicts", boom)
    got = (await mcp_server.call_tool("memory_get", {"id": 1})).structured_content
    assert got["notes"][0]["id"] == 1  # the read itself is intact
    assert "conflict" not in got


@pytest.mark.asyncio
async def test_hint_title_of_a_titleless_note_is_empty_string(
    settings: Settings, services: Services, mcp_server, monkeypatch
) -> None:
    """The review nit: reading note 1, whose conflict partner is a titleless
    note (NULL title) - the hint object keeps its shape, `title` is an empty
    string, never null."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes (id, text, namespace, vector_status) "
            "VALUES (4, 'заметка без заголовка', 'default', 'pending')"
        )
        conn.execute(
            "INSERT INTO links (note_a, note_b, kind, score) "
            "VALUES (1, 4, 'conflict', 0.8)"
        )
        # The hint serves the freshest conflict first - pin note 4's
        # freshness explicitly (same-second inserts would tie into the
        # smaller-id rule and make the expectation timing-dependent).
        conn.execute(
            "UPDATE notes SET updated_at = '2030-01-01T00:00:00Z' WHERE id = 4"
        )
    got = (await mcp_server.call_tool("memory_get", {"id": 1})).structured_content
    # Note 4 is the freshest conflict side - the hint serves it first.
    assert got["conflict"]["id"] == 4
    assert got["conflict"]["title"] == ""
    assert got["conflict"]["hint"] == CONFLICT_HINT_TEXT


def json_dumps(payload) -> str:
    import json

    return json.dumps(payload, ensure_ascii=False)
