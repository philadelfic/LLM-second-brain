"""The MCP surface tests (Phase 1, Step 3) — against a live uvicorn server.

ARCHITECTURE §7 "the MCP surface": the handshake (including the
instructions field), tools/list → all 34 (8 note/node tools + 9 comment/
logs/history + 5 skills area, lsb-0007-03), the calls by a real MCP client,
the token negatives, a custom MCP_PATH. The server is raised in a subprocess
on separate ports.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import (
    create_mcp_http_client,
    streamable_http_client,
)

from app.config import get_settings
from app.services.dedup import DEDUP_HINT
from app.transport.mcp import (
    HINT_INVALID_MODE,
    HINT_INVALID_UPDATED_AFTER,
    server_instructions,
    SERVER_NAME,
    tool_descriptions,
    TOOL_NAMES,
)


from tests.conftest import TEST_ENV


# 3.4.1 (LSBN-T-26): the texts carrying the limit number are assembled by
# the functions over the settings — here the assembly is over the test
# environment values (the role of the former constants; the number comes
# from Settings, not a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

TOKEN = TEST_ENV["MCP_AUTH_TOKEN"]
# The ports are unique per xdist worker (PYTEST_XDIST_WORKER = "gw<N>";
# outside xdist the variable is absent → index 0, the former ports). The
# session fixtures below live per-worker under xdist: the fixed ports
# collided between the workers (the tests connected to a foreign server/DB).
# Step 4 = 3 ports of this file + 1 slot for the module fixture of
# test_logging.py, so the ports do not collide between the files either.
# LSBN-D-28: the chunk server port was 18768 — the same as test_logging.py
# (LOG_SERVER_PORT = 18768 + 4*worker): the files shared the port, the
# module fixture of test_logging answered /health with a FOREIGN server and
# its own subprocess fell on the bind. The chunk server is moved into a
# separate range.
_XDIST_WORKER = os.environ.get("PYTEST_XDIST_WORKER", "")
_WORKER_INDEX = int(_XDIST_WORKER[2:]) if _XDIST_WORKER else 0
PORT_STRIDE = 4
SERVER_PORT = 18765 + PORT_STRIDE * _WORKER_INDEX
CUSTOM_PORT = 18766 + PORT_STRIDE * _WORKER_INDEX
NS_PORT = 18767 + PORT_STRIDE * _WORKER_INDEX
CHUNK_PORT = 18900 + PORT_STRIDE * _WORKER_INDEX
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _start_server(port: int, extra_env: dict[str, str]) -> Iterator[str]:
    """Raise uvicorn in a subprocess and wait for the /health readiness."""
    env = {**os.environ, **TEST_ENV, "PORT": str(port), **extra_env}
    log = tempfile.NamedTemporaryFile(  # noqa: SIM115 — closed below
        mode="w+", prefix=f"second-brain-test-{port}-", suffix=".log", delete=False
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
         "--port", str(port)],
        cwd=REPO_ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 30.0
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                log.flush()
                raise RuntimeError(
                    f"тестовый сервер (порт {port}) упал при старте:\n"
                    f"{open(log.name).read()}"
                )
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError(f"тестовый сервер (порт {port}) не поднялся за 30с")
        yield f"http://127.0.0.1:{port}"
    finally:
        process.terminate()
        process.wait(timeout=10)


@pytest.fixture(scope="session")
def server_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A server with the default settings (MCP_PATH=/mcp, its own DB)."""
    db = tmp_path_factory.mktemp("mcp-server") / "notes.db"
    yield from _start_server(SERVER_PORT, {"DB_PATH": str(db)})


@pytest.fixture(scope="session")
def custom_path_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A server with an overridden MCP_PATH=/memory (and its own DB)."""
    db = tmp_path_factory.mktemp("mcp-custom") / "notes.db"
    yield from _start_server(CUSTOM_PORT, {"MCP_PATH": "/memory", "DB_PATH": str(db)})


@pytest.fixture(scope="session")
def ns_db(tmp_path_factory: pytest.TempPathFactory) -> str:
    """A separate DB for the namespace tests (the isolation from the common memory)."""
    return str(tmp_path_factory.mktemp("mcp-ns") / "notes.db")


@pytest.fixture(scope="session")
def chunk_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """A server with a small chunk window: a multi-chunk note fits the soft
    NOTE_TEXT_LIMIT (LSBN-S-1) — the default 1024 tokens require a text
    noticeably longer than 1500 chars, which the soft limit no longer
    allows."""
    db = tmp_path_factory.mktemp("mcp-chunk") / "notes.db"
    yield from _start_server(
        CHUNK_PORT,
        {
            "DB_PATH": str(db),
            "CHUNK_SIZE": "64",
            "CHUNK_OVERLAP": "16",
            "CHUNK_MIN_TARGET": "8",
        },
    )


@pytest.fixture(scope="session")
def ns_url(ns_db: str) -> Iterator[str]:
    """A server with the default MCP_PATH=/mcp and its own (namespace-isolated) DB."""
    yield from _start_server(NS_PORT, {"DB_PATH": ns_db})


def _register_namespace(db_path: str, path: str, description: str) -> None:
    """Register a node right in the DB of the namespace server (the operator
    REST handle will come in Step 6; for the MCP test we fill the registry
    directly)."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO namespaces (path, description) VALUES (?, ?)",
            (path, description),
        )


@asynccontextmanager
async def connect(base_url: str, path: str = "/mcp", token: str | None = TOKEN) -> AsyncIterator[ClientSession]:
    """Connect to the MCP endpoint and run initialize."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    http_client = create_mcp_http_client(headers=headers)
    async with streamable_http_client(f"{base_url}{path}", http_client=http_client) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            yield session


class TestHandshake:
    @pytest.mark.asyncio
    async def test_initialize_delivers_server_info_and_instructions(
        self, server_url: str
    ) -> None:
        """The handshake: the server name and the full instructions text (ARCH §5.1)."""
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with streamable_http_client(
            f"{server_url}/mcp", http_client=create_mcp_http_client(headers=headers)
        ) as streams, ClientSession(*streams) as session:
            result = await session.initialize()
        assert result.server_info.name == SERVER_NAME
        # Phase 10: the instructions = the base + the namespace rule + the
        # registry map (§5.7, the orientation layer 1). The base is the
        # prefix; the map depends on the registry at the assembly moment.
        assert result.instructions.startswith(SERVER_INSTRUCTIONS)
        assert "Node map (path: description)" in result.instructions
        assert result.protocol_version  # the version is agreed at the handshake

    @pytest.mark.asyncio
    async def test_health_open_on_live_server(self, server_url: str) -> None:
        """The framework integration: /health of the live server is reachable without a token."""
        response = httpx.get(f"{server_url}/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestToolsList:
    @pytest.mark.asyncio
    async def test_thirty_one_tools(self, server_url: str) -> None:
        """No. 12 (no12-02) + no24-02 + LSBN-F-10 (f10-02/03): the surface = 8
        note/node tools (+ memory_comment_search = 9) + 1 warnings + 5
        skills + 5 user + 3 terms + 2 common history reading tools + 6 logs."""
        async with connect(server_url) as session:
            tools = await session.list_tools()
        assert len(tools.tools) == 34
        assert {tool.name for tool in tools.tools} == TOOL_NAMES

    @pytest.mark.asyncio
    async def test_descriptions_are_canonical_teaching_texts(
        self, server_url: str
    ) -> None:
        """The description of every tool is the verbatim ARCHITECTURE §5.2 text."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        for name, description in TOOL_DESCRIPTIONS.items():
            assert tools[name].description == description

    @pytest.mark.asyncio
    async def test_search_schema(self, server_url: str) -> None:
        """The FR-1 contract: query is required (1..512), top_k 1..20, the default from the env."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        schema = tools["memory_search"].input_schema
        assert schema["required"] == ["query"]
        props = schema["properties"]
        assert props["query"]["maxLength"] == 512  # MAX_QUERY_CHARS
        assert props["query"]["minLength"] == 1
        assert props["top_k"]["default"] == 5  # DEFAULT_TOP_K
        assert props["top_k"]["minimum"] == 1
        assert props["top_k"]["maximum"] == 20

    @pytest.mark.asyncio
    async def test_list_schema(self, server_url: str) -> None:
        """The FR-1/FR-2 contract (lsb-0013-02): limit 1..20 (the default 20), offset ≥ 0.

        The schema does NOT declare the upper bound: the service checks it —
        otherwise limit=50 would give a schema-error instead of a soft
        refusal with a hint.
        """
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        props = tools["memory_list"].input_schema["properties"]
        assert props["limit"]["default"] == 20  # DEFAULT_LIST_LIMIT
        assert props["limit"]["minimum"] == 1
        assert props["limit"]["description"] == "Page size (1..20)"
        assert "maximum" not in props["limit"]
        assert props["offset"]["default"] == 0
        assert props["offset"]["minimum"] == 0

    @pytest.mark.asyncio
    async def test_get_schema_batch(self, server_url: str) -> None:
        """The FR-3 contract (lsb-0003): ids — a list of 1..20
        (MAX_GET_BATCH), id — an alias; query/chunk/limit — the chunk
        reading; F-13 (3.4.0) adds `budget_chars`; F-16 (3.4.0) — the
        neighborhood map `map*` — all optional."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        schema = tools["memory_get"].input_schema
        assert set(schema["properties"]) == {
            "ids", "id", "query", "chunk", "limit", "budget_chars",
            "map", "map_level", "map_limit", "map_offset",
        }
        assert schema["properties"]["map"]["default"] is False
        assert schema["properties"]["map_level"]["default"] == "auto"
        assert schema["properties"]["map_limit"]["default"] == 8
        assert schema["properties"]["map_offset"]["default"] == 0
        assert schema.get("required") is None
        ids = schema["properties"]["ids"]["anyOf"][0]
        assert ids["maxItems"] == 20  # MAX_GET_BATCH
        assert ids["minItems"] == 1

    @pytest.mark.asyncio
    async def test_save_update_schema(self, server_url: str) -> None:
        """The FR-4/FR-5 + M1/M2 contracts (3.4.0): the text maxLength — the
        MAX_NOTE_CHARS default (1500); text in save became optional (the
        default "") for the sake of the `notes` array (F-23, item 3) —
        1..SAVE_NOTES_MAX (20) self-sufficient notes by one call, save has
        no required arguments; title (Phase 11, decision no. 9) — optional
        in the schema: the refusal belongs to the service (fail+hint "set a
        title ≤5 words"), not the schema. lsb-0004-01: text in
        memory_update is optional — only id is required.
        """
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        save_schema = tools["memory_save"].input_schema
        save_text = save_schema["properties"]["text"]
        # 3.4.1 (LSBN-T-26): the maxLength — from the environment settings
        assert save_text["maxLength"] == get_settings().max_note_chars
        assert save_text["default"] == ""  # text is optional (M2: notes)
        assert save_schema.get("required") is None  # text or notes — either
        notes = save_schema["properties"]["notes"]["anyOf"][0]
        assert notes["type"] == "array"
        assert notes["minItems"] == 1
        assert notes["maxItems"] == 20  # SAVE_NOTES_MAX
        assert tools["memory_update"].input_schema["required"] == ["id"]
        assert save_schema["properties"]["title"]["default"] is None
        assert tools["memory_update"].input_schema["properties"]["title"]["default"] is None

    @pytest.mark.asyncio
    async def test_namespace_params_in_schemas(self, server_url: str) -> None:
        """§5.7: namespace in save/update (the save default), search/list +
        namespace_exact; delete without a namespace (by id)."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        assert tools["memory_save"].input_schema["properties"]["namespace"]["default"] is None
        assert tools["memory_update"].input_schema["properties"]["namespace"]["default"] is None
        srch = tools["memory_search"].input_schema["properties"]
        assert srch["namespace"]["default"] is None
        assert srch["namespace_exact"]["default"] is False
        lst = tools["memory_list"].input_schema["properties"]
        assert lst["namespace"]["default"] is None
        assert lst["namespace_exact"]["default"] is False
        assert "namespace" not in tools["memory_delete"].input_schema["properties"]
        assert "namespace" not in tools["memory_get"].input_schema["properties"]

    @pytest.mark.asyncio
    async def test_memory_save_default_namespace_in_schema(self, server_url: str) -> None:
        """No. 28: the `namespace` default in the save schema — None (not
        "default"): "not passed" is distinguishable from an explicit node
        and gives the node hint."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        namespace = tools["memory_save"].input_schema["properties"]["namespace"]
        assert namespace["default"] is None

    @pytest.mark.asyncio
    async def test_search_schema_mode(self, server_url: str) -> None:
        """FR-3.1: mode in the memory_search schema, the 'semantic' default, optional."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        schema = tools["memory_search"].input_schema
        assert schema["required"] == ["query"]  # mode is not required
        assert schema["properties"]["mode"]["default"] == "semantic"

    @pytest.mark.asyncio
    async def test_list_schema_detail(self, server_url: str) -> None:
        """FR-4.1: detail in the memory_list schema; F-13 (3.4.0): the 'titles' default."""
        async with connect(server_url) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        props = tools["memory_list"].input_schema["properties"]
        assert props["detail"]["default"] == "titles"


class TestToolCalls:
    @pytest.mark.asyncio
    async def test_schema_rejects_empty_query(self, server_url: str) -> None:
        """The schema constraints really reject the garbage arguments."""
        async with connect(server_url) as session:
            call = await session.call_tool("memory_search", {"query": ""})
        assert call.is_error is True
        assert "string_too_short" in call.content[0].text

    @pytest.mark.asyncio
    async def test_schema_rejects_too_long_note(self, server_url: str) -> None:
        async with connect(server_url) as session:
            call = await session.call_tool("memory_save", {"text": "x" * 36000})
        assert call.is_error is True
        assert "string_too_long" in call.content[0].text

    @pytest.mark.asyncio
    async def test_note_over_soft_limit_soft_fail_with_hint(
        self, server_url: str
    ) -> None:
        """LSBN-S-1 + M2: a note longer than the soft limit (from the env) is
        refused softly, with a hint (the limit + the actual length + the
        splitting rule). Over the scalar `text` the path is unreachable (the
        schema carries the limit maxLength — M1), so an element of the
        `notes` array (the elements have no maxLength): {stored: false,
        hint} at THIS element, the neighbor is saved."""
        limit = get_settings().max_note_chars
        async with connect(server_url) as session:
            call = await session.call_tool(
                "memory_save",
                {"notes": [
                    {"text": "x" * (limit + 1), "title": "Слишком длинная заметка"},
                    {"text": "короткая заметка рядом с длинной", "title": "Короткая"},
                ]},
            )
        assert call.is_error is False
        body = call.structured_content
        assert body["stored_count"] == 1
        assert body["notes"][0]["stored"] is False
        assert f"{limit}-character note limit" in body["notes"][0]["hint"]
        assert f"{limit + 1} characters" in body["notes"][0]["hint"]
        assert body["notes"][1]["stored"] is True

    @pytest.mark.asyncio
    async def test_schema_rejects_too_many_ids(self, server_url: str) -> None:
        async with connect(server_url) as session:
            call = await session.call_tool("memory_get", {"ids": list(range(1, 30))})
        assert call.is_error is True
        assert "too_long" in call.content[0].text or "too_many" in call.content[0].text


class TestTokenNegatives:
    @pytest.mark.asyncio
    async def test_initialize_without_token_fails(self, server_url: str) -> None:
        """An MCP client without a token does not pass even initialize (HTTP 401)."""
        with pytest.raises(BaseException) as exc_info:
            async with connect(server_url, token=None) as session:
                await session.list_tools()
        assert _has_mcp_error(exc_info.value)

    def test_raw_initialize_without_token_401(self, server_url: str) -> None:
        """A raw JSON-RPC initialize without a token → 401 (not a JSON-RPC answer)."""
        response = httpx.post(
            f"{server_url}/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "raw-test", "version": "0"},
                },
            },
            headers={"Accept": "application/json, text/event-stream"},
        )
        assert response.status_code == 401
        assert response.json() == {"detail": "Unauthorized"}

    def test_raw_initialize_with_wrong_token_401(self, server_url: str) -> None:
        response = httpx.post(
            f"{server_url}/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={
                "Authorization": "Bearer wrong",
                "Accept": "application/json, text/event-stream",
            },
        )
        assert response.status_code == 401


class TestCustomMcpPath:
    @pytest.mark.asyncio
    async def test_handshake_on_custom_path(self, custom_path_url: str) -> None:
        """The MCP_PATH from the env really changes the endpoint path (§8)."""
        async with connect(custom_path_url, path="/memory") as session:
            tools = await session.list_tools()
        assert {tool.name for tool in tools.tools} == TOOL_NAMES

    def test_default_path_absent_on_custom_server(self, custom_path_url: str) -> None:
        """/mcp on a server with MCP_PATH=/memory — 404 with the correct token."""
        response = httpx.post(
            f"{custom_path_url}/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "Accept": "application/json, text/event-stream",
            },
        )
        assert response.status_code == 404


def _has_mcp_error(exc: BaseException) -> bool:
    """The exception tree has an MCP transport error (HTTP 401)."""
    if type(exc).__name__ == "MCPError":
        return True
    subs = getattr(exc, "exceptions", None)
    if subs:
        return any(_has_mcp_error(sub) for sub in subs)
    return False

async def _saved_id(
    session: ClientSession, text: str, title: str = "Тестовая заметка"
) -> int:
    """An E2E helper: save a note with a valid title (decision no. 9) and return the id."""
    call = await session.call_tool("memory_save", {"text": text, "title": title})
    assert call.is_error is False, call.content
    content = call.structured_content
    assert content["stored"] is True
    assert content["summary_pending"] is True  # the summarization mode
    return content["id"]


class TestMemoryFlow:
    """An E2E over the live server: the full CRUD + the search via an MCP client."""

    marker = f"genmarker-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_save_get_roundtrip(self, server_url: str) -> None:
        text = f"{self.marker}: деплой TaskFlow прошёл 2026-08-29"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text)
            got = (await session.call_tool("memory_get", {"ids": [note_id]})).structured_content
        note = got["notes"][0]
        assert note["id"] == note_id
        assert note["text"] == text
        assert note["created_at"].endswith("Z") and note["updated_at"].endswith("Z")
        # The compact Phase 9 contract: get — a whitelist of five fields (+namespace Phase 10).
        assert set(note) == {"id", "text", "chars", "created_at", "updated_at", "namespace", "expires_at", "comment"}
        assert note["chars"] == len(text)  # lsb-0010-04: the full text volume
        assert note["namespace"] == "default"  # a save without a node → default (§5.7)
        assert "title" not in note  # Phase 11: get without a title (the full text is there)

    @pytest.mark.asyncio
    async def test_single_id_alias(self, server_url: str) -> None:
        text = f"{self.marker}: алиас одиночного id"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text)
            got = (await session.call_tool("memory_get", {"id": note_id})).structured_content
        assert got["notes"][0]["id"] == note_id

    @pytest.mark.asyncio
    async def test_chunk_read_by_index(self, chunk_url: str) -> None:
        """lsb-0003: memory_get with chunk=N returns the note chunks (a list)."""
        text = f"{self.marker}: " + ("длинный текст заметки для нескольких чанков " * 25)
        async with connect(chunk_url) as session:
            note_id = await _saved_id(session, text, title="Чанк чтение")
            got = (
                await session.call_tool("memory_get", {"id": note_id, "chunk": 0})
            ).structured_content
        assert got["chunks"]
        assert got["chunks"][0]["chunk_index"] == 0
        assert got["total_chunks"] >= 1
        assert "chars" in got

    @pytest.mark.asyncio
    async def test_get_without_chunk_stays_full_note(self, server_url: str) -> None:
        """The backward compatibility (FR-1): without query/chunk — the whole note."""
        text = f"{self.marker}: по-прежнему целиком"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text)
            got = (
                await session.call_tool("memory_get", {"ids": [note_id]})
            ).structured_content
        assert got["notes"][0]["id"] == note_id

    @pytest.mark.asyncio
    async def test_chunk_read_multi_id_refused(self, server_url: str) -> None:
        """A chunk read over several ids — a soft refusal (ids+chunks)."""
        async with connect(server_url) as session:
            got = (
                await session.call_tool("memory_get", {"ids": [1, 2], "chunk": 0})
            ).structured_content
        assert got["chunks"] == []
        assert "single id" in got["hint"]

    @pytest.mark.asyncio
    async def test_limit_without_query_refused(self, server_url: str) -> None:
        """A limit without query/chunk — a soft refusal."""
        async with connect(server_url) as session:
            got = (
                await session.call_tool("memory_get", {"id": 1, "limit": 3})
            ).structured_content
        assert got["chunks"] == []
        assert "limit" in got["hint"]

    @pytest.mark.asyncio
    async def test_query_and_chunk_refused(self, server_url: str) -> None:
        """query + chunk together — a soft refusal (a hint)."""
        async with connect(server_url) as session:
            got = (
                await session.call_tool(
                    "memory_get", {"id": 1, "query": "x", "chunk": 0}
                )
            ).structured_content
        assert got["chunks"] == []
        assert "not both" in got["hint"]

    @pytest.mark.asyncio
    async def test_search_returns_no_full_text(self, server_url: str) -> None:
        """FR-1 (Phase 9): compact hits without a snippet/the scores; the
        warning is cut off. F-13 (3.4.0): the default — the headers {id,
        title, namespace, chars, score}."""
        text = f"{self.marker}: квантовый кулер в стойке 192.168.7.7"
        async with connect(server_url) as session:
            await _saved_id(session, text)
            found = (await session.call_tool(
                "memory_search", {"query": "квантовый кулер"}
            )).structured_content
        # The test environment without semantics; the headers without a
        # summary — we pick the hit by the full text volume (chars = the len
        # of our note text).
        hit = next(r for r in found["results"] if r["chars"] == len(text))
        assert set(hit) == {
            "id", "title", "namespace", "chars", "score",
        }  # F-13: the headers instead of the summaries; the title is a soft key
        assert hit["chars"] == len(text)  # lsb-0010-04: chars — the full text
        assert hit["title"] == "Тестовая заметка"  # the title — the soft key of the headers
        assert hit["namespace"] == "default"
        assert "snippet" not in hit
        assert "cosine" not in hit
        assert "rrf_score" not in hit  # the output has score (rounded), not rrf_score
        assert "summary" not in hit  # the summary — by a point read over the id
        assert "summary_status" not in hit
        assert "author" not in hit
        assert "text" not in hit
        assert "warning" not in found  # the warning is cut off even at a degradation

    @pytest.mark.asyncio
    async def test_list_default_shows_titles_only(self, server_url: str) -> None:
        """F-13 (3.4.0): the default listing detail — titles (compact)."""
        async with connect(server_url) as session:
            await _saved_id(session, f"{self.marker}: для списка")
            listed = (await session.call_tool(
                "memory_list", {"limit": 5}
            )).structured_content
        assert listed["total"] >= 1
        assert listed["items"]  # ours is among the first page
        for item in listed["items"]:
            assert set(item) == {"id", "title", "namespace"}  # F-13: titles
            assert "summary" not in item  # the summary — the explicit summaries detail
            assert "summary_status" not in item
            assert "author" not in item

    @pytest.mark.asyncio
    async def test_search_title_mode_finds_by_title(self, server_url: str) -> None:
        """FR-3.1/FR-2.1: mode='title' finds by the title substring (compact)."""
        title = f"Квантовый кулер {self.marker}"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, f"{self.marker}: текст для title-поиска", title=title)
            found = (await session.call_tool(
                "memory_search", {"query": "квантовый", "mode": "title"}
            )).structured_content
        hit = next(r for r in found["results"] if r["id"] == note_id)
        # the title contract FR-2.2: score instead of created_at/updated_at
        assert set(hit) == {"id", "title", "namespace", "summary", "score"}
        assert hit["title"] == title
        assert hit["namespace"] == "default"
        assert "created_at" not in hit

    @pytest.mark.asyncio
    async def test_search_semantic_mode_headers(self, server_url: str) -> None:
        """FR-3.2: mode='semantic' explicitly — the F-13 (3.4.0) default headers."""
        text = f"{self.marker}: семантический режим явно"
        async with connect(server_url) as session:
            await _saved_id(session, text)
            found = (await session.call_tool(
                "memory_search", {"query": "семантический режим", "mode": "semantic"}
            )).structured_content
        hit = next(r for r in found["results"] if r["chars"] == len(text))
        assert set(hit) == {"id", "title", "namespace", "chars", "score"}
        assert "summary" not in hit
        assert "created_at" not in hit

    @pytest.mark.asyncio
    async def test_search_invalid_mode_soft_fail(self, server_url: str) -> None:
        """FR-3.4: an unknown mode — a soft refusal with a hint of the available modes."""
        async with connect(server_url) as session:
            found = (await session.call_tool(
                "memory_search", {"query": "что-то", "mode": "hybrid"}
            )).structured_content
        assert found["results"] == []
        assert "semantic" in found["hint"] and "title" in found["hint"]

    @pytest.mark.asyncio
    async def test_list_titles_detail_compact(self, server_url: str) -> None:
        """FR-4.1: detail='titles' — compact (id, title, namespace), no summary."""
        async with connect(server_url) as session:
            await _saved_id(session, f"{self.marker}: для titles-листинга")
            listed = (await session.call_tool(
                "memory_list", {"limit": 5, "detail": "titles"}
            )).structured_content
        assert listed["total"] >= 1
        assert listed["items"]
        for item in listed["items"]:
            assert set(item) == {"id", "title", "namespace"}
            assert "summary" not in item
            assert "created_at" not in item

    @pytest.mark.asyncio
    async def test_list_summaries_detail_unchanged(self, server_url: str) -> None:
        """FR-4.2: detail='summaries' — as it is now (the full compact contract)."""
        async with connect(server_url) as session:
            await _saved_id(session, f"{self.marker}: для summaries-листинга")
            listed = (await session.call_tool(
                "memory_list", {"limit": 5, "detail": "summaries"}
            )).structured_content
        assert listed["total"] >= 1
        for item in listed["items"]:
            assert set(item) == {
                "id", "summary", "chars", "created_at", "updated_at", "namespace", "title",
                "expires_at",  # lsb-0004-02
            }

    @pytest.mark.asyncio
    async def test_list_invalid_detail_soft_fail(self, server_url: str) -> None:
        """FR-4.1: an unknown detail — a soft refusal with a hint of the available forms."""
        async with connect(server_url) as session:
            listed = (await session.call_tool(
                "memory_list", {"limit": 5, "detail": "full"}
            )).structured_content
        assert listed["items"] == [] and listed["total"] == 0
        assert "summaries" in listed["hint"] and "titles" in listed["hint"]

    @pytest.mark.asyncio
    async def test_update_full_rewrite(self, server_url: str) -> None:
        async with connect(server_url) as session:
            note_id = await _saved_id(
                session, f"{self.marker}: старый текст для апдейта"
            )
            updated = (await session.call_tool("memory_update", {
                "id": note_id, "text": f"{self.marker}: новый полный текст",
            })).structured_content
            assert updated == {"id": note_id, "updated": True}
            assert "summary_pending" not in updated
            got = (await session.call_tool("memory_get", {"ids": [note_id]})).structured_content
        assert got["notes"][0]["text"] == f"{self.marker}: новый полный текст"

    @pytest.mark.asyncio
    async def test_delete_is_soft(self, server_url: str) -> None:
        async with connect(server_url) as session:
            note_id = await _saved_id(session, f"{self.marker}: на удаление")
            deleted = (await session.call_tool("memory_delete", {"id": note_id})).structured_content
            assert deleted == {"id": note_id, "deleted": True}
            got = (await session.call_tool("memory_get", {"ids": [note_id]})).structured_content
            listed = (await session.call_tool("memory_list", {})).structured_content
        # The soft answer: the deleted one is visible neither in get nor in list (rowcount-wise trash).
        assert got["notes"] == []
        assert all(item["id"] != note_id for item in listed["items"])

    @pytest.mark.asyncio
    async def test_soft_answers_for_missing_ids(self, server_url: str) -> None:
        """FR-3/FR-5/FR-6: unknown ids — soft answers, not errors."""
        async with connect(server_url) as session:
            got = (await session.call_tool("memory_get", {"ids": [10**9]})).structured_content
            assert got["notes"] == [] and got["hint"]
            upd = (await session.call_tool(
                "memory_update", {"id": 10**9, "text": "_body_"}
            )).structured_content
            assert upd["updated"] is False and upd["hint"]
            dele = (await session.call_tool(
                "memory_delete", {"id": 10**9}
            )).structured_content
            assert dele["deleted"] is False and dele["hint"]

    @pytest.mark.asyncio
    async def test_empty_search_gives_hint(self, server_url: str) -> None:
        async with connect(server_url) as session:
            found = (await session.call_tool(
                "memory_search", {"query": "неттакогословафффф"}
            )).structured_content
        assert found["results"] == []
        assert "rephrase" in found["hint"]
        assert "warning" not in found

    @pytest.mark.asyncio
    async def test_save_duplicate_compact_answer(self, server_url: str) -> None:
        """A duplicate via MCP: the id of the existing one, stored=false, a hint; text/duplicated cut off."""
        text = f"{self.marker}: дубль через повторный save"
        async with connect(server_url) as session:
            first = (await session.call_tool(
                "memory_save", {"text": text, "title": "Дубль тест"}
            )).structured_content
            assert first["stored"] is True
            second = (await session.call_tool(
                "memory_save", {"text": text, "title": "Дубль тест"}
            )).structured_content
        assert second["id"] == first["id"]
        assert second["stored"] is False
        assert second["hint"] == DEDUP_HINT  # verbatim — the service constant
        assert "text" not in second
        assert "duplicated" not in second

    @pytest.mark.asyncio
    async def test_list_beyond_total_gives_page_hint(self, server_url: str) -> None:
        """offset >= total: an empty page + the canonical service hint.

        lsb-0013-02: the page fields are always there, a "+N more" is NOT
        added to this hint (there is exactly one output hint).
        """
        async with connect(server_url) as session:
            listed = (await session.call_tool(
                "memory_list", {"limit": 1, "offset": 10**9}
            )).structured_content
        assert set(listed) == {
            "items", "total", "has_more", "next_offset", "next_cursor", "hint"
        }
        assert listed["items"] == []
        assert listed["has_more"] is False
        assert listed["next_offset"] is None and listed["next_cursor"] is None
        assert listed["hint"] == (
            "page beyond the memory: offset ≥ total; reduce offset"
        )

    @pytest.mark.asyncio
    async def test_get_partial_batch_keeps_request_order(self, server_url: str) -> None:
        """A partial batch: a missing id falls out silently, the order — as in the request."""
        first_text = f"{self.marker}: batch первая заметка"
        second_text = f"{self.marker}: batch вторая заметка"
        async with connect(server_url) as session:
            id1 = await _saved_id(session, first_text)
            id2 = await _saved_id(session, second_text)
            got = (await session.call_tool(
                "memory_get", {"ids": [id1, 10**9, id2]}
            )).structured_content
        notes = got["notes"]
        assert [note["id"] for note in notes] == [id1, id2]  # the request order
        # F-13 (3.4.0): a batch — the headers; the full text volume confirms
        # the order the same way the text used to.
        assert [note["chars"] for note in notes] == [
            len(first_text), len(second_text),
        ]
        assert all("text" not in note for note in notes)
        assert "hint" not in got  # a successful answer — without a hint (Phase 9)

    @pytest.mark.asyncio
    async def test_memory_save_similar_in_response(self, server_url: str) -> None:
        """No. 30: save delivers `similar` with the id of a lexically close
        note next to id/stored/summary_pending; the note itself is created."""
        first_text = f"{self.marker}: реестр зарплат СУБО и чек-лист деплоя"
        second_text = f"{self.marker}: реестр зарплат СУБО, чек-лист деплоя и контакты"
        async with connect(server_url) as session:
            first = (await session.call_tool(
                "memory_save", {"text": first_text, "title": "СУБО реестр"}
            )).structured_content
            assert first["stored"] is True
            second = (await session.call_tool(
                "memory_save", {"text": second_text, "title": "СУБО реестр"}
            )).structured_content
        assert second["stored"] is True
        assert second["id"] != first["id"]
        assert {"id", "stored", "summary_pending"} <= set(second)
        assert first["id"] in [item["id"] for item in second["similar"]]


class TestTitleMCP:
    """Phase 11 (decision no. 9): the title in save/update and the outputs — over the live server.

    A save without a title / with one longer than 5 words — fail+hint "set a
    title ≤5 words", the note is not created; the title in search/list; in
    get — NO; update — a valid one is overwritten, at absence it is kept.
    """

    marker = f"titlemarker-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_save_without_title_fails_with_hint(self, server_url: str) -> None:
        """A save without a title → fail+hint, the note is NOT created."""
        async with connect(server_url) as session:
            before = (await session.call_tool(
                "memory_list", {"limit": 1}
            )).structured_content
            saved = (await session.call_tool(
                "memory_save", {"text": f"{self.marker}: заметка без названия"}
            )).structured_content
            after = (await session.call_tool(
                "memory_list", {"limit": 1}
            )).structured_content
        assert saved == {"stored": False, "hint": "set a title ≤5 words"}
        assert after["total"] == before["total"]  # the note is not created

    @pytest.mark.asyncio
    async def test_save_too_long_title_fails_with_hint(self, server_url: str) -> None:
        """6 words (> TITLE_MAX_WORDS) → fail+hint, the note is NOT created."""
        async with connect(server_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": f"{self.marker}: длинное название",
                                "title": "раз два три четыре пять шесть"}
            )).structured_content
        assert saved == {"stored": False, "hint": "set a title ≤5 words"}

    @pytest.mark.asyncio
    async def test_save_five_word_title_stored_and_visible(self, server_url: str) -> None:
        """5 words — the validity boundary: saved, the title is visible in list."""
        text = f"{self.marker}: пять слов в названии"
        async with connect(server_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": text, "title": "раз два три четыре пять"}
            )).structured_content
            assert saved["stored"] is True
            listed = (await session.call_tool(
                "memory_list", {"limit": 20}
            )).structured_content
        item = next(i for i in listed["items"] if i["id"] == saved["id"])
        assert item["title"] == "раз два три четыре пять"

    @pytest.mark.asyncio
    async def test_update_title_overwrite_and_keep(self, server_url: str) -> None:
        """update: a title overwrites; without a title — the former one stays."""
        async with connect(server_url) as session:
            note_id = await _saved_id(
                session, f"{self.marker}: апдейт названия", title="Первое название"
            )
            upd = (await session.call_tool(
                "memory_update", {"id": note_id,
                                  "text": f"{self.marker}: апдейт с названием",
                                  "title": "Второе название"}
            )).structured_content
            assert upd == {"id": note_id, "updated": True}
            listed = (await session.call_tool(
                "memory_list", {"limit": 20}
            )).structured_content
            upd2 = (await session.call_tool(
                "memory_update", {"id": note_id,
                                  "text": f"{self.marker}: апдейт без названия"}
            )).structured_content
            assert upd2 == {"id": note_id, "updated": True}
            listed2 = (await session.call_tool(
                "memory_list", {"limit": 20}
            )).structured_content
        item = next(i for i in listed["items"] if i["id"] == note_id)
        assert item["title"] == "Второе название"  # the overwrite
        item2 = next(i for i in listed2["items"] if i["id"] == note_id)
        assert item2["title"] == "Второе название"  # not passed — the former one

    @pytest.mark.asyncio
    async def test_update_too_long_title_fails(self, server_url: str) -> None:
        """An update with an invalid title → a soft refusal + a hint; the note is untouched."""
        async with connect(server_url) as session:
            note_id = await _saved_id(
                session, f"{self.marker}: апдейт плохого названия"
            )
            upd = (await session.call_tool(
                "memory_update", {"id": note_id,
                                  "text": f"{self.marker}: не должно записаться",
                                  "title": "раз два три четыре пять шесть"}
            )).structured_content
            listed = (await session.call_tool(
                "memory_list", {"limit": 20}
            )).structured_content
        assert upd["updated"] is False
        assert upd["hint"] == "set a title ≤5 words"
        item = next(i for i in listed["items"] if i["id"] == note_id)
        # The note is untouched: the invalid title was not written (the default one is in place).
        assert item["title"] == "Тестовая заметка"

    @pytest.mark.asyncio
    async def test_get_note_has_no_title(self, server_url: str) -> None:
        """memory_get — WITHOUT a title (the context economy: the full text is there)."""
        async with connect(server_url) as session:
            note_id = await _saved_id(
                session, f"{self.marker}: get без названия"
            )
            got = (await session.call_tool(
                "memory_get", {"ids": [note_id]}
            )).structured_content
        assert "title" not in got["notes"][0]


class TestCommentSearchMCP:
    """no24-02 (3.2.0): a separate memory_comment_search tool — comments only.

    Not a memory_search mode: the results are not mixed with the semantic
    search; the output is compact ({id, title, namespace, comment,
    updated_at}); an invalid updated_after and an unknown node — a soft
    refusal with a hint.
    """

    marker = f"csearch-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_memory_comment_search_tool(self, server_url: str) -> None:
        """The tool is registered, compact; an invalid updated_after/node → a hint."""
        text = f"{self.marker}: заметка для отдельного поиска пометок"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text, title="Пометки поиск")
            comment = f"{self.marker} пригодится к задаче"
            await session.call_tool(
                "memory_update", {"id": note_id, "comment": comment}
            )
            found = (await session.call_tool(
                "memory_comment_search", {"query": self.marker}
            )).structured_content
            bad = (await session.call_tool(
                "memory_comment_search",
                {"query": self.marker, "updated_after": "за неделю"},
            )).structured_content
            unknown = (await session.call_tool(
                "memory_comment_search",
                {"query": self.marker, "namespace": "nope"},
            )).structured_content
        hit = next(r for r in found["results"] if r["id"] == note_id)
        assert set(hit) == {"id", "title", "namespace", "comment", "updated_at"}
        assert hit["comment"] == comment
        assert bad["results"] == [] and bad["hint"] == HINT_INVALID_UPDATED_AFTER
        assert unknown["results"] == [] and "nope" in unknown["hint"]

    @pytest.mark.asyncio
    async def test_memory_search_has_no_comment_mode(self, server_url: str) -> None:
        """The comments are a separate tool, not a mode: mode='comment' → a soft refusal."""
        async with connect(server_url) as session:
            found = (await session.call_tool(
                "memory_search", {"query": "тест", "mode": "comment"}
            )).structured_content
        assert found["results"] == []
        assert found["hint"] == HINT_INVALID_MODE


class TestCommentMCP:
    """no24-01 (3.2.0): `comment` — an edit/a write/a read, outside the listings and the search."""

    marker = f"commentmarker-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_memory_update_comment_and_get(self, server_url: str) -> None:
        """memory_update with a comment → {id, updated}; memory_get carries the comment."""
        text = f"{self.marker}: заметка для комментария"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text, title="Комментарий MCP")
            updated = (await session.call_tool(
                "memory_update", {"id": note_id, "comment": "пригодится к задаче X"}
            )).structured_content
            assert updated == {"id": note_id, "updated": True}
            got = (await session.call_tool(
                "memory_get", {"ids": [note_id]}
            )).structured_content
        note = got["notes"][0]
        assert note["comment"] == "пригодится к задаче X"
        assert note["text"] == text  # the text is not overwritten

    @pytest.mark.asyncio
    async def test_memory_save_comment_and_get(self, server_url: str) -> None:
        """memory_save accepts a comment right away."""
        text = f"{self.marker}: заметка с пометкой при записи"
        async with connect(server_url) as session:
            saved = (await session.call_tool("memory_save", {
                "text": text, "title": "Пометка при записи", "comment": "почему записал",
            })).structured_content
            assert saved["stored"] is True
            got = (await session.call_tool(
                "memory_get", {"ids": [saved["id"]]}
            )).structured_content
        assert got["notes"][0]["comment"] == "почему записал"

    @pytest.mark.asyncio
    async def test_memory_update_comment_too_long_hint(self, server_url: str) -> None:
        """251 chars → a soft refusal {id, updated: False, hint}, without an exception."""
        async with connect(server_url) as session:
            note_id = await _saved_id(session, f"{self.marker}: лимит пометки")
            upd = (await session.call_tool("memory_update", {
                "id": note_id, "comment": "х" * 251,
            })).structured_content
            got = (await session.call_tool(
                "memory_get", {"ids": [note_id]}
            )).structured_content
        assert upd == {
            "id": note_id, "updated": False,
            "hint": "comment: up to 250 characters, got 251",
        }
        assert got["notes"][0]["comment"] is None  # the note is untouched

    @pytest.mark.asyncio
    async def test_memory_get_has_no_comment_in_chunk_mode(self, chunk_url: str) -> None:
        """The chunk mode of memory_get does not return the comment (chunks are there)."""
        text = f"{self.marker}: " + ("длинный текст для чанков " * 30)
        async with connect(chunk_url) as session:
            note_id = await _saved_id(session, text, title="Чанк и комментарий")
            await session.call_tool(
                "memory_update", {"id": note_id, "comment": "не в чанках"}
            )
            got = (await session.call_tool(
                "memory_get", {"id": note_id, "chunk": 0}
            )).structured_content
        assert got["chunks"]
        assert "comment" not in got
        assert all("comment" not in chunk for chunk in got["chunks"])

    @pytest.mark.asyncio
    async def test_memory_list_and_search_have_no_comment(self, server_url: str) -> None:
        """The listing (summaries/titles) and the semantic search do not carry the comment."""
        text = f"{self.marker}: заметка для листинга"
        async with connect(server_url) as session:
            note_id = await _saved_id(session, text, title="Листинг и пометка")
            await session.call_tool(
                "memory_update", {"id": note_id, "comment": "в листинг не идёт"}
            )
            listed = (await session.call_tool(
                "memory_list", {"limit": 5}
            )).structured_content
            titled = (await session.call_tool(
                "memory_list", {"limit": 5, "detail": "titles"}
            )).structured_content
            found = (await session.call_tool(
                "memory_search", {"query": self.marker}
            )).structured_content
        assert listed["items"] and titled["items"]
        for item in listed["items"] + titled["items"]:
            assert "comment" not in item
        for hit in found["results"]:
            assert "comment" not in hit


class TestNamespaceMCP:
    """Phase 10 (Step 3): the namespace parameters and memory_namespaces over the live server.
    An isolated DB (ns_url/ns_db) — the common memory of the other tests is not touched."""

    marker = f"nsmarker-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_save_into_registered_namespace(self, ns_url: str, ns_db: str) -> None:
        """A save with a registered node: stored=True, the label in the get output (§5.7)."""
        _register_namespace(ns_db, "work", "Рабочие заметки. Подпроекты — в листьях.")
        text = f"{self.marker}: деплой в work-узел"
        async with connect(ns_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": text, "title": "Деплой в work", "namespace": "work"}
            )).structured_content
            assert saved["stored"] is True
            got = (await session.call_tool(
                "memory_get", {"ids": [saved["id"]]}
            )).structured_content
        assert got["notes"][0]["namespace"] == "work"

    @pytest.mark.asyncio
    async def test_save_unregistered_namespace_fails_with_hint(
        self, ns_url: str, ns_db: str
    ) -> None:
        """A save into an unregistered node → fail + a hint (the client does not create nodes)."""
        async with connect(ns_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": f"{self.marker}: в неизвестный узел",
                                "title": "В неизвестный узел",
                                "namespace": "nope"}
            )).structured_content
        assert saved == {"stored": False, "hint": "namespace «nope» is not registered; create the missing domains via memory_namespace_create with a description from the purpose; up-to-date map — memory_namespaces"}

    @pytest.mark.asyncio
    async def test_search_unregistered_namespace_gives_hint(
        self, ns_url: str, ns_db: str
    ) -> None:
        async with connect(ns_url) as session:
            found = (await session.call_tool(
                "memory_search", {"query": "что угодно", "namespace": "nope"}
            )).structured_content
        assert found["results"] == []
        assert "nope" in found["hint"]

    @pytest.mark.asyncio
    async def test_list_namespace_filter(self, ns_url: str, ns_db: str) -> None:
        _register_namespace(ns_db, "work", "Рабочие заметки. Подпроекты — в листьях.")
        _register_namespace(ns_db, "projects", "Личные проекты. Сайт-резюме.")
        async with connect(ns_url) as session:
            await session.call_tool(
                "memory_save", {"text": f"{self.marker}: в work",
                                "title": "В work", "namespace": "work"}
            )
            await session.call_tool(
                "memory_save", {"text": f"{self.marker}: в projects",
                                "title": "В projects", "namespace": "projects"}
            )
            work = (await session.call_tool(
                "memory_list", {"namespace": "work", "limit": 5}
            )).structured_content
        assert all(item["namespace"] == "work" for item in work["items"])

    @pytest.mark.asyncio
    async def test_update_unregistered_namespace_fails(self, ns_url: str, ns_db: str) -> None:
        _register_namespace(ns_db, "work", "Рабочие заметки.")
        async with connect(ns_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": f"{self.marker}: к перемещению",
                                "title": "К перемещению"}
            )).structured_content
            upd = (await session.call_tool(
                "memory_update", {"id": saved["id"],
                                  "text": f"{self.marker}: новая", "namespace": "nope"}
            )).structured_content
        assert upd["updated"] is False
        assert "nope" in upd["hint"]

    @pytest.mark.asyncio
    async def test_update_moves_namespace(self, ns_url: str, ns_db: str) -> None:
        _register_namespace(ns_db, "work", "Рабочие заметки.")
        async with connect(ns_url) as session:
            saved = (await session.call_tool(
                "memory_save", {"text": f"{self.marker}: в default",
                                "title": "В default"}
            )).structured_content
            upd = (await session.call_tool(
                "memory_update", {"id": saved["id"],
                                  "text": f"{self.marker}: переехала", "namespace": "work"}
            )).structured_content
            got = (await session.call_tool(
                "memory_get", {"ids": [saved["id"]]}
            )).structured_content
        assert upd["updated"] is True
        assert got["notes"][0]["namespace"] == "work"

    @pytest.mark.asyncio
    async def test_memory_save_namespace_hint_in_response(
        self, ns_url: str, ns_db: str
    ) -> None:
        """No. 28: a save without a namespace carries `namespace_hint` next to
        id/stored, and the dedup `hint` of the foreign node is kept."""
        _register_namespace(ns_db, "noding", "Реестр зарплат СУБО и доступы")
        text = f"{self.marker}: реестр зарплат СУБО"
        async with connect(ns_url) as session:
            first = (await session.call_tool(
                "memory_save", {"text": text, "title": "СУБО реестр",
                                "namespace": "noding"}
            )).structured_content
            assert first["stored"] is True
            saved = (await session.call_tool(
                "memory_save", {"text": text, "title": "СУБО реестр"}
            )).structured_content
        assert {"id", "stored", "summary_pending"} <= set(saved)
        assert "noding" in saved["namespace_hint"]
        assert "noding" in saved["hint"]

    @pytest.mark.asyncio
    async def test_save_foreign_duplicate_gives_hint(self, ns_url: str, ns_db: str) -> None:
        """A verbatim duplicate in a foreign node: the write is not blocked, a hint (US-8)."""
        _register_namespace(ns_db, "work", "Рабочие заметки. Подпроекты — в листьях.")
        text = f"{self.marker}: дубль между узлами"
        async with connect(ns_url) as session:
            first = (await session.call_tool(
                "memory_save", {"text": text, "title": "Межузловой дубль",
                                "namespace": "work"}
            )).structured_content
            assert first["stored"] is True
            second = (await session.call_tool(
                "memory_save", {"text": text, "title": "Межузловой дубль"}
            )).structured_content
        assert second["stored"] is True
        assert "work" in second["hint"]

    @pytest.mark.asyncio
    async def test_memory_namespaces_registry(self, ns_url: str, ns_db: str) -> None:
        """memory_namespaces: the compact contract (§5.7) + promotion_candidates."""
        _register_namespace(ns_db, "work", "Рабочие заметки. Подпроекты — в листьях.")
        async with connect(ns_url) as session:
            registry = (await session.call_tool("memory_namespaces", {})).structured_content
        paths = {node["path"] for node in registry["namespaces"]}
        nsmap = {node["path"]: node for node in registry["namespaces"]}
        assert "default" in paths and "work" in paths
        assert set(nsmap["work"]) == {
            "path", "description", "status", "notes_count",
            "subtree_count", "updated_at",
        }
        assert nsmap["work"]["status"] == "confirmed"
        assert nsmap["work"]["description"] == "Рабочие заметки. Подпроекты — в листьях."
        # promotion_candidates: the growing groups of default notes with a
        # common hint (Step 5): an aggregation over the live DB, not yet run
        # through the judge.
        _seed_default_group(ns_db, "work", "subo", 15)
        async with connect(ns_url) as session:
            registry = (await session.call_tool("memory_namespaces", {})).structured_content
        assert registry["promotion_candidates"] == [
            {"domain": "work", "subdomain": "subo", "count": 15}
        ]


class TestNamespaceCreateMCP:
    """lsb-0005-05 (FR-6/FR-8): memory_namespace_create — the model creates a
    node of any level (1..3, including the roots) with a mandatory
    description, confirmed, a direct creation (the judge is not called).
    The refusals (a duplicate / a missing parent / an invalid path / an
    empty description) — a soft fail + a hint. A separate process from
    save: save does not create nodes."""

    marker = f"nscreate-{uuid.uuid4().hex[:8]}"

    @pytest.mark.asyncio
    async def test_create_root_depth1(self, ns_url: str) -> None:
        """A depth 1 root is created confirmed with a mandatory description."""
        path = f"{self.marker}"
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": path, "description": "Созданный моделью корень. Домен теста."},
            )).structured_content
        assert res["created"] is True
        assert res["path"] == path
        assert res["status"] == "confirmed"
        assert res["description"] == "Созданный моделью корень. Домен теста."

    @pytest.mark.asyncio
    async def test_create_depth2_and_depth3(self, ns_url: str) -> None:
        """A depth 2 subdomain and a depth 3 section (the parents are created first)."""
        root = f"{self.marker}2"
        async with connect(ns_url) as session:
            root_res = (await session.call_tool(
                "memory_namespace_create",
                {"path": root, "description": "Корень для глубины."},
            )).structured_content
            assert root_res["created"] is True
            sub = (await session.call_tool(
                "memory_namespace_create",
                {"path": f"{root}/sub", "description": "Поддомен глубины 2."},
            )).structured_content
            assert sub["created"] is True
            assert sub["path"] == f"{root}/sub"
            leaf = (await session.call_tool(
                "memory_namespace_create",
                {"path": f"{root}/sub/leaf", "description": "Раздел глубины 3."},
            )).structured_content
        assert leaf["created"] is True
        assert leaf["path"] == f"{root}/sub/leaf"

    @pytest.mark.asyncio
    async def test_create_rejects_default_nesting(self, ns_url: str) -> None:
        """default/x — an invalid path: a soft refusal with a hint."""
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": "default/x", "description": "Вложенность под default."},
            )).structured_content
        assert res["created"] is False
        assert "default" in res["hint"]

    @pytest.mark.asyncio
    async def test_create_rejects_missing_parent(self, ns_url: str) -> None:
        """A missing depth 2 parent → a soft refusal with a hint."""
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": f"{self.marker}-nope/sub",
                 "description": "Лист без корня."},
            )).structured_content
        assert res["created"] is False
        assert "parent" in res["hint"]

    @pytest.mark.asyncio
    async def test_create_duplicate_fails_with_hint(self, ns_url: str) -> None:
        """A node duplicate → a soft refusal with a hint ("already registered")."""
        path = f"{self.marker}-dup"
        async with connect(ns_url) as session:
            first = (await session.call_tool(
                "memory_namespace_create",
                {"path": path, "description": "Первый раз."},
            )).structured_content
            assert first["created"] is True
            second = (await session.call_tool(
                "memory_namespace_create",
                {"path": path, "description": "Другое описание."},
            )).structured_content
        assert second["created"] is False
        assert "already" in second["hint"]

    @pytest.mark.asyncio
    async def test_create_rejects_empty_description(self, ns_url: str) -> None:
        """An empty/blank description → a soft refusal with a hint (the mandatory)."""
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": f"{self.marker}-empty", "description": ""},
            )).structured_content
        assert res["created"] is False
        assert "empty" in res["hint"]

    @pytest.mark.asyncio
    async def test_create_rejects_too_long_description(self, ns_url: str) -> None:
        """lsb-0005-08: >2 sentences (the description contract) → a soft refusal."""
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": f"{self.marker}-long",
                 "description": "Первое. Второе. Третье."},
            )).structured_content
        assert res["created"] is False
        assert "sentences" in res["hint"]

    @pytest.mark.asyncio
    async def test_create_rejects_depth4(self, ns_url: str) -> None:
        """A depth 4 (> MAX_DEPTH) → a soft refusal with a hint."""
        async with connect(ns_url) as session:
            res = (await session.call_tool(
                "memory_namespace_create",
                {"path": "a/b/c/d", "description": "Слишком глубоко."},
            )).structured_content
        assert res["created"] is False
        assert "levels" in res["hint"]

class TestNamespaceCreateAntiseonymy:
    """lsb-0005-06 (FR-6): the creation anti-synonymy — a cosine prefilter of
    the new node description against the thematic nodes of the registry. An
    in-process MCP with a deterministic HashEmbedder (live embeddings are
    unavailable in the units). A close description (>0.90) → a soft refusal
    "there is a similar one: <the nearest>" (1 nearest), the creation does
    not happen; an unlike one → a creation; a root is checked against the
    roots; an embedding failure → a creation (a degradation)."""

    marker = f"nsanti-{uuid.uuid4().hex[:8]}"

    @pytest.fixture
    def mcp_fake(self, test_env: dict[str, str]):
        """An in-process MCP over a test DB with a deterministic fake embedder."""
        from app.config import get_settings
        from app.services import Services
        from app.services.namespaces import NamespaceService
        from app.services.terms import TermsService
        from app.services.user_facts import UserFactsService
        from app.storage.db import init_db
        from app.transport.mcp import build_mcp
        from fakes import HashEmbedder

        settings = get_settings()
        init_db(settings)
        services = Services(
            notes=None,
            search=None,
            embedding=HashEmbedder(64),
            dedup=None,
            summary=None,
            judge=None,
            backup=None,
            namespaces=NamespaceService(settings),
            classifier=None,
            promotion=None,
            user_facts=UserFactsService(settings, embedding=HashEmbedder(64)),
            terms=TermsService(settings, embedding=HashEmbedder(64)),
            links=None,
        )
        return build_mcp(settings, services)

    @pytest.fixture
    def mcp_fail(self, test_env: dict[str, str]):
        """An in-process MCP with a failed embedder (the NFR-3 degradation check)."""
        from app.config import get_settings
        from app.services import Services
        from app.services.namespaces import NamespaceService
        from app.services.terms import TermsService
        from app.services.user_facts import UserFactsService
        from app.storage.db import init_db
        from app.transport.mcp import build_mcp
        from fakes import FailingEmbedder

        settings = get_settings()
        init_db(settings)
        services = Services(
            notes=None,
            search=None,
            embedding=FailingEmbedder(),
            dedup=None,
            summary=None,
            judge=None,
            backup=None,
            namespaces=NamespaceService(settings),
            classifier=None,
            promotion=None,
            user_facts=UserFactsService(settings, embedding=FailingEmbedder()),
            terms=TermsService(settings, embedding=FailingEmbedder()),
            links=None,
        )
        return build_mcp(settings, services)

    @pytest.mark.asyncio
    async def test_similar_description_rejected_with_hint(self, mcp_fake) -> None:
        """A close description (>0.90) → a soft refusal: created False, a hint
        "there is a similar one: <the nearest>" (1 nearest), the creation
        does not happen."""
        await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work",
             "description": "Рабочие заметки. Подпроекты в листьях."},
        )
        res = (await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work2",
             "description": "Рабочие заметки. Подпроекты в листьях."},
        )).structured_content
        assert res == {"created": False, "hint": "there is a similar one: work"}

    @pytest.mark.asyncio
    async def test_unrelated_description_creates(self, mcp_fake) -> None:
        """An unlike description → the node is created."""
        await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work",
             "description": "Рабочие заметки. Подпроекты."},
        )
        res = (await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "finance",
             "description": "Личные финансы и бюджетирование."},
        )).structured_content
        assert res["created"] is True
        assert res["path"] == "finance"

    @pytest.mark.asyncio
    async def test_root_checked_against_roots_only(self, mcp_fake) -> None:
        """A root is checked against the roots: a similar LEAF does not block the root."""
        await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work",
             "description": "Рабочие заметки. Подпроекты."},
        )
        await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work/sub",
             "description": "Подпроекты финансового планирования."},
        )
        # A new root with a description identical to the work/sub leaf: a
        # root is checked only against the roots (work), the leaf is not
        # considered → it is created.
        res = (await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "finance",
             "description": "Подпроекты финансового планирования."},
        )).structured_content
        assert res["created"] is True
        assert res["path"] == "finance"

    @pytest.mark.asyncio
    async def test_leaf_compared_against_all_thematic(self, mcp_fake) -> None:
        """A leaf is checked against all the thematic nodes: a close root → a refusal."""
        await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work",
             "description": "Сервисы HR и зарплаты."},
        )
        res = (await mcp_fake.call_tool(
            "memory_namespace_create",
            {"path": "work/payroll",
             "description": "Сервисы HR и зарплаты."},
        )).structured_content
        assert res["created"] is False
        assert res["hint"] == "there is a similar one: work"

    @pytest.mark.asyncio
    async def test_embedding_failure_still_creates(self, mcp_fail) -> None:
        """An embedding failure → the prefilter is skipped: the creation happens (NFR-3)."""
        res = (await mcp_fail.call_tool(
            "memory_namespace_create",
            {"path": "work", "description": "Рабочие заметки."},
        )).structured_content
        assert res["created"] is True
        assert res["path"] == "work"


def _seed_default_group(
    db_path: str, domain: str, slug: str, count: int
) -> None:
    """Default notes with a ready markup (the trigger input is an SQL aggregation)."""
    with sqlite3.connect(db_path) as conn:
        for i in range(count):
            conn.execute(
                "INSERT INTO notes (text, summary, summary_status, namespace, "
                "hint_path, confidence, classified_at) "
                "VALUES (?, ?, 'ok', 'default', ?, 0.7, ?)",
                (f"mcp seed {i} про {slug}", f"суммари {i}", f"{domain}/{slug}",
                 "2026-09-03T00:00:00Z"),
            )


class TestFailLogging:
    """Pool 11: the tool refusals are observable in the logs (NFR-4) + a strict memory_get.

    A unit layer against an in-process MCP server: caplog catches the app
    logs in the same process (the e2e servers are subprocesses, their
    stdout does not get into caplog).
    """

    @pytest.fixture
    def mcp_inproc(self, test_env: dict[str, str]):
        """An in-process MCP server over a test DB (caplog sees its logs)."""
        from app.config import get_settings
        from app.services import build_services
        from app.storage.db import init_db
        from app.transport.mcp import build_mcp

        settings = get_settings()
        init_db(settings)
        services = build_services(settings)
        return build_mcp(settings, services)

    @pytest.mark.asyncio
    async def test_memory_get_rejects_ambiguous_input(self, mcp_inproc) -> None:
        """Both parameters (ids + id) → a loud call error, not a silent priority."""
        with pytest.raises(Exception) as exc_info:
            await mcp_inproc.call_tool("memory_get", {"ids": [1], "id": 1})
        # The SDK wraps ValueError into UnexpectedToolError; the cause is our ValueError.
        assert isinstance(exc_info.value.__cause__, ValueError)

    @pytest.mark.asyncio
    async def test_save_invalid_title_fail_logged(self, mcp_inproc, caplog) -> None:
        """A save with an invalid title: a fail log (failed=True, tool, latency), the answer unchanged."""
        with caplog.at_level(logging.INFO, logger="app"):
            result = await mcp_inproc.call_tool(
                "memory_save", {"text": "x", "title": "раз два три четыре пять шесть"}
            )
        assert result.structured_content == {
            "stored": False, "hint": "set a title ≤5 words",
        }
        fail = _tool_fail_records(caplog, "memory_save")
        assert fail
        assert fail[-1].reason == "set a title ≤5 words"
        assert fail[-1].latency_ms >= 0

    @pytest.mark.asyncio
    async def test_save_unregistered_namespace_fail_logged(self, mcp_inproc, caplog) -> None:
        """A save into an unregistered node: a fail log with the node name, the answer unchanged."""
        with caplog.at_level(logging.INFO, logger="app"):
            result = await mcp_inproc.call_tool(
                "memory_save", {"text": "x", "title": "В неизвестный узел",
                                "namespace": "nope"}
            )
        assert result.structured_content["stored"] is False
        assert "nope" in result.structured_content["hint"]
        fail = _tool_fail_records(caplog, "memory_save")
        assert fail
        assert "nope" in fail[-1].reason

    @pytest.mark.asyncio
    async def test_search_fail_logged(self, mcp_inproc, caplog) -> None:
        """A search into an unregistered node: a fail log (failed=True, tool, latency)."""
        with caplog.at_level(logging.INFO, logger="app"):
            result = await mcp_inproc.call_tool(
                "memory_search", {"query": "что угодно", "namespace": "nope"}
            )
        assert result.structured_content["results"] == []
        assert "nope" in result.structured_content["hint"]
        fail = _tool_fail_records(caplog, "memory_search")
        assert fail
        assert "nope" in fail[-1].reason
        assert fail[-1].latency_ms >= 0

    @pytest.mark.asyncio
    async def test_list_fail_logged(self, mcp_inproc, caplog) -> None:
        """A list into an unregistered node: a fail log (failed=True, tool, latency)."""
        with caplog.at_level(logging.INFO, logger="app"):
            result = await mcp_inproc.call_tool("memory_list", {"namespace": "nope"})
        assert result.structured_content["items"] == []
        assert "nope" in result.structured_content["hint"]
        fail = _tool_fail_records(caplog, "memory_list")
        assert fail
        assert "nope" in fail[-1].reason
        assert fail[-1].latency_ms >= 0

    @pytest.mark.asyncio
    async def test_namespace_create_fail_logged(self, mcp_inproc, caplog) -> None:
        """memory_namespace_create: a node duplicate and an empty description
        — a fail log, the answer {created: False, hint}, the node is not
        created twice."""
        with caplog.at_level(logging.INFO, logger="app"):
            first = await mcp_inproc.call_tool(
                "memory_namespace_create",
                {"path": "failns", "description": "Создан для проверки."},
            )
            duplicate = await mcp_inproc.call_tool(
                "memory_namespace_create",
                {"path": "failns", "description": "Дубль."},
            )
        assert first.structured_content["created"] is True
        assert first.structured_content["path"] == "failns"
        assert duplicate.structured_content == {
            "created": False, "hint": "node «failns» is already registered",
        }
        fail = _tool_fail_records(caplog, "memory_namespace_create")
        assert fail
        assert "already registered" in fail[-1].reason
        assert fail[-1].latency_ms >= 0


def _tool_fail_records(caplog, tool: str) -> list:
    """The caplog records: tool_call for this tool with failed=True."""
    return [
        r for r in caplog.records
        if getattr(r, "event", None) == "tool_call"
        and getattr(r, "tool", None) == tool
        and getattr(r, "failed", None) is True
    ]


class TestInstructionsBudget:
    """The §2 budget measurement: the namespace map in the instructions ≤ ~1300 tokens.
    We build the full instructions over a real registry (a unit, no network)."""

    def test_map_in_instructions_within_budget(self, test_env: dict[str, str]) -> None:
        from app.config import get_settings
        from app.services import build_services
        from app.services.namespaces import NamespaceService
        from app.storage.db import init_db
        from app.transport.mcp import build_instructions

        settings = get_settings()
        init_db(settings)
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки. Подпроекты — в листьях.")
        ns.create("projects", "Личные проекты. Сайт-резюме.")
        ns.create("work/sbos2020", "СУБО 2020: сервисы HR.")
        instructions = build_instructions(build_services(settings))
        assert SERVER_INSTRUCTIONS in instructions
        # Phase 11 (decision no. 9): the title rule is inlined into the instructions base.
        assert "title" in SERVER_INSTRUCTIONS
        assert "≤5 words" in SERVER_INSTRUCTIONS
        assert "- work: Рабочие заметки. Подпроекты — в листьях." in instructions
        assert "- projects: Личные проекты. Сайт-резюме." in instructions
        assert "- work/sbos2020: СУБО 2020: сервисы HR." in instructions
        # the §2 budget: a rough token estimate ≈ len/4; ~10 nodes are far
        # from ~1300 (the base alone is ~300 tokens).
        assert len(instructions.encode("utf-8")) / 4 <= 1300


    def test_instructions_have_no_russian(self, test_env: dict[str, str]) -> None:
        """LSBN-F-11 (f11-02): the injection statics are EN-only.

        The "EN-only" requirement concerns the STATIC parts: the core, the
        rules, the announce manifest, the logs section, the lifetime line
        and the tool description texts. The operator data — the node
        descriptions in the map (`_namespace_map`) and the skills announce
        lines — come from the DB and can be Russian: we do not touch them
        (see test_map_in_instructions_within_budget).
        """
        from app.transport.mcp import (
            server_instructions,
            _LOGS_SECTION,
            _NS_RULES,
            _NOTE_LIFETIME_SECTION,
            _SKILLS_ANNOUNCE_MORE,
            _SKILLS_ANNOUNCE_RULES,
        )

        static = (
            server_instructions(get_settings().max_note_chars),
            _NS_RULES,
            _LOGS_SECTION,
            _NOTE_LIFETIME_SECTION,
            _SKILLS_ANNOUNCE_RULES,
            _SKILLS_ANNOUNCE_MORE,
            *TOOL_DESCRIPTIONS.values(),
        )
        for text in static:
            assert not any("\u0400" <= char <= "\u04FF" for char in text), text[:80]

    def test_instructions_carry_english_default(self, test_env: dict[str, str]) -> None:
        """The node map carries the EN description of `default` and not the former RU default.

        No. 34 (3.2.0): the description is a model text, hence English; the
        line is taken from the registry as is, there is no second copy of
        the text in `mcp.py`.
        """
        from app.config import get_settings
        from app.services import build_services
        from app.storage.db import (
            DEFAULT_NAMESPACE_DESCRIPTION,
            DEFAULT_NAMESPACE_DESCRIPTION_LEGACY,
            init_db,
        )
        from app.transport.mcp import build_instructions

        settings = get_settings()
        init_db(settings)
        instructions = build_instructions(build_services(settings))
        assert f"- default: {DEFAULT_NAMESPACE_DESCRIPTION}" in instructions
        assert DEFAULT_NAMESPACE_DESCRIPTION_LEGACY not in instructions

    def test_instructions_carry_note_lifetime(self, test_env: dict[str, str]) -> None:
        """No. 46 (no46-02): the instructions carry the note lifetime line (a TTL).

        The model at the connection sees: what is passed (`expires_at` with
        the TTL examples), what LSB does (it deletes the note itself at the
        expiry) and that a note with a lifetime is not merged with the
        others. The line is impersonal — no names and no "operator".
        """
        from app.config import get_settings
        from app.services import build_services
        from app.storage.db import init_db
        from app.transport.mcp import _NOTE_LIFETIME_SECTION, build_instructions

        settings = get_settings()
        init_db(settings)
        instructions = build_instructions(build_services(settings))
        assert _NOTE_LIFETIME_SECTION in instructions
        assert "`expires_at`" in instructions
        assert "`memory_save`" in instructions
        for ttl in ("«1d»", "«2h»", "«30m»", "«45s»", "«2w»"):
            assert ttl in instructions
        assert "LSB deletes the note when it expires" in instructions
        assert "never merged with other notes" in instructions
        assert "operator" not in instructions.lower()

    def test_instructions_lifetime_is_the_tail(self, test_env: dict[str, str]) -> None:
        """The term order is fixed: "logs → lifetime", the lifetime is the last."""
        from app.config import get_settings
        from app.services import build_services
        from app.storage.db import init_db
        from app.transport.mcp import (
            _NOTE_LIFETIME_SECTION,
            _logs_section,
            _note_lifetime_section,
            build_instructions,
        )

        settings = get_settings()
        init_db(settings)
        services = build_services(settings)
        text = build_instructions(services, settings)
        lifetime = _note_lifetime_section(services, settings)
        assert lifetime == _NOTE_LIFETIME_SECTION
        # The whole tail: the logs section (if enabled) + the lifetime line.
        assert text.endswith(_logs_section(services, settings) + lifetime)
        logs = _logs_section(services, settings)
        if logs:
            assert text.index(logs) < text.index(lifetime)

    def test_instructions_lifetime_canon_verbatim(self) -> None:
        """The constant is the verbatim literal of the no46-02 brief canon."""
        from app.transport.mcp import _NOTE_LIFETIME_SECTION

        canon = (
            "\n\nNotes can carry a lifetime: pass `expires_at` (a TTL like «1d», «2h», "
            "«30m», «45s», «2w») to `memory_save` — LSB deletes the note when it "
            "expires. A note with a lifetime is never merged with other notes."
        )
        assert _NOTE_LIFETIME_SECTION == canon

    def test_instructions_lifetime_within_budget(self, test_env: dict[str, str]) -> None:
        """The lifetime line fits the §2 budget and does not displace the neighboring terms."""
        from app.config import get_settings
        from app.services import build_services
        from app.storage.db import init_db
        from app.transport.mcp import (
            _NS_RULES,
            _NOTE_LIFETIME_SECTION,
            build_instructions,
        )

        settings = get_settings()
        init_db(settings)
        instructions = build_instructions(build_services(settings))
        # The §2 budget (LSBN-F-11): a rough token estimate ≈ len/4, the 1300 limit.
        assert len(instructions.encode("utf-8")) / 4 <= 1300
        assert _NOTE_LIFETIME_SECTION in instructions
        # The line does not displace the namespace rules and the skills announce.
        assert _NS_RULES in instructions
        assert "Hierarchical namespaces are large sections" in instructions
        assert "Skills are stored procedures" in instructions
        assert len(_NOTE_LIFETIME_SECTION) <= 300


class TestFreshnessMCP:
    """no29-01: an invalid `updated_after` — a soft refusal with a hint (fail+hint)."""

    @pytest.mark.asyncio
    async def test_memory_search_invalid_updated_after_hint(
        self, server_url: str
    ) -> None:
        """Both modes: without an exception, with the single freshness hint."""
        async with connect(server_url) as session:
            for mode in ("semantic", "title"):
                found = (await session.call_tool(
                    "memory_search",
                    {"query": "что-то", "mode": mode, "updated_after": "за неделю"},
                )).structured_content
                assert found["results"] == []
                assert found["hint"] == HINT_INVALID_UPDATED_AFTER

    @pytest.mark.asyncio
    async def test_memory_list_invalid_updated_after_hint(
        self, server_url: str
    ) -> None:
        """The listing: an empty output with a hint (as an unknown detail)."""
        async with connect(server_url) as session:
            listed = (await session.call_tool(
                "memory_list", {"updated_after": "xx"}
            )).structured_content
        assert listed["items"] == [] and listed["total"] == 0
        assert listed["hint"] == HINT_INVALID_UPDATED_AFTER


class TestFreshnessBoundaryMCP:
    """No. 29 (FR-2.6): the `updated_after` boundary is INCLUSIVE over the
    whole MCP surface — the listing (`n.updated_at >= ?`) and the search
    (both sides of the hybrid: the FTS and the active vector candidate set).

    Why a separate check: the no. 29 acceptance sets a probe `updated_at`
    EQUAL to the boundary and expects it in the output. We go into our own
    node of an isolated DB and with `namespace_exact`: the freshness window
    fits one page, so the boundary itself is visible, not the tail of a
    long output; the text of both probes carries one marker, so without the
    filter the search would return both.
    """

    node = "freshness-check"
    boundary = "2001-01-01T00:00:00Z"
    stale = "2000-01-01T00:00:00Z"

    @staticmethod
    def _set_updated_at(db_path: str, note_id: int, stamp: str) -> None:
        """A direct updated_at edit (the FTS trigger — UPDATE OF text,title — does not fire)."""
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE notes SET updated_at = ? WHERE id = ?", (stamp, note_id)
            )

    async def _save_pair(
        self, session: ClientSession, marker: str
    ) -> tuple[int, int]:
        """Two probes in our own node: one lands exactly at the boundary, the other — earlier."""
        on_boundary = (await session.call_tool(
            "memory_save",
            {
                "text": f"{marker} заметка ровно на границе свежести",
                "title": "На границе",
                "namespace": self.node,
            },
        )).structured_content
        stale = (await session.call_tool(
            "memory_save",
            {
                "text": f"{marker} заметка заведомо раньше границы",
                "title": "Раньше границы",
                "namespace": self.node,
            },
        )).structured_content
        assert on_boundary["stored"] is True and stale["stored"] is True
        return on_boundary["id"], stale["id"]

    @pytest.mark.asyncio
    async def test_memory_list_keeps_the_note_updated_at_the_boundary(
        self, ns_url: str, ns_db: str
    ) -> None:
        """A note with `updated_at` EQUAL to the boundary stays; older — no."""
        _register_namespace(
            ns_db, self.node, "Узел проверки свежести. Тестовый узел приёмки."
        )
        marker = f"freshlist-{uuid.uuid4().hex[:8]}"
        async with connect(ns_url) as session:
            on_boundary, stale = await self._save_pair(session, marker)
            self._set_updated_at(ns_db, on_boundary, self.boundary)
            self._set_updated_at(ns_db, stale, self.stale)
            listed = (await session.call_tool(
                "memory_list",
                {
                    "limit": 20,
                    "namespace": self.node,
                    "namespace_exact": True,
                    "updated_after": self.boundary,
                },
            )).structured_content
        ids = [item["id"] for item in listed["items"]]
        assert on_boundary in ids
        assert stale not in ids
        assert listed["total"] == len(ids) == 1

    @pytest.mark.asyncio
    async def test_memory_search_keeps_the_note_updated_at_the_boundary(
        self, ns_url: str, ns_db: str
    ) -> None:
        """The same marker at both probes: after the filter only the boundary stays."""
        _register_namespace(
            ns_db, self.node, "Узел проверки свежести. Тестовый узел приёмки."
        )
        marker = f"freshsearch-{uuid.uuid4().hex[:8]}"
        async with connect(ns_url) as session:
            on_boundary, stale = await self._save_pair(session, marker)
            self._set_updated_at(ns_db, on_boundary, self.boundary)
            self._set_updated_at(ns_db, stale, self.stale)
            found = (await session.call_tool(
                "memory_search",
                {
                    "query": marker,
                    "namespace": self.node,
                    "namespace_exact": True,
                    "updated_after": self.boundary,
                },
            )).structured_content
        hit_ids = [row["id"] for row in found["results"]]
        assert on_boundary in hit_ids
        assert stale not in hit_ids
