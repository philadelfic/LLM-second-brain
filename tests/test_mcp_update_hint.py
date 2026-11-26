"""Hint about a fresh release in MCP tool answers (№45, 3.2.0; arch §7.1).

Unit without an MCP client: the `UpdateHintMiddleware` middleware appends to the tool
answer a top-level field `update_hint` (an impersonal text, EN) if
`UpdateChecker.hint()` returned text. In the handler's critical path — only a cache
read (no file/network access). By default the check is disabled:
the handler output does not change by a byte.
"""

from __future__ import annotations

import copy

import pytest
from mcp.types import CallToolResult, TextContent

from app.config import Settings
from app.services.update_check import UpdateChecker
from app.transport.mcp import UpdateHintMiddleware

REQUIRED_ENV: dict[str, str] = {
    "EMBEDDING_BASE_URL": "http://localhost:11434",
    "SUMMARY_BASE_URL": "http://localhost:11434",
    "SUMMARY_MODEL": "lfm2.5:latest",
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "lfm2.5:latest",
    "MCP_AUTH_TOKEN": "test-secret-token",
}


def _settings(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    return Settings()


class _Ctx:
    """Minimal MCP request context: the middleware reads only the method."""

    method = "tools/call"


def _result(payload: dict | None = None) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="{...}")],
        structured_content=payload if payload is not None else {"items": []},
        is_error=False,
    )


async def _call(mw: UpdateHintMiddleware, result: CallToolResult) -> CallToolResult:
    async def call_next(ctx) -> CallToolResult:
        return result

    return await mw(_Ctx(), call_next)


def _enabled_checker(monkeypatch: pytest.MonkeyPatch, *, version: str = "9.9.9") -> UpdateChecker:
    """Checker with a filled cache: the source is replaced by a fetcher (no file/network)."""
    settings = _settings(
        monkeypatch,
        UPDATE_CHECK_ENABLED="true",
        UPDATE_SOURCE_FILE="/tmp/irrelevant.json",
    )
    checker = UpdateChecker(
        settings, fetcher=lambda: {"version": version, "notes": "shiny new release"}
    )
    checker.refresh()
    return checker


@pytest.mark.asyncio
async def test_tool_response_carries_update_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a ready hint the tool answer carries the update_hint field."""
    checker = _enabled_checker(monkeypatch)
    out = await _call(UpdateHintMiddleware(checker), _result())
    hint = out.structured_content["update_hint"]
    assert "v9.9.9" in hint
    assert "shiny new release" in hint
    assert "operator" not in hint.lower()  # impersonality


@pytest.mark.asyncio
async def test_update_hint_does_not_replace_hint_or_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """update_hint is a separate field; hint/fail are not replaced."""
    checker = _enabled_checker(monkeypatch)
    payload = {"hint": "set a title", "fail": "soft", "items": []}
    out = await _call(UpdateHintMiddleware(checker), _result(dict(payload)))
    assert out.structured_content["hint"] == "set a title"
    assert out.structured_content["fail"] == "soft"
    assert "update_hint" in out.structured_content


@pytest.mark.asyncio
async def test_call_path_reads_cache_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The handler path does not read the source: the fetcher is called only in the background (once)."""
    calls: list[int] = []

    def fetcher() -> dict | None:
        calls.append(1)
        if len(calls) > 1:
            raise AssertionError("источник прочитан в пути вызова ручки")
        return {"version": "9.9.9", "notes": "n"}

    settings = _settings(
        monkeypatch, UPDATE_CHECK_ENABLED="true", UPDATE_SOURCE_FILE="/tmp/x.json"
    )
    checker = UpdateChecker(settings, fetcher=fetcher)
    checker.refresh()  # background loop in prod; here — cache preparation
    out = await _call(UpdateHintMiddleware(checker), _result())
    assert out.structured_content["update_hint"]
    assert len(calls) == 1  # the handler call did not read the source


@pytest.mark.asyncio
async def test_default_disabled_output_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default (check disabled) — the handler output does not change by a byte."""
    settings = _settings(monkeypatch)  # UPDATE_CHECK_ENABLED defaults to false
    checker = UpdateChecker(
        settings,
        fetcher=lambda: (_ for _ in ()).throw(AssertionError("источник не читаем")),
    )
    result = _result({"hint": "keep", "items": [1, 2, 3]})
    before = copy.deepcopy(result.structured_content)
    content_before = list(result.content)
    out = await _call(UpdateHintMiddleware(checker), result)
    assert out.structured_content == before
    assert out.content == content_before
    assert "update_hint" not in out.structured_content
