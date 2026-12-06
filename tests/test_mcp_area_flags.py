"""Gate of the MCP surface by area flags (№40, FR-2.1/FR-2.4, FR-4.1).

A disabled area does not get into the surface at all: its block of handlers is not
registered, the skills announcement is not embedded by the area flag; enabled
areas and the core tools (memory, history) are in place. The surface composition
is deterministic with one set of env and matches the `enabled_areas` registry.
"""

from __future__ import annotations

import pytest
from fakes import clear_seeded_skills

from app.config import get_settings
from app.services import build_services
from app.services.areas import enabled_areas
from app.storage.db import init_db, session, transaction
from app.transport.mcp import build_instructions, build_mcp

DIM = 64

# There are exactly as many handlers per area as declared (no40-01).
AREA_TOOLS = {
    "skills": frozenset(
        {
            "skills_search",
            "skills_list",
            "skills_get",
            "skills_save",
            "skills_delete",
        }
    ),
    "terms": frozenset({"terms_search", "terms_save", "terms_get"}),
    "user": frozenset(
        {"user_search", "user_save", "user_update", "user_delete", "user_get"}
    ),
}

FLAG_NAMES = (
    "AREA_SKILLS_ENABLED",
    "AREA_TERMS_ENABLED",
    "AREA_USER_FACTS_ENABLED",
)

_ANNOUNCE_MARKER = "Skills are stored procedures"


def _settings(monkeypatch: pytest.MonkeyPatch, **flags: str):
    """Settings with a given set of flags (the rest are unset, default true)."""
    for name in FLAG_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


def _seed_skill(settings) -> None:
    """An active skill — so that the announcement is non-empty when the area is enabled."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO skills (name, description, steps, text) "
            "VALUES ('Деплой релиза', 'как катить релиз', 'шаги', 'текст')"
        )


@pytest.mark.asyncio
async def test_disabled_area_tools_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """AREA_SKILLS_ENABLED=false: no skills_* handlers, other areas are in place."""
    settings = _settings(monkeypatch, AREA_SKILLS_ENABLED="false")
    names = {
        tool.name
        for tool in await build_mcp(settings, build_services(settings)).list_tools()
    }
    assert not (AREA_TOOLS["skills"] & names)
    assert AREA_TOOLS["terms"] <= names
    assert AREA_TOOLS["user"] <= names
    # Core tools are not affected by the area gate.
    assert {"memory_search", "memory_list", "memory_get"} <= names
    assert {"history_list", "history_get"} <= names


@pytest.mark.asyncio
async def test_disabled_area_announce_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The skills announcement is suppressed BY THE AREA FLAG (not by a None service)."""
    settings = _settings(monkeypatch, AREA_SKILLS_ENABLED="false")
    _seed_skill(settings)
    assert _ANNOUNCE_MARKER not in build_instructions(build_services(settings))

    enabled = _settings(monkeypatch)  # flag unset → default true
    _seed_skill(enabled)
    assert _ANNOUNCE_MARKER in build_instructions(build_services(enabled))


@pytest.mark.asyncio
async def test_surface_matches_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """For each set of flags the surface = the registry of enabled areas."""
    combos = (
        {},
        {"AREA_SKILLS_ENABLED": "false"},
        {"AREA_TERMS_ENABLED": "false"},
        {"AREA_USER_FACTS_ENABLED": "false"},
        {
            "AREA_SKILLS_ENABLED": "false",
            "AREA_TERMS_ENABLED": "false",
            "AREA_USER_FACTS_ENABLED": "false",
        },
    )
    for flags in combos:
        settings = _settings(monkeypatch, **flags)
        services = build_services(settings)
        # Services are always assembled (decision 2026-10-08) — the flag does not affect assembly.
        assert services.skills is not None
        assert services.terms is not None
        assert services.user_facts is not None

        names = {
            tool.name
            for tool in await build_mcp(settings, services).list_tools()
        }
        enabled = {spec.name for spec in enabled_areas(settings)}
        for area, tools in AREA_TOOLS.items():
            if area in enabled:
                assert tools <= names, f"{area} enabled but tools missing: {flags}"
            else:
                assert not (tools & names), f"{area} disabled but tools present: {flags}"
