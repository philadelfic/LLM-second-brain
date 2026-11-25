"""The area flags (#40, release 3.2.0): the configuration, the registry of the enabled ones, REST.

FR-1.1…FR-1.4: the env flags `AREA_*_ENABLED` (the default "enabled") and the registry
`enabled_areas(settings)` filter `ALL_AREAS`; an invalid value —
a fatal start with the enumeration of ALL the violations (ConfigError, NFR-6), and not
a silent switch-off. The area services with a disabled flag are still
assembled (the owner's decision 2026-10-08): the operator's REST and the history layer
must have access to the data of the disabled area — the flag gates the surface
MCP, the section/announce in the instructions and the background loop `areas`, but not the assembly.
"""

from __future__ import annotations

import asyncio
import itertools

import pytest
from fastapi.testclient import TestClient

from app.config import ConfigError, get_settings, load_settings
from app.main import create_app
from app.services import build_services
from app.services.areas import ALL_AREAS, enabled_areas
from app.transport.mcp import build_mcp


def _settings(monkeypatch: pytest.MonkeyPatch, **flags: str):
    """Rebuild the settings with the area flags (we drop the cache — the env changes)."""
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    return get_settings()


def _tool_names(mcp) -> set[str]:
    """The names of the tools of the assembled MCP surface (in-process)."""
    async def _list() -> set[str]:
        return {tool.name for tool in await mcp.list_tools()}

    return asyncio.run(_list())


class TestRegistry:
    def test_defaults_all_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The default without compose edits: all four areas are enabled and assembled."""
        settings = _settings(monkeypatch)
        assert [spec.name for spec in enabled_areas(settings)] == [
            "skills",
            "terms",
            "user",
            "logs",
        ]
        services = build_services(settings)
        assert services.skills is not None
        assert services.terms is not None
        assert services.user_facts is not None
        # LSBN-F-10 (f10-04, §13.11): the service of the logs area — by the same rule.
        assert services.logs is not None

    def test_every_area_has_settings_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every area of the registry has a flag field name (`settings_flag`)."""
        settings = _settings(monkeypatch)
        for spec in ALL_AREAS:
            assert spec.settings_flag.startswith("area_")
            assert isinstance(getattr(settings, spec.settings_flag), bool)


class TestDisabledSurface:
    def test_disabled_area_surface_gated(
        self, monkeypatch: pytest.MonkeyPatch, token: str
    ) -> None:
        """AREA_TERMS_ENABLED=false: not in the registry/on MCP, but the REST works."""
        settings = _settings(monkeypatch, AREA_TERMS_ENABLED="false")
        assert [spec.name for spec in enabled_areas(settings)] == [
            "skills",
            "user",
            "logs",
        ]

        services = build_services(settings)
        # The decision 2026-10-08: the service is always assembled — the data is available to the REST/history.
        assert services.terms is not None
        names = _tool_names(build_mcp(settings, services))
        assert not {name for name in names if name.startswith("terms_")}
        assert {"skills_search", "user_search"} <= names

        # The operator's REST stays complete: the term record works.
        app = create_app(settings)
        with TestClient(app) as client:
            response = client.post(
                "/terms",
                json={
                    "term": "ГЗ",
                    "context": "студенты МГУ",
                    "definition": "государственный экзамен",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
            assert response.status_code == 201, response.text
            assert response.json()["created"] is True


    def test_disabled_logs_area_keeps_service(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AREA_LOGS_ENABLED=false: no agent handles, the service is assembled (§13.11)."""
        settings = _settings(monkeypatch, AREA_LOGS_ENABLED="false")
        services = build_services(settings)
        assert services.logs is not None
        names = _tool_names(build_mcp(settings, services))
        assert not {name for name in names if name.startswith("logs_")}
        assert {"history_list", "history_get"} <= names


class TestInvalidFlag:
    def test_invalid_flag_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An invalid flag — a fatal start; the message carries ALL the violations."""
        get_settings.cache_clear()
        monkeypatch.setenv("AREA_USER_FACTS_ENABLED", "maybe")
        monkeypatch.setenv("AREA_TERMS_ENABLED", "nope")
        with pytest.raises(ConfigError) as exc:
            load_settings()
        message = str(exc.value)
        assert "area_user_facts_enabled" in message
        assert "area_terms_enabled" in message


# The area flags (the order — as in the registry) and the core of the agent surface:
# 8 memory handles + 2 common history handles (#41) + 1 warnings (#12).
# The core is not subject to the area gate.
_FLAG_NAMES = (
    "AREA_SKILLS_ENABLED",
    "AREA_TERMS_ENABLED",
    "AREA_USER_FACTS_ENABLED",
    "AREA_LOGS_ENABLED",
)

# The areas of the registry and their agent surface coincide without favours (f10-02:
# the logs area got the `logs_*` handles — the temporary exception of f10-01 is lifted).
_CORE_TOOLS = frozenset(
    {
        "memory_search",
        "memory_list",
        "memory_get",
        "memory_save",
        "memory_update",
        "memory_delete",
        "memory_namespaces",
        "memory_namespace_create",
        "memory_comment_search",
        "history_list",
        "history_get",
        "warnings_list",
        "tuning_list",
        "tuning_get",
    }
)


def _areas_in_surface(names: set[str]) -> set[str]:
    """The areas whose handles are actually registered (we determine them by the prefix)."""
    return {
        spec.name
        for spec in ALL_AREAS
        if any(name.startswith(f"{spec.name}_") for name in names)
    }


def test_surface_consistency(monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-4.1/FR-4.2: the composition of the agent surface is derived deterministically from the flags.

    For ALL the combinations of the flags: the areas whose handles are registered coincide
    with the registry `enabled_areas` (neither extra nor missing), the core is unchanged,
    the area services are always assembled (the decision 2026-10-08 — the assembly does not
    depend on the flag), and the same configuration gives the same composition.
    """
    for combo in itertools.product(("true", "false"), repeat=len(_FLAG_NAMES)):
        flags = dict(zip(_FLAG_NAMES, combo))
        settings = _settings(monkeypatch, **flags)
        services = build_services(settings)
        # The service is always assembled: the operator's REST and the data history do not lose.
        assert services.skills is not None
        assert services.terms is not None
        assert services.user_facts is not None

        names = _tool_names(build_mcp(settings, services))
        enabled = {spec.name for spec in enabled_areas(settings)}
        assert _areas_in_surface(names) == enabled, flags
        assert _CORE_TOOLS <= names, flags
        # No extra handles: everything outside the core belongs to the ENABLED area.
        prefixes = tuple(f"{area}_" for area in enabled)
        assert all(name.startswith(prefixes) for name in names - _CORE_TOOLS), flags
        # Determinism: the same configuration → the same composition of the surface.
        rebuilt = _tool_names(build_mcp(settings, build_services(settings)))
        assert rebuilt == names, flags
