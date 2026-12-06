"""Startup check of the LLM slots (Phase 11, decision no. 5) — the main.py lifespan.

The scenarios of decision no. 5: ok → INFO + `last_attempt_ok=True` (/health is
honest until the first real call); auth_failed (401/403) → fatal (SystemExit(2),
a hint about {SLOT}_API_KEY); unreachable/model_missing (network/timeout/5xx/404/
the model is not in the list) → WARN, the start continues (NFR-3). The log
events provider_check_started / provider_check_result (slot, provider, outcome).

Two layers of the check:
- **the helper** (`_provider_startup_check`) with MockTransport clients of the
  slots — deterministic outcomes without the network (401/ok/model_missing);
- **the real lifespan** (create_app → init_db → check → worker):
  loopback:1 — the network is unreachable → WARN and a working start; a 401
  outcome (the `check` client is replaced with auth_failed — the 401→
  auth_failed mapping is already covered by the LLMClient tests, pool 2) —
  SystemExit(2).

Release 3.10.0 (LSBN-S-21): there is no slot mode — there is only one
(`operation`), and the startup check walks the OPERATIONS (their clients and
their addresses), as in the `operation` mode of 3.9.0. An operation without an
address is not in the contour and is not checked.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging

import httpx
import pytest

from app.config import get_settings
from app.main import _provider_startup_check, create_app
from app.services import Services, build_services
from app.services.llm_client import (
    CHECK_AUTH_FAILED,
    CHECK_OK,
    LLMClient,
    SlotSpec,
)
from app.services.operations import OPERATION_FIELDS, OPERATION_NAMES

# The env of the OPERATIONS: the mode of the slot layer is one (3.10.0), so
# the operations own their addresses. An operation without an address is not a
# part of the contour and is not checked at the startup.
OPERATION_ENV: dict[str, str] = {
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "SUMMARIZE_MODEL": "test-summarize-model",
    "EMBED_BASE_URL": "http://127.0.0.1:1",
    "EMBED_MODEL": "test-embed-model",
}


def operation_env_names() -> set[str]:
    """The env names of the operations, except `JUDGE_*` (those are the `judge`
    operation's names).

    The common test environment sets the addresses of ALL operations — here we
    need the contour of three (summarize/embed/judge): an operation without an
    address is not in the contour and is not checked at the startup.
    """
    names: set[str] = set()
    for operation in OPERATION_NAMES:
        for field in OPERATION_FIELDS:
            names.add(f"{operation.upper()}_{field.upper()}")
    return {name for name in names if not name.startswith("JUDGE_")}


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings with the env overridden (by default — the test environment)."""
    for name in operation_env_names():
        monkeypatch.delenv(name, raising=False)
    for name, value in {**OPERATION_ENV, **env}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _ok_handler(model: str):
    """A 200 with the slot model in /api/tags → the ok outcome."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": model}]})

    return handler


def _status_handler(status: int):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=f"HTTP {status}")

    return handler


def _model_of(settings, operation: str) -> str:
    """The effective model of the operation (the one the check compares)."""
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec.model


def _with_mock_operations(settings, **handlers) -> Services:
    """build_services with MockTransport clients of the OPERATIONS (the check without a network)."""
    services = build_services(settings)
    clients = dict(services.operation_clients)
    for operation, handler in handlers.items():
        spec, _sources = SlotSpec.for_operation(operation, settings)
        clients[operation] = LLMClient(spec, transport=handler)
    return dataclasses.replace(services, operation_clients=clients)


async def _run_lifespan(app) -> None:
    """Enter and exit the real lifespan (init_db → check → worker)."""
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    await context.__aexit__(None, None, None)


def _check_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "provider_check_result"
    ]


def _started_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "provider_check_started"
    ]


# --- the removed mode flag: a loud start refusal (LSBN-S-21) ------------------


def test_the_removed_mode_flag_refuses_the_start(monkeypatch, capsys) -> None:
    """`SLOT_MODEL=legacy` — a start refusal with an explanation (LSBN-S-21).

    The slot mode is gone: a contour with the old flag must not silently start
    in another mode — it must say why it does not start.
    """
    monkeypatch.setenv("SLOT_MODEL", "legacy")
    with pytest.raises(SystemExit) as excinfo:
        create_app()
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "SLOT_MODEL=legacy" in stderr
    assert "3.10.0" in stderr
    assert "legacy" in stderr


@pytest.mark.parametrize("value", ["legacy", "LEGACY", "operation-mode", "1"])
def test_any_other_value_of_the_flag_refuses_the_start(
    monkeypatch, capsys, value: str
) -> None:
    """Any value of the flag except `operation` — a start refusal."""
    monkeypatch.setenv("SLOT_MODEL", value)
    with pytest.raises(SystemExit) as excinfo:
        create_app()
    assert excinfo.value.code == 2
    assert "not supported" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "", "operation"])
def test_the_accepted_values_of_the_flag_do_not_refuse(
    monkeypatch, value: str | None
) -> None:
    """An empty value and `operation` — the start passes (the old compose does not break)."""
    if value is None:
        monkeypatch.delenv("SLOT_MODEL", raising=False)
    else:
        monkeypatch.setenv("SLOT_MODEL", value)
    app = create_app(make_settings(monkeypatch))
    assert app is not None


# --- the check helper: the outcomes of decision no. 5 -------------------------


def test_ok_sets_last_attempt_true_and_logs_info(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler(_model_of(settings, "embed")),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    # ok → INFO + last_attempt_ok=True: /health is honest until the first call.
    assert services.embedding.last_attempt_ok is True
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True
    assert len(_started_records(caplog)) == 3
    results = _check_records(caplog)
    assert len(results) == 3
    assert all(record.outcome == "ok" for record in results)  # type: ignore[attr-defined]
    # The names of the check are the names of the OPERATIONS (3.10.0).
    assert {record.slot for record in results} == {"embed", "summarize", "judge"}  # type: ignore[attr-defined]
    assert {record.provider for record in results} == {"ollama"}  # type: ignore[attr-defined]
    # The INFO log with the slot details (slot, provider, model, key set or not).
    embed = next(r for r in results if r.slot == "embed")  # type: ignore[attr-defined]
    assert embed.model == _model_of(settings, "embed")  # type: ignore[attr-defined]
    assert embed.api_key is False  # type: ignore[attr-defined]
    assert embed.levelno == logging.INFO  # type: ignore[attr-defined]


def test_the_check_walks_only_the_operations_in_use(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The acceptance criterion P6: the check walks ONLY the operations in use.

                An operation in use is enabled and has an address. An
                operation without an address (a disabled one too) is not in
                the contour: it is not checked (otherwise — a noisy WARN
                about an operation the contour never calls). The second
                criterion: no group clients — the only check names are the
                names of the OPERATIONS.
    """
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler(_model_of(settings, "embed")),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    checked = {record.slot for record in _check_records(caplog)}  # type: ignore[attr-defined]
    # Exactly the operations with an address (in the contour) were checked.
    in_use = {
        operation
        for operation in OPERATION_NAMES
        if SlotSpec.for_operation(operation, settings)[0].base_url.strip()
    }
    assert checked == in_use
    assert checked  # the contour is not empty — the check happened
    # The operations without an address are not in the check.
    for operation in OPERATION_NAMES:
        if operation not in in_use:
            assert operation not in checked
    # The GROUP slot names are not in the check (the groups left with their layer).
    for group in ("embedding", "summary", "decision"):
        assert group not in checked


def test_auth_failed_is_fatal_with_slot_hint(
    monkeypatch, caplog: pytest.LogCaptureFixture, capsys
) -> None:
    """401/403 → a fatal start refusal: SystemExit(2) + a hint about {SLOT}_API_KEY."""
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_status_handler(401),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        with pytest.raises(SystemExit) as excinfo:
            asyncio.run(_provider_startup_check(services))
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "EMBED_API_KEY" in stderr
    # The outcome is logged (audit) before the fatal refusal.
    results = _check_records(caplog)
    assert results and any(
        getattr(record, "outcome", None) == "auth_failed"
        and getattr(record, "slot", None) == "embed"
        for record in results
    )


def test_unreachable_warns_and_continues(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Network/timeout → WARN, the start continues (NFR-3): no exception.

    The real clients on loopback:1 (guaranteed refused) — the unreachable
    outcome for all three checked operations; the acceptance pool 4 (the
    brief §1.5 refinement): last_attempt_ok is not touched — the NFR-4
    semantics of "the outcome of the last REAL attempt", the startup
    liveness GET does not count; the degradation is visible in the WARN
    logs of the start, the first real call will set False/True itself.
    """
    settings = make_settings(monkeypatch)  # TEST_ENV: all addresses at 127.0.0.1:1
    services = build_services(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))  # does not raise
    results = _check_records(caplog)
    assert len(results) == 3
    assert {record.outcome for record in results} == {"unreachable"}  # type: ignore[attr-defined]
    assert all(
        record.levelno == logging.WARNING for record in results
    )  # type: ignore[attr-defined]
    assert services.embedding.last_attempt_ok is None
    assert services.summary.last_attempt_ok is None
    assert services.judge.last_attempt_ok is None


def test_model_missing_warns_and_continues(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The slot model is not in /api/tags → WARN (we catch a typo), not fatal."""
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler("совсем-другая-модель"),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    embed = [
        record
        for record in _check_records(caplog)
        if getattr(record, "slot", None) == "embed"
    ]
    assert embed and embed[0].outcome == "model_missing"
    assert services.embedding.last_attempt_ok is None
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True


def test_di_assembly_without_slot_clients_is_noop(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A DI assembly without the slot clients (fake services):
    the check is an ok stub — no network, no events (the brief §3)."""
    settings = make_settings(monkeypatch)
    services = dataclasses.replace(
        build_services(settings),
        operation_clients={},
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    assert _check_records(caplog) == []
    assert _started_records(caplog) == []


# --- the real lifespan: the order init_db → check → worker ---------------------


def test_lifespan_unreachable_warns_and_starts(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The network is unreachable (loopback:1): WARN per operation, the service starts."""
    app = create_app(make_settings(monkeypatch))
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_run_lifespan(app))
    events = {getattr(record, "event", None) for record in caplog.records}
    assert "provider_check_started" in events
    assert "provider_check_result" in events
    assert "startup" in events  # "service started" — the start continued
    assert {record.outcome for record in _check_records(caplog)} == {  # type: ignore[attr-defined]
        "unreachable"
    }


def test_lifespan_auth_failed_is_fatal(monkeypatch, capsys) -> None:
    """lifespan: an auth_failed operation → SystemExit(2) with a hint.

    The 401/403 → auth_failed mapping is covered by the client tests (pool 2);
    here the lifespan wiring is checked: the fatal outcome drops the start.
    """
    monkeypatch.setattr(LLMClient, "check", lambda self: CHECK_AUTH_FAILED)
    app = create_app(make_settings(monkeypatch))
    with pytest.raises(SystemExit) as excinfo:
        asyncio.run(_run_lifespan(app))
    assert excinfo.value.code == 2
    assert "_API_KEY" in capsys.readouterr().err


def test_lifespan_ok_initializes_health(monkeypatch) -> None:
    """ok per operation → last_attempt_ok=True on the services right at the start.

    check is replaced with a constant ok (the detailed outcomes are covered by
    the client tests, pool 2) — here the lifespan wiring: the /health carriers
    are initialized before the first real call.
    """
    monkeypatch.setattr(LLMClient, "check", lambda self: CHECK_OK)
    app = create_app(make_settings(monkeypatch))
    asyncio.run(_run_lifespan(app))
    services = app.state.services
    assert services.embedding.last_attempt_ok is True
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True
