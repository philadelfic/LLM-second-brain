"""The contour on the operation names (release 3.10.0, LSBN-S-19).

The `operation` mode (`SLOT_MODEL=operation`) must be able to run a contour
that stands ENTIRELY on the operation env names (`SUMMARIZE_*`, `TITLE_*`,
`MERGE_*`, `SPLIT_*`, `CLASSIFY_*`, `DESCRIBE_*`, `STRUCTURE_JUDGE_*`,
`EMBED_*`):

- the group values (`SUMMARY_*`, `EMBEDDING_*`) are NOT required there — the
  slot layer is out of the chain, so the contour starts without them;
- the startup check walks the OPERATIONS (their own clients, their own
  addresses) — not the group clients;
- `/health.operations` shows the effective value of the operation, not the
  group value that does not act;
- a `*_NO_OUTPUT_LIMITS` flag of the slot layer warns: it does not act there
  and there is no per-operation equivalent.

The `legacy` mode keeps its behaviour in every respect: the group values are
required, the startup check walks the group clients, the health block shows
the group value (it is the effective one there) and the flag acts.

The names of the `judge` and `decision` operations are the group names of
those operations (`JUDGE_*`, `DECISION_*`) — they act in every mode, so they
are not a part of the migration.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os

import httpx
import pytest

from app.config import ConfigError, Settings, get_settings
from app.main import _operations_config_warnings, _provider_startup_check
from app.services import build_services
from app.services.llm_client import LLMClient
from app.services.operations import (
    OPERATION_REGISTRY,
    no_output_limits_warnings,
    operations_health,
)

# The slot-GROUP names: the ones that do not act in the `operation` mode.
GROUP_ENV: tuple[str, ...] = (
    "EMBEDDING_BASE_URL",
    "SUMMARY_BASE_URL",
    "SUMMARY_MODEL",
    "EMBEDDING_MODEL",
)

# The operation env of a contour that stands entirely on the operation names:
# a model and an address per operation. `JUDGE_*` is the env of the `judge`
# operation (it acts in every mode), `DECISION_*` is the reserve slot.
OPERATION_ENV: dict[str, str] = {
    "SUMMARIZE_MODEL": "op-summarize-model",
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "TITLE_MODEL": "op-title-model",
    "TITLE_BASE_URL": "http://127.0.0.1:1",
    "MERGE_MODEL": "op-merge-model",
    "MERGE_BASE_URL": "http://127.0.0.1:1",
    "SPLIT_MODEL": "op-split-model",
    "SPLIT_BASE_URL": "http://127.0.0.1:1",
    "CLASSIFY_MODEL": "op-classify-model",
    "CLASSIFY_BASE_URL": "http://127.0.0.1:1",
    "DESCRIBE_MODEL": "op-describe-model",
    "DESCRIBE_BASE_URL": "http://127.0.0.1:1",
    "STRUCTURE_JUDGE_MODEL": "op-structure-judge-model",
    "STRUCTURE_JUDGE_BASE_URL": "http://127.0.0.1:1",
    "EMBED_MODEL": "op-embed-model",
    "EMBED_BASE_URL": "http://127.0.0.1:1",
    "JUDGE_MODEL": "op-judge-model",
    "JUDGE_BASE_URL": "http://127.0.0.1:1",
}

# The operations of the registry that are checked at the startup (the
# `decision` operation is not there: the decision slot has its own client and
# its own check).
CHECKED_OPERATIONS: tuple[str, ...] = tuple(
    operation for operation in OPERATION_REGISTRY if operation != "decision"
)


@pytest.fixture
def operation_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A clean env: no group name of the migration, only the operation names."""
    for name in list(os.environ):
        if name.startswith(("SUMMARY_", "EMBEDDING_")) and name not in OPERATION_ENV:
            monkeypatch.delenv(name, raising=False)
    for name, value in OPERATION_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("MCP_AUTH_TOKEN", "test-secret-token")
    get_settings.cache_clear()
    return monkeypatch


def _settings(env: pytest.MonkeyPatch, **extra: str) -> Settings:
    """The settings of the env (the cache is cleared on both sides)."""
    for name, value in extra.items():
        env.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _ok_handler(model: str):
    """200 with the model of the slot in /api/tags — the outcome `ok`."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": model}]})

    return handler


def _with_group_env(env: pytest.MonkeyPatch) -> None:
    """The group values of the `legacy` mode (they are required there)."""
    for name, value in (
        ("EMBEDDING_BASE_URL", "http://127.0.0.1:1"),
        ("EMBEDDING_MODEL", "group-embed-model"),
        ("SUMMARY_BASE_URL", "http://127.0.0.1:1"),
        ("SUMMARY_MODEL", "group-summary-model"),
        ("JUDGE_BASE_URL", "http://127.0.0.1:1"),
        ("JUDGE_MODEL", "group-judge-model"),
    ):
        env.setenv(name, value)


def _with_mock_operations(settings: Settings):
    """build_services with MockTransport clients of the operations."""
    services = build_services(settings)
    clients = {
        operation: LLMClient(client.spec, transport=_ok_handler(client.spec.model))
        for operation, client in services.operation_clients.items()
    }
    return dataclasses.replace(services, operation_clients=clients)


def _check_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "provider_check_result"
    ]


# --- the criterion 1: the group values are required in the legacy mode only ---


def test_the_contour_on_the_operation_names_validates(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """The `operation` mode starts on the operation names alone."""
    settings = _settings(operation_env, SLOT_MODEL="operation")
    assert settings.slot_model == "operation"
    # The group values are empty — they do not act in this mode.
    assert settings.summary_model == ""
    assert settings.summary_base_url == ""
    assert settings.embedding_base_url == ""
    # The operations keep their own values.
    assert settings.summarize_model == "op-summarize-model"
    assert settings.embed_base_url == "http://127.0.0.1:1"


def test_the_contour_without_the_group_names_does_not_pass_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """The `legacy` mode still requires the group values — the start fails."""
    with pytest.raises(ConfigError):
        _settings(operation_env, SLOT_MODEL="legacy")


def test_the_empty_group_value_is_still_fatal_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """An empty group value is as fatal as a missing one in the `legacy` mode."""
    operation_env.setenv("SUMMARY_MODEL", "")
    with pytest.raises(ConfigError):
        _settings(operation_env, SLOT_MODEL="legacy")


def test_the_malformed_operation_address_is_fatal(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """The http(s) check follows the mode: the addresses that are set."""
    operation_env.setenv("SUMMARIZE_BASE_URL", "127.0.0.1:1")
    with pytest.raises(ConfigError, match="summarize_base_url"):
        _settings(operation_env, SLOT_MODEL="operation")


# --- the criterion 2: the startup check walks the operations ----------------


def test_the_startup_check_walks_the_operations_in_the_operation_mode(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The check goes to the per-operation clients, not to the group ones."""
    settings = _settings(operation_env, SLOT_MODEL="operation")
    services = _with_mock_operations(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services, settings))
    records = _check_records(caplog)
    # One check per operation of the registry (the decision slot is separate).
    assert {record.slot for record in records} == set(CHECKED_OPERATIONS)  # type: ignore[attr-defined]
    assert all(record.outcome == "ok" for record in records)  # type: ignore[attr-defined]
    # The group clients have no address in this mode — a check of them would
    # not be `ok` (their model is empty and their address is empty).
    assert all(record.model != "" for record in records)  # type: ignore[attr-defined]
    # The health flag of a service belongs to its primary operation.
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True
    assert services.embedding.last_attempt_ok is True


def test_the_startup_check_of_the_legacy_mode_is_unchanged(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The `legacy` mode checks the three group clients — as before."""
    _with_group_env(operation_env)
    settings = _settings(operation_env, SLOT_MODEL="legacy")
    services = build_services(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services, settings))
    records = _check_records(caplog)
    assert {record.slot for record in records} == {"embedding", "summary", "judge"}  # type: ignore[attr-defined]


# --- the criterion 3: the health block shows the effective model -----------


def test_the_health_operations_does_not_show_the_group_model(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """The group model does not act in the `operation` mode — it is not shown."""
    # The operation has no own model; the group one is set, but it does not
    # act in this mode.
    operation_env.delenv("SUMMARIZE_MODEL", raising=False)
    settings = _settings(
        operation_env, SLOT_MODEL="operation", SUMMARY_MODEL="group-summary-model"
    )
    block = operations_health(settings)
    # The group model is set, but it does not act: the operation is not
    # configured, and this is visible unambiguously.
    assert block["summarize"]["model"] == ""
    assert block["summarize"]["source"] == "default"
    # The operation with its own model shows exactly that model.
    assert block["merge"]["model"] == "op-merge-model"
    assert block["merge"]["source"] == "op"


def test_the_health_operations_of_the_legacy_mode_shows_the_group_model(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """In the `legacy` mode the group model IS the effective one — as before."""
    operation_env.delenv("SUMMARIZE_MODEL", raising=False)
    _with_group_env(operation_env)
    settings = _settings(operation_env, SLOT_MODEL="legacy")
    block = operations_health(settings)
    assert block["summarize"]["model"] == "group-summary-model"
    assert block["summarize"]["source"] == "slot"


def test_an_unset_operation_model_has_the_source_default(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """Every operation of the registry: an unset model -> `source=default`.

    LSBN-S-19 (fix cycle 1): an empty value is "not set" (the rule of the
    config validator) — the source of an unset model must be `default`, not
    `op` (an empty model with the source `op` is a lie).

    The `judge` operation is the exception: `JUDGE_MODEL` is required in
    EVERY mode (the decision of the pilot in the fix cycle 2), so the judge
    operation is always configured.
    """
    for name in (
        "SUMMARIZE_MODEL",
        "TITLE_MODEL",
        "MERGE_MODEL",
        "SPLIT_MODEL",
        "CLASSIFY_MODEL",
        "DESCRIBE_MODEL",
        "STRUCTURE_JUDGE_MODEL",
        "EMBED_MODEL",
    ):
        operation_env.delenv(name, raising=False)
    settings = _settings(operation_env, SLOT_MODEL="operation")
    block = operations_health(settings)
    for operation in OPERATION_REGISTRY:
        if operation == "decision":
            continue
        if operation == "judge":
            assert block[operation]["model"] == "op-judge-model"
            assert block[operation]["source"] == "op"
            continue
        assert block[operation]["model"] == "", operation
        assert block[operation]["source"] == "default", operation


# --- the criterion 3a: the http(s) check follows the mode -------------------


def test_the_inert_group_address_does_not_kill_the_start(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """A leftover legacy address without a scheme does not kill the start.

    LSBN-S-19 (fix cycle 1): in the `operation` mode the group layer is out
    of the chain — a value that does not act must not kill the start (the
    startup only warns about such a name).
    """
    operation_env.setenv("SUMMARY_BASE_URL", "localhost:11434")
    operation_env.setenv("EMBEDDING_BASE_URL", "localhost:11434")
    settings = _settings(operation_env, SLOT_MODEL="operation")
    assert settings.summary_base_url == "localhost:11434"


def test_the_group_address_is_still_checked_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """In the `legacy` mode the group address is checked — as before."""
    _with_group_env(operation_env)
    operation_env.setenv("SUMMARY_BASE_URL", "localhost:11434")
    with pytest.raises(ConfigError, match="summary_base_url"):
        _settings(operation_env, SLOT_MODEL="legacy")


def test_the_decision_address_is_checked_as_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """The address of the reserve decision slot: its own check, both modes.

    LSBN-S-19 (fix cycle 2): the address of the decision slot is checked
    only when the slot is enabled — exactly as in the `legacy` mode. The
    mode-independent list of the addresses must not cover it.
    """
    operation_env.setenv("DECISION_BASE_URL", "localhost:11434")
    settings = _settings(operation_env, SLOT_MODEL="operation")
    assert settings.decision_base_url == "localhost:11434"
    _with_group_env(operation_env)
    settings = _settings(operation_env, SLOT_MODEL="legacy")
    assert settings.decision_base_url == "localhost:11434"
    # With the slot on, its own check fires — in both modes.
    operation_env.setenv("DECISION_ENABLED", "true")
    with pytest.raises(ConfigError, match="decision_base_url"):
        _settings(operation_env, SLOT_MODEL="operation")
    with pytest.raises(ConfigError, match="decision_base_url"):
        _settings(operation_env, SLOT_MODEL="legacy")


# --- the criterion 3b: the judge values are required in every mode ---------


def test_the_judge_values_are_required_in_the_operation_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """`JUDGE_MODEL` / `JUDGE_BASE_URL` обязательны в обоих режимах.

    LSBN-S-19 (the decision of the pilot in the fix cycle 2): `JUDGE_*` is
    the env name of the `judge` operation, and the `legacy` mode requires
    both values — a contour in the `operation` mode that forgot them would
    come up with a silently dead dedup judge.
    """
    operation_env.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(ConfigError):
        _settings(operation_env, SLOT_MODEL="operation")
    operation_env.setenv("JUDGE_MODEL", "")
    with pytest.raises(ConfigError):
        _settings(operation_env, SLOT_MODEL="operation")
    operation_env.setenv("JUDGE_MODEL", "op-judge-model")
    settings = _settings(operation_env, SLOT_MODEL="operation")
    assert settings.judge_model == "op-judge-model"


def test_the_judge_values_are_required_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch,
) -> None:
    """В `legacy` поведение не изменилось: те же тексты ошибок."""
    operation_env.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(ConfigError, match="judge_model"):
        _settings(operation_env, SLOT_MODEL="legacy")
    operation_env.setenv("JUDGE_MODEL", "")
    with pytest.raises(ConfigError, match="judge_model"):
        _settings(operation_env, SLOT_MODEL="legacy")


# --- the criterion 2a: the check does not touch the operations out of use ---


def test_the_startup_check_skips_the_operations_that_are_not_in_use(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An operation without an address is not checked — no noise WARN.

    LSBN-S-19 (fix cycle 2): a contour that stands on a few operations
    (`SUMMARIZE_*`, `EMBED_*`, `JUDGE_*`) must not receive an "unreachable"
    WARN for the operations it does not use.
    """
    for name in (
        "TITLE_MODEL",
        "TITLE_BASE_URL",
        "MERGE_MODEL",
        "MERGE_BASE_URL",
        "SPLIT_MODEL",
        "SPLIT_BASE_URL",
        "CLASSIFY_MODEL",
        "CLASSIFY_BASE_URL",
        "DESCRIBE_MODEL",
        "DESCRIBE_BASE_URL",
        "STRUCTURE_JUDGE_MODEL",
        "STRUCTURE_JUDGE_BASE_URL",
    ):
        operation_env.delenv(name, raising=False)
    settings = _settings(operation_env, SLOT_MODEL="operation")
    services = _with_mock_operations(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services, settings))
    records = _check_records(caplog)
    assert {record.slot for record in records} == {"summarize", "embed", "judge"}  # type: ignore[attr-defined]
    assert all(record.outcome == "ok" for record in records)  # type: ignore[attr-defined]
    # No warning about the operations that are not in use.
    assert not [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "slot_config_warning"
        and getattr(record, "slot", None)
        in {"title", "merge", "split", "classify", "describe", "structure_judge"}
    ]
    # The health flag of the configured operation is set.
    assert services.summary.last_attempt_ok is True


def test_the_startup_check_skips_the_operation_switched_off(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An operation switched off by the operator is not checked."""
    settings = _settings(operation_env, SLOT_MODEL="operation", MERGE_ENABLED="false")
    services = _with_mock_operations(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services, settings))
    records = _check_records(caplog)
    assert "merge" not in {record.slot for record in records}  # type: ignore[attr-defined]
    assert "summarize" in {record.slot for record in records}  # type: ignore[attr-defined]


# --- the criterion 4: the *_NO_OUTPUT_LIMITS flag warns --------------------


def test_the_no_output_limits_flag_warns_in_the_operation_mode(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The flag does not act in the `operation` mode — the startup says so."""
    settings = _settings(
        operation_env, SLOT_MODEL="operation", SUMMARY_NO_OUTPUT_LIMITS="true"
    )
    warnings = no_output_limits_warnings(settings)
    codes = {code for code, _text in warnings}
    assert codes == {"no_output_limits_not_applicable"}
    text = " ".join(text for _code, text in warnings)
    assert "SUMMARY_NO_OUTPUT_LIMITS" in text
    assert "no per-operation equivalent" in text
    # The startup logs it (a warning, not a fatal error).
    with caplog.at_level(logging.WARNING, logger="app"):
        _operations_config_warnings(logging.getLogger("app"), settings)
    records = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "operation_flag_warning"
    ]
    assert records
    assert all(record.levelno == logging.WARNING for record in records)


def test_the_no_output_limits_flag_is_silent_in_the_legacy_mode(
    operation_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """In the `legacy` mode the flag acts — nothing is warned about."""
    _with_group_env(operation_env)
    settings = _settings(
        operation_env, SLOT_MODEL="legacy", SUMMARY_NO_OUTPUT_LIMITS="true"
    )
    assert no_output_limits_warnings(settings) == []
    with caplog.at_level(logging.WARNING, logger="app"):
        _operations_config_warnings(logging.getLogger("app"), settings)
    assert [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "operation_flag_warning"
    ] == []
