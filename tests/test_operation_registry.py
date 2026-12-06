"""The operation registry (release 3.9.0, LSBN-S-5) in the one mode (3.10.0).

    The registry declares the ten operations with their contract (a fact about
    the code, not an operator switch). Release 3.10.0 (LSBN-S-21): the mode of
    the slot layer is a CONSTANT (`operation`) — the slot layer is out of the
    chain ("operation -> default"), and the flag `SLOT_MODEL` is not a field
    of the settings any more. The per-operation thresholds are "base +
    override": unset -> the global base, set -> the override.
"""

from __future__ import annotations


import pytest
from fakes import FixedSummarizer, HashEmbedder, RecordingDedup

from app.config import ConfigError, Settings, get_settings
from app.services.llm_client import SlotSpec
from app.services.operations import (
    CONTRACTS,
    OPERATION_REGISTRY,
    breaker_key,
    operation_enabled,
    operation_mode,
    pause_after,
    pause_sec,
    resolve_operation,
    settings_env_names,
    unknown_operation_warnings,
)
from app.services.worker import BackgroundWorker
from app.storage.db import init_db

REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://127.0.0.1:1",
    "JUDGE_MODEL": "slot-judge-model",
    "MCP_AUTH_TOKEN": "test-secret-token",
}



def load(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    """Build Settings from the required env + the overrides (a clean env)."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    # LSBN-S-21 (3.10.0): the flag of the mode is not a field of the settings
    # any more — it is cleared explicitly (the app ignores it, the test does
    # not want a stale value of the process).
    monkeypatch.delenv("SLOT_MODEL", raising=False)
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    get_settings.cache_clear()
    try:
        return get_settings()
    finally:
        get_settings.cache_clear()


# --- criterion 1: the registry covers the ten operations ---------------------


def test_registry_covers_ten_operations() -> None:
    """The registry: ten operations, none missing."""
    assert len(OPERATION_REGISTRY) == 10
    assert tuple(OPERATION_REGISTRY) == (
        "summarize",
        "title",
        "merge",
        "split",
        "classify",
        "describe",
        "judge",
        "structure_judge",
        "embed",
        "decision",
    )


def test_every_operation_has_a_contract_and_its_fields() -> None:
    """Each operation declares a contract of the closed set (B7) and its own
    flat env fields."""
    for name, spec in OPERATION_REGISTRY.items():
        assert spec.name == name
        assert spec.contract in CONTRACTS, name
        assert spec.fields, name


def test_contracts_are_the_closed_set_of_the_design() -> None:
    """The contract set and the contract of every operation (the design, B7)."""
    assert CONTRACTS == {
        "text",
        "marker",
        "label",
        "probability",
        "parts-by-delimiter",
    }
    assert {
        name: spec.contract for name, spec in OPERATION_REGISTRY.items()
    } == {
        "summarize": "text",
        "title": "text",
        "merge": "parts-by-delimiter",
        "split": "parts-by-delimiter",
        "classify": "label",
        "describe": "text",
        "judge": "marker",
        "structure_judge": "marker",
        "embed": "text",
        "decision": "probability",
    }


def test_the_registry_has_no_slot_group_left() -> None:
    """The slot groups are gone (LSBN-S-21): the spec carries no group."""
    for name, spec in OPERATION_REGISTRY.items():
        assert not hasattr(spec, "legacy_slot"), name


# --- criterion 3: the `operation` mode cuts the slot layer out ---------------


def test_operation_mode_reads_the_operation_env(monkeypatch) -> None:
    """The value comes from `<OP>_*`, not from the slot group."""
    settings = load(
        monkeypatch,
        MERGE_MODEL="merge-only-model",
        SUMMARY_MODEL="slot-summary-model",
    )
    assert operation_mode(settings) is True
    values, sources = resolve_operation("merge", settings)
    assert values["model"] == "merge-only-model"
    assert sources["model"] == "op"
    spec, sources = SlotSpec.for_operation("merge", settings)
    assert spec.model == "merge-only-model"
    assert spec.model_source == "op"
    assert spec.name == "merge"


def test_operation_mode_does_not_inherit_the_slot(monkeypatch) -> None:
    """An unset field is NOT taken from the slot group: its source is
    `default` and the slot value is not consulted."""
    settings = load(
        monkeypatch,
        SUMMARY_MODEL="slot-summary-model",
        SUMMARY_TIMEOUT_SEC="850",
    )
    _values, sources = resolve_operation("merge", settings)
    assert sources["model"] == "default"
    assert sources["timeout_sec"] == "default"
    assert "slot" not in set(sources.values())
    spec, _sources = SlotSpec.for_operation("merge", settings)
    assert spec.model != "slot-summary-model"
    assert spec.read_timeout != 850.0


def test_the_breaker_key_is_the_operation_name(monkeypatch) -> None:
    """The breaker key: the operation name (one breaker per operation).

            LSBN-S-21 (3.10.0): the mode is one — there is no group of
            breakers any more.
    """
    settings = load(monkeypatch)
    assert breaker_key("merge", settings) == "merge"
    assert breaker_key("judge", settings) == "judge"
    assert breaker_key("embed", settings) == "embed"
    assert breaker_key("decision", settings) == "decision"


# --- criterion 4: the per-operation thresholds (base + override) --------------


def test_pause_thresholds_fall_back_to_the_global_base(monkeypatch) -> None:
    """Unset per-operation thresholds -> the global base."""
    settings = load(monkeypatch, SLOT_PAUSE_AFTER="5", SLOT_PAUSE_SEC="120")
    assert pause_after("merge", settings) == 5
    assert pause_sec("merge", settings) == 120
    assert settings.merge_pause_after is None
    assert settings.merge_pause_sec is None


def test_pause_thresholds_override_the_base(monkeypatch) -> None:
    """A set per-operation threshold beats the base - for that operation
    only."""
    settings = load(
        monkeypatch,
        SLOT_PAUSE_AFTER="5",
        SLOT_PAUSE_SEC="120",
        MERGE_PAUSE_AFTER="2",
        MERGE_PAUSE_SEC="60",
    )
    assert pause_after("merge", settings) == 2
    assert pause_sec("merge", settings) == 60
    assert pause_after("title", settings) == 5
    assert pause_sec("title", settings) == 120


def test_operation_enabled_switch(monkeypatch) -> None:
    """The enable switch of an operation: unset -> on; false -> off."""
    settings = load(monkeypatch)
    assert operation_enabled("summarize", settings) is True
    off = load(monkeypatch, MERGE_ENABLED="false")
    assert operation_enabled("merge", off) is False
    # The decision operation reuses the F-12 switch (off by default).
    assert operation_enabled("decision", settings) is False
    on = load(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://127.0.0.1:1",
        DECISION_MODEL="decision-model",
    )
    assert operation_enabled("decision", on) is True


# --- criterion 5: no false WARN about an unknown operation -------------------


def _new_operation_env() -> dict[str, str]:
    """The env of every new operation field (`<OP>_*`)."""
    env: dict[str, str] = {}
    for name in OPERATION_REGISTRY:
        env[f"{name.upper()}_MODEL"] = "operation-model"
        env[f"{name.upper()}_PAUSE_AFTER"] = "2"
        env[f"{name.upper()}_PAUSE_SEC"] = "60"
        if name != "decision":  # decision reuses the F-12 switch
            env[f"{name.upper()}_ENABLED"] = "true"
    return env


def test_new_operation_env_does_not_warn(monkeypatch) -> None:
    """No new env name produces a false WARN `unknown_operation`."""
    env = _new_operation_env()
    settings = load(monkeypatch, **env)
    warnings = unknown_operation_warnings(settings)
    assert [
        text for _code, text in warnings if any(name in text for name in env)
    ] == [], warnings


def test_typo_in_a_new_operation_env_still_warns(monkeypatch) -> None:
    """A typo of a new field is still a typo candidate."""
    load(monkeypatch, MERG_PAUSE_AFTER="2")
    warnings = unknown_operation_warnings()
    assert [text for _code, text in warnings if "MERG_PAUSE_AFTER" in text], warnings


def test_settings_env_names_contain_the_new_fields() -> None:
    """The Settings fields are the authoritative list of env names (3.8.1) -
    the new fields are in it."""
    names = settings_env_names()
    # LSBN-S-21 (3.10.0): the flag of the mode is not a field of the settings
    # any more — the mode is a constant of the code.
    assert "SLOT_MODEL" not in names
    for name in OPERATION_REGISTRY:
        assert f"{name.upper()}_PAUSE_AFTER" in names
        assert f"{name.upper()}_PAUSE_SEC" in names
        if name != "decision":
            assert f"{name.upper()}_ENABLED" in names


# --- the worker: the breaker key follows the mode ----------------------------


def test_the_worker_breakers_are_keyed_by_the_operation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_breakers`: one breaker per operation (the one mode).

            LSBN-S-21 (3.10.0): the mode is one — the breakers of the slot
            groups are gone.
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("MERGE_PAUSE_AFTER", "2")
    get_settings.cache_clear()
    operation = get_settings()
    init_db(operation)
    worker = BackgroundWorker(
        operation,
        HashEmbedder(8),
        FixedSummarizer("F."),
        RecordingDedup(),
    )
    assert set(worker._breakers) == set(OPERATION_REGISTRY) - {"decision"}
    # The `decision` operation's breaker lives in the SERVICE (arch §13.8) —
    # the worker keeps no second breaker for it (release 3.9.0, LSBN-S-13).
    assert "decision" not in worker._breakers
    # The per-operation threshold reached the breaker of the operation; the
    # unset per-operation pause falls back to the global base.
    assert worker._breakers["merge"]._open_after == 2
    assert worker._breakers["merge"]._pause_sec == operation.slot_pause_sec
    assert worker._breakers["title"]._open_after == operation.slot_pause_after
    get_settings.cache_clear()
    assert worker._breakers["title"]._open_after == operation.slot_pause_after
    get_settings.cache_clear()


# --- the contour on the operation names (release 3.10.0, LSBN-S-21) ----------


def test_the_malformed_operation_address_is_fatal(monkeypatch) -> None:
    """The http(s) check follows the operations: the addresses that are set.

    The env of the contour is the env of the OPERATION — the address of an
    operation is checked like any other address of the settings.
    """
    with pytest.raises(ConfigError, match="summarize_base_url"):
        load(monkeypatch, SUMMARIZE_BASE_URL="127.0.0.1:1")


def test_the_judge_values_are_required(monkeypatch) -> None:
    """`JUDGE_MODEL` / `JUDGE_BASE_URL` are mandatory in every contour.

    `JUDGE_*` is the env of the operation `judge`: a contour that forgot the
    values would come up with a silently dead dedup judge.
    """
    with pytest.raises(ConfigError):
        load(monkeypatch, JUDGE_MODEL="")
    with pytest.raises(ConfigError):
        load(monkeypatch, JUDGE_BASE_URL="")


def test_the_decision_address_is_checked_when_the_slot_is_on(monkeypatch) -> None:
    """The address of the reserve decision slot: its own check.

    The mode-independent list of the addresses must not cover it: the check
    fires when the operator turns the slot on.
    """
    with pytest.raises(ConfigError, match="decision_base_url"):
        load(
            monkeypatch,
            DECISION_ENABLED="true",
            DECISION_BASE_URL="localhost:11434",
            DECISION_MODEL="decision-model",
        )


def test_an_unset_operation_model_has_the_source_default(monkeypatch) -> None:
    """Every operation of the registry: an unset model -> `source=default`.

    An empty value is "not set" (the rule of the config validator): the
    source of an unset model must be `default`, not `op` (an empty model with
    the source `op` is a lie).
    """
    settings = load(monkeypatch)
    _values, sources = resolve_operation("summarize", settings)
    assert sources["model"] == "default"
