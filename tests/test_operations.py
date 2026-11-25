"""The registry of the operations and the override of a slot to an operation (LSBN-F-34, release 3.4.0).

The resolution chain per field: the env of the operation → the env of the slot → the default;
`None` = "not given" (the slot is inherited), a partial override is the norm.
The reserve slot (decision, the mechanics of F-12) is stronger: the override of the operation
does not apply to the reserve. The WARN of an unknown operation name is not fatal.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, get_settings
from app.services.llm_client import LLMClient, SlotSpec
from app.services.operations import (
    OPERATION_FIELDS,
    OPERATION_NAMES,
    settings_env_names,
    unknown_operation_warnings,
)


REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "slot-judge-model",
    "MCP_AUTH_TOKEN": "test-secret-token",
}


def operation_env_names() -> set[str]:
    """All the names of the env of the operations (`<OP>_<FIELD>`) — `load` cleans them.

    The common test environment (tests/conftest) sets the names of the operations — here
    a CLEAN table is needed: the test itself decides what is given (LSBN-S-21: the chain
    "operation -> default", the value of the operation is not taken from the slot).
    """
    names: set[str] = set()
    for operation in OPERATION_NAMES:
        names.add(f"{operation.upper()}_PAUSE_AFTER")
        names.add(f"{operation.upper()}_PAUSE_SEC")
        names.add(f"{operation.upper()}_ENABLED")
        for field in OPERATION_FIELDS:
            names.add(f"{operation.upper()}_{field.upper()}")
    return names


def load(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    """Assemble Settings from the required environment + the overrides."""
    for name in (
        *operation_env_names(),
        "MERG_MODEL",
        "DECISION_ENABLED",
        "DECISION_BASE_URL",
        "DECISION_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    get_settings.cache_clear()
    try:
        return get_settings()
    finally:
        get_settings.cache_clear()


# --- the registry -----------------------------------------------------------------


def test_the_registry_lists_the_operations_of_the_pipeline() -> None:
    """The registry: the list of the operations of the contour (without `decision` — the reserve slot
    has its own client and its own record in /health)."""
    assert OPERATION_NAMES == (
        "summarize",
        "title",
        "merge",
        "split",
        "classify",
        "describe",
        "judge",
        "structure_judge",
        "embed",
    )


def test_operation_fields_cover_the_brief_list() -> None:
    """The override fields — the list of the brief (9 fields, the flat names);
    LSBN-T-33 adds the tenth — the reasoning budget `reasoning_num_predict`;
    LSBN-E-2 (P-01) adds three budget knobs of the operation."""
    assert OPERATION_FIELDS == (
        "model",
        "provider",
        "base_url",
        "api_key",
        "think",
        "num_predict",
        "reasoning_num_predict",
        "timeout_sec",
        "context_tokens",
        "model_type",
        "budget_mode",
        "max_rounds",
        "watchdog_sec",
    )


def test_unknown_operation_name_is_rejected(monkeypatch) -> None:
    """for_operation with a name outside the registry — an error (the callers validate the name)."""
    with pytest.raises(ValueError, match="неизвестная операция"):
        SlotSpec.for_operation("summary", load(monkeypatch))


# --- the inheritance per field -------------------------------------------


def test_the_unset_operation_takes_the_default(monkeypatch) -> None:
    """An operation without its own env — the slot layer is outside the chain (LSBN-S-21).

    In the single mode the chain "operation -> default": the value of the slot
    (for example, `SUMMARY_MODEL`) is not taken by the operation.
    """
    settings = load(monkeypatch)
    spec, sources = SlotSpec.for_operation("title", settings)
    assert spec.name == "title"
    assert spec.model == ""
    assert spec.base_url == ""
    assert spec.model_source == "default"
    assert set(sources) == set(OPERATION_FIELDS)
    assert sources["model"] == "default"
    assert sources["provider"] == "default"


def test_partial_override_takes_the_defaults_elsewhere(monkeypatch) -> None:
    """A partial override (only MERGE_MODEL): the other fields —
    the defaults of the operation (the slot layer is outside the chain, LSBN-S-21)."""
    settings = load(
        monkeypatch, MERGE_MODEL="merge-only-model", SUMMARY_TIMEOUT_SEC="850"
    )  # SUMMARY_* — the rest of the group, it is not read
    spec, sources = SlotSpec.for_operation("merge", settings)
    assert spec.model == "merge-only-model"
    assert sources["model"] == "op"
    assert spec.base_url == ""  # neither a slot nor an operation — the default
    assert sources["base_url"] == "default"
    assert spec.read_timeout == 900.0
    assert sources["timeout_sec"] == "default"


def test_every_field_is_resolved_from_operation_env(monkeypatch) -> None:
    """The given fields of the operation override the slot: the model/address/timeout/
    think/budget/context/type/provider/key — the chain per field."""
    settings = load(
        monkeypatch,
        MERGE_MODEL="merge-model",
        MERGE_BASE_URL="http://merge.test:11434",
        MERGE_TIMEOUT_SEC="120",
        MERGE_THINK="false",
        MERGE_NUM_PREDICT="777",
        MERGE_REASONING_NUM_PREDICT="4000",
        MERGE_CONTEXT_TOKENS="8192",
        MERGE_MODEL_TYPE="reasoning",
        MERGE_PROVIDER="openai",
        MERGE_API_KEY="sk-merge-test",
        MERGE_BUDGET_MODE="capped",
        MERGE_MAX_ROUNDS="5",
        MERGE_WATCHDOG_SEC="30",
    )
    spec, sources = SlotSpec.for_operation("merge", settings)
    assert spec.model == "merge-model"
    assert spec.base_url == "http://merge.test:11434"
    assert spec.read_timeout == 120.0
    assert spec.think is False
    assert spec.num_predict == 777
    assert spec.reasoning_num_predict == 4000
    assert spec.context_tokens == 8192
    assert spec.model_type == "reasoning"
    assert spec.provider == "openai"
    assert spec.api_key == "sk-merge-test"
    # LSBN-E-2 (P-01): the budget knobs of the operation — from its own env.
    assert spec.budget_mode == "capped"
    assert spec.max_rounds == 5
    assert spec.watchdog_sec == 30
    assert all(sources[field] == "op" for field in OPERATION_FIELDS)
    assert spec.model_source == "op"


def test_the_slot_env_is_not_in_the_chain(monkeypatch) -> None:
    """A field that is not given by the operation is NOT taken from the slot (LSBN-S-21)."""
    settings = load(monkeypatch, SUMMARY_TIMEOUT_SEC="777")
    _spec, sources = SlotSpec.for_operation("title", settings)
    assert sources["model"] == "default"
    assert sources["timeout_sec"] == "default"
    assert SlotSpec.for_operation("title", settings)[0].read_timeout == 900.0


def test_operations_are_independent(monkeypatch) -> None:
    """MERGE_MODEL does not change summarize/title (the independence of the operations)."""
    settings = load(monkeypatch, MERGE_MODEL="merge-only-model")
    assert SlotSpec.for_operation("summarize", settings)[0].model == ""
    assert SlotSpec.for_operation("title", settings)[0].model == ""
    assert SlotSpec.for_operation("merge", settings)[0].model == "merge-only-model"


def test_embed_operation_overrides_timeout(monkeypatch) -> None:
    """EMBED_* overrides the encoding: the slot of embedding has no
    timeout of its own — the default is 720 s, the operation sets its own."""
    settings = load(monkeypatch, EMBED_MODEL="embed-x", EMBED_TIMEOUT_SEC="600")
    spec, sources = SlotSpec.for_operation("embed", settings)
    assert spec.model == "embed-x"
    assert spec.read_timeout == 600.0
    assert sources["model"] == "op"
    assert sources["timeout_sec"] == "op"


def test_describe_code_defaults_apply(monkeypatch) -> None:
    """The code defaults of the describe operation (the budget 512, think=false) — the lowest
    layer of the chain; DESCRIBE_NUM_PREDICT overrides them."""
    spec, _sources = SlotSpec.for_operation("describe", load(monkeypatch))
    assert spec.num_predict == 512
    assert spec.think is False
    over, _sources = SlotSpec.for_operation(
        "describe", load(monkeypatch, DESCRIBE_NUM_PREDICT="64")
    )
    assert over.num_predict == 64


def test_the_judge_operation_reads_its_own_env(monkeypatch) -> None:
    """The operation `judge`: `JUDGE_*` — its own env (the source `op`)."""
    settings = load(monkeypatch)
    spec, sources = SlotSpec.for_operation("judge", settings)
    assert spec.model == "slot-judge-model"
    # `JUDGE_*` — the env of the `judge` operation ITSELF, so the source is `op`.
    assert sources["model"] == "op"
    assert sources["provider"] == "op"


def test_structure_judge_operation_overrides(monkeypatch) -> None:
    """STRUCTURE_JUDGE_* overrides the model of the structure judge over the judge."""
    settings = load(monkeypatch, STRUCTURE_JUDGE_MODEL="structure-x")
    spec, sources = SlotSpec.for_operation("structure_judge", settings)
    assert spec.model == "structure-x"
    assert sources["model"] == "op"
    assert SlotSpec.for_operation("judge", settings)[0].model == "slot-judge-model"


# --- the reserve slot (F-12) is stronger ------------------------------------------


def test_decision_reserve_keeps_its_own_config(monkeypatch) -> None:
    """The reserve decision slot (F-12) is stronger: the override of the operations
    (both of the judge and of the merge) does not leak into DECISION_* — the reserve carries its own
    model/address, the main (generative) path — its own."""
    settings = load(
        monkeypatch,
        MERGE_MODEL="merge-only-model",
        STRUCTURE_JUDGE_MODEL="structure-x",
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://decision.test:11434",
        DECISION_MODEL="decision-model",
    )
    # The main path: the overrides apply.
    assert SlotSpec.for_operation("merge", settings)[0].model == "merge-only-model"
    assert SlotSpec.for_operation("structure_judge", settings)[0].model == (
        "structure-x"
    )
    # The reserve: the settings of ONLY the reserve slot (DECISION_*), the operations miss it.
    decision = SlotSpec.for_decision(settings)
    assert decision.model == "decision-model"
    assert decision.base_url == "http://decision.test:11434"
    assert SlotSpec.for_operation("merge", settings)[0].base_url != decision.base_url


# --- the WARN of an unknown operation name --------------------------------------


def test_unknown_operation_env_warns_not_fatal(monkeypatch) -> None:
    """MERG_MODEL (a typo) → the WARN unknown_operation; the service does not fall."""
    load(monkeypatch, MERG_MODEL="typo")
    warnings = unknown_operation_warnings()
    typo = [text for code, text in warnings if "MERG_MODEL" in text]
    assert typo, warnings
    assert all(code == "unknown_operation" for code, text in warnings if "MERG_MODEL" in text)  # noqa: E501
    # The valid names of the operations/the slot groups are not warned about.
    monkeypatch.delenv("MERG_MODEL", raising=False)
    assert not any("MERG_MODEL" in text for _code, text in unknown_operation_warnings())


def test_unknown_operation_env_is_ignored_by_settings(monkeypatch) -> None:
    """An unknown name does not break the parsing of Settings (extra=ignore).

    LSBN-S-21: the name of a group (`SUMMARY_MODEL`) is not in the configuration anymore —
    it is not read, like any unknown name.
    """
    settings = load(monkeypatch, MERG_MODEL="typo")
    assert "summary_model" not in type(settings).model_fields
    assert SlotSpec.for_operation("summarize", settings)[0].model == ""


def test_settings_timeouts_are_settings_not_operations(monkeypatch) -> None:
    """3.8.1: the global `*_TIMEOUT_SEC` — the fields of Settings, and not of the operations.

    The false WARNs on prod 3.8.0: the mask `<PREFIX>_<FIELD>` parsed
    `BACKUP_SHIP_TIMEOUT_SEC` as `BACKUP_SHIP` + `TIMEOUT_SEC` and complained about
    an "unknown operation". The settings are read as usual nevertheless.
    """
    settings = load(
        monkeypatch,
        BACKUP_SHIP_TIMEOUT_SEC="300",
        SHUTDOWN_TIMEOUT_SEC="30",
        SLOT_MIN_TIMEOUT_SEC="300",
    )
    names = (
        "BACKUP_SHIP_TIMEOUT_SEC",
        "SHUTDOWN_TIMEOUT_SEC",
        "SLOT_MIN_TIMEOUT_SEC",
    )
    warnings = [text for _code, text in unknown_operation_warnings(settings)]
    assert not [text for text in warnings if any(name in text for name in names)], warnings
    # The settings are really applied, and not dropped as an "operation".
    assert settings.backup_ship_timeout_sec == 300
    assert settings.shutdown_timeout_sec == 30
    assert settings.slot_min_timeout_sec == 300


def test_invented_operation_name_still_warns(monkeypatch) -> None:
    """An invented name is neither in the Settings nor in the registry — the WARN stays."""
    settings = load(monkeypatch, FROBNICATE_MODEL="typo")
    warnings = [text for _code, text in unknown_operation_warnings(settings)]
    assert [text for text in warnings if "FROBNICATE_MODEL" in text], warnings


def test_known_env_names_come_from_settings_fields() -> None:
    """The list of the known env names is built by the fields of Settings (3.8.1)."""
    known = settings_env_names()
    assert {
        "BACKUP_SHIP_TIMEOUT_SEC",
        "SHUTDOWN_TIMEOUT_SEC",
        "SLOT_MIN_TIMEOUT_SEC",
    } <= known
    assert "MERG_MODEL" not in known


# --- the validation of the configuration of the operations ----------------------------------------


def test_operation_timeout_validation(monkeypatch) -> None:
    """A zero timeout of an operation — the same fatal validation as for the slots."""
    with pytest.raises(ConfigError, match="merge_timeout_sec"):
        load(monkeypatch, MERGE_TIMEOUT_SEC="0")


def test_operation_provider_validation(monkeypatch) -> None:
    """A foreign provider of an operation — the fatal validation (ollama|openai)."""
    with pytest.raises(ConfigError, match="провайдер операции"):
        load(monkeypatch, TITLE_PROVIDER="anthropic")


def test_operation_warnings_use_slot_rules(monkeypatch) -> None:
    """An overridden operation goes through the rules of `slot_config_warnings`:
    a reasoning model with a short timeout → timeout_short."""
    settings = load(
        monkeypatch,
        MERGE_MODEL_TYPE="reasoning",
        MERGE_TIMEOUT_SEC="60",
    )
    spec, _sources = SlotSpec.for_operation("merge", settings)
    codes = [code for code, _text in LLMClient.slot_config_warnings(spec)]
    assert "timeout_short" in codes


# --- /health.operations ------------------------------------------------------


def test_operations_health_block_hides_addresses(monkeypatch) -> None:
    """The snapshot of /health.operations: the model/provider/source, WITHOUT the addresses."""
    from app.services.operations import operations_health

    settings = load(monkeypatch, MERGE_MODEL="merge-only-model")
    block = operations_health(settings)
    assert set(block) == set(OPERATION_NAMES)
    assert block["merge"]["model"] == "merge-only-model"
    assert block["merge"]["provider"] == "ollama"
    assert block["merge"]["source"] == "op"
    # LSBN-T-33: next to the model — the separate budgets of the operation; the context
    # is unknown → the degradation to the previous merge ceiling (35000), reasoning=0.
    assert block["merge"]["answer_budget"] == 35000
    assert block["merge"]["reasoning_budget"] == 0
    assert block["merge"]["sent_budget"] == 35000
    assert block["title"]["source"] == "default"  # the slot layer is outside the chain
    assert block["embed"]["source"] == "default"  # EMBED_MODEL is not given
    for name, snapshot in block.items():
        assert set(snapshot) == _expected_fields(name)
        assert "base_url" not in snapshot
        assert "http" not in str(snapshot)


# --- the log: ChatMeta carries the address and the source --------------------------------


def test_slot_call_log_fields_carry_base_url_and_source() -> None:
    """`slot_call`/the event of a refusal carry the base_url and the config_source from ChatMeta
    (decision №4 of the brief: the address — into the log, not into /health)."""

    from app.services.llm_client import ChatMeta
    from app.services.worker import _call_log_fields

    meta = ChatMeta(
        slot="summary",
        provider="ollama",
        model="merge-only-model",
        operation="merge",
        model_type="generation",
        budget=1,
        budget_source="explicit",
        prompt_tokens=None,
        completion_tokens=None,
        reasoning_tokens=None,
        had_thinking=False,
        thinking_chars=0,
        finish_reason="stop",
        truncated=False,
        duration_ms=1,
        base_url="http://merge.test:11434",
        config_source="op",
    )
    fields = _call_log_fields(meta)
    assert fields["base_url"] == "http://merge.test:11434"
    assert fields["config_source"] == "op"


def _expected_fields(name: str) -> set[str]:
    """The fields of the entry of the operation (spec 6.9, design 4.7).

    The repair part belongs to the eight generative operations; `embed` has no
    repair cycle (design 4.7); the defects belong to the summary alone.
    """
    from app.services.operations import GENERATIVE_OPERATIONS

    fields = {
        "model",
        "provider",
        "source",
        "answer_budget",
        "reasoning_budget",
        "sent_budget",
        "answer_source",
        "reasoning_source",
        "budget_mode",
        "budget_mode_reason",
        "context_tokens",
        "context_source",
    }
    if name in GENERATIVE_OPERATIONS:
        fields |= {
            "max_rounds",
            "watchdog_sec",
            "rounds_last",
            "rounds_avg",
            "last_repair_reason",
            "last_repair_detail",
            "counters",
        }
    if name == "summarize":
        fields |= {"defects"}
    return fields
