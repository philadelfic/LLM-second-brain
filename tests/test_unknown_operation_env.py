"""The typo scanner of the operation env names (release 3.10.0, LSBN-S-21).

Why this file. The scanner of the unknown operation env names is alive and it
is the only guard of the env surface of the contour: a name that no operation
claims is reported (and ignored), a name of an operation is silent. The names
of the old slot GROUPS are exactly such names now — the layer is gone, so they
are unknown names, not a special case.

The checks live here (they used to live in the file about the migration of the
old names — the migration itself is over, the scanner is not).
"""

from __future__ import annotations

import os

import pytest

from app.config import Settings, get_settings
from app.services.operations import (
    KNOWN_ENV_PREFIXES,
    OPERATION_FIELDS,
    OPERATION_REGISTRY,
    env_name,
    resolve_operation,
    unknown_operation_warnings,
)

DEV_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The prefixes of the operations and of the global slot knobs — the names that
# must NEVER be reported as unknown.
KNOWN_PREFIXES = (
    "SUMMARIZE_", "TITLE_", "MERGE_", "SPLIT_", "CLASSIFY_", "DESCRIBE_",
    "STRUCTURE_JUDGE_", "EMBED_", "JUDGE_", "DECISION_", "SLOT_",
)

# The required env of the service (the validator needs them in every contour).
REQUIRED_ENV: dict[str, str] = {
    "MCP_AUTH_TOKEN": "test-secret-token",
    "JUDGE_BASE_URL": "http://127.0.0.1:1",
    "JUDGE_MODEL": "snapshot-judge-model",
}


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """A clean env: no operation names, no slot knobs, no group names."""
    for name in list(os.environ):
        if name.endswith(("_MODEL", "_BASE_URL", "_API_KEY", "_NUM_PREDICT")):
            monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    return monkeypatch


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in {**REQUIRED_ENV, **env}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _warnings_about(settings: Settings, prefixes: tuple[str, ...]) -> list[str]:
    """The texts of the warnings that speak about the given prefixes."""
    texts = [text for _code, text in unknown_operation_warnings(settings)]
    return [text for text in texts if any(prefix in text for prefix in prefixes)]


def test_an_unknown_operation_env_is_reported(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """A name that no operation claims is reported (and ignored)."""
    settings = _settings(clean_env, SUMMARY_MODEL="old-model")
    texts = _warnings_about(settings, ("SUMMARY_MODEL",))
    assert texts, unknown_operation_warnings(settings)


def test_the_operation_names_are_silent(clean_env: pytest.MonkeyPatch) -> None:
    """The names of the operations never warn."""
    clean_env.setenv("SUMMARIZE_MODEL", "new-model")
    clean_env.setenv("TITLE_MODEL", "new-model")
    clean_env.setenv("EMBED_MODEL", "new-model")
    clean_env.setenv("STRUCTURE_JUDGE_MODEL", "new-model")
    settings = _settings(clean_env)
    assert _warnings_about(settings, KNOWN_PREFIXES) == []


def test_the_global_slot_knobs_are_silent(clean_env: pytest.MonkeyPatch) -> None:
    """`SLOT_PAUSE_AFTER` / `SLOT_PAUSE_SEC` / ... -> no warning."""
    clean_env.setenv("SLOT_PAUSE_AFTER", "5")
    clean_env.setenv("SLOT_PAUSE_SEC", "300")
    clean_env.setenv("SLOT_PROMPT_RESERVE_TOKENS", "128")
    clean_env.setenv("SLOT_MAX_OUTPUT_TOKENS", "4096")
    settings = _settings(clean_env)
    assert _warnings_about(settings, KNOWN_PREFIXES) == []
    # the knobs are read and keep their meaning (the base of the per-op thresholds)
    assert settings.slot_pause_after == 5
    assert settings.slot_pause_sec == 300
    assert settings.slot_prompt_reserve_tokens == 128


def test_the_decision_prefix_is_never_an_unknown_name(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """`DECISION_*` is the env of the `decision` operation - it never warns."""
    settings = _settings(
        clean_env,
        DECISION_MODEL="decision-model",
        DECISION_BASE_URL="http://127.0.0.1:1",
        DECISION_TIMEOUT_SEC="300",
    )
    assert _warnings_about(settings, ("DECISION_",)) == []


def test_the_decision_env_name_stays_the_decision_prefix() -> None:
    """The `decision` operation keeps the DECISION_* prefix (the owner's Q2)."""
    assert env_name("decision", "model") == "DECISION_MODEL"
    assert "decision" in OPERATION_REGISTRY


def test_the_registry_names_the_operations() -> None:
    """Every name the registry knows is an env name of the registry."""
    known = {
        env_name(operation, field)
        for operation in OPERATION_REGISTRY
        for field in OPERATION_FIELDS
    }
    assert known
    for operation in OPERATION_REGISTRY:
        assert env_name(operation, "model") in known
        assert operation.lower() in KNOWN_ENV_PREFIXES


def test_the_compose_carries_the_operation_names() -> None:
    """`docker-compose.yml`: the names of the operations are in the contour."""
    with open(os.path.join(DEV_ROOT, "docker-compose.yml"), encoding="utf-8") as fh:
        text = fh.read()
    for name in (
        "SUMMARIZE_MODEL", "TITLE_MODEL", "MERGE_MODEL", "SPLIT_MODEL",
        "CLASSIFY_MODEL", "DESCRIBE_MODEL", "STRUCTURE_JUDGE_MODEL",
        "EMBED_MODEL", "JUDGE_MODEL",
    ):
        assert name in text


def test_the_docs_carry_the_transition_table() -> None:
    """`docs/CONFIG.md`: the old -> new table and the release that removed it."""
    with open(os.path.join(DEV_ROOT, "docs", "CONFIG.md"), encoding="utf-8") as fh:
        text = fh.read()
    assert "SUMMARY_MODEL" in text
    assert "SUMMARIZE_MODEL" in text
    assert "EMBEDDING_MODEL" in text
    assert "EMBED_MODEL" in text
    assert "3.10.0" in text


# --- the old group names are inert (release 3.10.0, LSBN-S-21) ---------------


def test_the_old_group_names_are_not_read_by_the_configuration(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The group name is not read at all: there is no such field in the configuration."""
    settings = _settings(
        clean_env,
        SUMMARY_MODEL="old-model",
        EMBEDDING_MODEL="old-embed",
        SUMMARY_BASE_URL="http://old.test:9",
    )
    for field in (
        "summary_model",
        "embedding_model",
        "summary_base_url",
        "embedding_base_url",
    ):
        assert field not in type(settings).model_fields
        assert not hasattr(settings, field)


def test_the_old_group_name_does_not_reach_the_operation(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The value of the group does not act: the operation keeps its own."""
    settings = _settings(clean_env, SUMMARY_MODEL="old-model")
    _values, sources = resolve_operation("summarize", settings)
    assert sources["model"] == "default"


def test_the_startup_with_the_old_name_is_not_fatal(
    clean_env: pytest.MonkeyPatch,
) -> None:
    """The contour comes up: a leftover group value is not a fatal error."""
    settings = _settings(clean_env, SUMMARY_MODEL="old-model")
    assert settings.summarize_model != "old-model"


def test_the_old_group_names_are_not_operation_names() -> None:
    """The old groups are the prefixes no operation claims."""
    for group in ("summary", "embedding"):
        assert group not in OPERATION_REGISTRY
        assert group not in KNOWN_ENV_PREFIXES


def test_no_new_env_prefix_was_introduced() -> None:
    """No OPERATION_* / SLOT_MODEL_* env name: the names are `<OP>_*` only."""
    for field in Settings.model_fields:
        assert not field.upper().startswith("OPERATION_")
        assert not field.upper().startswith("SLOT_MODEL_")
