"""The slot budget's defaults and validation (#49, release 3.2.0; arch §8, §13.2).

    The budget defaults — auto ("as much as fits"): 0 in `*_NUM_PREDICT`, 0 in the
    contexts; the reserve and the protective ceiling are set. A reserve smaller
    than the declared context — a fatal configuration error.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, get_settings

REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "lfm2.5:latest",
    "MCP_AUTH_TOKEN": "test-secret-token",
}


def load(monkeypatch: pytest.MonkeyPatch, **overrides: str):
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    get_settings.cache_clear()
    try:
        return get_settings()
    finally:
        get_settings.cache_clear()


def test_auto_defaults(monkeypatch) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)
    settings = load(monkeypatch)
    assert settings.merge_num_predict == 0
    assert settings.judge_num_predict == 0
    assert settings.judge_context_tokens == 0
    # LSBN-S-21: group budgets are cut out — each operation has its own env
    assert settings.summarize_num_predict is None
    assert settings.summarize_context_tokens is None
    assert settings.slot_prompt_reserve_tokens == 512
    assert settings.slot_max_output_tokens == 32768


def test_reserve_above_context_fatal(monkeypatch) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)
    with pytest.raises(ConfigError, match="slot_prompt_reserve_tokens"):
        load(
            monkeypatch,
            SUMMARIZE_CONTEXT_TOKENS="4096",
            SLOT_PROMPT_RESERVE_TOKENS="8192",
        )


def test_a_context_of_zero_of_an_operation_starts(monkeypatch) -> None:
    """Context 0 for an operation means "unknown"; the start passes (LSBN-S-21).

    Regression to fix 0879932: an explicit 0 in the operation env (`MERGE_CONTEXT_TOKENS=0`)
    is a legitimate value ("context unknown", auto-budget degradation). It
    must not kill the start by comparing the headroom with zero.
    """
    monkeypatch.delenv("DB_PATH", raising=False)
    settings = load(monkeypatch, MERGE_CONTEXT_TOKENS="0")
    assert settings.merge_context_tokens == 0


def test_thinking_judge_without_budget_is_fatal(monkeypatch) -> None:
    """A thinking judge with auto-budget and an unknown context — a fatal start.

    Otherwise the auto-budget degrades to the previous cap of the judge operation (256 tokens),
    reasoning eats the answer and the verdict never comes (live failure 12.11.2026).
    """
    monkeypatch.delenv("DB_PATH", raising=False)
    with pytest.raises(ConfigError, match="JUDGE_NUM_PREDICT"):
        load(monkeypatch, JUDGE_THINK="true")


def test_thinking_judge_with_explicit_budget_ok(monkeypatch) -> None:
    """An explicit budget or a declared context of a thinking judge — the start is possible."""
    monkeypatch.delenv("DB_PATH", raising=False)
    settings = load(monkeypatch, JUDGE_THINK="true", JUDGE_NUM_PREDICT="4096")
    assert settings.judge_num_predict == 4096
    settings = load(
        monkeypatch, JUDGE_THINK="true", JUDGE_CONTEXT_TOKENS="131072"
    )
    assert settings.judge_context_tokens == 131072


def test_thoughtless_judge_auto_budget_ok(monkeypatch) -> None:
    """A non-thinking judge with auto-budget — the previous behavior, the start is possible."""
    monkeypatch.delenv("DB_PATH", raising=False)
    settings = load(monkeypatch, JUDGE_THINK="false")
    assert settings.judge_think is False
