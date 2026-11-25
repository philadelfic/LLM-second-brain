"""The operation knobs `<OP>_BUDGET_MODE`, `<OP>_MAX_ROUNDS`, `<OP>_WATCHDOG_SEC`
(release 3.10.0, LSBN-E-2, P-01).

The chain is "operation env -> code default": the env of the operation
overrides the value, without it the code default applies (the mode
`unlimited`, three rounds, no base of the soft deadline). An inadmissible
value is a startup error. The eight generative operations carry the knobs;
`embed` and `decision` are not among them (FR-41.15).
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, get_settings
from app.services.llm_client import SlotSpec
from app.services.operations import GENERATIVE_OPERATION_NAMES

# The eight generative operations (the order of the registry).
OPERATIONS: tuple[str, ...] = (
    "summarize",
    "title",
    "merge",
    "split",
    "classify",
    "describe",
    "judge",
    "structure_judge",
)


def _settings(tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _spec(operation: str, settings: Settings) -> SlotSpec:
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec


def test_the_knobs_reach_every_operation(tmp_path, monkeypatch) -> None:
    """The env of the operation reaches the spec of every one of the eight."""
    expected = {
        "summarize": (5, 30),
        "title": (6, 31),
        "merge": (7, 32),
        "split": (8, 33),
        "classify": (9, 34),
        "describe": (10, 35),
        "judge": (2, 36),
        "structure_judge": (1, 37),
    }
    env = {}
    for operation, (rounds, watchdog) in expected.items():
        env[f"{operation.upper()}_BUDGET_MODE"] = "capped"
        env[f"{operation.upper()}_MAX_ROUNDS"] = str(rounds)
        env[f"{operation.upper()}_WATCHDOG_SEC"] = str(watchdog)
    settings = _settings(tmp_path, monkeypatch, **env)
    for operation, (rounds, watchdog) in expected.items():
        spec = _spec(operation, settings)
        assert spec.budget_mode == "capped", operation
        assert spec.max_rounds == rounds, operation
        assert spec.watchdog_sec == watchdog, operation


def test_the_defaults_without_the_new_env(tmp_path, monkeypatch) -> None:
    """Without the new env the code defaults apply: unlimited, 3 rounds, 0."""
    settings = _settings(tmp_path, monkeypatch)
    for operation in OPERATIONS:
        spec = _spec(operation, settings)
        assert spec.budget_mode == "unlimited", operation
        assert spec.max_rounds == 3, operation
        assert spec.watchdog_sec == 0, operation


def test_embed_and_decision_stay_capped(tmp_path, monkeypatch) -> None:
    """`embed` and `decision` are not generative - their budget is capped."""
    settings = _settings(tmp_path, monkeypatch)
    assert "embed" not in GENERATIVE_OPERATION_NAMES
    assert "decision" not in GENERATIVE_OPERATION_NAMES
    for operation in ("embed", "decision"):
        assert _spec(operation, settings).budget_mode == "capped"
    # FR-41.15: the real decision slot (the factory of the client) is capped.
    assert SlotSpec.for_decision(settings).budget_mode == "capped"


def test_the_default_of_the_mode_is_capped() -> None:
    """The default of the field is `capped` (the design, P-01)."""
    assert SlotSpec.__dataclass_fields__["budget_mode"].default == "capped"


@pytest.mark.parametrize(
    ("env_name", "value"),
    [
        ("SUMMARIZE_BUDGET_MODE", "wide"),
        ("TITLE_BUDGET_MODE", "unlimited!"),
        ("MERGE_MAX_ROUNDS", "0"),
        ("SPLIT_MAX_ROUNDS", "11"),
        ("CLASSIFY_MAX_ROUNDS", "-1"),
        ("DESCRIBE_WATCHDOG_SEC", "-5"),
        ("JUDGE_WATCHDOG_SEC", "-1"),
        ("STRUCTURE_JUDGE_MAX_ROUNDS", "many"),
    ],
)
def test_an_inadmissible_value_is_a_startup_error(
    tmp_path, monkeypatch, env_name: str, value: str
) -> None:
    """An inadmissible value of a knob - the start refuses the configuration."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv(env_name, value)
    get_settings.cache_clear()
    with pytest.raises(ConfigError):
        get_settings()
    get_settings.cache_clear()


def test_the_mode_is_read_case_insensitively(tmp_path, monkeypatch) -> None:
    """The spelling of the mode is normalized: `CAPPED` is `capped`."""
    settings = _settings(tmp_path, monkeypatch, SUMMARIZE_BUDGET_MODE="CAPPED")
    assert _spec("summarize", settings).budget_mode == "capped"
