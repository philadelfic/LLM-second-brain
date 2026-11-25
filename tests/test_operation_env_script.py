"""The env names of the operations — the one place that spells them (3.10.0).

    `scripts/operation_env.py` is the module the scripts of the contour import:
    it knows HOW an operation is spelled in the environment (`SUMMARIZE_*`,
    `EMBED_*`) and what the effective values of an operation are.

    The checks here are UNIT checks of that module — no contour, no model, no
    network. The live tier (the ranking measurement, the live env file) is the
    zone of the acceptance (S-19c) — it is not restored here.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from app.config import get_settings

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "operation_env.py"


def _module():
    """The module of the script — loaded by its path (it is a script)."""
    spec = importlib.util.spec_from_file_location("operation_env", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["operation_env"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def operation_env():
    return _module()


def test_the_env_prefix_is_the_name_of_the_operation(operation_env) -> None:
    """The prefix of the env of an operation is its own name."""
    assert operation_env.env_prefix("summarize") == "SUMMARIZE"
    assert operation_env.env_prefix("embed") == "EMBED"
    assert operation_env.env_prefix("structure_judge") == "STRUCTURE_JUDGE"


def test_the_env_name_of_a_field(operation_env) -> None:
    """The env name of a field is the prefix and the field."""
    assert operation_env.env_name("summarize", "model") == "SUMMARIZE_MODEL"
    assert operation_env.env_name("embed", "base_url") == "EMBED_BASE_URL"


def test_the_effective_embed_values_when_the_env_is_not_set(
    operation_env, monkeypatch
) -> None:
    """The operation env is NOT set: the effective values are the defaults.

    An unset env is not an empty value of the contour — the operation keeps
    the defaults of the code (the values of the env of the OPERATION are the
    only source).
    """
    for name in ("EMBED_MODEL", "EMBED_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    try:
        settings = get_settings()
        model, base_url = operation_env.effective_embed(settings)
    finally:
        get_settings.cache_clear()
    assert model == ""
    assert base_url == ""


def test_the_effective_embed_values_when_the_env_is_set(
    operation_env, monkeypatch
) -> None:
    """The env of the operation IS set: the effective values are its own."""
    monkeypatch.setenv("EMBED_MODEL", "qwen3-embedding:4b")
    monkeypatch.setenv("EMBED_BASE_URL", "http://192.168.3.109:11434")
    get_settings.cache_clear()
    try:
        settings = get_settings()
        model, base_url = operation_env.effective_embed(settings)
    finally:
        get_settings.cache_clear()
    assert model == "qwen3-embedding:4b"
    assert base_url == "http://192.168.3.109:11434"


def test_the_script_prints_the_prefix_of_an_operation(
    operation_env, capsys
) -> None:
    """As a command: the prefix of the operation (and nothing else)."""
    assert operation_env.main(["summarize"]) == 0
    assert capsys.readouterr().out.strip() == "SUMMARIZE"


def test_the_script_refuses_an_unknown_operation(operation_env, capsys) -> None:
    """An unknown name is a usage error — the code is 2, not a traceback."""
    assert operation_env.main(["nosuchoperation"]) == 2
    assert "nosuchoperation" in capsys.readouterr().err
