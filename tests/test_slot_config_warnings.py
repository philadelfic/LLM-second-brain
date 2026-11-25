"""Slot configuration warnings (№49, release 3.2.0; arch §7.2, §13.5).

A pure function `LLMClient.slot_config_warnings(spec)` — without network and app
start: five codes (`reasoning_tight_budget`, `reasoning_think_off`,
`budget_gt_context`, `context_unknown`, `timeout_short`) fire when appropriate and
stay silent on a clean configuration. The model type decides which protections apply:
`generation` + `think=false` — a standard prohibition, not a warning.
"""

from __future__ import annotations

from app.services.llm_client import LLMClient, SlotSpec


def make_spec(**over: object) -> SlotSpec:
    base: dict[str, object] = {
        "name": "summary",
        "provider": "ollama",
        "base_url": "http://slot.test",
        "model": "m",
        "api_key": "",
        "read_timeout": 900.0,
        "context_tokens": 32768,
    }
    base.update(over)
    return SlotSpec(**base)  # type: ignore[arg-type]


def codes(spec: SlotSpec) -> list[str]:
    return [code for code, _text in LLMClient.slot_config_warnings(spec)]


def test_reasoning_tight_budget() -> None:
    """reasoning + context 8192 + explicit budget 256 → little room for reasoning."""
    spec = make_spec(model_type="reasoning", context_tokens=8192, num_predict=256)
    assert "reasoning_tight_budget" in codes(spec)


def test_reasoning_tight_budget_ok_at_default() -> None:
    """reasoning + context 32768 + auto-budget → no warning."""
    spec = make_spec(model_type="reasoning", context_tokens=32768, num_predict=0)
    assert codes(spec) == []


def test_reasoning_think_off() -> None:
    """reasoning + think=False → is reasoning forbidden deliberately?"""
    spec = make_spec(model_type="reasoning", think=False)
    assert "reasoning_think_off" in codes(spec)


def test_think_off_without_reasoning_is_quiet() -> None:
    """generation + think=False → a standard prohibition, no warning."""
    spec = make_spec(model_type="generation", think=False)
    assert codes(spec) == []


def test_budget_gt_context() -> None:
    """An explicit budget of 40000 with context 32768 → the server will truncate/reject."""
    spec = make_spec(context_tokens=32768, num_predict=40000)
    assert "budget_gt_context" in codes(spec)


def test_context_unknown_warns() -> None:
    """Context 0 → degradation to the previous caps, exactly one warning."""
    spec = make_spec(context_tokens=0)
    assert codes(spec) == ["context_unknown"]


def test_timeout_short() -> None:
    """reasoning + timeout 60 s → long reasoning looks like a timeout."""
    spec = make_spec(model_type="reasoning", read_timeout=60.0)
    assert "timeout_short" in codes(spec)


def test_clean_config_no_warnings() -> None:
    """generation + context 32768 + timeout 900 → the list is empty."""
    spec = make_spec(model_type="generation", context_tokens=32768, read_timeout=900.0)
    assert codes(spec) == []
