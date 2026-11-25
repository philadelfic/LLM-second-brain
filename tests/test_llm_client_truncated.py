"""The trim versus the empty answer: the precedence rule (lsbdef-0008, 3.2.0).

    A unit via httpx.MockTransport — no network. An empty `content` at
    `done_reason`/`finish_reason = length` is a budget TRIM (the `truncated`
    flag), not an "empty answer" (`empty`): exactly this case (a reasoning model
    ate the output budget) drove the judge queue into an eternal loop. The flags
    are mutually exclusive, so `classify_llm_error` regularly gives
    `SlotOutcome.TRUNCATED`. A non-empty trimmed answer is still returned.
"""

from __future__ import annotations

import httpx
import pytest

from app.config import get_settings
from app.services.llm_client import LLMClient, LLMError, SlotSpec


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def unlimited_spec(monkeypatch: pytest.MonkeyPatch, operation: str = "summarize") -> SlotSpec:
    """P-13 in the WORKING default: `unlimited` via `<OP>_BUDGET_MODE` (I-5)."""
    settings = make_settings(
        monkeypatch, **{f"{operation.upper()}_BUDGET_MODE": "unlimited"}
    )
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec


def make_spec(provider: str = "ollama", **over: object) -> SlotSpec:
    base: dict[str, object] = {
        "name": "summary" if provider == "ollama" else "judge",
        "provider": provider,
        "base_url": "http://slot.test",
        "model": "m",
        "api_key": "",
        "read_timeout": 5.0,
    }
    base.update(over)
    return SlotSpec(**base)  # type: ignore[arg-type]


def make_client(spec: SlotSpec, body: dict) -> LLMClient:
    return LLMClient(
        spec, transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    )


def ollama_body(**over: object) -> dict:
    body = {
        "model": "m",
        "message": {"role": "assistant", "content": "Ответ модели."},
        "done": True,
    }
    body.update(over)
    return body


def openai_body(**over: object) -> dict:
    body = {
        "id": "chatcmpl-1",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Ответ."}}
        ],
    }
    body.update(over)
    return body


def test_empty_with_length_is_truncated() -> None:
    """`done_reason=length` + empty content → truncated, NOT empty (§13.8)."""
    body = ollama_body(done_reason="length")
    body["message"]["content"] = ""
    with pytest.raises(LLMError) as excinfo:
        make_client(make_spec(), body).chat_result("sys", "user")
    assert excinfo.value.truncated is True
    assert excinfo.value.empty is False


def test_empty_without_length_is_empty() -> None:
    """`done_reason=stop` + empty content → the old empty, without truncated."""
    body = ollama_body(done_reason="stop")
    body["message"]["content"] = "   "
    with pytest.raises(LLMError) as excinfo:
        make_client(make_spec(), body).chat_result("sys", "user")
    assert excinfo.value.empty is True
    assert excinfo.value.truncated is False


def test_truncated_with_content_returns_content() -> None:
    """A non-empty trimmed answer is returned; the flag goes into ChatMeta."""
    body = ollama_body(done_reason="length")
    result = make_client(make_spec(), body).chat_result("sys", "user")
    assert result.content == "Ответ модели."
    assert result.meta.truncated is True
    assert result.meta.finish_reason == "length"


def test_openai_length_same_rule() -> None:
    """openai `finish_reason=length` + empty content → truncated (the same rule)."""
    body = openai_body()
    body["choices"][0]["message"]["content"] = ""
    body["choices"][0]["finish_reason"] = "length"
    with pytest.raises(LLMError) as excinfo:
        make_client(make_spec("openai"), body).chat_result("sys", "user")
    assert excinfo.value.truncated is True
    assert excinfo.value.empty is False


def test_truncated_with_the_limit_carries_budget_stop_reason() -> None:
    """Release 3.10.0 (P-13, spec 6.7): `length` with a sent limit and an empty
    content - after the auto-retry is exhausted the metadata says why."""
    body = ollama_body(done_reason="length")
    body["message"]["content"] = ""
    with pytest.raises(LLMError) as excinfo:
        make_client(make_spec(), body).chat_result("sys", "user", num_predict=10)
    assert excinfo.value.meta is not None
    assert excinfo.value.meta.stop_reason == "budget_eaten_by_reasoning"


def test_length_without_the_limit_is_a_runaway() -> None:
    """Release 3.10.0 (P-13, spec 6.7): `length` without a sent limit is a
    runaway - the result carries the sign, the cycle does not check it."""
    body = ollama_body(done_reason="length", message={"role": "assistant", "content": "обрыв"})
    result = make_client(make_spec(no_output_limits=True), body).chat_result(
        "sys", "user"
    )
    assert result.content == "обрыв"
    assert result.meta.stop_reason == "runaway"
    assert result.meta.watchdog == "length_unlimited"


# --- C-1 / I-5: the runaway in the WORKING default (`unlimited`) ---------------


@pytest.mark.parametrize("thinking", [None, "рассуждение " * 10])
def test_empty_runaway_without_the_limit_is_a_refusal(
    monkeypatch: pytest.MonkeyPatch, thinking: str | None
) -> None:
    """C-1: `length` + empty content with NO limit stays a CLIENT REFUSAL (D-3).

    The base contract: the not-yet-migrated callers must not receive an empty
    result that `cap_summary` would save as a summary (invariant I-13). The
    exception carries the new classifier metadata for the repair cycle.
    """
    body = ollama_body(done_reason="length")
    body["message"]["content"] = ""
    if thinking is not None:
        body["message"]["thinking"] = thinking
    with pytest.raises(LLMError) as excinfo:
        make_client(unlimited_spec(monkeypatch), body).chat_result("sys", "user")
    error = excinfo.value
    assert error.truncated is True
    assert error.empty is False
    assert error.meta is not None
    assert error.meta.stop_reason == "runaway"
    assert error.meta.watchdog == "length_unlimited"
    assert error.meta.num_predict_sent is None
    assert error.meta.budget_mode == "unlimited"


def test_unlimited_length_without_the_limit_is_a_runaway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I-5: the runaway is checked in `unlimited`, set through `<OP>_BUDGET_MODE`.

    No legacy `no_output_limits` flag: the request carries no limit because of
    the budget mode itself.
    """
    body = ollama_body(
        done_reason="length", message={"role": "assistant", "content": "  обрыв  "}
    )
    spec = unlimited_spec(monkeypatch)
    assert spec.no_output_limits is False
    result = make_client(spec, body).chat_result("sys", "user")
    assert result.content == "обрыв"  # the contract of the base: stripped
    assert result.meta.stop_reason == "runaway"
    assert result.meta.watchdog == "length_unlimited"
    assert result.meta.budget_mode == "unlimited"


def test_unlimited_stop_with_empty_content_and_thinking_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """I-5: `stop` + empty content + reasoning - the `empty` refusal in unlimited."""
    body = ollama_body(done_reason="stop")
    body["message"]["content"] = ""
    body["message"]["thinking"] = "думал, но не ответил"
    with pytest.raises(LLMError) as excinfo:
        make_client(unlimited_spec(monkeypatch), body).chat_result("sys", "user")
    assert excinfo.value.empty is True
    assert excinfo.value.meta is not None
    assert excinfo.value.meta.budget_mode == "unlimited"
