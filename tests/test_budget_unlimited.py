"""The unlimited budget mode in the transport (release 3.10.0, LSBN-E-2,
P-03 and P-05).

The limit of the generation is NOT sent to the provider (no `num_predict`, no
`max_tokens`), but the window (`options.num_ctx`) and the temperature are. The
auto-retry with the doubled budget belongs to the capped mode only. The
degradation to `capped` follows the matrix of spec 6.6, with an explicit
reason.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings, get_settings
from app.services import llm_client
from app.services.llm_client import (
    DEFAULT_CONTEXT_TOKENS,
    TEMPERATURE,
    LLMClient,
    LLMError,
    LLMReasoningBudgetError,
    SlotSpec,
)

SYSTEM = "The system prompt of the test."
USER = "The user text of the test."


@pytest.fixture(autouse=True)
def _clean_process_degradation():
    """The degradation of the budget mode is a state of the process."""
    llm_client.reset_budget_degradation()
    yield
    llm_client.reset_budget_degradation()


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _spec(operation: str, settings: Settings) -> SlotSpec:
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec


class _Recorder:
    def __init__(self, actions: list) -> None:
        self.actions = actions
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        action = self.actions.pop(0) if len(self.actions) > 1 else self.actions[0]
        if isinstance(action, Exception):
            raise action
        return action

    @property
    def calls(self) -> int:
        return len(self.requests)

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].read().decode())


def _client(
    settings: Settings, actions: list, operation: str = "summarize"
) -> tuple[LLMClient, _Recorder]:
    recorder = _Recorder(actions)
    return (
        LLMClient(
            _spec(operation, settings),
            transport=httpx.MockTransport(recorder.handler),
        ),
        recorder,
    )


def _ollama_ok(content: str = "The answer.", thinking: str | None = None) -> httpx.Response:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "message": message,
            "done": True,
            "done_reason": "stop",
        },
    )


def _openai_ok(content: str = "The answer.") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


# --- the body of the request ------------------------------------------------


def test_the_unlimited_ollama_body_has_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No `num_predict`, but the window and the temperature are sent."""
    settings = _settings(monkeypatch)
    client, recorder = _client(settings, [_ollama_ok()])
    client.chat(SYSTEM, USER)
    options = recorder.body()["options"]
    assert "num_predict" not in options
    assert options["temperature"] == TEMPERATURE
    assert options["num_ctx"] == 32768


def test_the_unlimited_openai_body_has_no_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No `max_tokens`, the temperature is sent."""
    settings = _settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
    client, recorder = _client(settings, [_openai_ok()])
    client.chat(SYSTEM, USER)
    body = recorder.body()
    assert "max_tokens" not in body
    assert body["temperature"] == TEMPERATURE


def test_the_bodies_with_and_without_thinking_differ_only_by_the_ban(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """think=true and think=false differ only by the explicit ban."""
    settings = _settings(monkeypatch)
    client, recorder = _client(settings, [_ollama_ok(), _ollama_ok()])
    client.chat(SYSTEM, USER, think=True)
    client.chat(SYSTEM, USER, think=False)
    thinking = recorder.body(0)
    plain = recorder.body(1)
    assert "think" not in thinking
    assert plain["think"] is False
    plain.pop("think")
    assert thinking == plain


def test_the_capped_body_is_the_previous_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """In the capped mode the limit is sent, as before."""
    settings = _settings(
        monkeypatch, SUMMARIZE_BUDGET_MODE="capped", SUMMARIZE_CONTEXT_TOKENS="8192"
    )
    client, recorder = _client(settings, [_ollama_ok()])
    client.chat(SYSTEM, USER)
    options = recorder.body()["options"]
    assert options["num_predict"] > 0
    assert options["num_ctx"] == 8192


def test_the_metadata_of_the_unlimited_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode and the sent limit are in the metadata of the call."""
    settings = _settings(monkeypatch)
    client, _recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, USER)
    assert result.meta.budget_mode == "unlimited"
    assert result.meta.budget_mode_reason is None
    assert result.meta.num_predict_sent is None


def test_no_auto_retry_with_the_doubled_budget_in_unlimited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The auto-retry with the doubled budget belongs to the capped mode."""
    settings = _settings(monkeypatch)
    client, recorder = _client(settings, [_ollama_ok("", thinking="thinking...")])
    with pytest.raises(LLMError) as exc_info:
        client.chat(SYSTEM, USER)
    # The empty answer with the reasoning and `stop` is an empty answer - the
    # unlimited mode sent no limit, so no budget could be eaten.
    assert exc_info.value.empty is True
    assert not isinstance(exc_info.value, LLMReasoningBudgetError)
    assert recorder.calls == 1


# --- the degradation to capped (spec 6.6) -----------------------------------


def test_the_degradation_operator_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """`<OP>_BUDGET_MODE=capped` - the operator's flag, the limit is sent."""
    settings = _settings(monkeypatch, SUMMARIZE_BUDGET_MODE="capped")
    client, recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, USER)
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "operator_flag"
    assert "num_predict" in recorder.body()["options"]


def test_the_degradation_operator_num_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    """`<OP>_NUM_PREDICT` of the operator - the limit is sent, as today."""
    settings = _settings(monkeypatch, SUMMARIZE_NUM_PREDICT="1024")
    client, recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, USER)
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "operator_num_predict"
    assert recorder.body()["options"]["num_predict"] == 1024


def test_the_code_default_of_describe_is_not_an_operator_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The code default of describe (512) is not the operator's limit."""
    settings = _settings(monkeypatch)
    client, recorder = _client(settings, [_ollama_ok()], operation="describe")
    result = client.chat_result(SYSTEM, USER)
    assert result.meta.budget_mode == "unlimited"
    assert result.meta.budget_mode_reason is None
    assert "num_predict" not in recorder.body()["options"]


def test_the_degradation_window_too_small(monkeypatch: pytest.MonkeyPatch) -> None:
    """The window does not fit the prompt and the reserve - `capped`."""
    settings = _settings(monkeypatch, SUMMARIZE_CONTEXT_TOKENS="2000")
    client, recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, "word " * 3000)
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "window_too_small"
    assert "num_predict" in recorder.body()["options"]


def test_the_degradation_provider_rejected_unlimited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP 400 on a request without a limit - one retry in capped."""
    settings = _settings(monkeypatch)
    client, recorder = _client(
        settings, [httpx.Response(400, json={"error": "no limit"}), _ollama_ok()]
    )
    result = client.chat_result(SYSTEM, USER)
    assert recorder.calls == 2
    assert "num_predict" not in recorder.body(0)["options"]
    assert "num_predict" in recorder.body(1)["options"]
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "provider_rejected_unlimited"


def test_the_degradation_stays_for_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the rejection the operation stays capped for the process."""
    settings = _settings(monkeypatch)
    client, recorder = _client(
        settings, [httpx.Response(400, json={"error": "no limit"}), _ollama_ok()]
    )
    client.chat_result(SYSTEM, USER)
    assert "summarize" in llm_client.capped_operations()
    client, recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, USER)
    assert recorder.calls == 1
    assert "num_predict" in recorder.body()["options"]
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "provider_rejected_unlimited"


# --- the fixes of the review (LSBN-F-41) -----------------------------------


def test_the_legacy_flag_keeps_its_label_on_the_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-1: the retry in capped sends no limit - the label stays `legacy_flag`."""
    settings = _settings(monkeypatch, JUDGE_NO_OUTPUT_LIMITS="true")
    client, recorder = _client(
        settings,
        [httpx.Response(400, json={"error": "no limit"}), _ollama_ok()],
        operation="judge",
    )
    result = client.chat_result(SYSTEM, USER)
    assert recorder.calls == 2
    assert "num_predict" not in recorder.body(0)["options"]
    assert "num_predict" not in recorder.body(1)["options"]
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "legacy_flag"
    assert result.meta.num_predict_sent is None


def test_the_explicit_mode_is_older_than_the_legacy_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-2: `<OP>_BUDGET_MODE=capped` wins over `JUDGE_NO_OUTPUT_LIMITS=true`."""
    settings = _settings(
        monkeypatch, JUDGE_NO_OUTPUT_LIMITS="true", JUDGE_BUDGET_MODE="capped"
    )
    client, recorder = _client(settings, [_ollama_ok()], operation="judge")
    result = client.chat_result(SYSTEM, USER)
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "operator_flag"
    assert "num_predict" in recorder.body()["options"]


def test_the_sent_limit_fits_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-4: in the `window_too_small` branch the sent limit is not above the window."""
    settings = _settings(monkeypatch)
    client, recorder = _client(settings, [_ollama_ok()])
    result = client.chat_result(SYSTEM, "word " * 60000)
    assert result.meta.budget_mode == "capped"
    assert result.meta.budget_mode_reason == "window_too_small"
    assert result.meta.sent_budget <= DEFAULT_CONTEXT_TOKENS
    assert recorder.body()["options"]["num_predict"] == result.meta.sent_budget
