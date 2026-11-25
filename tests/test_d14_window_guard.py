"""The D-14 guard: the window of the model is declared ALWAYS (release 3.10.0,
LSBN-E-2, P-04).

Eight generative operations x two providers x {declared, not declared}: the
effective window is above zero; the body of the ollama request carries
`options.num_ctx` equal to that window. The openai request has no window in
the body - the window takes part in the budget computation. `embed` and
`decision` are not touched (FR-41.15).
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import Settings, get_settings
from app.services.llm_client import DEFAULT_CONTEXT_TOKENS, LLMClient, SlotSpec
from app.services.splitter import count_tokens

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

SYSTEM = "The system prompt of the test."
USER = "The user text of the test."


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


def _ok_body(provider: str = "ollama") -> dict:
    if provider == "openai":
        return {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "The answer."},
                    "finish_reason": "stop",
                }
            ],
        }
    return {
        "model": "test-model",
        "message": {"role": "assistant", "content": "The answer."},
        "done": True,
        "done_reason": "stop",
    }


class _Recorder:
    def __init__(self, provider: str = "ollama") -> None:
        self.provider = provider
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=_ok_body(self.provider))

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].read().decode())


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_the_effective_window_is_always_above_zero(
    monkeypatch: pytest.MonkeyPatch, operation: str, provider: str
) -> None:
    """Declared and not declared - the effective window is always positive."""
    for declared, expected in ((None, DEFAULT_CONTEXT_TOKENS), ("8192", 8192)):
        env = {f"{operation.upper()}_PROVIDER": provider}
        if declared is not None:
            env[f"{operation.upper()}_CONTEXT_TOKENS"] = declared
        settings = _settings(monkeypatch, **env)
        spec = _spec(operation, settings)
        assert spec.window_tokens == expected, (operation, provider, declared)
        assert spec.window_tokens > 0
        assert spec.context_source == ("op" if declared else "default")


@pytest.mark.parametrize("operation", OPERATIONS)
def test_the_ollama_body_carries_the_window(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """The body of the ollama request carries `options.num_ctx`."""
    for declared, expected in ((None, DEFAULT_CONTEXT_TOKENS), ("8192", 8192)):
        env = {}
        if declared is not None:
            env[f"{operation.upper()}_CONTEXT_TOKENS"] = declared
        settings = _settings(monkeypatch, **env)
        recorder = _Recorder()
        client = LLMClient(
            _spec(operation, settings),
            transport=httpx.MockTransport(recorder.handler),
        )
        client.chat(SYSTEM, USER)
        assert recorder.body()["options"]["num_ctx"] == expected


def test_the_openai_window_takes_part_in_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The openai body has no window - it takes part in the budget."""
    settings = _settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
    recorder = _Recorder("openai")
    client = LLMClient(
        _spec("summarize", settings),
        transport=httpx.MockTransport(recorder.handler),
    )
    result = client.chat_result(SYSTEM, USER)
    body = recorder.body()
    assert "options" not in body
    assert "max_tokens" not in body
    # The room of the window: the window minus the prompt and the reserve.
    prompt_tokens = count_tokens(SYSTEM) + count_tokens(USER)
    assert result.meta.sent_budget == min(
        DEFAULT_CONTEXT_TOKENS - prompt_tokens - 512,
        32768,
    )


def test_the_startup_warning_without_a_declared_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window is not declared - the startup warns (the code default)."""
    settings = _settings(monkeypatch)
    spec = _spec("summarize", settings)
    codes = [code for code, _text in LLMClient.slot_config_warnings(spec)]
    assert "context_default" in codes
    declared = _spec(
        "summarize",
        _settings(monkeypatch, SUMMARIZE_CONTEXT_TOKENS="8192"),
    )
    codes = [code for code, _text in LLMClient.slot_config_warnings(declared)]
    assert "context_default" not in codes


def test_embed_and_decision_are_not_touched(monkeypatch: pytest.MonkeyPatch) -> None:
    """`embed` and `decision`: the window is not managed, the mode is capped."""
    settings = _settings(monkeypatch)
    for operation in ("embed", "decision"):
        spec = _spec(operation, settings)
        assert spec.window_tokens == 0
        assert spec.budget_mode == "capped"


# --- the fixes of the review (LSBN-F-41) -----------------------------------


def test_the_legacy_branch_of_the_judge_keeps_the_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-6: `JUDGE_NO_OUTPUT_LIMITS` - the window is sent, the limit is not."""
    settings = _settings(monkeypatch, JUDGE_NO_OUTPUT_LIMITS="true")
    recorder = _Recorder()
    client = LLMClient(
        _spec("judge", settings),
        transport=httpx.MockTransport(recorder.handler),
    )
    client.chat(SYSTEM, USER)
    options = recorder.body()["options"]
    assert options["num_ctx"] == DEFAULT_CONTEXT_TOKENS
    assert "num_predict" not in options


def test_one_warning_without_a_declared_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M-3: without `<OP>_CONTEXT_TOKENS` there is exactly one warning."""
    settings = _settings(monkeypatch)
    spec = _spec("summarize", settings)
    codes = [code for code, _text in LLMClient.slot_config_warnings(spec)]
    assert codes == ["context_default"]
