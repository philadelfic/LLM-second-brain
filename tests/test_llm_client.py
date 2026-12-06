"""Tests for LLMClient (Phase 11, pool 2 "LLM adapter").

Unit over httpx.MockTransport — no network. Covered: the payload contracts of
both providers (the exact key set), Bearer only with a key set,
401/403 — LLMAuthError with a hint and no retry, 429/5xx — the transient flag
(the caller decides on the retry), reasoning fields dropped, check() — all
four outcomes + a model missing from /api/tags, the timeout parameters.

LSBN-S-21 (3.10.0): the client has a single source of configuration — the
operation. The group-slot factories (`for_summary`/`for_judge`/`for_embedding`)
are cut out of the code, so every test takes the spec of an operation
(`SlotSpec.for_operation`): address, model and key — from the operation env
(`SUMMARIZE_*`, `JUDGE_*`, `EMBED_*`).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from app.config import Settings, get_settings
from app.services import build_services
from app.services.llm_client import (
    CHECK_AUTH_FAILED,
    CHECK_MODEL_MISSING,
    CHECK_OK,
    CHECK_UNREACHABLE,
    CONNECT_TIMEOUT_SEC_OLLAMA,
    CONNECT_TIMEOUT_SEC_OPENAI,
    OPERATION_READ_TIMEOUT_SEC,
    TEMPERATURE,
    LLMClient,
    LLMError,
    LLMAuthError,
    LLMReasoningBudgetError,
    SlotSpec,
)
from app.services.operations import OPERATION_REGISTRY
from app.services.slot_outcome import SlotOutcome, classify_llm_error
from app.services.splitter import count_tokens

SYSTEM = "Системный промпт теста."
USER = "Пользовательский текст теста."


# --- helpers ---------------------------------------------------------------


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings with the environment overridden (the test one by default).

    Release 3.10.0 (LSBN-E-2, P-03): the default budget mode of the operations is
    `unlimited` (no generation limit is sent), so the tests of this
    module that check the OLD request body contract (`num_predict` /
    `max_tokens`) turn on the `capped` mode explicitly. The `unlimited` mode
    contract is checked by tests/test_budget_unlimited.py.
    """
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for operation in (
        "SUMMARIZE",
        "TITLE",
        "MERGE",
        "SPLIT",
        "CLASSIFY",
        "DESCRIBE",
        "JUDGE",
        "STRUCTURE_JUDGE",
    ):
        monkeypatch.setenv(f"{operation}_BUDGET_MODE", "capped")
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def op_spec(operation: str, settings: Settings) -> SlotSpec:
    """The spec of an operation (LSBN-S-21: the only source of a client)."""
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec


class Recorder:
    """Transport log: counts the requests and hands out scripted responses in order."""

    def __init__(self, actions: list) -> None:
        self.actions = actions  # httpx.Response | Exception, one per call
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


def make_client(spec: SlotSpec, actions: list) -> tuple[LLMClient, Recorder]:
    recorder = Recorder(actions)
    client = LLMClient(spec, transport=httpx.MockTransport(recorder.handler))
    return client, recorder


def last_payload(recorder: Recorder) -> dict:
    return json.loads(recorder.requests[0].read().decode())


def ollama_chat_ok(content: str = "Ответ модели.") -> httpx.Response:
    """The normal /api/chat response (the thinking field is present — it is dropped)."""
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "created_at": "2026-09-04T12:00:00Z",
            "message": {
                "role": "assistant",
                "content": content,
                "thinking": "длинные рассуждения, которые не должны доехать до вызывающего",
            },
            "done": True,
        },
    )


def openai_chat_ok(content: str = "Ответ модели.") -> httpx.Response:
    """The normal /v1/chat/completions response (the reasoning fields are present)."""
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": "скрытые рассуждения провайдера",
                        "reasoning": "второй вариант reasoning-поля",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
    )


def tags_body(*names: str) -> httpx.Response:
    """The GET /api/tags response (ollama)."""
    return httpx.Response(200, json={"models": [{"name": n} for n in names]})


def models_body(*ids: str) -> httpx.Response:
    """The GET /v1/models response (openai)."""
    return httpx.Response(200, json={"object": "list", "data": [{"id": i} for i in ids]})


# --- ollama chat: the payload contract ----------------------------------------


class TestOllamaChatPayload:
    def test_payload_exact_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Byte-for-byte: model, system+user messages, stream:false,
        num_predict, temperature; NO keep_alive and no think when the flag is true."""
        settings = make_settings(
            monkeypatch, SUMMARIZE_THINK="true", SUMMARIZE_NUM_PREDICT="777"
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        content = client.chat(SYSTEM, USER, num_predict=777)
        assert content == "Ответ модели."
        assert recorder.calls == 1
        request = recorder.requests[0]
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        payload = last_payload(recorder)
        assert set(payload.keys()) == {"model", "messages", "stream", "options"}
        assert payload == {
            "model": "test-summary-model",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER},
            ],
            "stream": False,
            # Release 3.10.0 (LSBN-E-2, P-04): the model window is declared ALWAYS —
            # here it is the code default (32768), the operation context is unset.
            "options": {
                "num_predict": 777,
                "temperature": TEMPERATURE,
                "num_ctx": 32768,
            },
        }

    def test_think_false_sends_explicit_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SUMMARIZE_THINK=false -> an explicit "think": false in the body (as in v2.0)."""
        settings = make_settings(monkeypatch, SUMMARIZE_THINK="false")
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        client.chat(SYSTEM, USER, num_predict=10)
        payload = last_payload(recorder)
        assert payload["think"] is False
        assert "keep_alive" not in payload

    def test_judge_slot_think_false_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The judge slot: the default JUDGE_THINK=false -> reasoning is explicitly forbidden."""
        settings = make_settings(monkeypatch)
        client, recorder = make_client(op_spec("judge", settings), [ollama_chat_ok()])
        client.chat(SYSTEM, USER, num_predict=256)
        assert last_payload(recorder)["think"] is False

    def test_think_override_for_structural_judge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """think=bool in the call overrides the slot flag (the structure judge:
        NAMESPACE_JUDGE_THINK on top of JUDGE_THINK)."""
        settings = make_settings(monkeypatch, JUDGE_THINK="true", JUDGE_NUM_PREDICT="4096")
        client, recorder = make_client(op_spec("judge", settings), [ollama_chat_ok()])
        client.chat(SYSTEM, USER, num_predict=8, think=False)
        assert last_payload(recorder)["think"] is False

    def test_keep_alive_never_sent(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Decision №6: keep_alive is never sent (in v2.0 "15m" was sent)."""
        settings = make_settings(monkeypatch, SUMMARIZE_THINK="false")
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        client.chat(SYSTEM, USER, num_predict=5, think=True)
        assert "keep_alive" not in last_payload(recorder)


# --- openai chat: payload contract + Bearer -----------------------------------


class TestOpenaiChatPayload:
    def make_openai_summary(self, monkeypatch: pytest.MonkeyPatch, key: str):
        settings = make_settings(
            monkeypatch, SUMMARIZE_PROVIDER="openai", SUMMARIZE_API_KEY=key
        )
        return op_spec("summarize", settings)

    def test_payload_exact_contract_with_bearer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Byte-for-byte: max_tokens = num_predict, temperature, the Bearer header;
        no ollama fields (stream/num_predict/think)."""
        client, recorder = make_client(
            self.make_openai_summary(monkeypatch, "sk-test-key"), [openai_chat_ok()]
        )
        content = client.chat(SYSTEM, USER, num_predict=123)
        assert content == "Ответ модели."
        request = recorder.requests[0]
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-test-key"
        payload = last_payload(recorder)
        assert set(payload.keys()) == {"model", "messages", "max_tokens", "temperature"}
        assert payload == {
            "model": "test-summary-model",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": USER},
            ],
            "max_tokens": 123,
            "temperature": TEMPERATURE,
        }

    def test_empty_key_request_has_no_authorization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty key -> the request WITHOUT Authorization (decision №4)."""
        client, recorder = make_client(
            self.make_openai_summary(monkeypatch, ""), [openai_chat_ok()]
        )
        client.chat(SYSTEM, USER, num_predict=10)
        assert "Authorization" not in recorder.requests[0].headers

    def test_judge_slot_openai_bearer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Any slot: openai with a key sends the Bearer of its own {SLOT}_API_KEY."""
        settings = make_settings(
            monkeypatch, JUDGE_PROVIDER="openai", JUDGE_API_KEY="sk-judge"
        )
        client, recorder = make_client(op_spec("judge", settings), [openai_chat_ok()])
        client.chat(SYSTEM, USER, num_predict=256)
        assert recorder.requests[0].headers["Authorization"] == "Bearer sk-judge"
        assert last_payload(recorder)["max_tokens"] == 256


# --- 401/403: auth errors with a hint, no retry --------------------------------


class TestAuthErrors:
    def test_401_empty_key_hint_and_no_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """401 with an empty key: LLMAuthError with the hint "set {OP}_API_KEY…",
        one attempt — no retry."""
        settings = make_settings(
            monkeypatch, SUMMARIZE_PROVIDER="openai", SUMMARIZE_API_KEY=""
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [httpx.Response(401, json={"error": "no key"})]
        )
        with pytest.raises(LLMAuthError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        message = str(exc_info.value)
        assert "провайдер openai слота summarize" in message
        assert "(401)" in message
        assert "SUMMARIZE_API_KEY" in message
        assert "docker-compose" in message
        assert exc_info.value.transient is False
        assert exc_info.value.auth is True
        assert exc_info.value.status == 401
        assert recorder.calls == 1

    def test_403_bad_key_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """403 with a key set (but wrong): the hint that the API rejected the key."""
        settings = make_settings(
            monkeypatch, JUDGE_PROVIDER="openai", JUDGE_API_KEY="sk-wrong"
        )
        client, recorder = make_client(
            op_spec("judge", settings), [httpx.Response(403, json={"error": "denied"})]
        )
        with pytest.raises(LLMAuthError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert "(403)" in str(exc_info.value)
        assert "ключ отклонён API" in str(exc_info.value)
        assert "задай" not in str(exc_info.value)
        assert recorder.calls == 1

    def test_401_embedding_slot_hint_names_slot(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The hint uses the slot name: EMBED_API_KEY."""
        settings = make_settings(
            monkeypatch, EMBED_PROVIDER="openai", EMBED_API_KEY=""
        )
        client, recorder = make_client(
            op_spec("embed", settings),
            [httpx.Response(401, json={"error": "no key"})],
        )
        with pytest.raises(LLMAuthError) as exc_info:
            client.embed(["текст"])
        assert "EMBED_API_KEY" in str(exc_info.value)
        assert recorder.calls == 1

    def test_401_ollama_is_plain_error_without_key_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ollama sends no Bearer — its 401 is not about the key: a plain LLMError
        WITHOUT a hint about {SLOT}_API_KEY, but with the `auth` flag: the call outcome is
        AUTH (arch §6.1 "401/403 — waiting is pointless"; acceptance 13.10.2026,
        the auth branch of scenario 3).
        """
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="ollama")
        client, recorder = make_client(
            op_spec("summarize", settings), [httpx.Response(401, text="denied")]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert not isinstance(exc_info.value, LLMAuthError)
        assert "API_KEY" not in str(exc_info.value)
        assert exc_info.value.transient is False
        assert exc_info.value.auth is True
        assert exc_info.value.status == 401
        assert recorder.calls == 1

    def test_403_ollama_is_plain_error_with_auth_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """403 on an ollama slot: the same `auth` flag (an access refusal is not
        "an off-contract response"); one attempt, no retry.
        """
        settings = make_settings(monkeypatch, JUDGE_PROVIDER="ollama")
        client, recorder = make_client(
            op_spec("judge", settings), [httpx.Response(403, text="denied")]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert not isinstance(exc_info.value, LLMAuthError)
        assert exc_info.value.auth is True
        assert exc_info.value.transient is False
        assert recorder.calls == 1


# --- 429/5xx/transport: the transient flag, the client does not retry --------


class TestTransientErrors:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_transient_statuses_marked(self, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
        """429 (overload) and 5xx — transient: the signal for the embedder retry."""
        settings = make_settings(monkeypatch)
        client, recorder = make_client(
            op_spec("summarize", settings), [httpx.Response(status, text="busy")]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.transient is True
        assert exc_info.value.status == status
        assert recorder.calls == 1  # the client does not retry — the caller decides

    @pytest.mark.parametrize("status", [400, 404, 422])
    def test_client_errors_not_transient(self, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
        """Other 4xx — not transient (a request/config error)."""
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(status, text="bad")]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.transient is False

    def test_timeout_and_transport_transient(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Timeout/transport — transient (as in v2.0: retry candidates)."""
        settings = make_settings(monkeypatch)
        for exc in (
            httpx.ConnectError("connection refused"),
            httpx.ReadTimeout("timed out"),
        ):
            client, recorder = make_client(op_spec("summarize", settings), [exc])
            with pytest.raises(LLMError) as exc_info:
                client.chat(SYSTEM, USER, num_predict=10)
            assert exc_info.value.transient is True
            assert "недоступен" in str(exc_info.value)
            assert recorder.calls == 1

    def test_timeout_flag_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A separate timeout flag (№39 §6.3): a transport timeout is marked
        as both timeout and transient — the outcome differs at the client boundary."""
        settings = make_settings(monkeypatch)
        client, recorder = make_client(
            op_spec("summarize", settings), [httpx.ReadTimeout("timed out")]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.timeout is True
        assert exc_info.value.transient is True
        assert exc_info.value.empty is False
        assert recorder.calls == 1

    def test_openai_429_transient_no_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """429 from openai — transient (the embedder retries), no retry inside the client."""
        settings = make_settings(
            monkeypatch, EMBED_PROVIDER="openai", EMBED_API_KEY="sk-e"
        )
        client, recorder = make_client(
            op_spec("embed", settings), [httpx.Response(429, json={})]
        )
        with pytest.raises(LLMError) as exc_info:
            client.embed(["текст"])
        assert exc_info.value.transient is True
        assert recorder.calls == 1


# --- chat response parsing: reasoning away, empty content is a refusal ----------


class TestChatParsing:
    def test_ollama_thinking_dropped_content_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The `thinking` field is dropped: only message.content is read."""
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [ollama_chat_ok("**ДУБЛЬ**")]
        )
        assert client.chat(SYSTEM, USER, num_predict=10) == "**ДУБЛЬ**"

    def test_openai_reasoning_fields_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`reasoning_content`/`reasoning` are ignored: only
        choices[0].message.content is read."""
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
        client, _ = make_client(
            op_spec("summarize", settings), [openai_chat_ok("Итоговый ответ")]
        )
        assert client.chat(SYSTEM, USER, num_predict=10) == "Итоговый ответ"

    def test_openai_content_none_with_reasoning_is_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A response of pure reasoning with `stop` is the empty outcome `empty`
        (spec 6.7, P-13): the budget is not consumed, the repair runs in the thread."""
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
        body = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "только размышления",
                    },
                }
            ]
        }
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(200, json=body)]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.empty is True
        assert not isinstance(exc_info.value, LLMReasoningBudgetError)

    @pytest.mark.parametrize("content", ["", "   "])
    def test_empty_content_with_thinking_is_empty(
        self, monkeypatch: pytest.MonkeyPatch, content: str
    ) -> None:
        """An empty content with a non-empty thinking and `stop` — `empty`
        (spec 6.7, P-13): the `empty_with_thinking` violation, not a budget error."""
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [ollama_chat_ok(content)]
        )
        with pytest.raises(LLMError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.empty is True
        assert not isinstance(exc_info.value, LLMReasoningBudgetError)

    def test_empty_content_without_thinking_is_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty content WITHOUT reasoning — the former refusal empty (№39 §6.3):
        "empty" is not "unavailability", the type is not mixed with a budget error."""
        settings = make_settings(monkeypatch)
        body = {
            "model": "test-model",
            "message": {"role": "assistant", "content": "   "},
            "done": True,
        }
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(200, json=body)]
        )
        with pytest.raises(LLMError, match="пустой content") as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.empty is True
        assert exc_info.value.transient is False
        assert not isinstance(exc_info.value, LLMReasoningBudgetError)

    def test_budget_error_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LLMReasoningBudgetError: truncated=True, empty=False, transient=False
        -> the outcome TRUNCATED (the task waits for attention, not a back-off)."""
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [ollama_chat_thinking_empty()]
        )
        with pytest.raises(LLMReasoningBudgetError) as exc_info:
            client.chat(SYSTEM, USER, num_predict=10)
        assert exc_info.value.truncated is True
        assert exc_info.value.empty is False
        assert exc_info.value.transient is False
        assert classify_llm_error(exc_info.value) is SlotOutcome.TRUNCATED

    def test_content_stripped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [ollama_chat_ok("  ответ с пробелами  ")]
        )
        assert client.chat(SYSTEM, USER, num_predict=10) == "ответ с пробелами"

    def test_openai_missing_choices_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(200, json={"object": "chat.completion"})]
        )
        with pytest.raises(LLMError, match="пустой content"):
            client.chat(SYSTEM, USER, num_predict=10)

    def test_non_json_answer_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(200, text="не json")]
        )
        with pytest.raises(LLMError, match="не-JSON"):
            client.chat(SYSTEM, USER, num_predict=10)


# --- separate answer/reasoning budgets (LSBN-T-33) ------------------------------


def ollama_chat_thinking_empty() -> httpx.Response:
    """A "flint-class" response: done_reason=length, thinking non-empty, content empty."""
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "message": {"role": "assistant", "content": "", "thinking": "x" * 500},
            "done": True,
            "done_reason": "length",
        },
    )


class TestSplitBudgets:
    """The answer budget is not shared with reasoning: sent = answer + reasoning
    (the context window), an empty content with thinking — one auto-retry ×2."""

    def test_sent_covers_answer_plus_reasoning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit answer of 12000 with a context of 32768: the whole window goes
        into num_predict (the answer + the reasoning reserve), not just the answer."""
        settings = make_settings(
            monkeypatch,
            SUMMARIZE_CONTEXT_TOKENS="32768",
            SUMMARIZE_THINK="true",
            SUMMARIZE_NUM_PREDICT="12000",
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        result = client.chat_result(SYSTEM, USER)
        prompt = count_tokens(SYSTEM) + count_tokens(USER)
        window = 32768 - prompt - 512
        assert last_payload(recorder)["options"]["num_predict"] == window
        meta = result.meta
        assert meta.answer_budget == 12000
        assert meta.reasoning_budget == window - 12000
        assert meta.sent_budget == window
        assert meta.budget == meta.sent_budget
        assert meta.answer_source == "explicit"
        assert meta.reasoning_source == "context"

    def test_think_false_sends_answer_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """think=false: no reasoning is reserved, sent = the answer."""
        settings = make_settings(
            monkeypatch,
            SUMMARIZE_CONTEXT_TOKENS="32768",
            SUMMARIZE_THINK="false",
            SUMMARIZE_NUM_PREDICT="12000",
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        client.chat_result(SYSTEM, USER)
        assert last_payload(recorder)["options"]["num_predict"] == 12000

    def test_unknown_context_degrades(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The context is unknown: degradation — sent = the answer, reasoning = 0."""
        settings = make_settings(
            monkeypatch, SUMMARIZE_THINK="true", SUMMARIZE_NUM_PREDICT="12000"
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_ok()]
        )
        result = client.chat_result(SYSTEM, USER)
        assert last_payload(recorder)["options"]["num_predict"] == 12000
        assert result.meta.reasoning_budget == 0
        assert result.meta.reasoning_source == "legacy"

    def test_escalation_retries_with_doubled_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first call: the content is empty, thinking was present -> an auto-retry with
        a doubled sent (up to the window); meta carries escalated_from and the budgets of the SECOND call."""
        settings = make_settings(
            monkeypatch,
            SUMMARIZE_CONTEXT_TOKENS="32768",
            SUMMARIZE_THINK="true",
            SUMMARIZE_NUM_PREDICT="12000",
            SLOT_REASONING_NUM_PREDICT="4000",
        )
        client, recorder = make_client(
            op_spec("summarize", settings),
            [ollama_chat_thinking_empty(), ollama_chat_ok("спасённый ответ")],
        )
        result = client.chat_result(SYSTEM, USER)
        assert result.content == "спасённый ответ"
        assert recorder.calls == 2
        assert last_payload(recorder)["options"]["num_predict"] == 16000  # first call: 12000+4000
        second_payload = json.loads(recorder.requests[1].read().decode())
        # The retry: ×2 = 32000 (the window ceiling is not reached — the window is even wider).
        assert second_payload["options"]["num_predict"] == 32000
        assert result.meta.escalated_from == 16000
        assert result.meta.sent_budget == 32000

    def test_escalation_exhausted_raises_budget_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The window is exhausted by the first call (sent = the window, the reasoning was
        not reserved) — no retry, the LLMReasoningBudgetError refusal goes
        up (the task waits for attention, not a back-off)."""
        settings = make_settings(
            monkeypatch,
            SUMMARIZE_CONTEXT_TOKENS="32768",
            SUMMARIZE_THINK="true",
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_thinking_empty()]
        )
        with pytest.raises(LLMReasoningBudgetError, match="съеден рассуждением"):
            client.chat_result(SYSTEM, USER)
        assert recorder.calls == 1

    def test_no_escalation_without_context(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The context is unknown: degradation (reasoning=0) — no retry, one
        attempt, the "eaten by reasoning" refusal."""
        settings = make_settings(monkeypatch, SUMMARIZE_THINK="true")
        client, recorder = make_client(
            op_spec("summarize", settings), [ollama_chat_thinking_empty()]
        )
        with pytest.raises(LLMReasoningBudgetError, match="съеден рассуждением"):
            client.chat_result(SYSTEM, USER)
        assert recorder.calls == 1


# --- embed: payload contracts + response parsing --------------------------------


class TestEmbed:
    def test_ollama_embed_payload_and_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """POST /api/embed: model + input:[...]; the vectors are returned as is
        (the count/dimension is checked by EmbeddingService — not the client)."""
        settings = make_settings(monkeypatch)
        vectors = [[0.1, 0.2], [0.3, 0.4]]
        client, recorder = make_client(
            op_spec("embed", settings),
            [httpx.Response(200, json={"embeddings": vectors})],
        )
        result = client.embed(["текст один", "текст два"])
        assert result == vectors
        request = recorder.requests[0]
        assert request.method == "POST"
        assert request.url.path == "/api/embed"
        assert last_payload(recorder) == {
            "model": "qwen3-embedding:8b",
            "input": ["текст один", "текст два"],
        }

    def test_openai_embed_payload_bearer_and_ordering(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """POST /v1/embeddings: model + input, Bearer; the response items
        are ordered by index (the result order = the input order)."""
        settings = make_settings(
            monkeypatch, EMBED_PROVIDER="openai", EMBED_API_KEY="sk-e"
        )
        body = {
            "data": [
                {"index": 1, "embedding": [0.3, 0.4]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        }
        client, recorder = make_client(
            op_spec("embed", settings), [httpx.Response(200, json=body)]
        )
        result = client.embed(["а", "б"])
        assert result == [[0.1, 0.2], [0.3, 0.4]]
        request = recorder.requests[0]
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer sk-e"
        assert last_payload(recorder) == {"model": "qwen3-embedding:8b", "input": ["а", "б"]}

    def test_openai_embed_empty_key_no_authorization(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = make_settings(
            monkeypatch, EMBED_PROVIDER="openai", EMBED_API_KEY=""
        )
        client, recorder = make_client(
            op_spec("embed", settings),
            [httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})],
        )
        client.embed(["текст"])
        assert "Authorization" not in recorder.requests[0].headers

    def test_openai_embed_item_without_embedding_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = make_settings(monkeypatch, EMBED_PROVIDER="openai")
        body = {"data": [{"index": 0, "object": "embedding"}]}
        client, _ = make_client(
            op_spec("embed", settings), [httpx.Response(200, json=body)]
        )
        with pytest.raises(LLMError, match="без embedding"):
            client.embed(["текст"])

    def test_unexpected_embed_format_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("embed", settings), [httpx.Response(200, json={"nope": True})]
        )
        with pytest.raises(LLMError, match="неожиданный формат"):
            client.embed(["текст"])

    def test_embed_empty_input_valueerror(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, _ = make_client(op_spec("embed", settings), [])
        with pytest.raises(ValueError, match="пустой список"):
            client.embed([])


# --- check(): four outcomes, one attempt, ~5 s ---------------------------------


class TestCheck:
    def test_ollama_ok_when_model_listed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch, JUDGE_MODEL="lfm2.5:latest")
        client, recorder = make_client(
            op_spec("judge", settings), [tags_body("lfm2.5:latest", "qwen3:32b")]
        )
        assert client.check() == CHECK_OK
        request = recorder.requests[0]
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        assert recorder.calls == 1

    def test_ollama_model_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The slot model is not in /api/tags -> model_missing."""
        settings = make_settings(monkeypatch, JUDGE_MODEL="lfm2.5:latest")
        client, _ = make_client(
            op_spec("judge", settings), [tags_body("qwen3:32b", "llama3:8b")]
        )
        assert client.check() == CHECK_MODEL_MISSING

    def test_ollama_unreachable_on_transport_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, recorder = make_client(
            op_spec("summarize", settings),
            [httpx.ConnectError("connection refused")],
        )
        assert client.check() == CHECK_UNREACHABLE
        assert recorder.calls == 1

    @pytest.mark.parametrize("status", [500, 503, 404])
    def test_ollama_unreachable_on_bad_status(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        """5xx/404 — unreachable (WARN + degradation), it does not raise."""
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(status, text="oops")]
        )
        assert client.check() == CHECK_UNREACHABLE

    def test_ollama_non_json_unreachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch)
        client, _ = make_client(
            op_spec("summarize", settings), [httpx.Response(200, text="мусор")]
        )
        assert client.check() == CHECK_UNREACHABLE

    def test_openai_ok_and_get_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(
            monkeypatch,
            SUMMARIZE_PROVIDER="openai",
            SUMMARIZE_MODEL="text-embedding-3",
            SUMMARIZE_API_KEY="sk-test",
        )
        client, recorder = make_client(
            op_spec("summarize", settings), [models_body("text-embedding-3", "gpt-x")]
        )
        assert client.check() == CHECK_OK
        assert recorder.requests[0].url.path == "/v1/models"
        assert recorder.requests[0].headers["Authorization"] == "Bearer sk-test"  # see below
        assert recorder.calls == 1

    def test_openai_model_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
        client, _ = make_client(
            op_spec("summarize", settings), [models_body("some-other-model")]
        )
        assert client.check() == CHECK_MODEL_MISSING

    def test_openai_auth_failed_on_401(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """401 on the openai check -> auth_failed: fatality is decided by main.py."""
        settings = make_settings(monkeypatch, JUDGE_PROVIDER="openai", JUDGE_API_KEY="sk-wrong")
        client, _ = make_client(
            op_spec("judge", settings), [httpx.Response(401, json={"error": "bad key"})]
        )
        assert client.check() == CHECK_AUTH_FAILED

    def test_openai_check_empty_key_sends_no_bearer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai", SUMMARIZE_API_KEY="")
        client, recorder = make_client(
            op_spec("summarize", settings), [models_body("test-summary-model")]
        )
        assert client.check() == CHECK_OK
        assert "Authorization" not in recorder.requests[0].headers


# --- slot configuration and timeouts --------------------------------------------


class TestSlotsAndTimeouts:
    def test_embed_spec(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The spec of the `embed` operation: its own env, no think."""
        settings = make_settings(
            monkeypatch, EMBED_API_KEY="sk-e", EMBED_PROVIDER="openai"
        )
        spec = op_spec("embed", settings)
        assert spec.name == "embed"
        assert spec.provider == "openai"
        assert spec.base_url == "http://127.0.0.1:1"
        assert spec.model == "qwen3-embedding:8b"
        assert spec.api_key == "sk-e"
        assert spec.read_timeout == OPERATION_READ_TIMEOUT_SEC == 900.0
        assert spec.think is None

    def test_summarize_spec_timeouts_and_think(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(
            monkeypatch, SUMMARIZE_TIMEOUT_SEC="750", SUMMARIZE_THINK="true"
        )
        spec = op_spec("summarize", settings)
        assert spec.read_timeout == 750.0
        assert spec.think is True

    def test_judge_spec_timeouts_and_think(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = make_settings(monkeypatch, JUDGE_TIMEOUT_SEC="300")
        spec = op_spec("judge", settings)
        assert spec.read_timeout == 300.0
        assert spec.think is False  # the JUDGE_THINK default

    def test_the_operation_env_is_the_only_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """LSBN-S-21 (3.10.0): an operation has no slot group — the address and the model
        come from the operation env; the group name is not read at all."""
        settings = make_settings(
            monkeypatch,
            SUMMARY_BASE_URL="http://legacy.test:9",
            SUMMARY_MODEL="legacy-model",
            SUMMARIZE_BASE_URL="http://op.test:9",
            SUMMARIZE_MODEL="op-model",
        )
        spec = op_spec("summarize", settings)
        assert spec.base_url == "http://op.test:9"
        assert spec.model == "op-model"
        assert "summary_base_url" not in type(settings).model_fields
        assert "summary_model" not in type(settings).model_fields

    def test_connect_timeout_per_provider(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """connect: ollama 2 s (LAN), openai 10 s (cloud); read — per operation."""
        ollama_client, _ = make_client(
            op_spec("summarize", make_settings(monkeypatch)), []
        )
        assert ollama_client._client.timeout.connect == CONNECT_TIMEOUT_SEC_OLLAMA == 2.0
        openai_client, _ = make_client(
            op_spec("summarize",
                make_settings(monkeypatch, SUMMARIZE_PROVIDER="openai")
            ),
            [],
        )
        assert openai_client._client.timeout.connect == CONNECT_TIMEOUT_SEC_OPENAI == 10.0
        assert ollama_client._client.timeout.read == OPERATION_READ_TIMEOUT_SEC == 900.0

    def test_close_is_idempotent_enough(self, monkeypatch: pytest.MonkeyPatch) -> None:
        client, _ = make_client(op_spec("summarize", make_settings(monkeypatch)), [])
        client.close()
        client.close()  # a repeated close does not crash


def test_options_carry_num_ctx_from_declared_context(monkeypatch) -> None:
    """LSBN-D-14: the declared context goes into the request as num_ctx.

    Without it the server takes its own default (262 144 on the AI server), the model does not fit
    into the video memory and generation drops several times over — the live case of 11.11.2026.
    """
    settings = make_settings(monkeypatch, SUMMARIZE_CONTEXT_TOKENS="32768")
    client, recorder = make_client(op_spec("summarize", settings), [ollama_chat_ok()])
    client.chat(SYSTEM, USER, num_predict=100)
    options = last_payload(recorder)["options"]
    assert options["num_ctx"] == 32768
    # with a declared context the sent budget = the answer + the reasoning (the rest of the window)
    assert options["num_predict"] > 100


def test_num_ctx_is_the_code_default_when_context_unknown(monkeypatch) -> None:
    """The context is not declared (0) — num_ctx equals the code default (the D-14 guard).

    Release 3.10.0 (LSBN-E-2, P-04): the model window is ALWAYS set — the declared
    `<OP>_CONTEXT_TOKENS` or the code default (32768); the server no longer
    chooses on its own.
    """
    settings = make_settings(monkeypatch, SUMMARIZE_CONTEXT_TOKENS="0")
    client, recorder = make_client(op_spec("summarize", settings), [ollama_chat_ok()])
    client.chat(SYSTEM, USER, num_predict=100)
    assert last_payload(recorder)["options"]["num_ctx"] == 32768


def test_no_output_limits_is_not_an_operation_env(monkeypatch) -> None:
    """LSBN-S-21 (3.10.0): the `*_NO_OUTPUT_LIMITS` flag lived in the group slots — and
    the groups are cut out: an operation has no such env, and the request carries its own limits."""
    settings = make_settings(
        monkeypatch, SUMMARIZE_NO_OUTPUT_LIMITS="true", SUMMARIZE_CONTEXT_TOKENS="65536"
    )
    assert "summarize_no_output_limits" not in type(settings).model_fields
    spec = op_spec("summarize", settings)
    assert spec.no_output_limits is False
    client, recorder = make_client(spec, [ollama_chat_ok()])
    client.chat(SYSTEM, USER, num_predict=100)
    payload = last_payload(recorder)
    assert payload["options"]["num_predict"] > 0  # the answer limit is in place
    assert payload.get("options", {}).get("num_ctx") == 65536  # the window is intact
    assert payload["stream"] is False


def test_the_client_honours_the_flag_on_a_spec(monkeypatch) -> None:
    """The client itself (not the configuration) can drop the limits: 12.11.2026 — the cloud
    models at ollama.com do not accept them. The spec is built by hand."""
    settings = make_settings(monkeypatch)
    spec = op_spec("summarize", settings)
    client, recorder = make_client(
        replace(spec, no_output_limits=True),
        [ollama_chat_ok()],
    )
    client.chat(SYSTEM, USER, num_predict=100)
    payload = last_payload(recorder)
    assert "num_predict" not in payload  # no answer limit
    assert payload["stream"] is False


# --- guard: the group layer is cut out of the code (LSBN-S-21) --------------------


def test_there_is_no_group_factory_or_client_in_the_code() -> None:
    """Guard P3: there is not a single factory and not a single client of a GROUP slot in `app/`.

    `for_summary` / `for_judge` / `for_embedding` / `llm_summary` / `llm_judge`
    / `llm_embedding` — zero occurrences in the application code.
    """
    app_root = Path(__file__).resolve().parents[1] / "app"
    forbidden = (
        "for_summary",
        "for_judge",
        "for_embedding",
        "llm_summary",
        "llm_judge",
        "llm_embedding",
    )
    hits = []
    for path in sorted(app_root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in forbidden:
            if name in text:
                hits.append(f"{path.relative_to(app_root)}: {name}")
    assert hits == []


def test_the_services_hold_the_client_of_every_operation(monkeypatch) -> None:
    """`Services.operation_clients` is filled for every operation of the registry."""
    settings = make_settings(monkeypatch)
    services = build_services(settings)
    assert set(services.operation_clients) == set(OPERATION_REGISTRY) - {"decision"}
    assert services.llm_decision is None  # the reserve slot is off by default
