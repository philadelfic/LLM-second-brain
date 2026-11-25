"""ClassificationService (Phase 10, Step 4; Phase 11 — the client of the summary slot).

The chat contract of the summary slot for the classifier (ollama — POST /api/chat,
openai — /v1/chat/completions), the JSON markup. The unit tests via
httpx.MockTransport — without a network; the live classification slot (the same model,
as the summarization) — the integration ones, the marker `integration`. The contracts:
REQUIREMENTS §5.7 (the three markup fields, a small num_predict, think:false,
the known nodes in the user message; the markup parameters — internal data,
not in MCP), the prompt — from the registry (the decision #7).
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services.classifier import (
    CLASSIFIER_NUM_PREDICT,
    Classification,
    ClassificationError,
    ClassificationService,
)

KNOWN = [
    {"path": "work", "description": "Рабочие заметки. Подпроекты — в листьях."},
    {"path": "projects", "description": "Личные проекты. Сайт-резюме."},
]


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def ok_body(content: str) -> dict:
    """The standard answer of /api/chat: the content — the JSON markup of the classifier."""
    return {
        "model": "test-summary-model",
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


class Recorder:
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


def make_service(settings, actions: list) -> tuple[ClassificationService, Recorder]:
    recorder = Recorder(actions)
    service = ClassificationService(
        settings, transport=httpx.MockTransport(recorder.handler)
    )
    return service, recorder


def last_payload(recorder: Recorder) -> dict:
    return json.loads(recorder.requests[0].read().decode())


NOTE = "СУБО 2020: реестр зарплат на сервере appsrv payroll"


# --- the successful path ----------------------------------------------------------

def test_classify_returns_classification(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "work/sbos-2020", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    # The contract of 6.2 (the ruling of 26.11): a hint is accepted only as a
    # member of the prompt's list — the node travels in the list itself.
    result = service.classify(
        NOTE, KNOWN + [{"path": "work/sbos-2020", "description": "Проект SBOS 2020."}]
    )
    assert (result.hint_path, result.confidence) == ("work/sbos-2020", 0.9)
    assert result.meta is not None  # #49: the result carries the metadata of the call
    assert service.last_attempt_ok is True
    service.close()


def test_general_note_returns_null_hints(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": null, "confidence": 0.2}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    result = service.classify(NOTE, KNOWN)
    assert (result.hint_path, result.confidence) == (None, 0.2)
    service.close()


def test_known_nodes_in_user_message(monkeypatch) -> None:
    """The known nodes (path: description) get into the user message (§5.7)."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "work", "confidence": 0.8}')
    service, recorder = make_service(settings, [httpx.Response(200, json=body)])
    service.classify(NOTE, KNOWN)
    payload = last_payload(recorder)
    user = payload["messages"][1]["content"]
    assert "Заметка:" in user and NOTE in user
    assert "- work: Рабочие заметки. Подпроекты — в листьях." in user
    assert "- projects: Личные проекты. Сайт-резюме." in user
    service.close()


def test_payload_small_num_predict_and_think_false(monkeypatch) -> None:
    """A small budget of the JSON markup and think:false (without the reasoning).

    Release 3.10.0 (LSBN-E-2, P-03): the default budget mode — `unlimited`
    (the generation limit is not sent), therefore the test of the request body contract
    enables the `capped` mode explicitly.
    """
    settings = make_settings(monkeypatch, CLASSIFY_BUDGET_MODE="capped")
    body = ok_body('{"hint_path": null, "confidence": 0.0}')
    service, recorder = make_service(settings, [httpx.Response(200, json=body)])
    service.classify(NOTE, KNOWN)
    payload = last_payload(recorder)
    assert payload["options"]["num_predict"] == CLASSIFIER_NUM_PREDICT
    assert payload["think"] is False
    # LSBN-S-21: the classify operation has its own model (env CLASSIFY_MODEL).
    assert payload["model"] == settings.classify_model
    # Phase 11: the temperature — the level of the slot client (0.1, as in the summarization;
    # the separate zero one of the classifier stayed in v2.0).
    assert payload["options"]["temperature"] == 0.1
    assert "keep_alive" not in payload  # the decision #6
    service.close()


# The slug-variant case (`work/SBOS 2020` → a new slug) moved to
# tests/test_classifier_repair.py::test_slug_variant_is_claimed_then_verbatim_path_accepted
# (the ruling of 26.11: a slug variant of a known path is a `bad_path` claim, not a
# normalization). The case/collar/fence normalizations stay below.


def test_hint_path_normalized(monkeypatch) -> None:
    """The known-path variants normalize to the registry string: ` Work `,
    `/work/`, ` work ` all carry the canonical `work` (the ruling of 26.11 —
    the validator compares normalized and saves the canonical path).

        The fix cycle (M-4): the test is back under its name with the edge
        spaces/slashes subvariants; the framing subvariants stay in
        `test_code_fence_stripped` and `test_thinking_response_wrapper_stripped`,
        the slug variant is a claim, not a normalization (the file comment above).
    """
    settings = make_settings(monkeypatch)
    for content in (
        '{"hint_path": " Work ", "confidence": 0.9}',
        '{"hint_path": "/work/", "confidence": 0.9}',
        '{"hint_path": "Work", "confidence": 0.9}',
    ):
        service, _ = make_service(settings, [httpx.Response(200, json=ok_body(content))])
        assert service.classify(NOTE, KNOWN).hint_path == "work"
        service.close()


def test_single_segment_hint_normalized(monkeypatch) -> None:
    """A depth-1 hint (the domain) is normalized (the case/the hyphens)."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "Work", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    result = service.classify(NOTE, KNOWN)
    assert result.hint_path == "work"
    service.close()


def test_code_fence_stripped(monkeypatch) -> None:
    """The model may wrap the JSON in a code fence — we take out the object."""
    settings = make_settings(monkeypatch)
    content = '```json\n{"hint_path": "work", "confidence": 0.7}\n```'
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body(content))])
    result = service.classify(NOTE, KNOWN)
    assert result.hint_path == "work"
    service.close()


def test_thinking_response_wrapper_stripped(monkeypatch) -> None:
    """The thinking/response wrapper (ornith:35b) is cut off before the JSON parsing."""
    settings = make_settings(monkeypatch)
    content = (
        ' thinking\nThe user asks: "You are a tag classifier..." '
        '"confidence": 0.0}. Ensure no extra text.\n response\n'
        '{"hint_path": "work", "confidence": 0.7}'
    )
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body(content))])
    result = service.classify(NOTE, KNOWN)
    assert (result.hint_path, result.confidence) == ("work", 0.7)
    # #49: the metadata of the call (the budget, the model type, the tokens) goes apart from the JSON parsing
    assert result.meta is not None and result.meta.operation == "classify"
    service.close()


# --- the negatives ---------------------------------------------------------------

def test_invalid_confidence_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "work", "confidence": 1.5}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    assert service.last_attempt_ok is False
    service.close()


def test_invalid_path_slug_raises(monkeypatch) -> None:
    """A non-slug segment of hint_path — an incorrect markup → ClassificationError."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "work/не слаг", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    service.close()


def test_invalid_domain_slug_raises(monkeypatch) -> None:
    """A non-slug domain_hint — an incorrect markup → ClassificationError,
    last_attempt_ok=False (pool 2: otherwise NamespaceValidationError killed
    the summary loop through _auto_move_target)."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "Работа", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    assert service.last_attempt_ok is False
    service.close()


def test_default_path_rejected(monkeypatch) -> None:
    """The nesting under default is forbidden: hint_path 'default/...' →
    ClassificationError (default — a system node)."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "default/work", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    assert service.last_attempt_ok is False
    service.close()


def test_too_deep_path_rejected(monkeypatch) -> None:
    """An extra level: a hint_path of 4 segments → ClassificationError."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "a/b/c/d", "confidence": 0.9}')
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    assert service.last_attempt_ok is False
    service.close()


def test_non_json_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body("просто текст"))])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    service.close()


def test_empty_content_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body("  "))])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    service.close()


def test_http_error_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(500, text="boom")])
    with pytest.raises(ClassificationError):
        service.classify(NOTE, KNOWN)
    assert service.last_attempt_ok is False
    service.close()


def test_last_attempt_ok_none_before_attempts(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body('{"hint_path": null, "confidence": 0.0}'))])
    assert service.last_attempt_ok is None
    service.close()
