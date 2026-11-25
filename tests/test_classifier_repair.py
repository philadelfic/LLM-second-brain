"""The classifier on the shared repair cycle (release 3.10.0, P-20).

AC-40.8 (the service part): an invalid answer goes back to the same thread as a
claim and the next valid answer is saved (`rounds = 2`); a runaway is ONE call
and a quarantine; the known nodes of the validator are exactly the prompt's
list (`known_paths`).
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services.classifier import ClassificationError, ClassificationService

MODEL = "test-summary-model"

KNOWN = [
    {"path": "work", "description": "Рабочие заметки."},
    {"path": "projects", "description": "Личные проекты."},
]

NOTE = "СУБО 2020: реестр зарплат на сервере appsrv payroll"


def make_settings(monkeypatch: pytest.MonkeyPatch):
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def ok_body(content: str) -> dict:
    """The standard answer of /api/chat with the given content."""
    return {
        "model": MODEL,
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


class Recorder:
    """The scripted answers: one action per call, the last one repeats."""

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

    def messages(self, call: int) -> list[dict]:
        return json.loads(self.requests[call].read().decode())["messages"]


def make_service(settings, actions: list) -> tuple[ClassificationService, Recorder]:
    recorder = Recorder(actions)
    service = ClassificationService(
        settings, transport=httpx.MockTransport(recorder.handler)
    )
    return service, recorder


# --- a claim in the same thread ---------------------------------------------------


def test_invalid_json_claim_then_valid(monkeypatch) -> None:
    """An invalid JSON is a claim; the valid second answer is saved, rounds = 2."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(
                200, json=ok_body('{"hint_path": "work", "confidence": 0.85}')
            ),
        ],
    )
    result = service.classify(NOTE, KNOWN)
    assert (result.hint_path, result.confidence) == ("work", 0.85)
    assert recorder.calls == 2
    assert service.last_attempt_ok is True

    # Round 2 is the same thread: system, user, assistant(round 1), user(claim).
    messages = recorder.messages(1)
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[2]["content"] == "просто текст"
    assert messages[3]["content"].strip()

    # The metadata of the job travels on the result: two rounds, the reason.
    assert result.meta is not None
    assert result.meta.rounds == 2
    assert result.meta.repair_reasons == ("not_json",)
    service.close()


# --- runaway: one call and a quarantine -------------------------------------------


def test_runaway_is_one_call_and_quarantine(monkeypatch) -> None:
    """`length` without a sent limit: the answer is NOT checked, one call, quarantine."""
    settings = make_settings(monkeypatch)
    body = ok_body('{"hint_path": "work", "confidence": 0.9}')
    body["done_reason"] = "length"
    service, recorder = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(ClassificationError) as exc_info:
        service.classify(NOTE, KNOWN)
    error = exc_info.value
    assert recorder.calls == 1
    assert service.last_attempt_ok is False
    assert error.repair is not None
    assert error.repair.stop_reason == "runaway"
    assert error.repair.watchdog == "length_unlimited"
    assert error.repair.rounds == 1
    assert "stop_reason=runaway" in str(error)
    service.close()


# --- the known nodes of the validator are the prompt's list ------------------------


def test_known_paths_come_from_the_prompt_list(monkeypatch) -> None:
    """The same answer passes with a node in the list and is a claim without it."""
    settings = make_settings(monkeypatch)
    answer = ok_body('{"hint_path": "archive", "confidence": 0.7}')

    accepted, _ = make_service(settings, [httpx.Response(200, json=answer)])
    result = accepted.classify(NOTE, KNOWN + [{"path": "archive", "description": "Архив."}])
    assert result.hint_path == "archive"
    accepted.close()

    substituted, recorder = make_service(settings, [httpx.Response(200, json=answer)])
    with pytest.raises(ClassificationError) as exc_info:
        substituted.classify(NOTE, KNOWN)
    assert recorder.calls == 2  # the claim went back; the answer did not change
    assert exc_info.value.repair is not None
    assert exc_info.value.repair.violations[0].kind == "bad_path"
    assert exc_info.value.repair.stop_reason == "no_progress"
    substituted.close()
