"""The classifier on the shared repair cycle (release 3.10.0, P-20).

AC-40.8 (the service part): an invalid answer goes back to the same thread as a
claim and the next valid answer is saved (`rounds = 2`); a runaway is ONE call
and a quarantine; the known nodes of the validator are exactly the prompt's
list (`known_paths`).
"""

from __future__ import annotations

import json
import logging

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


class _RoundsCapture(logging.Handler):
    """The records of the `app.rounds` channel, whatever the propagation."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if getattr(r, "event", None) == name]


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
    # The fix cycle (N-4): the claim names the defect, not a stub.
    assert "не JSON" in messages[3]["content"]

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
    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        with pytest.raises(ClassificationError) as exc_info:
            service.classify(NOTE, KNOWN)
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)
    error = exc_info.value
    assert recorder.calls == 1
    assert service.last_attempt_ok is False
    assert error.repair is not None
    assert error.repair.stop_reason == "runaway"
    assert error.repair.watchdog == "length_unlimited"
    assert error.repair.rounds == 1
    assert "stop_reason=runaway" in str(error)
    # The fix cycle (M-2): every classify quarantine freezes for attention —
    # the terminal record of the job names the carrier.
    results = rounds.events("repair_result")
    assert len(results) == 1
    assert getattr(results[0], "carrier") == "attention"
    service.close()


# --- the note text never reaches the journal --------------------------------


def test_note_text_never_reaches_rounds_journal(monkeypatch) -> None:
    """The fix cycle (M-3): `sources` is NOT passed on classify — in success
    and in quarantine alike no record of the channel carries the note text."""
    settings = make_settings(monkeypatch)
    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        saved, _ = make_service(
            settings,
            [
                httpx.Response(
                    200, json=ok_body('{"hint_path": "work", "confidence": 0.85}')
                )
            ],
        )
        result = saved.classify(NOTE, KNOWN)
        assert result.hint_path == "work"
        saved.close()

        quarantined, _ = make_service(
            settings, [httpx.Response(200, json=ok_body("не JSON"))]
        )
        with pytest.raises(ClassificationError):
            quarantined.classify(NOTE, KNOWN)
        quarantined.close()
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    jobs = rounds.events("repair_job")
    assert len(jobs) == 2
    for job in jobs:
        assert getattr(job, "sources") == []
    for record in rounds.records:
        assert NOTE not in str(vars(record))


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


# --- the contract of the slug normalization (the ruling of 26.11) ------------------


def test_slug_variant_is_claimed_then_verbatim_path_accepted(monkeypatch) -> None:
    """A slug variant of a KNOWN path is not normalized into a new slug: round 1
    is a `bad_path` claim, the verbatim registry path is accepted in round 2.

        The ruling of 26.11 (P-20, option (a)): the validator's normalization
        covers the case/the edge slashes only — `work/SBOS 2020` is not turned
        into `work/sbos-2020`; the claim names the offending path, the model
        takes the path verbatim from the list in the next round, and the saved
        value is the list's own string.
    """
    settings = make_settings(monkeypatch)
    service, recorder = make_service(
        settings,
        [
            httpx.Response(
                200, json=ok_body('{"hint_path": "work/SBOS 2020", "confidence": 0.9}')
            ),
            httpx.Response(200, json=ok_body('{"hint_path": "work", "confidence": 0.9}')),
        ],
    )
    result = service.classify(NOTE, KNOWN)
    assert result.hint_path == "work"  # the registry's string, not a new slug
    assert recorder.calls == 2
    assert service.last_attempt_ok is True

    # Round 2 carries the claim in the same thread; the metadata names the reason.
    messages = recorder.messages(1)
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert "work/SBOS 2020" in messages[3]["content"]
    # The fix cycle (N-4): the claim names the WHOLE node list, not the
    # offending path only.
    assert "projects, work" in messages[3]["content"]
    assert "всего 2" in messages[3]["content"]
    assert result.meta is not None
    assert result.meta.rounds == 2
    assert result.meta.repair_reasons == ("bad_path",)
    service.close()


def test_empty_node_list_accepts_only_null(monkeypatch) -> None:
    """An empty registry: every path is a `bad_path` claim — only `null` passes.

        The ruling of 26.11: no bypass is added for the empty registry (it would
        give back the freedom of 3.9) — the claim reads "...the node list is
        empty, 0 in total... or null".
    """
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body('{"hint_path": null, "confidence": 0.1}'))]
    )
    result = service.classify(NOTE, [])
    assert result.hint_path is None
    assert result.confidence == pytest.approx(0.1)
    service.close()

    service, recorder = make_service(
        settings, [httpx.Response(200, json=ok_body('{"hint_path": "work", "confidence": 0.9}'))]
    )
    with pytest.raises(ClassificationError) as exc_info:
        service.classify(NOTE, [])
    assert recorder.calls == 2  # the claim went back; the answer did not change
    assert exc_info.value.repair is not None
    assert exc_info.value.repair.violations[0].kind == "bad_path"
    assert exc_info.value.repair.stop_reason == "no_progress"
    service.close()
