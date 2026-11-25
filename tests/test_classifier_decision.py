"""Labelling of a node on the decision slot (LSBN-F-12, release 3.2.0; arch §6.4/§7.3/§13.6).

The classifier returns the SAME external contract (`hint_path` of 1..3 slugs or
`null`, `confidence` 0..1), but the decision may come from the decision slot: the state
— the note + the known nodes (as today), one `choice` question of the registry with the labels
= the node paths + a fallback `generic`, label → `hint_path`, the probability of the label →
`confidence`, the path is still validated by `NamespaceService.validate_path`.
The switch to the generative path — on the unavailability/unsupported slot, on the
label cap (`DECISION_MAX_LABELS`) and on an invalid label; the probabilities live
only in the log of `DecisionService`.

Unit without network: the decision client and the generative slot — on httpx.MockTransport.
"""

from __future__ import annotations

import json
import logging
import pathlib

import httpx
import pytest

from app.config import get_settings
from app.services.classifier import Classification, ClassificationError, ClassificationService
from app.services.decision import DecisionService
from app.services.llm_client import LLMClient, SlotSpec
from app.services.prompts import PromptRegistry
from app.services.warnings import WarningsService

TEXT = "Заметка про рабочий проект SBOS-2020."
CLASSIFY_QUESTION = "note_section"
GENERIC_LABEL = "generic"

KNOWN = [
    {"path": "work/sbos2020", "description": "рабочий проект"},
    {"path": "life", "description": "быт"},
]


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def decision_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    return make_settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://127.0.0.1:11434",
        DECISION_MODEL="decision-test",
        **env,
    )


class Recorder:
    """Transport log: counts the requests, hands out the scripted answers in order."""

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


def systemone(answers: dict) -> httpx.Response:
    return httpx.Response(200, json={"answers": answers})


def choice(label: str, probabilities: dict | None = None) -> httpx.Response:
    body: dict = {"type": "choice", "choice": label}
    if probabilities is not None:
        body["probabilities"] = probabilities
    return systemone({CLASSIFY_QUESTION: body})


def chat_body(hint_path: str | None = "life", confidence: float = 0.42) -> httpx.Response:
    payload = json.dumps({"hint_path": hint_path, "confidence": confidence})
    return httpx.Response(
        200,
        json={
            "model": "test-summary-model",
            "message": {"role": "assistant", "content": payload},
            "done": True,
        },
    )


def make_classifier(
    settings,
    decision_actions: list,
    generative_actions: list,
    registry: PromptRegistry | None = None,
):
    """The labelling service on the decision slot; `registry` — to substitute your own question file."""
    registry = registry or PromptRegistry(None)
    decision_recorder = Recorder(decision_actions)
    decider = DecisionService(
        settings,
        llm=LLMClient(
            SlotSpec.for_decision(settings), transport=decision_recorder.handler
        ),
        registry=registry,
    )
    generative = Recorder(generative_actions)
    classifier = ClassificationService(
        settings,
        httpx.MockTransport(generative.handler),
        registry=registry,
        decider=decider,
    )
    return classifier, decider, decision_recorder, generative


def payloads(recorder: Recorder) -> list[dict]:
    return [json.loads(request.read().decode()) for request in recorder.requests]


def events(caplog, name: str) -> list:
    return [record for record in caplog.records if getattr(record, "event", None) == name]


# --- the labelling from the decision ------------------------------------------------------


def test_hint_path_from_choice(monkeypatch, caplog) -> None:
    """The label `work/sbos2020` → `hint_path`; the probability of the label → `confidence`."""
    settings = decision_settings(monkeypatch)
    classifier, decider, decision, generative = make_classifier(
        settings,
        [choice("work/sbos2020", {"work/sbos2020": 0.9, "life": 0.06, "generic": 0.04})],
        [chat_body()],
    )
    result = classifier.classify(TEXT, KNOWN)
    assert result.hint_path == "work/sbos2020"
    assert result.confidence == pytest.approx(0.9)
    assert result.meta is not None and result.meta.model_type == "decision"
    assert generative.calls == 0
    body = payloads(decision)[0]
    assert list(body["questions"]) == [CLASSIFY_QUESTION]
    question = body["questions"][CLASSIFY_QUESTION]
    assert question["type"] == "choice"
    # The choice options are the `criteria` keys: a node path -> its description (LSBN-F-37),
    # plus the fallback label `generic` with its own wording.
    assert list(question["criteria"]) == ["work/sbos2020", "life", GENERIC_LABEL]
    assert question["criteria"]["work/sbos2020"] == "рабочий проект"
    assert question["criteria"]["life"] == "быт"
    assert question["criteria"][GENERIC_LABEL] == "the note is generic and not bound to a known section"
    # state — only the note (cut by DECISION_NOTE_CHARS): the node map
    # went into criteria, so the state does not contain the list of the known nodes.
    assert body["state"] == TEXT


def test_state_is_note_only_and_cut(monkeypatch, caplog) -> None:
    """LSBN-F-37: the state is the note without the list of the nodes, cut by DECISION_NOTE_CHARS.

    An empty node description goes into criteria as `null` (a bare label): the server
    accepts such a variant, and the node map does not inflate the state.
    """
    settings = decision_settings(monkeypatch, DECISION_NOTE_CHARS="100")
    long_text = "я" * 250
    nodes = [
        {"path": "work/sbos2020", "description": ""},
        {"path": "life", "description": "быт"},
    ]
    classifier, decider, decision, generative = make_classifier(
        settings,
        [choice("life", {"life": 0.9, "work/sbos2020": 0.05, GENERIC_LABEL: 0.05})],
        [chat_body()],
    )
    result = classifier.classify(long_text, nodes)
    assert result.hint_path == "life"
    body = payloads(decision)[0]
    assert body["state"] == long_text[: settings.decision_note_chars]
    criteria = body["questions"][CLASSIFY_QUESTION]["criteria"]
    assert criteria["work/sbos2020"] is None
    assert criteria["life"] == "быт"
    assert criteria[GENERIC_LABEL] == "the note is generic and not bound to a known section"


def test_generic_label_maps_to_null(monkeypatch, caplog) -> None:
    """The fallback label `generic` → `hint_path is None`."""
    settings = decision_settings(monkeypatch)
    classifier, decider, decision, generative = make_classifier(
        settings,
        [choice("generic", {"generic": 0.8, "life": 0.1, "work/sbos2020": 0.1})],
        [chat_body()],
    )
    result = classifier.classify(TEXT, KNOWN)
    assert result.hint_path is None
    assert result.confidence == pytest.approx(0.8)
    assert generative.calls == 0


def test_registry_wordings_survive_the_node_map(monkeypatch, tmp_path) -> None:
    """The wordings of decision_questions.json do not get lost in criteria (the LSBN-F-37 review).

    The merge: first the registry, then the live node map. A node description overrides
    the criterion of its path, and the wordings of the file for the other labels remain —
    otherwise a tuning of the question in the file would die silently.
    """
    path = tmp_path / "decision_questions.json"
    path.write_text(
        json.dumps(
            {
                "classify": [
                    {
                        "name": CLASSIFY_QUESTION,
                        "text": "Which section does the note belong to?",
                        "kind": "choice",
                        "labels": [GENERIC_LABEL],
                        "criteria": {
                            GENERIC_LABEL: "формулировка из файла реестра",
                            "life": "быт из файла",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    settings = decision_settings(monkeypatch)
    classifier, decider, decision, generative = make_classifier(
        settings,
        [choice("work/sbos2020", {"work/sbos2020": 0.9, GENERIC_LABEL: 0.1})],
        [chat_body()],
        registry=PromptRegistry(tmp_path),
    )
    assert classifier.classify(TEXT, KNOWN).hint_path == "work/sbos2020"
    criteria = payloads(decision)[0]["questions"][CLASSIFY_QUESTION]["criteria"]
    # The wording of the file for `generic` is alive: GENERIC_CRITERION does not override it.
    assert criteria[GENERIC_LABEL] == "формулировка из файла реестра"
    # The live map is stronger than the file for the same path.
    assert criteria["life"] == "быт"
    # A node that is not in the file is there too.
    assert criteria["work/sbos2020"] == "рабочий проект"


# --- the decision is not applicable: there is nothing to choose from --------------------------------


def test_single_candidate_skips_decision(monkeypatch, caplog) -> None:
    """A single candidate (an empty node map) → NO decision call, we go generative.

    The server rejects a `choice` question with a single label (400 "criteria must
    contain 2–26 candidates"), therefore with fewer than two candidates the decision is
    not asked at all: the `decision_skipped` event, the switch counters do not
    grow, the decision-slot gap does not move.
    """
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        classifier, decider, decision, generative = make_classifier(
            settings,
            [choice(GENERIC_LABEL, {GENERIC_LABEL: 0.9})],
            # The contract of 6.2 (the ruling of 26.11): with an empty node list
            # only `null` passes the generative path.
            [chat_body(None, 0.61)],
        )
        result = classifier.classify(TEXT, [])
    assert result.hint_path is None
    assert result.confidence == pytest.approx(0.61)
    assert decision.calls == 0
    assert generative.calls == 1
    snapshot = decider.snapshot()
    assert snapshot["fallbacks"] == 0
    assert snapshot["by_reason"] == {
        "unavailable": 0,
        "unsupported": 0,
        "low_confidence": 0,
    }
    assert snapshot["breaker"]["state"] == "closed"
    records = events(caplog, "decision_skipped")
    assert records and records[0].reason == "single_candidate"
    assert records[0].candidates == 1
    assert records[0].slot == "decision"
    assert records[0].operation == "classify"
    # There was no refusal — no standard switches (and their events) either.
    assert not events(caplog, "decision_fallback")
    assert not events(caplog, "slot_paused")


def test_single_candidate_is_not_a_fallback_switch(monkeypatch) -> None:
    """Not applicable" is not a switch: even with `DECISION_FALLBACK=false` we go generative."""
    settings = decision_settings(monkeypatch, DECISION_FALLBACK="false")
    classifier, decider, decision, generative = make_classifier(
        settings,
        [choice(GENERIC_LABEL, {GENERIC_LABEL: 0.9})],
        [chat_body(None, 0.5)],  # the empty list accepts only `null` (contract 6.2)
    )
    result = classifier.classify(TEXT, [])
    assert result.hint_path is None
    assert result.confidence == pytest.approx(0.5)
    assert decision.calls == 0
    assert decider.snapshot()["fallbacks"] == 0


def test_two_candidates_call_decision(monkeypatch, caplog) -> None:
    """Two candidates (a node + `generic`) — the decision is still called (a regression)."""
    settings = decision_settings(monkeypatch)
    one_node = [{"path": "work/sbos2020", "description": "рабочий проект"}]
    with caplog.at_level(logging.INFO, logger="app"):
        classifier, decider, decision, generative = make_classifier(
            settings,
            [choice("work/sbos2020", {"work/sbos2020": 0.9, GENERIC_LABEL: 0.1})],
            [chat_body()],
        )
        result = classifier.classify(TEXT, one_node)
    assert result.hint_path == "work/sbos2020"
    assert result.confidence == pytest.approx(0.9)
    assert result.meta is not None and result.meta.model_type == "decision"
    assert decision.calls == 1
    assert generative.calls == 0
    question = payloads(decision)[0]["questions"][CLASSIFY_QUESTION]
    assert list(question["criteria"]) == ["work/sbos2020", GENERIC_LABEL]
    assert not events(caplog, "decision_skipped")


# --- the switch to the generative slot ----------------------------------------


def test_invalid_label_falls_back(monkeypatch, caplog) -> None:
    """The label does not pass `validate_path` → a switch, a generative parse."""
    settings = decision_settings(monkeypatch)
    with caplog.at_level(logging.INFO, logger="app"):
        classifier, decider, decision, generative = make_classifier(
            settings,
            [choice("default/secret", {"default/secret": 0.9})],
            [chat_body("life", 0.42)],
        )
        result = classifier.classify(TEXT, KNOWN)
    assert result.hint_path == "life"
    assert result.confidence == pytest.approx(0.42)
    assert generative.calls == 1
    assert decision.calls == 1


def test_too_many_labels_falls_back(monkeypatch, caplog) -> None:
    """More nodes than `DECISION_MAX_LABELS` → a switch, no decision call."""
    settings = decision_settings(monkeypatch, DECISION_MAX_LABELS="3")
    many = KNOWN + [
        {"path": "work/x", "description": "x"},
        {"path": "work/y", "description": "y"},
        {"path": "life/z", "description": "z"},
    ]
    with caplog.at_level(logging.INFO, logger="app"):
        classifier, decider, decision, generative = make_classifier(
            settings, [choice("life", {"life": 0.9})], [chat_body("life", 0.5)]
        )
        result = classifier.classify(TEXT, many)
    assert result.hint_path == "life"
    assert decision.calls == 0
    assert generative.calls == 1
    records = events(caplog, "decision_fallback")
    assert records and records[0].reason == "unsupported"


# --- regression ------------------------------------------------------------------


def test_classification_contract_unchanged(monkeypatch) -> None:
    """`Classification` carries `hint_path` + `confidence` 0..1; the generative
    path parses the same tagging (since 3.10 the parse lives in the classify
    validator of the repair cycle, so the contract goes through `classify`)."""
    settings = decision_settings(monkeypatch)
    known = [{"path": "work/sbos2020", "description": "рабочий проект"}]

    def service_with(hint_path, confidence) -> ClassificationService:
        return ClassificationService(
            settings,
            httpx.MockTransport(lambda request: chat_body(hint_path, confidence)),
        )

    assert set(Classification.__dataclass_fields__) == {"hint_path", "confidence", "meta"}
    service = service_with("work/sbos2020", 0.7)
    parsed = service.classify(TEXT, known)
    assert parsed.hint_path == "work/sbos2020"
    assert parsed.confidence == pytest.approx(0.7)
    service.close()
    service = service_with(None, 0)
    assert service.classify(TEXT, known).hint_path is None
    service.close()
    for hint_path, confidence in (("work/sbos2020", 1.5), ("default/secret", 0.5)):
        service = service_with(hint_path, confidence)
        with pytest.raises(ClassificationError):
            service.classify(TEXT, known)
        service.close()


def test_warnings_and_nodes_share_decision(monkeypatch, caplog) -> None:
    """Both `nodes` and `warnings` go through a single `classify` — one labelling question."""
    settings = decision_settings(monkeypatch)
    classifier, decider, decision, generative = make_classifier(
        settings,
        [
            choice("generic", {"generic": 0.9}),
            choice("generic", {"generic": 0.9}),
        ],
        [chat_body()],
    )

    class FakeNamespaces:
        def list_all(self) -> dict:
            return {"namespaces": KNOWN}

    class FakeConn:
        def __init__(self, row: dict) -> None:
            self._row = row

        def execute(self, *args, **kwargs) -> "FakeConn":
            return self

        def fetchone(self) -> dict:
            return self._row

        def __enter__(self) -> "FakeConn":
            return self

        def __exit__(self, *exc) -> bool:
            return False

    row = {
        "title": "заметка",
        "summary": "краткое содержание",
        "namespace": "life",
        "summary_status": "ok",
    }
    warnings = WarningsService(
        settings,
        classifier=classifier,
        namespaces=FakeNamespaces(),
        conn_factory=lambda _settings: FakeConn(row),
    )
    # The `warnings` job ("the note is not in its place").
    assert warnings.check_note(1) is None
    # The `nodes` job (a walk of default) — the same service and the same labelling question.
    assert classifier.classify(TEXT, KNOWN).hint_path is None
    assert decision.calls == 2
    assert [list(body["questions"]) for body in payloads(decision)] == [
        [CLASSIFY_QUESTION],
        [CLASSIFY_QUESTION],
    ]
