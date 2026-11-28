"""LSBN-F-31 P-2: the `judge_actions` group and the `log` threshold mode.

What is covered: the built-in group carries exactly the four fixed questions
in order, all `noul` + `log`; a `log` answer passes `decide()` with NO gate
(no `low_confidence` ever), while the same answer under `gate` is rejected
inside the uncertainty zone; the file `decision_questions.json` replaces the
group WHOLE and leaves `judge` built-in; a group without `complements` and an
unknown `threshold_mode` are a fatal `ConfigError`; the journal shows
`applied_threshold=null`, `applied_scale="none"` for a `log` answer.
"""

from __future__ import annotations

import json
import logging
import pathlib

import httpx
import pytest

from app.config import ConfigError, get_settings
from app.services.decision import DecisionService
from app.services.dedup_actions import QUESTION_NAMES
from app.services.llm_client import LLMClient, SlotSpec
from app.services.prompts import PromptRegistry

STATE = "state text"


# --- registry tests -----------------------------------------------------------


def test_builtin_judge_actions_group_complete() -> None:
    """Exactly the four questions, in the normative order, noul + log."""
    registry = PromptRegistry(None)
    group = registry.decision_questions["judge_actions"]
    assert [question.name for question in group] == list(QUESTION_NAMES)
    assert all(question.kind == "noul" for question in group)
    assert all(
        question.threshold_mode == "log" for question in group
    )
    # The binary `judge` group is untouched.
    judge = registry.decision_questions["judge"]
    assert [question.name for question in judge] == ["is_text_duplicate"]
    assert judge[0].threshold_mode == "gate"


def _write_questions(tmp_path: pathlib.Path, data: dict) -> pathlib.Path:
    path = tmp_path / "decision_questions.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_file_overrides_judge_actions_whole(tmp_path: pathlib.Path) -> None:
    """A file with one `judge_actions` group replaces it whole; `judge` stays."""
    reworded = {
        "judge_actions": [
            {
                "name": name,
                "text": f"Custom wording for {name}?",
                "kind": "noul",
                "threshold_mode": "log",
                "criteria": {"true": "yes", "false": "no"},
            }
            for name in QUESTION_NAMES
        ],
    }
    _write_questions(tmp_path, reworded)
    registry = PromptRegistry(tmp_path)
    group = registry.decision_questions["judge_actions"]
    assert [question.text for question in group] == [
        f"Custom wording for {name}?" for name in QUESTION_NAMES
    ]
    # The binary group stays built-in.
    assert registry.decision_questions["judge"][0].name == "is_text_duplicate"


def test_group_without_complements_is_config_error(tmp_path: pathlib.Path) -> None:
    """A renamed/dropped question breaks the code rules - a fatal error."""
    incomplete = {
        "judge_actions": [
            {
                "name": name,
                "text": f"{name}?",
                "kind": "noul",
                "criteria": {"true": "yes", "false": "no"},
            }
            for name in QUESTION_NAMES
            if name != "complements"
        ],
    }
    _write_questions(tmp_path, incomplete)
    with pytest.raises(ConfigError, match="complements"):
        PromptRegistry(tmp_path)


def test_unknown_threshold_mode_is_config_error(tmp_path: pathlib.Path) -> None:
    _write_questions(
        tmp_path,
        {
            "judge": [
                {
                    "name": "q",
                    "text": "?",
                    "kind": "noul",
                    "threshold_mode": "silent",
                },
            ],
        },
    )
    with pytest.raises(ConfigError, match="threshold_mode"):
        PromptRegistry(tmp_path)


# --- decide() with the log mode ------------------------------------------------


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _make_service(settings, payload: dict) -> DecisionService:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    llm = LLMClient(SlotSpec.for_decision(settings), transport=handler)
    return DecisionService(settings, llm=llm, registry=PromptRegistry(None))


def _log_question(threshold_mode: str = "log", **kwargs):
    from app.services.decision import DecisionQuestion

    return DecisionQuestion(
        name="q", text="Is Q true?", kind="noul", threshold_mode=threshold_mode, **kwargs
    )


def test_log_mode_passes_without_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """p=0.02 with `log`: accepted, no low_confidence (the AC of FR-31.2)."""
    settings = _settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
    )
    service = _make_service(settings, {"answers": {"q": {"noul": 0.02}}})
    result = service.decide(STATE, [_log_question()], operation="judge")
    assert result.answers["q"].label == "false"
    assert result.answers["q"].probability == pytest.approx(0.02)


def test_gate_mode_rejects_inside_the_zone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SAME answer under `gate`: inside the zone - low_confidence."""
    from app.services.decision import DecisionUnavailable

    settings = _settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
    )
    service = _make_service(settings, {"answers": {"q": {"noul": 0.02}}})
    # A question threshold next to the zone makes the rejection honest:
    # |0.02 - 0.05| < 0.05 (the default zone).
    with pytest.raises(DecisionUnavailable) as excinfo:
        service.decide(
            STATE, [_log_question("gate", threshold=0.05)], operation="judge"
        )
    assert excinfo.value.reason == "low_confidence"


def test_log_answer_journal_none_scale(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`decision_answer` for a log question: applied_threshold=null, scale=none."""
    settings = _settings(
        monkeypatch,
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://localhost:11434",
        DECISION_MODEL="decision-test",
    )
    service = _make_service(settings, {"answers": {"q": {"noul": 0.02}}})
    with caplog.at_level(logging.INFO, logger="app"):
        service.decide(STATE, [_log_question()], operation="judge")
    events = [
        record for record in caplog.records
        if getattr(record, "event", None) == "decision_answer"
    ]
    assert len(events) == 1
    answer = events[0].answers["q"]
    assert answer["applied_threshold"] is None
    assert answer["applied_scale"] == "none"
