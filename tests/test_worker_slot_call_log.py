"""The slot call journal in the worker (#49, release 3.2.0; arch §7.2).

    A unit without the network: a successful call writes a `slot_call` with the
    budget/source/tokens/duration; a slot failure where the call did happen — ONE
    block-2 event (#39) extended with the call fields.

    LSBN-S-21 (3.10.0): the mask of the secrets covers every `<OP>_API_KEY` —
    the keys of the operations are the ones that act, so a key must never reach
    a journal text.
"""

from __future__ import annotations

import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    RecordingDedup,
    fake_meta,
)

from app.config import get_settings
from app.services.judge import JudgeError
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.worker import BackgroundWorker
from app.storage.db import init_db


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # LSBN-T-37 (3.6.3): этот набор проверяет модельный путь выжимки — правило
    # короткого текста здесь выключено; его собственный набор —
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def records(caplog, event: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == event]


def test_slot_call_on_success(settings, caplog) -> None:
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка для журнала вызова слота", title="Журнал вызова")
    worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("Суммари."))
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_summary_pending() == 1
    calls = records(caplog, "slot_call")
    assert len(calls) == 1
    record = calls[0]
    # LSBN-S-21: джоба и слот в журнале — имена ОПЕРАЦИИ (режим слота один).
    assert record.job == "summarize"
    assert record.slot == "summarize"
    assert record.operation == "summary"
    assert record.budget == 1000
    assert record.budget_source == "legacy"
    assert record.completion_tokens == 5
    assert record.duration_ms == 1


class MetaFailingJudge:
    """A fake judge: the call happened, the verdict was not recognized — a failure with metadata."""

    def __init__(self) -> None:
        self.last_attempt_ok: bool | None = None

    def probe(self) -> str:
        return "ok"

    def judge(self, text_new: str, text_candidate: str):
        self.last_attempt_ok = False
        raise JudgeError(
            "вердикт не распознан",
            outcome=SlotOutcome.OFF_CONTRACT,
            meta=fake_meta("judge", "judge"),
        )

    def close(self) -> None:
        return None


def test_failure_event_carries_call_meta(settings, caplog) -> None:
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая заметка отказа судьи")
    notes.save("вторая заметка отказа судьи")
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Ф."),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=MetaFailingJudge(),
    )
    assert worker.process_pending() == 2  # creates dedup jobs (the judge queue)
    with caplog.at_level(logging.INFO, logger="app"):
        worker.process_judge_pending()
    failures = records(caplog, "dedup_judge_failed")
    assert len(failures) == 1  # there is no second record
    record = failures[0]
    assert record.outcome == "off_contract"
    assert record.budget == 1000
    assert record.budget_source == "legacy"
    assert record.operation == "judge"
    assert records(caplog, "slot_call") == []


# --- the mask of the secrets (LSBN-S-21, 3.10.0) -----------------------------


class TestSecretMask:
    """A key of an operation must not reach a journal text.

    LSBN-S-21 (3.10.0): the group keys (`embedding_api_key`, `summary_api_key`)
    are gone with the group layer — the keys that act are the keys of the
    operations, so the mask covers EVERY `<OP>_API_KEY`.
    """

    OPERATION_KEY_ENVS = (
        "JUDGE_API_KEY",
        "SUMMARIZE_API_KEY",
        "TITLE_API_KEY",
        "MERGE_API_KEY",
        "SPLIT_API_KEY",
        "CLASSIFY_API_KEY",
        "DESCRIBE_API_KEY",
        "STRUCTURE_JUDGE_API_KEY",
        "EMBED_API_KEY",
        "DECISION_API_KEY",
    )

    def test_the_mask_covers_every_key_of_the_registry(self) -> None:
        """The mask is built from the registry — a new operation is covered."""
        from app.services.operations import OPERATION_REGISTRY
        from app.services.worker import _OPERATION_API_KEY_FIELDS

        assert set(_OPERATION_API_KEY_FIELDS) == {
            f"{name}_api_key" for name in OPERATION_REGISTRY
        }
        assert set(self.OPERATION_KEY_ENVS) <= {
            name.upper() for name in _OPERATION_API_KEY_FIELDS
        }

    @pytest.mark.parametrize("env_name", OPERATION_KEY_ENVS)
    def test_the_key_of_an_operation_is_masked(
        self, settings, monkeypatch: pytest.MonkeyPatch, env_name: str
    ) -> None:
        monkeypatch.setenv(env_name, "sk-secret-value")
        get_settings.cache_clear()
        resolved = get_settings()
        worker = BackgroundWorker(resolved, HashEmbedder(8), FixedSummarizer("С."))
        masked = worker._mask_detail("отказ: авторизация sk-secret-value не прошла")
        assert "sk-secret-value" not in masked
        assert "sk-s***" in masked

    def test_the_key_does_not_reach_the_failure_event(
        self, settings, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        """The event of a failure carries the masked detail, not the key."""
        monkeypatch.setenv("SUMMARIZE_API_KEY", "sk-leak-me")
        get_settings.cache_clear()
        resolved = get_settings()
        worker = BackgroundWorker(resolved, HashEmbedder(8), FixedSummarizer("С."))
        with caplog.at_level(logging.WARNING, logger="app"):
            worker._log_slot_failure(
                "summarize",
                "summarize",
                SlotOutcome.AUTH,
                event="slot_failed",
                detail="401: sk-leak-me отклонён",
            )
        failures = records(caplog, "slot_failed")
        assert failures
        for record in failures:
            assert "sk-leak-me" not in str(record.detail)
            assert "sk-l***" in str(record.detail)

    def test_the_mcp_token_is_masked_too(self, settings) -> None:
        worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("С."))
        masked = worker._mask_detail("токен test-secret-token отклонён")
        assert "test-secret-token" not in masked
        assert "test***" in masked
