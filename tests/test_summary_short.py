"""LSBN-T-37 (3.6.3): a short note — an extract from its own text, without a model.

A 100-character note does not benefit from retelling: the extract is almost verbatim
equal to the note itself, and a model call on flint costs 40-75 seconds apiece.
Rule: text no longer than SUMMARY_SHORT_TEXT_CHARS → the extract is taken from
the text itself by the same `cap_summary` (word boundary, MAX_SUMMARY_CHARS limit),
summary_status='ok', the slot is not called, the journal gets a `summary_shortcircuit` event
(note_id, text_chars, summary_chars). 0 — the rule is off, the behaviour is
the same: all notes go the model way.

Checked here: a short note (no model), a short one longer than the extract
limit (same cap_summary), a long one (model path on the same fake),
the "exactly at the threshold" / "threshold+1" boundary and the disabled rule.
"""

from __future__ import annotations

import logging

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder

from app.config import get_settings
from app.services.notes import NoteService
from app.services.summary import cap_summary
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session

MODEL_ANSWER = "Выжимка модели одним предложением."


def _settings(tmp_path, monkeypatch, **env) -> object:
    """Settings on a tmp DB; env — overrides on top of test defaults."""
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """Settings with the default short-text threshold (400)."""
    return _settings(tmp_path, monkeypatch)


def _save(settings, text: str):
    """A note queued for summary (save → summary_status='pending')."""
    notes = NoteService(settings, FailingEmbedder())
    return notes.save(text)["id"], notes


def _row(settings, note_id: int):
    with session(settings) as conn:
        return conn.execute(
            "SELECT summary, summary_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()


def test_short_note_is_summarized_without_a_model_call(settings, caplog) -> None:
    """Text no longer than the threshold: extract = cap_summary(text), slot not called."""
    text = (
        "Интеграция офиса: ретроспектива продукта назначена на 12 сентября "
        "2026 года в 14:00, переговорная Браво."
    )
    assert len(text) <= settings.summary_short_text_chars
    note_id, notes = _save(settings, text)
    fake = FixedSummarizer(MODEL_ANSWER)
    worker = BackgroundWorker(settings, HashEmbedder(8), fake)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_summary_pending() == 1
    assert fake.calls == []  # slot call counter — zero
    row = _row(settings, note_id)
    assert row["summary_status"] == "ok"
    assert row["summary"] == cap_summary(text, settings.max_summary_chars)
    assert row["summary"] == text  # shorter than MAX_SUMMARY_CHARS — verbatim
    assert row["summary"] != MODEL_ANSWER
    # The output holds the ready extract, not a fallback truncation of the text.
    assert notes.get([note_id])["notes"][0]["summary"] == row["summary"]
    # Journal: one event per note, with id and text length.
    events = [
        rec
        for rec in caplog.records
        if getattr(rec, "event", None) == "summary_shortcircuit"
    ]
    assert len(events) == 1
    assert events[0].note_id == note_id
    assert events[0].text_chars == len(text)
    assert events[0].summary_chars == len(row["summary"])


def test_short_note_longer_than_summary_limit_is_capped(settings) -> None:
    """Short (not above the threshold) but longer than the extract limit — cut by the same cap_summary."""
    text = ("Длинная короткая заметка: " * 8).strip()
    assert settings.max_summary_chars < len(text) <= settings.summary_short_text_chars
    note_id, _ = _save(settings, text)
    fake = FixedSummarizer(MODEL_ANSWER)
    worker = BackgroundWorker(settings, HashEmbedder(8), fake)
    assert worker.process_summary_pending() == 1
    assert fake.calls == []
    row = _row(settings, note_id)
    assert row["summary"] == cap_summary(text, settings.max_summary_chars)
    assert len(row["summary"]) <= settings.max_summary_chars
    assert row["summary"].endswith("…")
    assert row["summary_status"] == "ok"


def test_long_note_takes_the_model_path(settings) -> None:
    """Longer than the threshold — the normal model path (same fake, same cap)."""
    text = (
        "Заметка длиннее порога: "
        + "подробности встречи, решения и сроки по каждому пункту. " * 12
    ).strip()
    assert len(text) > settings.summary_short_text_chars
    note_id, _ = _save(settings, text)
    fake = FixedSummarizer(MODEL_ANSWER)
    worker = BackgroundWorker(settings, HashEmbedder(8), fake)
    assert worker.process_summary_pending() == 1
    assert fake.calls == [text]  # model called exactly once, with this text
    row = _row(settings, note_id)
    assert row["summary"] == MODEL_ANSWER  # answer shorter than the limit — cap does not cut
    assert row["summary_status"] == "ok"


@pytest.mark.parametrize(("extra", "model_called"), [(0, False), (1, True)])
def test_threshold_boundary(tmp_path, monkeypatch, extra, model_called) -> None:
    """Boundary: exactly the threshold — from the text; threshold+1 — the model."""
    settings = _settings(tmp_path, monkeypatch, SUMMARY_SHORT_TEXT_CHARS="60")
    text = ("слово " * 30)[: 60 + extra]
    assert len(text) == 60 + extra
    note_id, _ = _save(settings, text)
    fake = FixedSummarizer(MODEL_ANSWER)
    worker = BackgroundWorker(settings, HashEmbedder(8), fake)
    assert worker.process_summary_pending() == 1
    row = _row(settings, note_id)
    assert row["summary_status"] == "ok"
    if model_called:
        assert fake.calls == [text]
        assert row["summary"] == MODEL_ANSWER
    else:
        assert fake.calls == []
        assert row["summary"] == cap_summary(text, settings.max_summary_chars)


def test_zero_disables_the_rule(tmp_path, monkeypatch) -> None:
    """SUMMARY_SHORT_TEXT_CHARS=0 — the rule is off: everything goes the model way."""
    settings = _settings(tmp_path, monkeypatch, SUMMARY_SHORT_TEXT_CHARS="0")
    assert settings.summary_short_text_chars == 0
    text = "Короткая заметка, которая при включённом правиле не дошла бы до модели."
    note_id, _ = _save(settings, text)
    fake = FixedSummarizer(MODEL_ANSWER)
    worker = BackgroundWorker(settings, HashEmbedder(8), fake)
    assert worker.process_summary_pending() == 1
    assert fake.calls == [text]
    row = _row(settings, note_id)
    assert row["summary"] == MODEL_ANSWER
    assert row["summary_status"] == "ok"
