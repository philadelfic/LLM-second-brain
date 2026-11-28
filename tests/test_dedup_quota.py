"""LSBN-F-31 P-5: the day quota of the auto-actions and the cosine floor.

What is covered: with a limit of 2 the third pair of the day is judged but
DEFERRED (`dedup_deferred`, zero data changes, the job closed as processed);
a new UTC day releases the quota (the date is substituted); a restart (the
fresh process state) resets the counter - the known behavior, pinned here;
the cosine floor is untouched: a pair below `DEDUP_CANDIDATE_SIMILARITY`
makes ZERO model calls, a pair above it is judged (the boundary values are
taken 0.79/0.81 - the exact 0.80 is not assertable against the float32
packing of the KNN).
"""

from __future__ import annotations

import logging

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder

from app.config import ConfigError, get_settings
from app.services import dedup_stats
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage import vectors
from app.storage.db import init_db, session, transaction
from test_dedup_flow_actions import (
    PROBS_MERGE,
    RecordingDedupLocal,
    ScriptedMultilabelJudge,
)


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    monkeypatch.setenv("DEDUP_ACTION_DAILY_LIMIT", "2")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    dedup_stats.reset()
    return settings


def _notes(settings, count: int) -> list[str]:
    texts = [f"заметка номер {number} про резервные копии" for number in range(count)]
    notes = NoteService(settings, FailingEmbedder())
    for text in texts:
        notes.save(text)
    return texts


def test_third_pair_of_the_day_is_deferred(dim8, caplog) -> None:
    """Limit 2: the first two merges apply, the third is deferred."""
    _notes(dim8, 4)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(default=PROBS_MERGE)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 4
        assert worker.process_judge_pending() == 4
        assert worker.process_merge_pending() == 2  # only the first two
    # Every pair WAS judged (the quota is spent after the answer, not before).
    assert len(judge.judge_calls) == 3
    deferred = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_deferred"
    ]
    assert len(deferred) == 1
    assert deferred[0].candidate_id == 1
    assert deferred[0].quota_left == 0
    assert deferred[0].rank > 0
    snapshot = dedup_stats.snapshot(dim8.dedup_action_daily_limit)
    assert snapshot["actions"]["merge"] == 2
    assert snapshot["actions"]["deferred"] == 1
    assert snapshot["used_today"] == 2


def test_day_rollover_releases_the_quota(dim8, monkeypatch) -> None:
    """The next UTC day allows actions again (the date is substituted)."""
    dedup_stats.reset()
    assert dedup_stats.try_consume(1, today="2026-11-28")
    assert not dedup_stats.try_consume(1, today="2026-11-28")
    assert dedup_stats.quota_left(1, today="2026-11-29") == 1
    assert dedup_stats.try_consume(1, today="2026-11-29")


def test_restart_resets_the_counter(dim8) -> None:
    """The counter is in-process: a restart (the fresh state) resets it. The
    known behavior (FR-31.8) - pinned here, the journal keeps the history."""
    assert dedup_stats.try_consume(dim8.dedup_action_daily_limit)
    assert dedup_stats.snapshot(dim8.dedup_action_daily_limit)["used_today"] == 1
    dedup_stats.reset()  # the fresh process starts with the empty state
    assert dedup_stats.snapshot(dim8.dedup_action_daily_limit)["used_today"] == 0
    assert dedup_stats.try_consume(dim8.dedup_action_daily_limit)


def test_nothing_and_uncertain_do_not_consume_the_quota(dim8) -> None:
    """Only `merge`/`link` take a slot (FR-31.8)."""
    dedup_stats.reset()
    for _ in range(5):
        dedup_stats.note_action("nothing")
    dedup_stats.note_action("uncertain")
    assert dedup_stats.snapshot(2)["used_today"] == 0


def test_unknown_action_name_is_value_error(dim8) -> None:
    dedup_stats.reset()
    with pytest.raises(ValueError, match="unknown action"):
        dedup_stats.note_action("link")  # the kinds are the names, not "link"


def _unit_vec(cosine_value: float) -> list[float]:
    return [cosine_value, (1.0 - cosine_value * cosine_value) ** 0.5] + [0.0] * 6


def _seed_floor_db(tmp_path, monkeypatch, second_vector):
    """A two-note DB: note 1 - SOURCE, note 2 - the tested cosine."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    dedup_stats.reset()
    with session(settings) as conn, transaction(conn):
        for note_id, vector in ((1, [1.0] + [0.0] * 7), (2, second_vector)):
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, vector_status) "
                "VALUES (?, ?, ?, 'default', 'ok')",
                (note_id, f"n{note_id}", f"текст {note_id}"),
            )
            vectors.upsert(conn, note_id, vector, "default")
    return settings


def test_cosine_floor_below_no_model_call(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-31.6: 0.79 is below the floor - no candidates, ZERO model calls."""
    settings = _seed_floor_db(tmp_path, monkeypatch, _unit_vec(0.79))
    from test_dedup_flow_actions import PROBS_NOTHING

    judge = ScriptedMultilabelJudge(default=PROBS_NOTHING)
    worker = BackgroundWorker(
        settings, HashEmbedder(8), FixedSummarizer("s."), judge=judge
    )
    assert worker._find_dedup_candidates(2, _unit_vec(0.79), "default") == []
    worker._create_job("judge", "dedup", 2, payload="{}")
    assert worker.process_judge_pending() == 1
    assert judge.judge_calls == []


def test_cosine_floor_above_is_judged(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FR-31.6: 0.85 is above the floor - the pair IS judged. (The exact
    0.80 boundary is not assertable: the KNN packs the vectors to float32,
    so a boundary cosine comes back a hair below the threshold.)"""
    settings = _seed_floor_db(tmp_path, monkeypatch, _unit_vec(0.85))
    from test_dedup_flow_actions import PROBS_NOTHING

    judge = ScriptedMultilabelJudge(default=PROBS_NOTHING)
    worker = BackgroundWorker(
        settings, HashEmbedder(8), FixedSummarizer("s."), judge=judge
    )
    found = worker._find_dedup_candidates(2, _unit_vec(0.85), "default")
    assert [candidate_id for candidate_id, _ in found] == [1]
    assert found[0][1] == pytest.approx(0.85, abs=1e-2)
    worker._create_job("judge", "dedup", 2, payload="{}")
    assert worker.process_judge_pending() == 1
    assert len(judge.judge_calls) == 1


def test_mode_validation_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEDUP_ACTION_MODE takes two values; the limit is >= 1."""
    for name, value in (
        ("DEDUP_ACTION_MODE", "wild"),
        ("DEDUP_ACTION_DAILY_LIMIT", "0"),
    ):
        monkeypatch.setenv(name, value)
        get_settings.cache_clear()
        with pytest.raises(ConfigError):
            get_settings()
        monkeypatch.delenv(name)
        get_settings.cache_clear()


def test_rank_tie_resolved_by_cosine_then_id() -> None:
    """FR-31.7: equal ranks - the higher cosine wins; equal ranks and
    cosines - the smaller id. The rank itself is order-only."""
    from app.services.dedup_stats import order_key

    pairs = [
        (0.5, 0.90, 7),  # rank 0.5 - the best
        (0.4, 0.95, 3),  # rank 0.4, cosine 0.95
        (0.4, 0.95, 5),  # the full tie of the previous: the smaller id wins
        (0.4, 0.80, 1),  # rank 0.4, lower cosine - after the tie above
    ]
    ordered = sorted(pairs, key=lambda pair: order_key(*pair))
    assert ordered == pairs
