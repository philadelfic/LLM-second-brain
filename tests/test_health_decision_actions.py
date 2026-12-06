"""LSBN-F-31 P-5: the action counters in `/health.operations.decision`.

After the flows of one pair per action (`merge`, `link/conflict`,
`link/related`, `nothing`, `uncertain`) the counters match the journal
records; the quota fields sit next to them; `GET /health` without a token
answers 200 (the existing openness rule, D-33).
"""

from __future__ import annotations

import itertools

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services import dedup_stats
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db
from test_dedup_flow_actions import (
    PerNoteDedup,
    PROBS_CONFLICT,
    PROBS_MERGE,
    PROBS_NOTHING,
    PROBS_RELATED,
    PROBS_UNCERTAIN,
    ScriptedMultilabelJudge,
)


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    dedup_stats.reset()
    return settings


_SERIAL = itertools.count(1)

PROBS = {
    "merge": PROBS_MERGE,
    "conflict": PROBS_CONFLICT,
    "related": PROBS_RELATED,
    "nothing": PROBS_NOTHING,
    "uncertain": PROBS_UNCERTAIN,
}


def _run_one_pair(settings, probs: dict[str, float]) -> None:
    """One fresh pair judged with the given answer set. The counters are
    process-wide by design, so every pair judges ONLY the fresh note (the
    candidates by note id); the leftovers of the previous pairs (part notes,
    re-vectorized note 1) close silently without judging."""
    notes = NoteService(settings, FailingEmbedder())
    # The unique texts: save folds a verbatim duplicate onto the existing
    # note - without the suffix every run would return the same pair.
    serial = next(_SERIAL)
    notes.save(f"ранняя заметка про индексы №{serial}")
    fresh = notes.save(f"поздняя заметка про индексы №{serial}")
    note_id = int(fresh["id"])
    judge = ScriptedMultilabelJudge(default=probs)
    dedup = PerNoteDedup(by_note={note_id: [(1, 0.85)]})
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        dedup,
        judge=judge,
    )
    worker.process_pending()
    worker.process_judge_pending()


def test_health_counters_match_the_journal(dim8) -> None:
    """One pair per action - the counters mirror the dedup_action records."""
    for name in ("merge", "conflict", "related", "nothing", "uncertain"):
        _run_one_pair(dim8, PROBS[name])
    snapshot = dedup_stats.snapshot(dim8.dedup_action_daily_limit)
    # merge=1, conflict=1, related=1, nothing=1, uncertain=1; deferred=0.
    assert snapshot["actions"] == {
        "merge": 1,
        "conflict": 1,
        "related": 1,
        "nothing": 1,
        "uncertain": 1,
        "deferred": 0,
    }
    # The quota: only merge + the two links took slots.
    assert snapshot["used_today"] == 3
    assert snapshot["daily_limit"] == dim8.dedup_action_daily_limit


def test_health_endpoint_shows_actions_without_token(dim8) -> None:
    """`GET /health` without a token: 200 and the actions block in
    `operations.decision` next to model/provider/source/paused."""
    _run_one_pair(dim8, PROBS["conflict"])
    settings = get_settings()
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    decision = response.json()["operations"]["decision"]
    assert decision["actions"]["conflict"] == 1
    assert decision["actions"]["merge"] == 0
    assert decision["daily_limit"] == settings.dedup_action_daily_limit
    assert decision["used_today"] == 1
    # The D-33 fields keep their shape.
    for field in ("model", "provider", "source", "paused"):
        assert field in decision
