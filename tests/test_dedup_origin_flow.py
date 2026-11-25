"""Acceptance LSBN-D-14 (3.6.2): parts of one source are not duplicates.

Slicing a long migration note produces N self-contained parts sharing the
same `origin_note_id` (`NoteService.save_migration_parts`). Their vectors are close
by construction, so the background dedup merged the parts back and lost content.
The whole flow, without models (HashEmbedder + ScriptedJudge): re-vectorization
of the parts → judge loop with the REAL DeduplicationService → the prefilter drops
candidates of their own origin group → the judge is never asked, no merge jobs,
both parts are alive.
"""

from __future__ import annotations

import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    ScriptedJudge,
    cosine,
)

from app.config import get_settings
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session

NEWLINE = chr(10)  # "title + text" join as in the worker (_embed_input)

PART_ONE = (
    "Часть 1: ежедневный бэкап кластера",
    (
        "Ежедневный бэкап кластера: проверяем снимок и журнал репликации утром, "
        "чиним расхождения."
    ),
)
PART_TWO = (
    "Часть 2: ежедневный бэкап кластера",
    (
        "Ежедневный бэкап кластера: проверяем снимок и журнал репликации вечером, "
        "чиним расхождения."
    ),
)


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def test_parts_of_one_source_never_reach_the_judge(dim8, caplog) -> None:
    """Slicing → vector → judge: not a single question, not a single merge job."""
    embedder = HashEmbedder(8)
    # Premise: the vectors of the parts are close enough that without the rule they would be
    # candidates to each other (otherwise the test is green for the wrong reason).
    first_input = NEWLINE.join(PART_ONE)
    second_input = NEWLINE.join(PART_TWO)
    assert (
        cosine(embedder.embed(first_input), embedder.embed(second_input))
        >= dim8.dedup_candidate_similarity
    )
    notes = NoteService(dim8, FailingEmbedder())
    saved = notes.save_migration_parts(999, "default", [PART_ONE, PART_TWO])
    part_ids = [int(part["id"]) for part in saved["parts"]]
    judge = ScriptedJudge(default=True)  # any question — "DUPLICATE"
    worker = BackgroundWorker(dim8, embedder, FixedSummarizer("С."), judge=judge)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2  # both parts re-vectorized
        assert worker.process_judge_pending() == 2  # no candidates — no questions
    assert judge.judge_calls == []  # the model was never asked
    assert [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_candidates"
    ] == []
    with session(dim8) as conn:
        merge_jobs = conn.execute(
            "SELECT COUNT(*) FROM worker_jobs WHERE kind = 'merge'"
        ).fetchone()[0]
        rows = conn.execute(
            "SELECT id, origin_note_id, vector_status, deleted_at "
            "FROM notes ORDER BY id"
        ).fetchall()
    assert merge_jobs == 0  # no merge jobs created
    assert [row["id"] for row in rows] == part_ids
    assert all(row["origin_note_id"] == 999 for row in rows)  # common source
    assert all(row["vector_status"] == "ok" for row in rows)
    assert all(row["deleted_at"] is None for row in rows)  # both parts alive
