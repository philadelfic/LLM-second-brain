"""A note with a timer (TTL) is never merged (no46-03, release 3.2.0).

Rule O. (2026-10-10): a note with `expires_at IS NOT NULL`

1. does not take part in the dedup neither as a new one nor as a candidate — the judge is not
   called for it, `merge_pair` does not pass for it;
2. on a physical deletion its links do not remain (see test_expiration_cleanup).

Four points are checked here:

* `DeduplicationService.find_candidates`/`find_by_text` exclude the TTL note
  on the SQL side (both the KNN branch and the text fallback);
* a fresh note with a TTL does not start the candidate check: an early exit
  of `process_judge_pending` before the judge, the `dedup_skipped` event with the reason
  `reason="note has a lifetime"`, the models are not called;
* the second barrier `process_merge_pending`: if any note of the pair has a TTL —
  there is no merge (both notes are intact, the summarizer is not called);
* a regression: a pair without a TTL merges as before.

Links (`links`) are allowed for a TTL note — that is a separate test about the cleanup on
physical deletion (tests/test_expiration_cleanup.py).
"""

from __future__ import annotations

import json
import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    RecordingDedup,
    ScriptedJudge,
)

from app.config import get_settings
from app.services.dedup import DeduplicationService
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage import vectors
from app.storage.db import init_db, session, transaction

E1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _set_vector(settings, note_id: int, vector: list[float]) -> None:
    """Write the ready full vector of the note (a unit of the dedup layer)."""
    with session(settings) as conn, transaction(conn):
        vectors.upsert(conn, note_id, vector)


def test_ttl_note_is_not_a_candidate(dim8) -> None:
    """A TTL note is not a candidate: neither the KNN branch nor the text fallback sees it."""
    notes = NoteService(dim8, HashEmbedder(8), DeduplicationService(dim8))
    ttl_text = "заметка с таймером и своим уникальным текстом"
    ttl_id = notes.save(ttl_text, expires_at="1d")["id"]
    _set_vector(dim8, ttl_id, E1)
    dedup = DeduplicationService(dim8)
    assert dedup.find_candidates(E1) == []       # the SQL side: TTL is not a candidate
    assert dedup.find_by_text(ttl_text) is None  # and not in the verbatim fallback
    # A note without a timer has not stopped being a candidate (regression).
    plain_text = "обычная заметка без таймера"
    plain_id = notes.save(plain_text)["id"]
    _set_vector(dim8, plain_id, E1)
    assert [note_id for note_id, _ in dedup.find_candidates(E1)] == [plain_id]
    found = dedup.find_by_text(plain_text)
    assert found is not None and found["id"] == plain_id


def test_ttl_note_skips_judge(dim8, caplog) -> None:
    """A fresh note with a TTL: an early exit before the judge, the dedup_skipped event.

    The judge (ScriptedJudge) deliberately gives the duplicate verdict — without
    the early exit it would have been called and would have created merge work.
    We check that the models were not poked and that no candidates were looked
    for the TTL note.
    """
    notes = NoteService(dim8, FailingEmbedder())  # save → pending, without vectors
    notes.save("ранняя заметка без таймера")
    ttl = notes.save("поздняя заметка с таймером", expires_at="1d")
    judge = ScriptedJudge([True])
    dedup = RecordingDedup(candidates=[(1, 0.95)])
    worker = BackgroundWorker(dim8, HashEmbedder(8), dedup=dedup, judge=judge)
    assert worker.process_pending() == 2          # vectorization → judge jobs
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_judge_pending() == 2  # both jobs are processed
    assert judge.judge_calls == []                # the judge was never asked
    # Candidates were looked for only for the note without a timer: the TTL one has an early exit.
    assert [call[0] for call in dedup.calls] == [1]
    with session(dim8) as conn:
        merge_jobs = conn.execute(
            "SELECT COUNT(*) FROM worker_jobs "
            "WHERE slot = 'summary' AND kind = 'merge'"
        ).fetchone()[0]
    assert merge_jobs == 0                        # the merge did not start
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_skipped"
    ]
    assert [(event.note_id, event.reason) for event in events] == [
        (ttl["id"], "note has a lifetime")
    ]


@pytest.mark.parametrize("ttl_on", ["older", "newer"])
def test_merge_refused_for_ttl_note(dim8, caplog, ttl_on) -> None:
    """The second barrier: if any note of the pair has a TTL → merge_pair is not performed.

    The merge job is set directly (as the judge loop would do it): we check
    the barrier of the merge path itself, not the early exit of the judge loop.
    """
    notes = NoteService(dim8, FailingEmbedder())
    older = notes.save("ранняя заметка пары")
    newer = notes.save("поздняя заметка пары")
    target = older["id"] if ttl_on == "older" else newer["id"]
    with session(dim8) as conn, transaction(conn):
        # A TTL sentinel on one side of the pair (absolute ISO-8601 UTC).
        conn.execute(
            "UPDATE notes SET expires_at = '2999-01-01T00:00:00Z' WHERE id = ?",
            (target,),
        )
    summarizer = FixedSummarizer(merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    worker._create_job(
        "summary",
        "merge",
        newer["id"],
        payload=json.dumps({"older_id": older["id"], "cosine": 0.95}),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 1  # the job is taken
    assert summarizer.merge_calls == []             # the summarizer was not called
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["text"] == "ранняя заметка пары"   # the early one is unchanged
    assert rows[1]["text"] == "поздняя заметка пары"  # the late one is not deleted
    assert rows[0]["deleted_at"] is None and rows[1]["deleted_at"] is None
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_skipped"
    ]
    assert len(events) == 1
    assert events[0].reason == "note has a lifetime"
    assert (events[0].older_id, events[0].note_id) == (older["id"], newer["id"])


def test_plain_notes_still_merge(dim8) -> None:
    """A regression: a pair without a timer merges as before (the barrier does not fire)."""
    notes = NoteService(dim8, FailingEmbedder())
    older = notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    summarizer = FixedSummarizer(merged="слитый текст")
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(older["id"], 0.95)]),
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # two sources + a part (F-23)
    assert rows[0]["text"] == "ранняя заметка про бэкапы"  # the sources are intact
    assert rows[0]["deleted_at"] is not None       # the early one — in the trash (p. 5)
    assert rows[1]["deleted_at"] is not None       # the late one — too
    assert rows[2]["text"] == "слитый текст"       # the text lives in the part
    assert rows[2]["deleted_at"] is None
