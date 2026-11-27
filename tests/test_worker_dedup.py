"""Background dedup in the worker (Phase 8, Stage 2.1; Phase 11, decision №10).

Since Phase 11 (decision №10) the worker has three slot loops: the embedding loop
vectorises the notes and creates judge jobs (dedup) in the judge slot queue;
the judge loop (process_judge_pending) searches cosine candidates and takes
the verdict (the LLM judge or the cosine fallback), an admitted duplicate creates a
merge job in the summary slot queue; the summary loop (process_merge_pending)
performs the merge (merge by the summarizer, the earlier note is updated, the later one goes to trash).

Here we check: the fact of a candidate search for every re-vectorised
note (RecordingDedup), the "only id < note_id" filter (a pair is processed
once — protection against looping), the dedup being skipped when vectorisation fails and
the coupling with the real DeduplicationService (the Stage 2.1 acceptance criterion: after
re-vectorisation a paraphrase produced a candidate).

Stage 2.2 (the fallback without a judge): the verdict "duplicate" by the cosine DEDUP_SIMILARITY —
the merge prompt by the summarizer (FixedSummarizer/MergeFailingSummarizer), the earlier
duplicate is updated with the merged text (re-vectorisation/re-summarisation
as usual), the later one — soft delete; a merge refusal keeps both notes, the merge
job stays pending (NFR-3).

Stage 3.2 (the judge): the cosine is only a prefilter, the final verdict belongs to
JudgeService (ScriptedJudge): every live candidate is asked about a pair of
texts (text_new = the fresh one, text_candidate = the earlier one), the first
admitted "DUPLICATE" is merged; "NOT A DUPLICATE" to all — both stay alive; a judge refusal (JudgeError) —
the judge job stays pending, a repeat by back-off (NFR-3).
"""

from __future__ import annotations

import json
import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    MergeFailingSummarizer,
    HashEmbedder,
    RecordingDedup,
    ScriptedJudge,
    cosine,
)

from app.config import get_settings
from app.services.dedup import DeduplicationService
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.warnings import WarningsService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    # LSBN-T-37 (3.6.3): this set checks the model path of the summary — the short-text
    # rule is off here; its own set is
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _dedup_records(caplog) -> list:
    """Log records with event=dedup_candidates (the candidate search in the judge loop)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_candidates"
    ]


def test_process_pending_searches_candidates_for_each_note(dim8) -> None:
    """Every re-vectorised note searches candidates with exclude_id = its id."""
    notes = NoteService(dim8, FailingEmbedder())  # save -> pending, no vectors
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    for text in texts:
        notes.save(text)
    dedup = RecordingDedup()  # gives no candidates — we check only the calls
    worker = BackgroundWorker(dim8, HashEmbedder(8), dedup=dedup)
    assert worker.process_pending() == 2  # embedding loop: vectors + judge jobs
    assert worker.process_judge_pending() == 2  # judge loop: the candidate search
    assert [call[0] for call in dedup.calls] == [1, 2]
    for exclude_id, vector, _namespace in dedup.calls:
        expected = HashEmbedder(8).embed(texts[exclude_id - 1])
        assert vector == pytest.approx(expected, abs=1e-6)


def test_process_pending_keeps_only_older_candidates(dim8, caplog) -> None:
    """The "later <-> earlier" pair is processed once: ids >= note_id are cut off.

    The fake returns both "candidate" notes for every call: while processing
    id=1 nothing remains (both are not earlier), for id=2 — only the earlier one (id=1).
    A found candidate is logged (event dedup_candidates) — the observability
    of the prefilter and the merge hookup point (Stage 2.2).
    """
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    dedup = RecordingDedup(candidates=[(1, 0.95), (2, 0.95)])
    worker = BackgroundWorker(dim8, HashEmbedder(8), dedup=dedup)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    records = _dedup_records(caplog)
    assert len(records) == 1
    assert records[0].note_id == 2
    assert records[0].candidates == [(1, 0.95)]


def test_embedding_failure_skips_dedup(dim8) -> None:
    """An encoding refusal — 0 vectors, no judge jobs, we never reach the dedup."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("заметка без векторизатора")
    dedup = RecordingDedup(candidates=[(0, 0.95)])
    worker = BackgroundWorker(dim8, FailingEmbedder(), dedup=dedup)
    assert worker.process_pending() == 0
    assert worker.process_judge_pending() == 0
    assert dedup.calls == []


def test_worker_builds_dedup_by_default(dim8) -> None:
    """Without DI the worker builds the real DeduplicationService itself (the coupling is alive)."""
    worker = BackgroundWorker(dim8, HashEmbedder(8))
    assert isinstance(worker._dedup, DeduplicationService)


def test_vectorized_paraphrase_yields_candidates(dim8, caplog) -> None:
    """The 2.1 acceptance criterion: after re-vectorisation a paraphrase produced a candidate.

    Both notes are pending -> the worker re-vectorises them in a batch -> the later one
    counts the earlier one as a candidate (cos ≈ 0.94 > DEDUP_CANDIDATE_SIMILARITY 0.80; the fact that both
    were kept rather than cut off follows from the cosine dedup in save
    being gone: the background pipeline decides).
    """
    embedder = HashEmbedder(8)
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # the save is instant
    first = notes.save(texts[0])
    second = notes.save(texts[1])
    assert "duplicated" not in first and "duplicated" not in second
    # The premise: the paraphrase is above the candidate threshold.
    pair_cos = cosine(embedder.embed(texts[0]), embedder.embed(texts[1]))
    assert pair_cos >= dim8.dedup_candidate_similarity
    worker = BackgroundWorker(dim8, embedder)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    records = _dedup_records(caplog)
    assert len(records) == 1
    assert records[0].note_id == second["id"]
    assert records[0].candidates == [
        (first["id"], pytest.approx(pair_cos, abs=1e-4))
    ]


# --- merging duplicates (Stage 2.2): the merge prompt, the earlier updated, the later to trash


def test_merge_updates_earlier_and_soft_deletes_later(dim8, caplog) -> None:
    """The 2.2 acceptance criterion: the paraphrase pair (the cosine of the real dedup
    0.94 > DEDUP_SIMILARITY 0.92) is merged: merge(sum(earlier, later))
    goes into the earlier note (pending for re-vectorisation/re-summarisation),
    the later one — to trash; a repeated run does not merge the pair a second time."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # save is instant
    notes.save(texts[0])
    notes.save(texts[1])
    merged_text = "Объединённая встреча: 12 сентября, 14:00, Браво."
    summarizer = FixedSummarizer("Фикс-суммари.", merged=merged_text)
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2  # embedding: vectors + judge jobs
        assert worker.process_judge_pending() == 2  # judge: the verdict -> a merge job
        assert worker.process_merge_pending() == 1  # summary: the merge
    # merge is called exactly once, the argument order: (earlier, later)
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    merged_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merged"
    ]
    assert len(merged_log) == 1
    assert merged_log[0].older_id == 1 and merged_log[0].note_id == 2
    # F-23 item 7: the journal carries the rounds, the model, the number of parts.
    assert merged_log[0].rounds == 1
    assert merged_log[0].model == "fake-model"
    assert merged_log[0].parts == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, summary_status, deleted_at "
            "FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # the two sources + the part
    assert rows[0]["text"] == texts[0]  # the sources are not rewritten
    assert rows[0]["deleted_at"] is not None  # the earlier one — in trash (F-23 item 5)
    assert rows[1]["deleted_at"] is not None  # the later one — too
    part = rows[2]
    assert part["text"] == merged_text  # the text lives in the part
    assert part["vector_status"] == "pending"  # vectorisation of the part is background
    assert part["summary_status"] == "pending"  # summarisation of the part is background
    assert part["deleted_at"] is None
    # the worker catches up the part, there is no second pair (no looping)
    assert worker.process_pending() == 1
    assert worker.process_judge_pending() == 1  # the dedup job of the part: no candidates
    assert worker.process_summary_pending() == 1
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT text, vector_status, summary, summary_status, deleted_at "
            "FROM notes WHERE id = 3"
        ).fetchone()
    assert row["text"] == merged_text
    assert row["vector_status"] == "ok" and row["summary_status"] == "ok"
    assert row["summary"] == "Фикс-суммари." and row["deleted_at"] is None
    assert len(summarizer.merge_calls) == 1  # the merge was not repeated


def test_merge_failure_keeps_both_and_retries(dim8, caplog) -> None:
    """A merge refusal (NFR-3): both notes are alive, the merge job stays pending
    (the queue back-off holds); after the summarizer recovers, a repeat
    completes the merge."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = MergeFailingSummarizer()  # merge refuses while fail is True
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # verdict -> merge job
        assert worker.process_merge_pending() == 0  # the merge refused
    assert len(summarizer.merge_calls) == 1  # there was a merge attempt
    warnings = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merge_failed"
    ]
    assert len(warnings) == 1 and warnings[0].older_id == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["vector_status"] == "ok"  # the earlier one is untouched
    assert rows[1]["vector_status"] == "ok"  # the fresh one too (the merge job is pending)
    assert all(row["deleted_at"] is None for row in rows)  # both alive (NFR-3)
    # we "fix" the summarizer — a repeat from the queue completes the merge
    summarizer.fail = False
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # the two sources + the part
    assert rows[0]["text"] == texts[0]  # the original earlier one is not rewritten
    assert rows[0]["deleted_at"] is not None  # both sources — in trash (F-23)
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == summarizer.merge_result  # the text lives in the part
    assert rows[2]["vector_status"] == "pending"  # and in the catch-up queue
    assert rows[2]["deleted_at"] is None
    assert len(summarizer.merge_calls) == 2  # a refusal + a successful repeat


def test_candidate_below_fallback_threshold_keeps_pair(dim8) -> None:
    """The fallback without a judge (DI None — the test mode): a candidate in the
    [DEDUP_CANDIDATE_SIMILARITY, DEDUP_SIMILARITY) zone is not a verdict: there is no merging,
    both notes stay with the status ok (with a judge this candidate
    is decided by the verdict — the Stage 3.2 tests below)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.85)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert summarizer.merge_calls == []  # 0.80 ≤ 0.85 < 0.92 — not a duplicate
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]  # no requeue: the vectorised status held


def test_merge_verdict_uses_dedup_similarity_env(tmp_path, monkeypatch) -> None:
    """The verdict threshold — DEDUP_SIMILARITY (env): 0.99 pushes the candidate
    0.95 into the judge's waiting zone — no merging."""
    for name, value in {
        "DB_PATH": str(tmp_path / "notes.db"),
        "EMBEDDING_DIM": "8",
        "PENDING_RETRY_SEC": "0",
        # LSBN-T-37: the model path of the summary, the short-text rule is off.
        "SUMMARY_SHORT_TEXT_CHARS": "0",
        "DEDUP_SIMILARITY": "0.99",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    notes = NoteService(settings, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        settings, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert summarizer.merge_calls == []  # 0.92 < 0.95 < 0.99 — the judge zone
    get_settings.cache_clear()


def test_merge_skips_when_candidate_vanishes(dim8) -> None:
    """The candidate went to trash before the merge — the pair is stale, the merging is cancelled
    without data loss (the fresh note stays processed)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    notes.delete(1)  # the earlier one became trash — before the batch vectorisation
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 1  # trash is not vectorised
    assert worker.process_judge_pending() == 1  # the candidate is stale — no merging
    assert summarizer.merge_calls == []  # the merging is cancelled
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT vector_status, deleted_at FROM notes WHERE id = 2"
        ).fetchone()
    assert row["vector_status"] == "ok" and row["deleted_at"] is None


def test_candidates_without_summarizer_stay_unmerged(dim8) -> None:
    """Without a summarizer (the Phase 3 test mode) merging is impossible:
    the merge job stays pending, both notes are alive with the status ok."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), None, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2  # verdict -> merge job
    assert worker.process_merge_pending() == 0  # without a summarizer there is no merging
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]


# --- the dedup judge (Stage 3.2): the LLM verdict on top of the cosine prefilter --------


def test_judge_merges_paraphrase_below_cosine_threshold(dim8, caplog) -> None:
    """The 3.2 acceptance criterion: a paraphrase the 0.92 "duplicate" threshold does not catch
    (a candidate with cosine 0.85 in the [0.80, 0.92) zone) is admitted as a duplicate by the judge —
    merging: merge into the earlier note (re-vectorisation/re-summarisation as usual),
    the later one — trash; the verdict and merge logs carry the cosine of the candidate."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # the save is instant
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([True])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 1
    # The judge is asked with a pair of texts: text_new = the fresh one, text_candidate = the earlier one.
    assert judge.judge_calls == [(texts[1], texts[0])]
    verdict_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge"
    ]
    assert len(verdict_log) == 1
    assert verdict_log[0].candidate_id == 1
    assert verdict_log[0].cosine == pytest.approx(0.85)
    assert verdict_log[0].verdict is True
    # merge was called with (earlier, later), the merge in the log with cosine 0.85.
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    merged_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merged"
    ]
    assert len(merged_log) == 1
    assert merged_log[0].older_id == 1 and merged_log[0].note_id == 2
    assert merged_log[0].cosine == pytest.approx(0.85)
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # the two sources + the part
    assert rows[0]["text"] == texts[0]  # the sources are not rewritten
    assert rows[0]["deleted_at"] is not None  # the earlier one — in trash (F-23 item 5)
    assert rows[1]["deleted_at"] is not None  # the later one — too
    assert rows[2]["text"] == "слитый текст"  # the text lives in the part
    assert rows[2]["vector_status"] == "pending"  # vectorisation of the part is background
    assert rows[2]["deleted_at"] is None


def test_judge_verdict_keeps_distinct_notes(dim8) -> None:
    """The 3.2 acceptance criterion: distinct notes are not merged by the judge — "NOT A DUPLICATE":
    merge is not called, both are alive with 'ok'. The case checks "the final decision is
    the judge, not the cosine": 0.94 >= DEDUP_SIMILARITY — the cosine fallback would have merged,
    the judge held."""
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([False])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert judge.judge_calls == [(texts[1], texts[0])]
    assert summarizer.merge_calls == []  # the verdict "NOT A DUPLICATE" — no merging
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]  # the statuses held — no requeue (the text did not change)


def test_judge_failure_keeps_both_and_retries(dim8, caplog) -> None:
    """A judge refusal (JudgeError, NFR-3): both notes are alive, the judge job
    stays pending (the queue back-off holds); after the judge recovers,
    a repeat from the queue completes the merge."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([True], fail=True)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 1  # the job of id=2 stays pending
    assert len(judge.judge_calls) == 1  # the question was asked before the refusal
    warnings = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge_failed"
    ]
    assert len(warnings) == 1 and warnings[0].candidates == [1]
    assert summarizer.merge_calls == []  # the judge never got to the merge
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["vector_status"] == "ok"  # the earlier one is untouched
    assert rows[1]["vector_status"] == "ok"  # the fresh one too (the job is pending)
    assert all(row["deleted_at"] is None for row in rows)  # both alive (NFR-3)
    # We "fix" the judge — a repeat from the queue brings the dedup to merging.
    judge.fail = False
    assert worker.process_judge_pending() == 1  # a repeat of the pending job
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # the two sources + the part
    assert rows[0]["text"] == texts[0]  # the original earlier one is not rewritten
    assert rows[0]["deleted_at"] is not None  # both sources — in trash (F-23)
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == summarizer.merge_result  # the text lives in the part
    assert rows[2]["vector_status"] == "pending"  # and in the catch-up queue
    assert rows[2]["deleted_at"] is None
    assert len(judge.judge_calls) == 2  # a refusal + a verdict on the repeat


def test_judge_picks_second_candidate_after_first_rejects(dim8) -> None:
    """Candidates are polled by descending cosine; "NOT A DUPLICATE" to the first one does not
    stop the polling — the first admitted one is merged (here — the second)."""
    texts = [
        "ранняя заметка про бэкапы",
        "близкая заметка про бэкапы",
        "свежая заметка про бэкапы снова",
    ]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    # The calls go in processing order: id=2 (against 1), then id=3
    # (against 1, then against 2) — the queue matches them exactly.
    judge = ScriptedJudge([False, False, True])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.87), (2, 0.81)]),
        judge=judge,
    )
    assert worker.process_pending() == 3
    assert worker.process_judge_pending() == 3
    assert worker.process_merge_pending() == 1
    assert judge.judge_calls == [
        (texts[1], texts[0]),  # id=2 against id=1: "NOT A DUPLICATE"
        (texts[2], texts[0]),  # id=3 against id=1: "NOT A DUPLICATE"
        (texts[2], texts[1]),  # id=3 against id=2: "DUPLICATE"
    ]
    # The merge with the first admitted one (id=2): merge(earlier, later).
    assert summarizer.merge_calls == [(texts[1], texts[2])]
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["text"] == texts[0] and rows[0]["deleted_at"] is None
    assert rows[1]["deleted_at"] is not None  # the earlier one of the pair (id=2) — in trash
    assert rows[2]["deleted_at"] is not None  # the fresh one of the pair (id=3) — too
    assert rows[3]["text"] == "слитый текст"  # the text lives in the part (id=4)
    assert rows[3]["vector_status"] == "pending"  # vectorisation of the part is background
    assert rows[3]["deleted_at"] is None


def test_dedup_judge_failed_event_carries_job_judge(dim8, caplog) -> None:
    """Judge job events carry the mandatory job field (FR-1.4)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка judge-джобы")
    notes.save("вторая заметка judge-джобы")
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        FixedSummarizer("С."),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=ScriptedJudge([True], fail=True),
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 1  # the judge refused — pending
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge_failed"
    ]
    assert [record.job for record in events] == ["judge"]


def test_merge_incomplete_defers_pair_with_warning(dim8, caplog) -> None:
    """F-23 item 6: the merge did not reach full coverage in 2 rounds
    (MergeIncompleteError) — the pair is DEFERRED: the merge job is dropped
    (no looping), BOTH notes are alive, the dedup_merge_deferred event
    in the job journal and an open merge_deferred record in warnings."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = MergeFailingSummarizer(merged="частичный текст без полноты")
    summarizer.fail = False
    summarizer.incomplete = True
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # verdict -> merge job
        assert worker.process_merge_pending() == 1  # deferred and dropped
    assert len(summarizer.merge_calls) == 1  # exactly one attempt (2 rounds inside)
    deferred = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merge_deferred"
    ]
    assert len(deferred) == 1 and deferred[0].older_id == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
        warning = conn.execute(
            "SELECT kind, subject_type, subject_id, status, payload "
            "FROM warnings WHERE status = 'open'"
        ).fetchone()
    assert len(rows) == 2  # there are no parts — the merge was not written
    assert all(row["deleted_at"] is None for row in rows)  # both alive (item 6)
    assert warning is not None
    assert warning["kind"] == "merge_deferred"
    assert warning["subject_type"] == "note" and warning["subject_id"] == 1
    assert '"newer_id": 2' in warning["payload"]
    # A repeated run finds no work: the pair is deferred, no looping.
    assert worker.process_merge_pending() == 0


def _timeout_merge_summarizer():
    """A fake: merge falls into the cycle quarantine (a timeout — one round, FR-40.14)."""
    from app.services.slot_outcome import SlotOutcome
    from app.services.summary import SummaryError

    class _TimeoutMerge:
        last_attempt_ok: bool | None = None

        def __init__(self) -> None:
            self.merge_calls: list = []

        def merge(self, text_a, text_b, *, title=None, note_id=None, older_id=None):
            self.merge_calls.append((text_a, text_b))
            raise SummaryError(
                "merge: жёсткий таймаут слота",
                outcome=SlotOutcome.TIMEOUT,
                rounds=1,
                stop_reason="timeout",
            )

        def summarize(self, text):
            raise AssertionError("не используется")

        def title(self, text):
            raise AssertionError("не используется")

        def close(self):
            return None

    return _TimeoutMerge()


def test_merge_cycle_quarantine_defers_pair(dim8, caplog) -> None:
    """I-1 (FR-40.14): the merge cycle quarantine (a timeout — one call) is a
    `deferred` carrier (OQ-4): the pair is DEFERRED with the numbers, and does not go
    to dedup_merge_failed (a repeat)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка таймаута")
    notes.save("вторая заметка таймаута")
    summarizer = _timeout_merge_summarizer()
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    _merge_job(worker, dim8, 2, 1)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_merge_pending() == 1  # deferred and dropped

    deferred = [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "dedup_merge_deferred"
    ]
    assert len(deferred) == 1 and deferred[0].older_id == 1
    assert len(summarizer.merge_calls) == 1  # one round — there is no storm of repeats
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT deleted_at FROM notes ORDER BY id"
        ).fetchall()
        warning = conn.execute(
            "SELECT payload FROM warnings WHERE status = 'open' "
            "AND kind = 'merge_deferred'"
        ).fetchone()
    assert len(rows) == 2 and all(r["deleted_at"] is None for r in rows)
    payload = json.loads(warning["payload"])
    assert payload["stop_reason"] == "timeout"
    # A repeated run finds no work: the pair is deferred, no looping.
    assert worker.process_merge_pending() == 0


def test_merge_deferred_warning_carries_loop_numbers(dim8) -> None:
    """M-1 (review): the deferral payload carries the loop numbers — rounds,
    stop_reason, violation_kind, need, got; removing any field fails."""
    from app.services.summary import MergeIncompleteError
    from app.services.validators import Violation

    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка чисел")
    notes.save("вторая заметка чисел")

    class _IncompleteMerge:
        last_attempt_ok: bool | None = None

        def merge(self, text_a, text_b, *, title=None, note_id=None, older_id=None):
            raise MergeIncompleteError(
                "merge incomplete after 2 round(s) (rounds_exhausted)",
                rounds=2,
                stop_reason="rounds_exhausted",
                violation=Violation("low_coverage", need=1.0, got=0.62),
            )

        def summarize(self, text):
            raise AssertionError("не используется")

        def title(self, text):
            raise AssertionError("не используется")

        def close(self):
            return None

    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        _IncompleteMerge(),
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    _merge_job(worker, dim8, 2, 1)
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        warning = conn.execute(
            "SELECT payload FROM warnings WHERE status = 'open' "
            "AND kind = 'merge_deferred'"
        ).fetchone()
    payload = json.loads(warning["payload"])
    assert payload["rounds"] == 2
    assert payload["stop_reason"] == "rounds_exhausted"
    assert payload["violation_kind"] == "low_coverage"
    assert payload["need"] == 1.0
    assert payload["got"] == 0.62


# --- a pair of one source: the merge-path barrier (LSBN-D-14, 3.6.2) ----------


def _origin_parts(notes: NoteService, count: int) -> list[int]:
    """Parts of one split: every origin_note_id is the source id (999)."""
    saved = notes.save_migration_parts(
        999,
        "default",
        [
            (f"часть {index}", f"текст части {index} про бэкапы кластера")
            for index in range(count)
        ],
    )
    return [int(part["id"]) for part in saved["parts"]]


def _merge_job(
    worker: BackgroundWorker, settings, note_id: int, older_id: int
) -> int:
    """The merge job in the summary queue — as the judge loop enqueues it."""
    worker._create_job(
        "summary", "merge", note_id, payload=json.dumps({"older_id": older_id})
    )
    with session(settings) as conn:
        row = conn.execute(
            # LSBN-S-21: the merge job row carries the operation name (`merge`).
            "SELECT id FROM worker_jobs WHERE slot IN ('summary', 'merge') "
            "AND kind = 'merge' "
            "AND note_id = ? ORDER BY id DESC",
            (note_id,),
        ).fetchone()
    assert row is not None
    return int(row["id"])


def _freeze_job(settings, job_id: int, attempts: int = 5) -> None:
    """Freeze a job: attention_at IS NOT NULL (the attempt counter is exhausted)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attempts = ?, "
            "attention_at = '2026-01-01T00:00:00Z' WHERE id = ?",
            (attempts, job_id),
        )


def _job_state(settings, job_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT status, attention_at, attempts FROM worker_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _skipped_records(caplog) -> list:
    """Log records event=dedup_skipped (the observability of the merge barriers)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_skipped"
    ]


def test_merge_job_of_one_source_is_skipped(dim8, caplog) -> None:
    """The merge path barrier (3.6.2): a pair of one source is not merged.

    Both notes are parts of one splitting (a common non-NULL origin_note_id): the job
    is dropped without a model call (`merge_calls == []`), the task is `done`, in the journal
    `dedup_skipped` with reason="same origin"; both parts are alive.
    """
    notes = NoteService(dim8, FailingEmbedder())
    older_id, note_id = _origin_parts(notes, 2)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, note_id, older_id)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == []  # the model is not called
    assert _job_state(dim8, job_id)["status"] == "done"
    events = _skipped_records(caplog)
    assert len(events) == 1
    assert events[0].reason == "same origin"
    # LSBN-S-21: the merge operation job — `merge` (there is one slot mode).
    assert events[0].job == "merge"
    assert events[0].older_id == older_id and events[0].note_id == note_id
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [row["id"] for row in rows] == [older_id, note_id]  # no part was born
    assert all(row["deleted_at"] is None for row in rows)  # both parts are alive


def test_merge_job_without_origin_merges_as_before(dim8, caplog) -> None:
    """Backward compatibility: origin_note_id IS NULL — the former behaviour."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, 2, 1)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    assert _skipped_records(caplog) == []  # the barrier does not trigger
    assert _job_state(dim8, job_id)["status"] == "done"
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, origin_note_id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # the two sources + the merge part
    assert rows[0]["origin_note_id"] is None  # ordinary notes without a group
    assert rows[1]["origin_note_id"] is None
    assert rows[0]["deleted_at"] is not None
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == "слитый текст"
    assert rows[2]["deleted_at"] is None


@pytest.mark.parametrize("part_first", [True, False])
def test_merge_job_mixed_origins_not_blocked(dim8, part_first: bool) -> None:
    """The rule about EQUAL groups: one NULL, the other non-NULL — we do not block."""
    notes = NoteService(dim8, FailingEmbedder())
    texts: dict[int, str] = {}
    if part_first:
        part_id = _origin_parts(notes, 1)[0]
        texts[part_id] = "текст части 0 про бэкапы кластера"
        ordinary_id = int(notes.save("обычная заметка про бэкапы")["id"])
        texts[ordinary_id] = "обычная заметка про бэкапы"
    else:
        ordinary_id = int(notes.save("обычная заметка про бэкапы")["id"])
        texts[ordinary_id] = "обычная заметка про бэкапы"
        part_id = _origin_parts(notes, 1)[0]
        texts[part_id] = "текст части 0 про бэкапы кластера"
    older_id, note_id = sorted((part_id, ordinary_id))
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    _merge_job(worker, dim8, note_id, older_id)
    assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == [(texts[older_id], texts[note_id])]


def test_frozen_merge_job_of_one_source_is_closed(dim8, caplog) -> None:
    """A frozen pair of one source is closed on the re-check.

    `_review_attention_jobs` (without models) drops the merge job with a common
    non-NULL origin: status='done', attention_at cleared — the attention counter
    of the summary slot (`/health.queues`) does not count it forever, the pair is not
    "released" and does not freeze again; both parts are alive.
    """
    notes = NoteService(dim8, FailingEmbedder())
    older_id, note_id = _origin_parts(notes, 2)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, note_id, older_id)
    _freeze_job(dim8, job_id)
    assert worker.attention_count() == 1
    # LSBN-S-21: the attention of the merge operation — at the operation (`merge`).
    assert worker.slots_health()["merge"]["attention"] == 1
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 0  # closed by the re-check
    state = _job_state(dim8, job_id)
    assert state["status"] == "done"
    assert state["attention_at"] is None  # /health and GET /jobs/attention are clean
    assert worker.attention_count() == 0
    assert worker.slots_health()["merge"]["attention"] == 0
    assert summarizer.merge_calls == []  # the model is not called
    events = _skipped_records(caplog)
    assert len(events) == 1 and events[0].reason == "same origin"
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [row["id"] for row in rows] == [older_id, note_id]
    assert all(row["deleted_at"] is None for row in rows)
