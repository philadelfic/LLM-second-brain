"""LSBN-F-28 P-2/P-3/P-4: the conflict flow in the dedup consumer.

On the worker with SUBSTITUTED judges (no models, no network): a conflict
verdict (`link kind='conflict'`) creates NO `summary/merge` job, touches NO
text, keeps both notes alive and stores exactly one `conflict` links row
(FR-28.5); the conflict has priority over the duplicate answer
(FR-28.5, "duplicate by subject + contradicts"); the journal carries ONE
`dedup_conflict` record per pair with the FR-28.7 fields - and NO
`dedup_action` duplicate (OQ-6); the human gets ONE open `note_conflict`
warning per pair, idempotent on a re-run, and a warning failure never
breaks the loop (FR-28.8); in the BINARY mode the conflict branch is
unreachable - the 3.9 behavior is bit-in-bit (FR-28.4, FR-28.11); without
a judge the cosine fallback merges as before and never invents a conflict;
with the slot down the pair just waits pending (FR-28.11, UC-3); parts of
one split never reach the judge at all (FR-28.12).
"""

from __future__ import annotations

import json
import logging

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, fake_meta

from app.config import get_settings
from app.services.dedup import DeduplicationService
from app.services.dedup_actions import MERGE, QUESTION_NAMES, derive, labels_of
from app.services.judge import JudgeError, JudgeResult
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.worker import BackgroundWorker
from app.services.warnings import WarningsService
from app.storage.db import init_db, session, transaction

# A "slot on .113" / "slot on .109" pair: one subject, contradicting facts.
TEXT_OLDER = "слот на .113 занят до вечера, релиз собрать не успеем"
TEXT_NEWER = "слот на .109 занят до вечера, релиз собрать не успеем"

# P(true) sets of the four judge answers (the multilabel mode).
PROBS_CONFLICT = {
    "same_entity": 0.9,
    "facts_match": 0.9,
    "contradicts": 0.9,
    "complements": 0.1,
}


class ScriptedMultilabelJudge:
    """A multilabel judge fake: scripted P(true) sets; the action is derived
    by the REAL code rules (the same chain JudgeService runs)."""

    def __init__(self, default: dict[str, float] | None = None) -> None:
        self.default = default
        self.judge_calls: list[tuple[str, str]] = []
        self.last_attempt_ok: bool | None = None

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.judge_calls.append((text_new, text_candidate))
        probs = self.default
        if probs is None:
            raise AssertionError("the scripted judge answers are not set")
        self.last_attempt_ok = True
        labels = labels_of(
            {
                name: type("A", (), {"label": "true" if p >= 0.5 else "false"})()
                for name, p in probs.items()
            }
        )
        action = derive(labels, probs)
        from app.services.dedup_actions import rank

        return JudgeResult(
            verdict=(action.kind == MERGE),
            meta=fake_meta("judge", "judge"),
            action=action.kind,
            link_kind=action.link_kind,
            answers={
                name: {
                    "label": "true" if labels[name] else "false",
                    "probability": probs[name],
                }
                for name in QUESTION_NAMES
            },
            uncertain=action.uncertain,
            rank=rank(action, probs),
        )

    def close(self) -> None:
        return None


class StaticJudge:
    """A judge fake returning ONE prepared JudgeResult verbatim - the binary
    seam and the probability-less multilabel seam tests."""

    def __init__(self, result: JudgeResult) -> None:
        self.result = result
        self.judge_calls: list[tuple[str, str]] = []

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.judge_calls.append((text_new, text_candidate))
        return self.result

    def close(self) -> None:
        return None


class UnavailableJudge:
    """A judge fake whose slot is down: JudgeError(unavailable), FR-28.11."""

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        raise JudgeError("judge slot is down", outcome=SlotOutcome.UNAVAILABLE)

    def close(self) -> None:
        return None


class RecordingDedupLocal:
    """The candidates fake of test_worker_dedup, local (no cross-test import)."""

    def __init__(self, candidates: list[tuple[int, float]] | None = None) -> None:
        self.candidates = list(candidates or [])
        self.calls: list[tuple[int | None, list[float], str | None]] = []

    def find_candidates(self, vector, exclude_id=None, namespace=None):
        self.calls.append((exclude_id, list(vector), namespace))
        return list(self.candidates)

    def close(self) -> None:
        return None


@pytest.fixture
def dim8_multilabel(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The conflict flow env: the multilabel action mode (the flip is OFF in
    production until F-31 ships - the tests run the branch through the mode)."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def dim8_binary(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """The binary mode: the default (OFF) - the conflict branch must be dead."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _texts(settings) -> dict[int, str]:
    with session(settings) as conn:
        rows = conn.execute("SELECT id, text FROM notes ORDER BY id").fetchall()
    return {row["id"]: row["text"] for row in rows}


def _alive(settings) -> set[int]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id FROM notes WHERE deleted_at IS NULL"
        ).fetchall()
    return {row["id"] for row in rows}


def _links_rows(settings) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT note_a, note_b, kind, score FROM links ORDER BY note_a, note_b"
        ).fetchall()


def _summary_jobs(settings) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT kind FROM worker_jobs WHERE slot IN ('summary', 'merge')"
        ).fetchall()


def _judge_job_status(settings) -> list:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT status FROM worker_jobs WHERE slot = 'judge' ORDER BY id"
        ).fetchall()
    return [row["status"] for row in rows]


def _conflict_worker(settings, judge) -> BackgroundWorker:
    """The standard pair worker: notes 1-2, the candidate (1, 0.85), no merge."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save(TEXT_OLDER)
    notes.save(TEXT_NEWER)
    return BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
        warnings=WarningsService(settings),
    )


def test_conflict_keeps_two_live_notes_no_merge(dim8_multilabel, caplog) -> None:
    """FR-28.5, the closure criterion: "slot .113" vs "slot .109" - no merge
    job, the texts byte-equal, both notes alive, one conflict links row."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # both jobs close; the pair is judged once (the later side)
        assert worker.process_merge_pending() == 0
    after = _texts(dim8_multilabel)
    assert after[1] == TEXT_OLDER and after[2] == TEXT_NEWER
    assert _alive(dim8_multilabel) == {1, 2}
    links = _links_rows(dim8_multilabel)
    assert len(links) == 1
    assert (links[0]["note_a"], links[0]["note_b"]) == (1, 2)
    assert links[0]["kind"] == "conflict"
    assert _summary_jobs(dim8_multilabel) == []


def test_conflict_priority_over_duplicate_answer(dim8_multilabel) -> None:
    """FR-28.5: "duplicate by subject + contradicts" (T,T,T,F) is a conflict,
    never a merge - the owner decision of 20.10.2026."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert _summary_jobs(dim8_multilabel) == []
    links = _links_rows(dim8_multilabel)
    assert len(links) == 1 and links[0]["kind"] == "conflict"


def test_conflict_journal_one_record_full_fields(dim8_multilabel, caplog) -> None:
    """FR-28.7 + OQ-6: ONE `dedup_conflict` per pair with every field; no
    `dedup_action` duplicate; the texts are absent from the record."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    conflicts = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_conflict"
    ]
    assert len(conflicts) == 1
    record = conflicts[0]
    assert record.note_id == 2
    assert record.candidate_id == 1
    assert record.cosine == pytest.approx(0.85)
    assert getattr(record, "class") == "conflict"  # `class` is a keyword
    assert record.probability == pytest.approx(0.9)  # P(contradicts)
    assert record.rank == pytest.approx(0.9 * 0.9)  # p_a * p_c (FR-31.7)
    assert record.initiator == "background"
    assert record.source == "decision"
    # The whole verdict travels with the record (the review fix): the four
    # answers with their probabilities.
    assert set(record.answers) == set(QUESTION_NAMES)
    assert record.answers["contradicts"]["probability"] == pytest.approx(0.9)
    assert record.answers["same_entity"]["label"] == "true"
    # OQ-6: no `dedup_action` duplicate on the conflict pair.
    actions = [
        rec
        for rec in caplog.records
        if getattr(rec, "event", None) == "dedup_action"
    ]
    assert actions == []
    # No note texts in the journal record (FR-28.7's rule).
    assert TEXT_OLDER not in record.getMessage()
    assert TEXT_NEWER not in record.getMessage()


def test_unapplied_conflict_leaves_deferred_with_class(
    dim8_multilabel, monkeypatch, caplog
) -> None:
    """The review fix: an UNAPPLIED conflict (the day quota spent) is not
    silent - `dedup_deferred` names the action and the link kind; no links
    row, no warning, no `dedup_conflict` (nothing was applied). The quota
    counter is process-wide - the test exhausts it explicitly and resets it
    back."""
    monkeypatch.setenv("DEDUP_ACTION_DAILY_LIMIT", "1")
    get_settings.cache_clear()
    settings = get_settings()
    from app.services import dedup_stats

    dedup_stats.reset()
    try:
        assert dedup_stats.try_consume(1) is True  # the day's single action
        notes = NoteService(settings, FailingEmbedder())
        notes.save(TEXT_OLDER)
        notes.save(TEXT_NEWER)
        worker = BackgroundWorker(
            settings,
            HashEmbedder(8),
            FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
            RecordingDedupLocal(candidates=[(1, 0.85)]),
            judge=ScriptedMultilabelJudge(default=PROBS_CONFLICT),
            warnings=WarningsService(settings),
        )
        with caplog.at_level(logging.INFO, logger="app"):
            assert worker.process_pending() == 2
            assert worker.process_judge_pending() == 2
    finally:
        dedup_stats.reset()
    deferred = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_deferred"
    ]
    assert len(deferred) == 1
    assert deferred[0].action == "link"
    assert deferred[0].link_kind == "conflict"
    assert _links_rows(settings) == []
    assert _summary_jobs(settings) == []
    with session(settings) as conn:
        open_warnings = conn.execute(
            "SELECT COUNT(*) AS n FROM warnings WHERE kind = 'note_conflict'"
        ).fetchone()["n"]
    assert open_warnings == 0


def test_conflict_journal_seam_probability_none(dim8_multilabel, caplog) -> None:
    """FR-28.7's null case: a verdict-style result in the multilabel mode
    (no four answers) - the conflict event carries probability=None and the
    default rank; the row is still written."""
    result = JudgeResult(
        verdict=False,
        meta=fake_meta("judge", "judge"),
        action="link",
        link_kind="conflict",
    )
    worker = _conflict_worker(dim8_multilabel, StaticJudge(result))
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    conflicts = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_conflict"
    ]
    assert len(conflicts) == 1
    assert conflicts[0].probability is None
    assert conflicts[0].rank == 0.0
    assert conflicts[0].source == "decision"  # fallback defaults to False
    assert len(_links_rows(dim8_multilabel)) == 1


def test_warning_note_conflict_one_per_pair_idempotent(dim8_multilabel) -> None:
    """FR-28.8: one open `note_conflict` warning, subject = the smaller id;
    a re-judged pair updates the row (same id) instead of adding one."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    with session(dim8_multilabel) as conn:
        rows = conn.execute(
            "SELECT id, subject_type, subject_id, status, resolved_at, payload "
            "FROM warnings WHERE kind = 'note_conflict'"
        ).fetchall()
    assert len(rows) == 1
    assert rows[0]["subject_type"] == "note"
    assert rows[0]["subject_id"] == 1  # min(note_id, candidate_id)
    assert rows[0]["status"] == "open" and rows[0]["resolved_at"] is None
    payload = json.loads(rows[0]["payload"])
    assert payload["other_id"] == 2
    assert payload["class"] == "conflict"
    assert payload["cosine"] == pytest.approx(0.85)
    assert payload["probability"] == pytest.approx(0.9)
    # The re-run: the pair is re-judged (a fresh pass) - the same warning
    # row, and updated_at moves STRICTLY forward (the row is aged first:
    # a >= comparison could never fail at the second resolution).
    first_id = rows[0]["id"]
    with session(dim8_multilabel) as conn, transaction(conn):
        conn.execute(
            "UPDATE warnings SET updated_at = '2000-01-01T00:00:00Z' "
            "WHERE id = ?",
            (first_id,),
        )
        conn.execute("UPDATE worker_jobs SET status = 'pending' WHERE slot = 'judge'")
    assert worker.process_judge_pending() == 2
    with session(dim8_multilabel) as conn:
        rows = conn.execute(
            "SELECT id, updated_at FROM warnings WHERE kind = 'note_conflict'"
        ).fetchall()
    assert len(rows) == 1 and rows[0]["id"] == first_id
    assert rows[0]["updated_at"] > "2000-01-01T00:00:00Z"
    assert len(_links_rows(dim8_multilabel)) == 1  # still one links row


def test_warning_survives_note_edit_lifted_on_merge(dim8_multilabel) -> None:
    """The review fix (UC-5/OQ-1): an edit of EITHER side (title, comment,
    even the text) does not resolve the conflict - the warning stays open;
    the MERGE of the pair lifts it (the full #12 resolution)."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    # The production wiring (app/main.py): the edit invalidation resolver.
    warnings = WarningsService(dim8_multilabel)
    notes = NoteService(dim8_multilabel, FailingEmbedder())
    notes.set_warnings_resolver(warnings.resolve_for_subject)

    def open_conflict() -> list:
        with session(dim8_multilabel) as conn:
            return conn.execute(
                "SELECT id, resolved_at FROM warnings "
                "WHERE kind = 'note_conflict' AND status = 'open'"
            ).fetchall()

    notes.update(1, title="новый заголовок первой")
    rows = open_conflict()
    assert len(rows) == 1 and rows[0]["resolved_at"] is None
    notes.update(2, comment="пометка ко второй")
    rows = open_conflict()
    assert len(rows) == 1 and rows[0]["resolved_at"] is None
    # The merge of the pair - the warning goes with it.
    notes.merge_pair(older_id=1, merged_text="слитый текст", newer_id=2)
    with session(dim8_multilabel) as conn:
        rows = conn.execute(
            "SELECT id, resolved_at FROM warnings WHERE kind = 'note_conflict'"
        ).fetchall()
    assert len(rows) == 1 and rows[0]["resolved_at"] is not None


def test_warning_failure_does_not_break_loop(dim8_multilabel, caplog) -> None:
    """FR-28.8: a warnings failure - the loop finishes, the pair is processed,
    `warning_open_failed` is journaled (the merge_deferred precedent)."""
    worker = _conflict_worker(
        dim8_multilabel, ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    )

    class BrokenWarnings:
        def open(self, *args, **kwargs):
            raise RuntimeError("warnings storage is down")

    worker._warnings = BrokenWarnings()
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # the jobs close as done despite the warning failure
    assert len(_links_rows(dim8_multilabel)) == 1  # the pair WAS processed
    assert _summary_jobs(dim8_multilabel) == []
    failures = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "warning_open_failed"
    ]
    assert len(failures) == 1
    assert failures[0].kind == "note_conflict"
    # The merge_deferred field semantics: older_id - the earlier side.
    assert failures[0].older_id == 1 and failures[0].note_id == 2


def test_binary_mode_conflict_branch_unreachable(dim8_binary) -> None:
    """FR-28.4/FR-28.11: in the binary mode the action fields are IGNORED -
    verdict=True is the former merge bit-in-bit, verdict=False is nothing;
    a link/conflict action on the result never leaks into the data."""
    notes = NoteService(dim8_binary, FailingEmbedder())
    notes.save(TEXT_OLDER)
    notes.save(TEXT_NEWER)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    # A "poison" result: action=link/conflict on a FALSE verdict - binary
    # reads only the verdict: no merge, no link.
    poison = JudgeResult(
        verdict=False,
        meta=fake_meta("judge", "judge"),
        action="link",
        link_kind="conflict",
        rank=0.9,
    )
    worker = BackgroundWorker(
        dim8_binary,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=StaticJudge(poison),
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert _links_rows(dim8_binary) == []
    assert _summary_jobs(dim8_binary) == []
    assert summarizer.merge_calls == []
    # The TRUE verdict is the former merge path bit-in-bit (a fresh pair of
    # texts: the literal dedup at save would swallow the same texts).
    notes.save("деплой на .10 прошёл без ошибок, отчёт приложен")
    notes.save("деплой на .12 откатили, отчёт приложен")
    worker2 = BackgroundWorker(
        dim8_binary,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(3, 0.85)]),
        judge=StaticJudge(
            JudgeResult(verdict=True, meta=fake_meta("judge", "judge"))
        ),
    )
    assert worker2.process_pending() == 2
    assert worker2.process_judge_pending() == 2
    assert len(_summary_jobs(dim8_binary)) == 1
    assert _links_rows(dim8_binary) == []  # no conflict row on the merge path


def test_no_judge_fallback_merges_without_conflict(dim8_binary) -> None:
    """FR-28.11: the no-judge cosine fallback merges as before - and never
    invents a conflict row."""
    notes = NoteService(dim8_binary, FailingEmbedder())
    notes.save(TEXT_OLDER)
    notes.save(TEXT_NEWER)
    worker = BackgroundWorker(  # no judge wired - the Stage-2.2 fallback
        dim8_binary,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        RecordingDedupLocal(candidates=[(1, 0.95)]),
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert _links_rows(dim8_binary) == []
    assert len(_summary_jobs(dim8_binary)) == 1


def test_judge_unavailable_no_fallback_pair_waits(
    dim8_binary, monkeypatch
) -> None:
    """FR-28.11/UC-3: DECISION_FALLBACK=false + the slot down - the pair waits
    pending; no links rows, no merge jobs, no conflict (UC-3)."""
    monkeypatch.setenv("DECISION_FALLBACK", "false")
    get_settings.cache_clear()
    settings = get_settings()
    notes = NoteService(settings, FailingEmbedder())
    notes.save(TEXT_OLDER)
    notes.save(TEXT_NEWER)
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=UnavailableJudge(),
    )
    assert worker.process_pending() == 2
    # Note 1 has no candidates - its job closes; the PAIR's job waits pending
    # (the batch released on the unavailable outcome, UC-3).
    assert worker.process_judge_pending() == 1
    assert _links_rows(settings) == []
    assert _summary_jobs(settings) == []
    assert _judge_job_status(settings) == ["done", "pending"]


def test_split_parts_never_reach_the_judge(dim8_multilabel) -> None:
    """FR-28.12: parts of one split are not candidates of each other - the
    judge is never asked, no conflict row can appear (LSBN-D-14)."""
    notes = NoteService(dim8_multilabel, FailingEmbedder())
    saved = notes.save_migration_parts(
        999,
        "default",
        [("часть одна", TEXT_OLDER), ("часть две", TEXT_NEWER)],
    )
    part_ids = [int(item["id"]) for item in saved["parts"]]
    judge = ScriptedMultilabelJudge(default=PROBS_CONFLICT)
    worker = BackgroundWorker(
        dim8_multilabel,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        DeduplicationService(dim8_multilabel),  # the REAL prefilter
        judge=judge,
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert judge.judge_calls == []  # the prefilter cut the own origin group
    assert _links_rows(dim8_multilabel) == []
    assert _alive(dim8_multilabel) == set(part_ids)
