"""LSBN-F-31 P-3: the worker applies the judge's action (multilabel mode).

On the worker with a SUBSTITUTED multilabel judge (no models): `link` writes
the judged pair and creates NO merge job and touches NO text; `merge`
creates the existing `summary/merge` job (the former path bit-in-bit);
`nothing`/`uncertain` write nothing to the data; every judged pair gets ONE
`dedup_action` journal record with the four probabilities; an inconsistent
set additionally gets `dedup_uncertain`; the candidate walk stops at the
first non-`nothing` action (OQ-7).
"""

from __future__ import annotations

import logging

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, fake_meta

from app.config import get_settings
from app.services.dedup_actions import (
    MERGE,
    QUESTION_NAMES,
    derive,
    labels_of,
    rank,
)
from app.services.judge import JudgeResult
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session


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
    return settings


class ScriptedMultilabelJudge:
    """A multilabel judge fake: scripted P(true) sets; the action is derived
    by the REAL code rules (the same chain JudgeService runs)."""

    def __init__(
        self,
        answers: list[dict[str, float]] | None = None,
        default: dict[str, float] | None = None,
    ) -> None:
        self.answers = list(answers or [])
        self.default = default
        self.judge_calls: list[tuple[str, str]] = []
        self.last_attempt_ok: bool | None = None

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.judge_calls.append((text_new, text_candidate))
        probs = self.answers.pop(0) if self.answers else self.default
        if probs is None:
            raise AssertionError("the scripted judge answers are exhausted")
        self.last_attempt_ok = True
        labels = labels_of(
            {
                name: type("A", (), {"label": "true" if p >= 0.5 else "false"})()
                for name, p in probs.items()
            }
        )
        action = derive(labels, probs)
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


class PerNoteDedup:
    """Candidates by the note's id (the walk-stop test)."""

    def __init__(self, by_note: dict[int, list[tuple[int, float]]]) -> None:
        self.by_note = by_note
        self.calls: list[int | None] = []

    def find_candidates(self, vector, exclude_id=None, namespace=None):
        self.calls.append(exclude_id)
        return list(self.by_note.get(exclude_id, []))

    def close(self) -> None:
        return None


PROBS_RELATED = {
    "same_entity": 0.9,
    "facts_match": 0.3,
    "contradicts": 0.1,
    "complements": 0.9,
}
PROBS_CONFLICT = {
    "same_entity": 0.9,
    "facts_match": 0.9,
    "contradicts": 0.9,
    "complements": 0.1,
}
PROBS_MERGE = {
    "same_entity": 0.95,
    "facts_match": 0.9,
    "contradicts": 0.1,
    "complements": 0.2,
}
PROBS_NOTHING = {
    "same_entity": 0.2,
    "facts_match": 0.2,
    "contradicts": 0.1,
    "complements": 0.1,
}
PROBS_UNCERTAIN = {
    "same_entity": 0.2,
    "facts_match": 0.9,
    "contradicts": 0.1,
    "complements": 0.1,
}


def _texts(settings) -> dict[int, str]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, text, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    return {row["id"]: row["text"] for row in rows}


def _links_rows(settings) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT note_a, note_b, kind, score FROM links ORDER BY note_a, note_b"
        ).fetchall()


def _link_writes_row_no_merge(
    dim8,
    caplog,
    probs,
    expected_kind,
    *,
    expect_dedup_action: bool = True,
) -> None:
    """`link` (both kinds): one links row, no merge job, texts byte-equal.

    LSBN-F-28 (OQ-6): the CONFLICT pair's single journal record is
    `dedup_conflict` (written when the action is applied in
    process_judge_pending) - `dedup_action` does not duplicate it; every
    other judged pair (e.g. `related`) keeps its one `dedup_action`.
    """
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(default=probs)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 0
    # The texts are byte-equal, both notes alive (FR-31.5).
    after = _texts(dim8)
    assert after[1] == texts[0] and after[2] == texts[1]
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT deleted_at FROM notes WHERE id IN (1, 2) ORDER BY id"
        ).fetchall()
    assert all(row["deleted_at"] is None for row in rows)
    # Exactly one links row with the expected kind and the pair's rank.
    links = _links_rows(dim8)
    assert len(links) == 1
    assert (links[0]["note_a"], links[0]["note_b"]) == (1, 2)
    assert links[0]["kind"] == expected_kind
    # No merge job: the summarizer was never asked (the queue is empty).
    assert summarizer.merge_calls == []
    # ONE dedup_action record with the four probabilities (FR-31.10) - for
    # the conflict pair ZERO: its record is dedup_conflict (LSBN-F-28, OQ-6).
    actions = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_action"
    ]
    if expect_dedup_action:
        assert len(actions) == 1
        assert actions[0].action == "link"
        assert actions[0].link_kind == expected_kind
        assert actions[0].mode == "multilabel"
        assert actions[0].fallback is False
        assert set(actions[0].answers) == set(QUESTION_NAMES)
        assert actions[0].answers["same_entity"]["probability"] == pytest.approx(
            probs["same_entity"]
        )
    else:
        assert actions == []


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


def test_link_related_writes_row_no_merge(dim8, caplog) -> None:
    """(T,F,F,*): `link kind='related'` - the "complements" pair is NOT merged."""
    _link_writes_row_no_merge(dim8, caplog, PROBS_RELATED, "related")


def test_link_conflict_writes_row_no_merge(dim8, caplog) -> None:
    """(T,T,T,*): the conflict priority - `link kind='conflict'`, no merge (FR-31.4).

    LSBN-F-28 (OQ-6): the conflict pair's journal record is `dedup_conflict`
    only - no `dedup_action` duplicate."""
    _link_writes_row_no_merge(
        dim8, caplog, PROBS_CONFLICT, "conflict", expect_dedup_action=False
    )


def test_merge_creates_job_no_link(dim8) -> None:
    """`merge`: the existing `summary/merge` job (with older_id), NO links row."""
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(default=PROBS_MERGE)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert worker.process_merge_pending() == 1
    # The former merge path bit-in-bit: the summarizer got the pair.
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    # No JUDGED row for the pair: the merge path writes no conflict/related
    # (the part-note mention links of merge_into_parts are a different story).
    with session(dim8) as conn:
        judged = conn.execute(
            "SELECT COUNT(*) AS n FROM links WHERE note_a = 1 AND note_b = 2"
        ).fetchone()
    assert judged["n"] == 0


def test_nothing_writes_nothing(dim8, caplog) -> None:
    """`nothing`: no job, no links row - only the journal record."""
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(default=PROBS_NOTHING)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 0
    assert summarizer.merge_calls == []
    assert _links_rows(dim8) == []
    actions = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_action"
    ]
    assert len(actions) == 1
    assert actions[0].action == "nothing"


def test_uncertain_event_no_changes(dim8, caplog) -> None:
    """a=F, b=T: `nothing` + `dedup_uncertain` with the four probabilities."""
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(default=PROBS_UNCERTAIN)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedupLocal(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    assert summarizer.merge_calls == []
    assert _links_rows(dim8) == []
    uncertain = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_uncertain"
    ]
    assert len(uncertain) == 1
    assert set(uncertain[0].answers) == set(QUESTION_NAMES)
    assert uncertain[0].answers["same_entity"]["probability"] == pytest.approx(0.2)


def test_walk_stops_at_first_non_nothing(dim8) -> None:
    """OQ-7: the first non-`nothing` action wins; the rest are not judged."""
    texts = ["первая", "вторая", "третья заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(
        answers=[PROBS_NOTHING, PROBS_RELATED],
        default=PROBS_MERGE,  # a third call would be a bug
    )
    dedup = PerNoteDedup(by_note={3: [(1, 0.86), (2, 0.85)]})
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer, dedup, judge=judge)
    assert worker.process_pending() == 3
    assert worker.process_judge_pending() == 3
    # Two calls: the first candidate - nothing, the second - link; stop.
    assert len(judge.judge_calls) == 2
    links = _links_rows(dim8)
    assert len(links) == 1
    assert (links[0]["note_a"], links[0]["note_b"]) == (2, 3)
    assert links[0]["kind"] == "related"


def test_walk_stops_at_first_link_second_candidate_unasked(dim8) -> None:
    """The first candidate already `link` - the second is not judged."""
    texts = ["первая", "вторая", "третья заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedMultilabelJudge(
        answers=[PROBS_CONFLICT],
        default=PROBS_MERGE,  # a second call would be a bug
    )
    dedup = PerNoteDedup(by_note={3: [(1, 0.86), (2, 0.85)]})
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer, dedup, judge=judge)
    assert worker.process_pending() == 3
    assert worker.process_judge_pending() == 3
    assert len(judge.judge_calls) == 1
    links = _links_rows(dim8)
    assert len(links) == 1
    assert links[0]["kind"] == "conflict"
    assert (links[0]["note_a"], links[0]["note_b"]) == (1, 3)
