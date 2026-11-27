"""The abort of a batch on the wait-class slot failures (LSBN-T-28; the precedent is the migration).

A live defect: the batches `process_summary_pending`/`process_title_pending`/
`process_judge_pending` were not interrupted on the transient failures — every
failure was caught per-item and did a `continue`, so a "hanging" provider (a
read timeout of 900 s, config.py `summary_timeout_sec`/`judge_timeout_sec`)
held the loop and the thread for up to 8 hours on a batch of 32 positions:
the loop was not in a back-off, the `queue_waiting` event was not written,
the degradation was invisible in the log.

The contract after LSBN-T-28 (this is what we check here):

* the wait-class of the outcomes (`_BATCH_ABORT_OUTCOMES`:
  UNAVAILABLE/TIMEOUT/AUTH) aborts the batch at any position (`break`): the
  model is called only up to the failure, the return value is the number of
  the processed positions BEFORE the failure (the done work is counted, as in
  the migration job `if outcome == "retry-later": break`), the tail stays
  pending — the work is NOT lost: the back-off of the loop, a tentative knock
  on the gap and the notifier box catch it up after the service returns;
* EMPTY/TRUNCATED/OFF_CONTRACT stay per-item (`continue`): they do not mean
  "the provider is down" — the batch CONTINUES (it is checked on EMPTY);
* on AUTH the slot gap opens immediately — the frame gate (LSBN-T-29) will
  not let the next batch through until the gap is closed;
* a failure not on the first position: the positions processed before the
  failure are written and counted in the return value, and by a repeated run
  (the service is "fixed") the tail is caught up without losses.

A unit without the network: the summarizer/judge are the test doubles, the
failures of the domain errors (`SummaryError`/`JudgeError`) carry the
`outcome=` of the needed class — the same `outcome_of` path as in the live
services; the vectorization — `HashEmbedder`.
"""

from __future__ import annotations

import pytest
from fakes import FailingEmbedder, HashEmbedder, RecordingDedup, fake_meta

from app.config import get_settings
from app.services.judge import JudgeError, JudgeResult
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.summary import SummaryError, SummaryResult
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

BATCH = 3  # the size of the job batches (`EMBEDDING_BATCH_SIZE`) in all the scenarios
TEXTS = [
    "заметка партии на отказ слота №1",
    "заметка партии на отказ слота №2",
    "заметка партии на отказ слота №3",
]
WAIT_OUTCOMES = [
    SlotOutcome.TIMEOUT,
    SlotOutcome.UNAVAILABLE,
    SlotOutcome.AUTH,
]


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", str(BATCH))
    # LSBN-T-37 (3.6.3): this set checks the model path of the summary — the rule
    # of the short text is off here; its own set —
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


class OutcomeSummarizer:
    """A fake summarizer: a failure of the needed outcome on the chosen calls by
    the count.

    `fail_outcome` — the outcome of `SummaryError`; `fail_at` — the numbers
    of the calls (from one, in the order of the batch) on which the fake
    fails; the other calls succeed. The `calls` log — the requested texts:
    the tests check that the batch is aborted exactly at the failed position
    (the next ones are not called).
    """

    def __init__(
        self,
        fail_outcome: SlotOutcome | None = None,
        *,
        fail_at: frozenset[int] = frozenset(),
    ) -> None:
        self.fail_outcome = fail_outcome
        self.fail_at = fail_at
        self.calls: list[str] = []
        self.last_attempt_ok: bool | None = None

    def _fail_or_result(self, text: str, operation: str) -> SummaryResult:
        position = len(self.calls)  # the call is already logged — the count starts from one
        if self.fail_outcome is not None and position in self.fail_at:
            self.last_attempt_ok = False
            raise SummaryError("слот недоступен", outcome=self.fail_outcome)
        self.last_attempt_ok = True
        return SummaryResult(
            text="Фикс-суммари одной строкой.", meta=fake_meta("summary", operation)
        )

    def summarize(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        self.calls.append(text)
        return self._fail_or_result(text, "summary")

    def title(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        self.calls.append(text)
        return self._fail_or_result(text, "title")

    def close(self) -> None:  # the interface compatibility with SummaryService
        return None


class OutcomeJudge:
    """A fake judge: a failure of the needed outcome on the chosen calls by the
    count.

    The Judge interface (like `FlakyJudge` from
    test_worker_queue_unavailable_models, but with the failure point by the
    call number): a live answer — "not a duplicate" (no merges, the judge job
    is dropped), a failure — `JudgeError` with the `fail_outcome` outcome.
    """

    def __init__(
        self,
        fail_outcome: SlotOutcome | None = None,
        *,
        fail_at: frozenset[int] = frozenset(),
    ) -> None:
        self.fail_outcome = fail_outcome
        self.fail_at = fail_at
        self.calls = 0

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.calls += 1
        if self.fail_outcome is not None and self.calls in self.fail_at:
            raise JudgeError("судья недоступен", outcome=self.fail_outcome)
        return JudgeResult(verdict=False, meta=fake_meta("judge", "judge"))

    def probe(self) -> str:  # the interface compatibility with JudgeService
        return "ok"

    def close(self) -> None:  # the interface compatibility with JudgeService
        return None


def _make_worker(settings, summarizer, judge=None) -> BackgroundWorker:
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(),
        judge=judge,
    )
    worker._ensure_job_table()
    return worker


def _save_notes(settings, count: int = BATCH) -> None:
    """A batch of notes without a summary (summary_status='pending') and without a title."""
    notes = NoteService(settings, FailingEmbedder())
    for text in TEXTS[:count]:
        notes.save(text)  # without a title — the legacy path: title IS NULL


def _summary_statuses(settings) -> list[str]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT summary_status FROM notes ORDER BY id"
        ).fetchall()
    return [row["summary_status"] for row in rows]


def _titles(settings) -> list[str | None]:
    with session(settings) as conn:
        rows = conn.execute("SELECT title FROM notes ORDER BY id").fetchall()
    return [row["title"] for row in rows]


# --- (a)/(b): the wait-class on the first position — the batch is aborted ------


@pytest.mark.parametrize("outcome", WAIT_OUTCOMES, ids=lambda o: o.value)
def test_summary_abort_on_first_position(settings, outcome) -> None:
    """TIMEOUT/UNAVAILABLE/AUTH on the first position: the batch is aborted, the tail is intact.

    The model (the fake summarizer with a counter) is called exactly once —
    the second and third positions of the batch are not burned; all the
    positions stay pending (the work is not lost), the function returned 0
    (not a single processed position).
    """
    summarizer = OutcomeSummarizer(outcome, fail_at=frozenset({1}))
    worker = _make_worker(settings, summarizer)
    _save_notes(settings)

    assert worker.process_summary_pending() == 0
    assert len(summarizer.calls) == 1  # the batch is aborted at the very first position
    assert _summary_statuses(settings) == ["pending"] * BATCH  # nothing is lost


@pytest.mark.parametrize("outcome", WAIT_OUTCOMES, ids=lambda o: o.value)
def test_judge_abort_on_first_position(settings, outcome) -> None:
    """Judge, the wait-class on the first position of the batch: the abort, the jobs are intact.

    Five judge jobs (the candidate is note 1), a failure on the first call of
    the judge: the other positions are not called, the return value is 0, all
    the jobs stay pending. AUTH additionally opens the slot gap immediately —
    the frame gate (LSBN-T-29) will not let the next batch through while the
    gap is not closed (a knock/the return of the service).
    """
    notes = NoteService(settings, FailingEmbedder())
    for index in range(1, 7):
        notes.save(f"заметка очереди отказавшего судьи №{index}")
    judge = OutcomeJudge(outcome, fail_at=frozenset({1}))
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        OutcomeSummarizer(),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    vectorized = 0
    while (portion := worker.process_pending()) > 0:  # batch 3: two batches
        vectorized += portion
    assert vectorized == 6
    with session(settings) as conn, transaction(conn):
        conn.execute("DELETE FROM worker_jobs WHERE note_id = 1")
    jobs = worker._pending_jobs("judge", "dedup", 10)
    assert len(jobs) == 5

    assert worker.process_judge_pending() == 0
    assert judge.calls == 1  # the batch is aborted at the very first failed pair
    remaining = worker._pending_jobs("judge", "dedup", 10)
    assert [job["id"] for job in remaining] == [job["id"] for job in jobs]
    if outcome is SlotOutcome.AUTH:
        assert worker._breakers["judge"].is_paused() is True  # the gate will close the batch


@pytest.mark.parametrize("outcome", WAIT_OUTCOMES, ids=lambda o: o.value)
def test_title_abort_on_first_position(settings, outcome) -> None:
    """The title domain, the wait-class on the first position: the abort, the titles are intact (NULL)."""
    summarizer = OutcomeSummarizer(outcome, fail_at=frozenset({1}))
    worker = _make_worker(settings, summarizer)
    _save_notes(settings)

    assert worker.process_title_pending() == 0
    assert len(summarizer.calls) == 1  # the batch is aborted at the very first position
    assert _titles(settings) == [None] * BATCH  # the titles are not lost — the back-off will catch up


# --- (c): EMPTY — the batch CONTINUES ------------------------------------------


def test_summary_empty_outcome_continues_batch(settings) -> None:
    """EMPTY does not abort the batch (it is not a wait-class): the position is skipped, the batch goes on.

    The fake fails with EMPTY on all the positions: the number of the calls —
    per the size of the batch (all the positions are processed), each stays
    pending by the EMPTY semantics (the per-item `continue`; the coverage —
    the slot gap after three failures), the return value is 0.
    """
    summarizer = OutcomeSummarizer(SlotOutcome.EMPTY, fail_at=frozenset({1, 2, 3}))
    worker = _make_worker(settings, summarizer)
    _save_notes(settings)

    assert worker.process_summary_pending() == 0
    assert len(summarizer.calls) == BATCH  # the batch is NOT aborted — all the positions were called
    assert _summary_statuses(settings) == ["pending"] * BATCH  # the EMPTY semantics: pending


# --- (d): a failure not on the first position — the done work is counted -------


def test_summary_abort_mid_batch_counts_done_then_drains(settings) -> None:
    """TIMEOUT on the third position: the first two are written, the return value is 2, the tail is pending.

    The done work is counted (as in the migration): the return value 2 — the
    progress of the loop, the interval is reset. The tail stays pending; the
    service is "fixed" — the next run catches it up without losses (the work
    is not lost).
    """
    summarizer = OutcomeSummarizer(SlotOutcome.TIMEOUT, fail_at=frozenset({3}))
    worker = _make_worker(settings, summarizer)
    _save_notes(settings)

    assert worker.process_summary_pending() == 2  # the positions processed before the failure
    assert len(summarizer.calls) == 3  # the failure — at the last position of the batch
    assert _summary_statuses(settings) == ["ok", "ok", "pending"]

    summarizer.fail_outcome = None  # the service returned
    summarizer.fail_at = frozenset()
    assert worker.process_summary_pending() == 1  # the tail is caught up
    assert _summary_statuses(settings) == ["ok"] * BATCH  # the work is not lost


def test_judge_abort_mid_batch_counts_done(settings) -> None:
    """Judge, TIMEOUT on the second position of the batch: the first is dropped (done), the return value is 1.

    The "not a duplicate" verdict on the first pair — the job is dropped and
    counted; the second pair failed with TIMEOUT — the batch is aborted, the
    tail (in the batch and behind it) stayed pending.
    """
    notes = NoteService(settings, FailingEmbedder())
    for index in range(1, 7):
        notes.save(f"заметка очереди судьи с отказом в середине №{index}")
    judge = OutcomeJudge(SlotOutcome.TIMEOUT, fail_at=frozenset({2}))
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        OutcomeSummarizer(),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    vectorized = 0
    while (portion := worker.process_pending()) > 0:  # batch 3: two batches
        vectorized += portion
    assert vectorized == 6
    with session(settings) as conn, transaction(conn):
        conn.execute("DELETE FROM worker_jobs WHERE note_id = 1")

    assert worker.process_judge_pending() == 1  # the first job is dropped, the second failed
    assert judge.calls == 2
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT note_id, status FROM worker_jobs WHERE slot = 'judge' "
            "AND kind = 'dedup' ORDER BY id"
        ).fetchall()
    assert [(row["note_id"], row["status"]) for row in rows] == [
        (2, "done"),  # the verdict is received before the failure
        (3, "pending"),  # TIMEOUT — the batch is aborted
        (4, "pending"),  # the tail of the batch was not called
        (5, "pending"),  # behind the batch — the next run
        (6, "pending"),  # behind the batch — the next run
    ]
