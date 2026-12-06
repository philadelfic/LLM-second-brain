"""The queue under unavailable models -> available (Backlog №39, release 3.3.0).

An end-to-end scenario over the judge queue (N=5 jobs, loop batch
`EMBEDDING_BATCH_SIZE=2`): while the judge slot is unavailable the queue WAITS — the jobs
stay `pending`, they are neither lost nor frozen, `/health.queues`
shows them honestly; when the slot comes alive the queue is drained to zero, and
the drain of 5 jobs takes >=3 loop iterations (2+2+1 by the batch), while a control
run after the drain finds no work. Two variants of unavailability:

* **a transient refusal** (`UNAVAILABLE` — network/5xx/429, the live path
  `classify_llm_error`): the slot breaker is NOT opened
  (`SlotBreaker._TRANSIENT_OUTCOMES`), the batch is dropped by the very first refusal
  (LSBN-T-28, `_BATCH_ABORT_OUTCOMES`: a "hanging" provider is not burned with calls
  along the tail of the batch), the work stays pending, the pair count (`attempts`) and
  the attention (`attention_at`) do not grow — waiting for model unavailability is normal
  (arch §6.2/§13.2);
* **a slot breaker** (`AUTH` — 401/403): the breaker opens immediately, the closed
  gate does not take the batch (the model calls are not burned), the work is visible in
  `waiting`; after the pause expires one successful `probe()` closes the breaker —
  the queue is drained (arch §6.2, §13.2).

The observability numbers (`queues_health`/`queue_stat`) are reconciled with the fact by
the `worker_jobs` rows — "the numbers match the fact" from the 3.3.0 brief acceptance.

The run goes through the frame wrapper `jobs._gated_process(spec)` (the same one in both
`run_loop` calls; since 3.4.1, LSBN-T-29, the slot gate lives in the frame, not in the job
body), without sleeps: the asynchronous `run_loop` wait (back-off, `queue_waiting`)
is covered by the neighbouring tests (`test_jobs.py`, `test_worker_queue_waiting_event.py`),
here the queue contract matters, not the schedule form; the loop driver
`_judge_queue_empty` is checked directly. The "unavailable" phase of the transient
scenario is one `process_judge_pending(5)` run with an explicit limit:
a transient refusal does not move the queue (the work stays `pending`, read in
id order), batch runs would take the same first two pairs; with LSBN-T-28
a judge refusal drops the batch on the very first pair (`judge_calls == 1`). There is no network:
the judge is a test double with `JudgeError` refusals of the required outcome, vectorisation is
`HashEmbedder`.

LSBN-T-30 (3.4.1) adds the embedding job here — the same theme "unavailable
models + a non-empty queue": after the queue re-check was introduced
(`_embedding_queue_empty`) the loop gives exactly TWO runs per interval (the regular one
and one immediate lost-wakeup, pool 6) and then sleeps with a grown back-off —
there is no idle storm (arch §3.2: a refusal is not progress, no39-05).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, RecordingDedup, fake_meta

from app.config import get_settings
from app.services import jobs
from app.services.embedding import EmbeddingError
from app.services.judge import JudgeError, JudgeResult
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.worker import BackgroundWorker, build_embedding_job, build_judge_job
from app.storage.db import init_db, session, transaction


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "2")  # the judge loop and vectorisation batch
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


class FlakyJudge:
    """A judge fake: the "unavailable" phase — a JudgeError with the given outcome.

    `fail_outcome` — the refusal outcome (`UNAVAILABLE`/`AUTH`); None — the slot
    answers (the verdict "not a duplicate", there are no merges — the judge queue is clean).
    The journals `judge_calls`/`probe_calls` — the test checks that with a closed
    gate the model calls are not burned.
    """

    def __init__(self, fail_outcome: SlotOutcome | None = None) -> None:
        self.fail_outcome = fail_outcome
        self.verdict = False
        self.judge_calls = 0
        self.probe_calls = 0

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.judge_calls += 1
        if self.fail_outcome is not None:
            raise JudgeError("judge slot unavailable", outcome=self.fail_outcome)
        return JudgeResult(verdict=self.verdict, meta=fake_meta("judge", "judge"))

    def probe(self) -> str:
        self.probe_calls += 1
        return "ok"

    def close(self) -> None:  # interface compatibility with JudgeService
        return None


def _freeze(monkeypatch, start: float = 1000.0) -> dict:
    """Freeze the breaker module clock (deterministic pauses)."""
    clock = {"t": start}
    monkeypatch.setattr("app.services.slot_breaker.time.time", lambda: clock["t"])
    return clock


def _backdate_judge_jobs(settings, seconds_ago: int) -> None:
    """Age the judge jobs (the `_backdate` pattern from test_worker_queues).

    The jobs are created just now — their age in the queue snapshot is 0 s; the check
    "the age of the oldest waiting job > 0" (3.3.1, LSBN-S-3) needs a
    deterministic non-zero age.
    """
    moment = (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET created_at = ?, updated_at = ? "
            "WHERE slot = 'judge' AND kind = 'dedup'",
            (moment, moment),
        )


def _worker_with_five_judge_jobs(settings, judge: FlakyJudge) -> BackgroundWorker:
    """Six vectorised notes; 5 judge jobs, each going to the judge.

    There is one candidate — the earlier note 1 (`RecordingDedup`), so for the notes
    2–6 the job reaches the judge call, while the job of note 1 is dropped right away
    (there are no candidates earlier than it — it and its job are removed by a setup DELETE).
    Re-vectorisation is cut by the same batch (`EMBEDDING_BATCH_SIZE=2`), so
    `process_pending` is driven in a loop to zero (3 batches: 2+2+2), not by a single
    run.
    """
    notes = NoteService(settings, FailingEmbedder())
    for index in range(1, 7):
        notes.save(f"заметка очереди недоступного судьи №{index}")
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари."),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    vectorized = 0
    while (portion := worker.process_pending()) > 0:  # batch 2: three batches
        vectorized += portion
    assert vectorized == 6  # re-vectorisation creates dedup jobs
    with session(settings) as conn, transaction(conn):
        conn.execute("DELETE FROM worker_jobs WHERE note_id = 1")
    assert len(worker._pending_jobs("judge", "dedup", 10)) == 5
    return worker


def _job_rows(settings) -> list[dict]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, note_id, status, attempts, attention_at FROM worker_jobs "
            "WHERE slot = 'judge' AND kind = 'dedup' ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


@pytest.mark.asyncio
async def test_transient_outage_waits_then_drains(settings, monkeypatch) -> None:
    """Scenarios 1–3: UNAVAILABLE -> the queue waits; it comes alive -> a drain in batches."""
    _freeze(monkeypatch)
    judge = FlakyJudge(fail_outcome=SlotOutcome.UNAVAILABLE)
    worker = _worker_with_five_judge_jobs(settings, judge)
    spec = build_judge_job(worker, settings)

    # --- the "unavailable" phase: a transient refusal, the breaker is not opened -------
    # One run with an explicit limit (see the module docstring): with LSBN-T-28 the first
    # judge refusal drops the batch (`break`, the wait class) — polling only up to
    # the first pair, the queue does not move.
    assert worker.process_judge_pending(5) == 0  # not a single job was processed
    assert judge.judge_calls == 1  # the batch is dropped by the very first refusing pair
    rows = _job_rows(settings)
    assert len(rows) == 5
    assert all(row["status"] == "pending" for row in rows)  # the jobs are alive
    assert all(row["attempts"] == 0 for row in rows)  # a transient does not grow the count
    assert all(row["attention_at"] is None for row in rows)  # no attention
    assert worker._breakers["judge"].is_paused() is False  # the breaker is NOT open
    assert worker._breakers["judge"].probe_due() is False  # and no knock is required
    assert judge.probe_calls == 0
    # The loop driver: the queue for the loop is NOT empty — the loop will come back for work.
    assert worker._judge_queue_empty() is False

    # --- observability in the waiting phase: the queue is honest ----------------------
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 5  # matches the fact by the worker_jobs rows
    assert isinstance(stat["oldest_pending_sec"], int)  # the age of the oldest is a number
    assert stat["waiting"] == 0
    assert stat["attention"] == 0

    # --- the "available" phase: the slot answers — a drain in batches of 2 --------
    judge.fail_outcome = None
    # Iteration 1: the first 2 jobs (notes 2–3).
    assert await jobs._gated_process(spec) == 2
    rows = _job_rows(settings)
    assert sum(row["status"] == "done" for row in rows) == 2
    assert sum(row["status"] == "pending" for row in rows) == 3
    # Iteration 2: the next 2 (notes 4–5).
    assert await jobs._gated_process(spec) == 2
    rows = _job_rows(settings)
    assert sum(row["status"] == "done" for row in rows) == 4
    assert sum(row["status"] == "pending" for row in rows) == 1
    # Iteration 3: the tail (note 6) — the drain took THREE loop runs (2+2+1).
    assert await jobs._gated_process(spec) == 1
    rows = _job_rows(settings)
    assert all(row["status"] == "done" for row in rows)  # not a single one is lost
    # A control run: the queue is empty — no busy-loop residue.
    assert await jobs._gated_process(spec) == 0
    assert not worker._pending_jobs("judge", "dedup", 10)
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["oldest_pending_sec"] is None  # the queue is empty — there is no "oldest"
    assert stat["waiting"] == 0
    assert stat["attention"] == 0


@pytest.mark.asyncio
async def test_auth_outage_breaker_waits_then_probe_drains(
    settings, monkeypatch
) -> None:
    """Scenario 4: an AUTH refusal — a closed gate and waiting; a knock -> a drain."""
    clock = _freeze(monkeypatch)
    judge = FlakyJudge(fail_outcome=SlotOutcome.AUTH)
    worker = _worker_with_five_judge_jobs(settings, judge)
    spec = build_judge_job(worker, settings)
    _backdate_judge_jobs(settings, 120)  # the oldest job is 120 s (deterministic age)

    # --- access refusal: the breaker opens immediately, the work does not move -------
    # The first run still has a live gate (the breaker is opened by the refusal OUTCOMES
    # inside the run) — it yields no processed batch, the work stays pending.
    assert await jobs._gated_process(spec) == 0
    assert worker._breakers["judge"].is_paused() is True
    rows = _job_rows(settings)
    assert len(rows) == 5
    assert all(row["status"] == "pending" for row in rows)
    assert all(row["attempts"] == 0 for row in rows)  # auth does not grow the pair count
    assert all(row["attention_at"] is None for row in rows)  # this is not attention

    # --- the closed gate: the batch is not taken, the model calls are not burned ----------
    calls_before = judge.judge_calls
    assert await jobs._gated_process(spec) == 0
    assert judge.judge_calls == calls_before  # the model was not called
    assert judge.probe_calls == 0  # the knock has not come yet
    # The queue is "empty" for the loop (otherwise the back-off loop would spin idle).
    assert worker._judge_queue_empty() is True
    # Observability: the work is not lost — it is visible as waiting (not attention).
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 5
    assert stat["attention"] == 0
    # The waiting age under the slot breaker IS VISIBLE (3.3.1, LSBN-S-3): caveat No.1
    # of the T2-no39 report ("the age is NOT visible in the breaker state") was removed by release
    # 3.3.1 — `queue_snapshot` zeroes `oldest_pending_sec` only with empty
    # pending+waiting, and the work under the breaker lives in waiting (the age is the same).
    assert isinstance(stat["oldest_pending_sec"], int)
    assert stat["oldest_pending_sec"] > 0
    assert worker.slots_health()["judge"]["state"] == "paused"

    # --- the pause has expired: a knock closes the breaker — a drain in batches of 2 ----
    clock["t"] += settings.slot_pause_sec + 1
    judge.fail_outcome = None
    # Iteration 1: one cheap knock at the gate, then the first 2 jobs.
    assert await jobs._gated_process(spec) == 2
    assert judge.probe_calls == 1  # one knock — before the first batch
    assert worker._breakers["judge"].is_paused() is False
    rows = _job_rows(settings)
    assert sum(row["status"] == "done" for row in rows) == 2
    assert sum(row["status"] == "pending" for row in rows) == 3
    # Iteration 2: the next 2 (notes 4–5).
    assert await jobs._gated_process(spec) == 2
    rows = _job_rows(settings)
    assert sum(row["status"] == "done" for row in rows) == 4
    assert sum(row["status"] == "pending" for row in rows) == 1
    # Iteration 3: the tail (note 6) — the drain took THREE loop runs (2+2+1).
    assert await jobs._gated_process(spec) == 1
    assert worker.slots_health()["judge"]["state"] == "closed"
    assert all(row["status"] == "done" for row in _job_rows(settings))
    # A control run: the queue is empty — no busy-loop residue.
    assert await jobs._gated_process(spec) == 0
    assert judge.probe_calls == 1  # the drain requires no repeated knocks
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 0
    assert stat["oldest_pending_sec"] is None


class UnavailableEmbedder:
    """An encoder fake: `EmbeddingError` with the transient outcome UNAVAILABLE.

    A transient refusal does NOT open the embedding slot breaker
    (`SlotBreaker._TRANSIENT_OUTCOMES`) — the gate takes the batch, the model is honestly
    called, and waiting out the unavailability is the job of the loop back-off (arch §13.2).
    `calls` — the sizes of the requested batches: the test counts the model calls and
    checks that there are no more than two per interval (LSBN-T-30).
    """

    def __init__(self) -> None:
        self.calls: list[int] = []

    def embed(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        raise EmbeddingError(
            "embedding slot unavailable", outcome=SlotOutcome.UNAVAILABLE
        )

    def close(self) -> None:  # interface compatibility with EmbeddingService
        return None


@pytest.mark.asyncio
async def test_embedding_outage_no_idle_storm(settings, monkeypatch) -> None:
    """LSBN-T-30, embedding: unavailable models + a non-empty queue — there is no storm.

    The queue re-check (`_embedding_queue_empty`) closes the lost wakeup,
    but does not turn unavailability into an idle storm: per interval — exactly two
    runs (the regular one + one immediate lost-wakeup), then the loop sleeps
    with a grown back-off and does not touch the model until the interval expires (arch
    §3.2: work the loop cannot take is not progress, no39-05).
    The notes are seeded by direct SQL (the `_seed_pending` precedent) without chunks —
    one run is exactly one model call, the call arithmetic is transparent.
    """
    with session(settings) as conn, transaction(conn):
        for index in range(1, 4):
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, vector_status) "
                "VALUES (?, ?, ?, 'default', 'pending')",
                (index, f"Заметка №{index}", f"текст заметки вектора №{index}"),
            )
    embedder = UnavailableEmbedder()
    worker = BackgroundWorker(settings, embedder)
    spec = build_embedding_job(worker, settings)

    # --- the "unavailable" phase: a transient refusal, the breaker is not opened ------
    assert await jobs._gated_process(spec) == 0  # one run returned 0
    assert embedder.calls == [2]  # the model was called once (batch 2 of 3)
    # LSBN-S-21: the breaker of the vectorisation operation is `embed`.
    assert worker._breakers["embed"].is_paused() is False  # there is no breaker
    assert worker._embedding_queue_empty() is False  # there is takeable work
    # The queue is honest: not a single note is lost or "processed".
    stat = worker.queues_health()["vector"]
    assert stat["pending"] == 3
    assert stat["waiting"] == 0

    # --- the loop: two runs per interval, then the grown back-off wait --------
    # The test does not wait for the real back-off: the loop's event wait
    # (D-35: `wait_for(event, interval)`) gets an instant-timeout spy — no
    # signal in this test, so every ladder step counts as fully elapsed and
    # the call is recorded (the `patch_sleep` pattern of test_jobs, moved to
    # the wait). Foreign `wait_for` calls run for real.
    real_wait_for = asyncio.wait_for
    waits: list[float] = []

    async def spy_wait_for(awaitable, timeout=None, *args: object, **kwargs: object):  # noqa: ANN001, ANN202
        if getattr(awaitable, "__qualname__", "") == "Event.wait":
            waits.append(float(timeout) if timeout is not None else -1.0)
            awaitable.close()  # the coroutine is not awaited - as on a real timeout
            raise asyncio.TimeoutError()
        return await real_wait_for(awaitable, timeout, *args, **kwargs)

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    await jobs.run_loop(
        spec, lambda: len(waits) >= 2, jobs.BackoffState(spec.interval_sec)
    )
    # Two iterations of two runs each, one embed_texts call per run,
    # plus the "unavailable" phase run above: exactly 5 model calls, not
    # dozens — there are no repeated calls before the interval expires.
    assert embedder.calls == [2, 2, 2, 2, 2]
    assert waits == [30.0, 60.0]  # the interval grew: the loop waits, it does not spin
    assert worker._embedding_event.is_set() is False  # a refusal does not set the signal
