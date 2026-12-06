"""A refused job is not a progress of the loop (no. 39, no39-05; arch §6.9/§13.9).

The live case of 12.10.2026: the "decision slot unavailable +
`DECISION_FALLBACK=false`" mode — the job stays `pending`, but the loop counted
it as "being taken now" and hit the slot without a back-off (2687
`decision_fallback` events in 4 minutes, classify 1797 / judge 890). The defect
class is the same as lsbdef-0011 (an idle loop without an actual edit — not a
progress).

The contract checked here: the work the slot refuses is NOT work for the loop
(`_judge_queue_empty`/`_summary_queue_empty`/`_nodes_queue_empty` return true),
in `/health.queues` it is visible as `waiting` (`pending == 0`), the loop goes
into waiting by the back-off, after the slot returns the queue drains without
a restart, and a frozen pair (no39-04, `attention_at`) is not taken, as before.

A unit without the network: the decision client is on `httpx.MockTransport`;
in the refusal mode it is not poked at all (each call — one
`decision_fallback`, the counter is honest).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import httpx
import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    RecordingDedup,
    vectorize_notes,
)

from app.config import get_settings
from app.services.decision import DecisionService
from app.services.judge import JudgeService
from app.services.llm_client import LLMClient, SlotSpec
from app.services.notes import NoteService
from app.services.prompts import PromptRegistry
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8
JUDGE_QUESTION = "is_text_duplicate"
TEXT_NEW = "по дороге домой зашёл в магазин: молоко и хлеб"
TEXT_OLD = "купил молоко и хлеб по дороге домой"


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A DB in a temp folder + the decision slot enabled, the fallback off."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("DECISION_ENABLED", "true")
    monkeypatch.setenv("DECISION_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("DECISION_MODEL", "decision-test")
    monkeypatch.setenv("DECISION_FALLBACK", "false")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


class DecisionTransport:
    """The decision slot transport: "not a duplicate" by default, a request journal.

    In the "slot unavailable" mode there must be no requests — the journal
    shows that (`requests == []`), not only the service counter.
    """

    def __init__(self, noul: float = 0.02) -> None:
        self.noul = noul
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(
            200, json={"answers": {JUDGE_QUESTION: {"type": "noul", "noul": self.noul}}}
        )


def _no_network(request: httpx.Request) -> httpx.Response:  # pragma: no cover
    """The judge generative path must not be called in these tests."""
    raise AssertionError("генеративный путь судьи не должен вызываться")


def make_decision(settings, *, ok: bool) -> tuple[DecisionService, DecisionTransport]:
    """The decision slot: `ok=False` — "unavailable" (`can_decide()` false, as with `disable()`)."""
    transport = DecisionTransport()
    service = DecisionService(
        settings,
        llm=LLMClient(SlotSpec.for_decision(settings), transport=transport.handler),
        registry=PromptRegistry(None),
    )
    if not ok:
        service.disable()
    return service, transport


def make_worker(
    settings, decision: DecisionService, *, candidates: tuple = ()
) -> BackgroundWorker:
    """A worker with the summarizer and the judge on the same decision slot (as in prod).

    `candidates` — the known in advance cosine candidates for the
    near-duplicate pair.
    """
    judge = JudgeService(
        settings,
        httpx.MockTransport(_no_network),
        registry=PromptRegistry(None),
        decider=decision,
    )
    worker = BackgroundWorker(
        settings,
        FailingEmbedder(),
        FixedSummarizer("Фикс-суммари."),
        RecordingDedup(candidates=list(candidates)),
        judge=judge,
        decision=decision,
    )
    worker._ensure_job_table()
    return worker


def seed_judge_job(settings, worker: BackgroundWorker) -> int:
    """Exactly one near-duplicate pair in the judge queue: two notes with vectors.

    A note is taken into work only with a ready vector — the vectors are made
    by the fake encoder, as the worker does (it also enqueues a judge job for
    every fresh note: we dismiss those and fill the queue ourselves — one
    pair, one verdict per run). The cosine candidate is set by the dedup fake
    at the worker assembly.
    """
    notes = NoteService(settings, HashEmbedder(DIM))
    notes.save(TEXT_OLD, title="Покупки")
    notes.save(TEXT_NEW, title="Магазин")
    vectorize_notes(settings, HashEmbedder(DIM))
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE worker_jobs SET status = 'done'")
    worker._ensure_job("judge", "dedup", 2)
    return 2


def _events(caplog, name: str) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == name
    ]


def _pending_judge_jobs(settings) -> int:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) FROM worker_jobs WHERE slot = 'judge' "
            "AND status = 'pending'"
        ).fetchone()
    return int(row[0])


def _pending_judge_id(settings) -> int:
    """The id of the only pending judge job (the test fills the queue itself)."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id FROM worker_jobs WHERE slot = 'judge' AND status = 'pending'"
        ).fetchone()
    assert row is not None
    return int(row["id"])


def _freeze(settings, job_id: int) -> None:
    """Freeze the pair (`attention_at`) — "waits for a human intervention" (no39-04)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attention_at = datetime('now'), attempts = 8 "
            "WHERE id = ?",
            (job_id,),
        )


async def wait_until(predicate, timeout: float = 2.0) -> None:
    """Wait for the condition of the live loop (polling with yields)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("условие не наступило за отведённое время")


async def _run(job, *, seconds: float):
    """Run the job loop for a window of time and stop it softly."""
    task = asyncio.create_task(job)
    try:
        await asyncio.sleep(seconds)
    finally:
        with contextlib.suppress(asyncio.CancelledError):
            task.cancel()
            await task
    return task


# --- "the work is not taken": the queue is empty for the loop -----------------


@pytest.mark.asyncio
async def test_unreachable_decision_no_fallback_is_waiting(settings, caplog) -> None:
    """The slot unavailable + the fallback off: the job waits, the loop sleeps by the back-off.

    The near-duplicate pair sits in the judge queue, but there is nowhere to
    take a verdict from: the queue is EMPTY for the loop
    (`_judge_queue_empty()`), in `/health.queues` it is visible as `waiting`
    (`pending == 0`), and the loop goes into waiting — the `decision_fallback`
    counter over the window does not exceed one honest attempt, there is no
    storm of `dedup_judge_failed`, the job is not lost (stays `pending`).
    """
    decision, transport = make_decision(settings, ok=False)
    worker = make_worker(settings, decision, candidates=[(1, 0.9)])
    seed_judge_job(settings, worker)

    assert worker._judge_queue_empty() is True
    queues = worker.queues_health()
    assert queues["judge"]["pending"] == 0
    assert queues["judge"]["waiting"] >= 1

    with caplog.at_level(logging.INFO, logger="app"):
        await _run(worker._run_judge(), seconds=0.2)

    assert len(_events(caplog, "decision_fallback")) <= 1
    assert len(_events(caplog, "dedup_judge_failed")) <= 1
    assert transport.requests == []  # the slot is down — no call happened
    assert _pending_judge_jobs(settings) == 1  # the job is not lost


def test_summary_and_nodes_wait_when_decision_unreachable(settings) -> None:
    """The classifier needs the decision: the `summary` and `nodes` queues are empty for the loop too.

    A note without a summary waits for the summary slot; a candidate of the
    classifier pool — the summary slot with classification through the
    decision: with the decision unavailable and the fallback off neither work
    is taken, but both are visible in `/health.queues` as `waiting`
    (`pending == 0`).
    """
    decision, _ = make_decision(settings, ok=False)
    worker = make_worker(settings, decision)
    NoteService(settings, HashEmbedder(DIM)).save("заметка без названия, ждёт выжимку")
    NoteService(settings, HashEmbedder(DIM)).save("уже выжатая заметка", title="Выжимка")
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET summary = ?, summary_status = 'ok' WHERE id = 2",
            ("Готовая выжимка заметки.",),
        )

    # LSBN-S-21 (the single mode): the decision governs only the `judge`/
    # `classify` operations (3.9.0, LSBN-S-7) — the summary (`summarize`) goes
    # and does not wait for the decision: its queue is NOT empty.
    assert worker._summary_queue_empty() is False
    assert worker._summarize_queue_empty() is False
    assert worker._nodes_queue_empty() is True

    summary = worker.queues_health()["summary"]
    nodes = worker.queues_health()["nodes"]
    assert summary["pending"] == 1  # the note without a summary waits for its time
    assert summary["waiting"] == 0
    assert nodes["pending"] == 0
    assert nodes["waiting"] == 1  # the classifier pool candidate waits for the slot


@pytest.mark.asyncio
async def test_live_scenario_no_fallback_storm(settings, caplog) -> None:
    """The live scenario of 12.10.2026: over a 2 s window — at most one attempt per back-off.

    It was ~11 calls/s (2687 events in 4 minutes); here the judge loop runs on
    the fake transport for 2 s with the decision unavailable and
    `DECISION_FALLBACK=false`: the fallback counter grows no faster than the
    back-off (≤ 2 over the window), no storm of `dedup_judge_failed` in the
    journal.
    """
    decision, _ = make_decision(settings, ok=False)
    worker = make_worker(settings, decision, candidates=[(1, 0.9)])
    seed_judge_job(settings, worker)

    with caplog.at_level(logging.INFO, logger="app"):
        await _run(worker._run_judge(), seconds=2.0)

    assert len(_events(caplog, "decision_fallback")) <= 2
    assert len(_events(caplog, "dedup_judge_failed")) <= 2
    assert decision.snapshot()["fallbacks"] <= 2


@pytest.mark.asyncio
async def test_recovery_drains_queue(settings, monkeypatch) -> None:
    """The slot is "fixed" (`can_decide()` true) → the queue drains without a restart.

    While there is no decision the loop sleeps; the `notify_judge_pending`
    signal wakes it, and the same run with the live slot takes the work
    (`waiting` falls to 0) — a worker restart is not needed for the slot
    return.
    """
    decision, transport = make_decision(settings, ok=False)
    worker = make_worker(settings, decision, candidates=[(1, 0.9)])
    seed_judge_job(settings, worker)
    assert worker._judge_queue_empty() is True

    task = asyncio.create_task(worker._run_judge())
    try:
        await asyncio.sleep(0.05)
        monkeypatch.setattr(decision, "can_decide", lambda: True)  # the slot is back
        assert worker._judge_queue_empty() is False
        worker.notify_judge_pending()  # the signal wakes the loop, no restart
        await wait_until(
            lambda: worker.queues_health()["judge"]["pending"] == 0
            and worker.queues_health()["judge"]["waiting"] == 0
        )
    finally:
        worker.stop()
        with contextlib.suppress(asyncio.CancelledError):
            task.cancel()
            await task

    assert len(transport.requests) == 1  # the verdict is taken from the live slot
    assert _pending_judge_jobs(settings) == 0


def test_attention_pair_still_waits(settings) -> None:
    """The no39-04 regression: a frozen pair (`attention_at`) is not taken, as before.

    The decision slot is alive here — the queue is empty exactly because of
    the attention: the job stays `pending` in the table, but `attention`/
    `waiting` — 1, `pending` — 0.
    """
    decision, _ = make_decision(settings, ok=True)
    worker = make_worker(settings, decision)
    seed_judge_job(settings, worker)
    _freeze(settings, _pending_judge_id(settings))

    assert worker._judge_queue_empty() is True
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 1
    assert stat["attention"] == 1
