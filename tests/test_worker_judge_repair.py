"""The judge pair carrier on the repair cycle (release 3.10.0, P-19 stage 2).

AC-40.15 (the worker part): an invalid verdict twice without progress — the
PAIR row is frozen for attention after the SECOND call (no attempt counter,
FR-40.15); a runaway — attention after ONE call; a frozen pair does not break
the neighbouring jobs (design §4.5, spec 6.5).
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    RecordingDedup,
)

from app.config import get_settings
from app.services.judge import JudgeService
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

INVALID = "Не могу определить, разные ли тексты."
VALID = "**NOT DUPLICATE**"


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("JUDGE_PROVIDER", "ollama")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def records(caplog, event: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if getattr(r, "event", None) == event]


class Script:
    """An ollama chat transport answering `contents` in order (the last repeats)."""

    def __init__(self, contents: list[str], *, done_reason: str = "stop") -> None:
        self.contents = contents
        self.done_reason = done_reason
        self.calls = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        index = min(self.calls, len(self.contents) - 1)
        self.calls += 1
        return httpx.Response(
            200,
            json={
                "model": "m",
                "message": {"role": "assistant", "content": self.contents[index]},
                "done": True,
                "done_reason": self.done_reason,
            },
        )


class TimeoutScript(Script):
    """The FIRST call hangs past the read deadline (httpx raises); the rest answer."""

    def __init__(self, contents: list[str]) -> None:
        super().__init__(contents)
        self.timed_out = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        if not self.timed_out:
            self.timed_out = True
            self.calls += 1
            raise httpx.ReadTimeout(
                "scripted: the read deadline passed", request=request
            )
        return super().handler(request)


def build_worker(settings, script: Script) -> BackgroundWorker:
    judge = JudgeService(
        settings, transport=httpx.MockTransport(script.handler)
    )
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("Ф."),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    worker._ensure_job_table()
    return worker


def judge_jobs(settings) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, note_id, status, attempts, attention_at, last_outcome, "
            "payload FROM worker_jobs WHERE slot = 'judge' AND kind = 'dedup' "
            "ORDER BY id"
        ).fetchall()


def seed(settings, count: int) -> None:
    notes = NoteService(settings, FailingEmbedder())
    for i in range(count):
        notes.save(f"заметка {i} про судьбу дедупа")


def test_invalid_twice_freezes_the_pair_after_the_second_call(
    settings, caplog
) -> None:
    """No marker twice → `no_progress`: attention right away, two calls only."""
    seed(settings, 2)
    script = Script([INVALID])
    worker = build_worker(settings, script)
    assert worker.process_pending() == 2
    with caplog.at_level(logging.INFO, logger="app"):
        worker.process_judge_pending()
    assert script.calls == 2
    jobs = judge_jobs(settings)
    frozen = [row for row in jobs if row["attention_at"] is not None]
    assert len(frozen) == 1
    job = frozen[0]
    assert job["note_id"] == 2
    assert job["status"] == "pending"
    assert job["attention_at"] is not None
    assert job["last_outcome"] == "no_progress"
    # the freeze does not count attempts (FR-40.15): the ceiling is set at once
    assert job["attempts"] == settings.slot_max_attempts
    payload = json.loads(job["payload"])
    assert payload["reason"] == "no_progress"
    assert payload["kind"] == "bad_marker"
    assert payload["rounds"] == 2
    # the pair identity survives the payload merge
    assert payload["candidate_id"] == 1
    events = records(caplog, "job_attention")
    assert len(events) == 1
    assert events[0].outcome == "no_progress"
    assert events[0].slot == "judge"
    # a frozen pair is not picked again: no more model calls
    worker.process_judge_pending()
    assert script.calls == 2


def test_runaway_freezes_the_pair_after_one_call(settings, caplog) -> None:
    """`length` without a sent limit → attention, the answer is not checked."""
    seed(settings, 2)
    script = Script(["**NOT DUPLICATE** but cut"], done_reason="length")
    worker = build_worker(settings, script)
    assert worker.process_pending() == 2
    with caplog.at_level(logging.INFO, logger="app"):
        worker.process_judge_pending()
    assert script.calls == 1
    jobs = judge_jobs(settings)
    frozen = [row for row in jobs if row["attention_at"] is not None]
    assert len(frozen) == 1
    job = frozen[0]
    assert job["note_id"] == 2
    assert job["last_outcome"] == "runaway"
    payload = json.loads(job["payload"])
    assert payload["reason"] == "runaway"
    assert payload["rounds"] == 1
    assert payload["kind"] is None
    events = records(caplog, "job_attention")
    assert len(events) == 1
    assert events[0].outcome == "runaway"


def test_a_frozen_pair_does_not_break_the_neighbours(settings, caplog) -> None:
    """The second job is judged normally after the first pair is quarantined."""
    seed(settings, 3)
    script = Script([INVALID, INVALID, VALID])
    worker = build_worker(settings, script)
    assert worker.process_pending() == 3
    with caplog.at_level(logging.INFO, logger="app"):
        done = worker.process_judge_pending()
    assert script.calls == 3
    jobs = judge_jobs(settings)
    # note 1 has no earlier candidates (its job is released without a call);
    # note 2 is frozen; note 3 is judged normally.
    assert len(jobs) == 3
    frozen = [row for row in jobs if row["attention_at"] is not None]
    assert len(frozen) == 1
    assert frozen[0]["note_id"] == 2
    assert frozen[0]["status"] == "pending"
    neighbour = [row for row in jobs if row["note_id"] == 3][0]
    assert neighbour["status"] == "done"
    assert neighbour["attention_at"] is None
    assert done == 2  # the sibling job and the empty one finished
    assert len(records(caplog, "job_attention")) == 1
    assert len(records(caplog, "dedup_judge_failed")) == 1


def test_timeout_freezes_the_pair_and_releases_the_batch(settings, caplog) -> None:
    """M-3: a hard timeout — ONE call, the PAIR row is frozen for attention
    (`timeout`), the batch is released: the sibling job stays `pending` and is
    picked up on the next pass."""
    seed(settings, 3)
    script = TimeoutScript(["**NOT DUPLICATE**"])
    worker = build_worker(settings, script)
    assert worker.process_pending() == 3
    with caplog.at_level(logging.INFO, logger="app"):
        worker.process_judge_pending()
    assert script.calls == 1
    jobs = judge_jobs(settings)
    frozen = [row for row in jobs if row["attention_at"] is not None]
    assert len(frozen) == 1
    job = frozen[0]
    assert job["note_id"] == 2
    assert job["status"] == "pending"
    assert job["last_outcome"] == "timeout"
    assert job["attempts"] == settings.slot_max_attempts
    payload = json.loads(job["payload"])
    assert payload["reason"] == "timeout"
    assert payload["rounds"] == 1
    events = records(caplog, "job_attention")
    assert len(events) == 1
    assert events[0].outcome == "timeout"
    # the batch is released: the sibling job stays pending
    sibling = [row for row in jobs if row["note_id"] == 3][0]
    assert sibling["status"] == "pending"
    assert sibling["attention_at"] is None
    # ... and the next pass processes it
    with caplog.at_level(logging.INFO, logger="app"):
        worker.process_judge_pending()
    jobs = judge_jobs(settings)
    sibling = [row for row in jobs if row["note_id"] == 3][0]
    assert sibling["status"] == "done"
    assert sibling["attention_at"] is None
    assert script.calls == 2
