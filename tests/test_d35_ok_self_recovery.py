"""D-35 / QA-6: the per-operation `ok` after an outage (3.10.0).

    The QA-6 live probe (S-20 re-acceptance, §5): a `summarize` outage for
    10+ minutes with work in the queue, then the channel is back — the note
    gets its summary, but `slots.summarize.ok` stays `false` for 600+ s.
    The step file asks to classify the cause BEFORE any fix:

    (a) a successful call does not update the operation's trace — REFUTED:
        `_log_slot_call` records `_operation_last_ok[operation] = True` and
        `_operation_ok` reads that trace first (the D-32 residue);
    (b) the flag reads the breaker's state — REFUTED: the breaker state is
        only the pre-first-attempt fallback;
    (c) the call is not made at all — CONFIRMED as the mechanism of the
        600+ s: an `unavailable` outage never opens the breaker
        (`paused_until` stays empty — as QA saw), so the probe machinery
        never engages and the only retry scheduler is the JOB LOOP's
        back-off ladder (30 → x2 → 900 s cap). The first post-recovery
        attempt — and with it the `ok=true` flip — waits out the grown
        interval. That pacing is the DESIGNED loop/back-off semantics
        (canon: the pause grows 30 s → x2 → 15 min; `slot_breaker.py`:
        "UNAVAILABLE/TIMEOUT never open a break — waiting is a normal
        state, handled by the loop's back-off"; D-23 accepted the
        ladder-paced recovery). Shortening it is a change of that
        semantics, not of a flag computation — the step returns
        NEEDS_DESIGN for it.

    These tests pin the flag-level facts of that classification: the flags
    self-recover within ONE successful call (no 640 s wait), and a dead
    channel keeps the exponential ladder with no breaker pause.

    The unit drives the summarize run the way `run_loop` does — the gate
    (`_slot_gate`) plus the batch (`_process_summarize`), with
    `BackoffState` for the ladder. The framework side (a productive run
    resets the interval, an empty one grows it) is covered by
    `tests/test_jobs.py` and is not duplicated here.
"""

from __future__ import annotations

import pytest
from fakes import (
    FixedClassifier,
    HashEmbedder,
    ScriptedJudge,
    clear_seeded_skills,
    fake_meta,
)

from app.config import get_settings
from app.services.jobs import BackoffState, next_interval
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.summary import SummaryError, SummaryResult
from app.services.worker import BackgroundWorker
from app.storage.db import init_db

DIM = 8
INTERVAL_SEC = 30


class QuietPromoter:
    """The promotion trigger's stand-in: the run does nothing."""

    def run(self, *args, **kwargs) -> None:
        return None


class ScriptedSummarizer:
    """A summarizer that fails N times with UNAVAILABLE, then answers.

    The outage shape of the QA-6 probe: the operation's proxy container is
    stopped — the call dies with a connection error, the outcome is
    `unavailable` (the transient class).
    """

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0
        self.last_attempt_ok: bool | None = None

    def summarize(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        self.calls += 1
        if self.calls <= self.failures:
            self.last_attempt_ok = False
            raise SummaryError("канал закрыт", outcome=SlotOutcome.UNAVAILABLE)
        self.last_attempt_ok = True
        return SummaryResult(
            text="Короткая выжимка одной строкой.",
            meta=fake_meta("summary", "summarize"),
        )

    def title(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        self.last_attempt_ok = True
        return SummaryResult(text="Тайтл", meta=fake_meta("summary", "title"))

    def probe(self) -> str:
        return "ok"

    def close(self) -> None:
        return None


def _worker(tmp_path, monkeypatch: pytest.MonkeyPatch, failures: int) -> tuple[
    BackgroundWorker, ScriptedSummarizer
]:
    """A worker with the scripted summarizer and one pending note."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.delenv("SLOT_MODEL", raising=False)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    summarizer = ScriptedSummarizer(failures)
    worker = BackgroundWorker(
        settings,
        HashEmbedder(DIM),
        summarizer,
        judge=ScriptedJudge(),
        classifier=FixedClassifier(),
        promoter=QuietPromoter(),
        decision=None,
    )
    NoteService(settings).save("Текст заметки длиннее порога короткой выжимки. " * 3)
    return worker, summarizer


def _ladder_run(worker: BackgroundWorker, backoff: BackoffState) -> int:
    """One loop iteration the way `run_loop` serves it: the gate, the batch,
    then the ladder step for a non-productive run."""
    gate = lambda: worker._slot_gate(  # noqa: E731
        worker._operation_slot("summarize"), "summarize"
    )
    processed = asyncio_run_process(worker) if gate() else 0
    if processed > 0:
        backoff.interval = float(INTERVAL_SEC)  # run_loop: progress resets
    else:
        backoff.grow(INTERVAL_SEC)  # run_loop: 0 is not progress
    return processed


def asyncio_run_process(worker: BackgroundWorker) -> int:
    """One synchronous run of the summarize batch."""
    import asyncio

    return asyncio.run(worker._process_summarize())


def test_after_outage_one_success_reopens_the_flag(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The channel dies for several attempts, then answers: `ok=true` lands
    within ONE successful call — the flag waits out no grown interval."""
    worker, summarizer = _worker(tmp_path, monkeypatch, failures=3)
    backoff = BackoffState(start_sec=INTERVAL_SEC)

    ladder: list[float] = []
    for _ in range(3):
        assert _ladder_run(worker, backoff) == 0
        ladder.append(backoff.interval)

    # The outage as QA saw it: the flag is down, the ladder grew, the
    # breaker NEVER opened (`unavailable` is transient — no pause, no probe).
    health = worker.slots_health()["summarize"]
    assert health["ok"] is False
    assert health["last_outcome"] == "unavailable"
    assert health["paused_until"] is None
    assert ladder == [60.0, 120.0, 240.0]  # the grown ladder: 30 -> x2 ...

    # The channel recovers. ONE call — not the 640 s of the grown ladder —
    # reopens every surface.
    summarizer.failures = 0
    assert _ladder_run(worker, backoff) == 1  # the note got its summary

    health = worker.slots_health()["summarize"]
    assert health["ok"] is True  # the operation's own trace (D-32)
    assert worker._summarizer.last_attempt_ok is True  # /health.summarizer_ok
    assert backoff.interval == float(INTERVAL_SEC)  # the ladder is reset
    assert health["paused_until"] is None  # still no breaker pause
    # The breaker's failure marker is KEPT by the documented design
    # (`SlotBreaker.note_success`: "last_outcome is kept"; the SlotStat
    # contract: "the last FAILURE's outcome") — the visible gap of the
    # "success closes" trio, a design question, not a flag computation.
    assert health["last_outcome"] == "unavailable"


def test_dead_channel_keeps_the_ladder_and_never_pauses(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the channel is really down, every run stays unproductive, the
    ladder grows to the cap, and no breaker pause ever engages."""
    worker, _summarizer = _worker(tmp_path, monkeypatch, failures=100)
    backoff = BackoffState(start_sec=INTERVAL_SEC)

    for _ in range(6):
        before = backoff.interval
        assert _ladder_run(worker, backoff) == 0
        assert backoff.interval == next_interval(before, INTERVAL_SEC)

    # The cap (app/services/jobs.py: MAX_INTERVAL_SEC) — the "не долбится"
    # contract of the canon; the retries stop accelerating.
    assert backoff.interval == 900.0

    health = worker.slots_health()["summarize"]
    assert health["ok"] is False
    assert health["last_outcome"] == "unavailable"
    assert health["paused_until"] is None
    breaker = worker._breakers["summarize"].snapshot()
    assert breaker["state"] == "closed"
    assert breaker["failures"] == 0  # transient outcomes never count
