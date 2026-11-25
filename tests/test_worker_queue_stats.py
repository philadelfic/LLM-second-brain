"""The queues with unavailable models: pending/waiting/attention (№39, 3.2.0).

Architecture §6.9/§13.9: `pending` — only the work the loop can take
RIGHT NOW; `waiting` — deferred by the slot/readiness; `attention` — waits for a human.
With an open slot outage all the current work moves to `waiting`
(`pending=0`), and the queue for the loop becomes empty — otherwise the deferred
job drives the back-off loop into a busy-loop (lsbdef-0008). A unit without a network.

3.3.1 (LSBN-S-3): `oldest_pending_sec` — the age of the oldest work waiting
for execution (pending OR waiting): with a slot outage the waiting age is visible,
null — only when both categories are empty.

3.4.1 (LSBN-T-29): the snapshots are two-component — `queue_stat` in the job gives the RAW
snapshot (its own waiting/attention computations are untouched), and the transfer
pending → waiting with a blocked slot is done by the frame: `is_gated` →
`gated_queue_stat` in `queues_health` (and in the `queue_waiting` event). Therefore
the gated states are checked here through `worker.queues_health()`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _ts(seconds_ago: int) -> str:
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _backdate(settings, table: str, row_id: int, seconds_ago: int) -> None:
    """Age a table row (the pattern of test_worker_queues): the determinism of the age."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            f"UPDATE {table} SET updated_at = ?, created_at = ? WHERE id = ?",
            (_ts(seconds_ago), _ts(seconds_ago), row_id),
        )


def make_worker(settings, embedding=None) -> BackgroundWorker:
    return BackgroundWorker(
        settings,
        embedding if embedding is not None else HashEmbedder(DIM),
        FixedSummarizer("Фикс-суммари."),
    )


def _judge_job_ids(settings) -> list[int]:
    with session(settings) as conn:
        return [int(row["id"]) for row in conn.execute(
            "SELECT id FROM worker_jobs WHERE slot = 'judge' ORDER BY id"
        ).fetchall()]


def _freeze(monkeypatch, start: float = 1000.0) -> dict:
    clock = {"t": start}
    monkeypatch.setattr("app.services.slot_breaker.time.time", lambda: clock["t"])
    return clock


def test_judge_waiting_and_attention(settings) -> None:
    """The pending work without attention — in pending; with attention — in attention/waiting."""
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    worker._create_job("judge", "dedup", 2)
    attention_id, pending_id = _judge_job_ids(settings)
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attention_at = ? WHERE id = ?",
            (_ts(0), attention_id),
        )

    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 1          # only the work without attention is taken
    assert stat["attention"] == 1        # the frozen one waits for a human
    assert stat["waiting"] == 1          # exactly the frozen one is deferred for the judge
    assert stat["oldest_pending_sec"] is not None
    assert pending_id != attention_id


def test_queue_empty_ignores_attention(settings) -> None:
    """A single attention job: the queue of the judge for the loop is empty (no busy-loop)."""
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    (job_id,) = _judge_job_ids(settings)
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attention_at = ? WHERE id = ?",
            (_ts(0), job_id),
        )

    assert worker._judge_queue_stat()["pending"] == 0
    assert worker._judge_queue_empty() is True


def test_paused_slot_moves_pending_to_waiting(settings, monkeypatch) -> None:
    """The outage is open: the raw snapshot is as is, the frame moves pending → waiting."""
    _freeze(monkeypatch)
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    worker._create_job("judge", "dedup", 2)
    assert worker._judge_queue_stat()["pending"] == 2  # the raw one — the job does not gate

    worker._breakers["judge"].note_failure(SlotOutcome.AUTH)  # the outage is open
    assert worker._judge_queue_stat()["pending"] == 2  # the raw one did not change
    stat = worker.queues_health()["judge"]  # the frame applies gated_queue_stat
    assert stat["pending"] == 0
    assert stat["waiting"] == 2  # all the current work — waiting for the slot
    assert worker._judge_queue_empty() is True  # the loop does not spin in vain


def test_vector_queue_waits_on_embedding_break(settings, monkeypatch) -> None:
    """An embedding outage: the vector queue waits for the slot (pending=0, waiting=1)."""
    _freeze(monkeypatch)
    NoteService(settings, FailingEmbedder()).save("заметка ждёт кодировщик")
    worker = make_worker(settings, FailingEmbedder())

    assert worker.queues_health()["vector"]["pending"] == 1
    # LSBN-S-21: the breaker of the vectorization operation — `embed`.
    worker._breakers["embed"].note_failure(SlotOutcome.AUTH)
    stat = worker.queues_health()["vector"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 1


# --- 3.3.1 (LSBN-S-3): the waiting age is visible and with a slot outage -------------


def test_vector_age_survives_embedding_break(settings, monkeypatch) -> None:
    """The acceptance of LSBN-S-3 p.1: with an embedding outage the age of the oldest is visible.

    With an open outage and a non-empty waiting `oldest_pending_sec` — an int ≥
    the aged value (a tolerance of ±1 s, as in `_assert_stat`), and not null; after
    the outage is closed the work returns to pending with an age of the same order.
    """
    _freeze(monkeypatch)
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая заметка в разрыве слота")
    notes.save("вторая заметка в разрыве слота")
    _backdate(settings, "notes", 1, 120)  # the oldest waits 120 s
    worker = make_worker(settings, FailingEmbedder())

    worker._breakers["embed"].note_failure(SlotOutcome.AUTH)  # the outage is open
    stat = worker.queues_health()["vector"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 2
    assert isinstance(stat["oldest_pending_sec"], int)
    assert stat["oldest_pending_sec"] >= 119

    worker._breakers["embed"].note_success()  # the outage is closed
    stat = worker.queues_health()["vector"]
    assert stat["pending"] == 2
    assert stat["waiting"] == 0
    assert isinstance(stat["oldest_pending_sec"], int)
    assert stat["oldest_pending_sec"] > 0  # the work is the same — the age order is the same


def test_queues_health_empty_db_age_is_null(settings) -> None:
    """The acceptance of LSBN-S-3 p.2 (a regression): an empty queue — the age is null.

    On a clean DB (the skill seed is removed — it is the pending of the areas area) all the queues
    are zero, `oldest_pending_sec is None`: null ⇔ there is no work neither in pending,
    nor in waiting (the reference is `test_queues_health_empty_queues_are_null`).
    The `migration` queue (M2 3.4.0) — has its own snapshot form (3 keys, without
    waiting: pending/oldest_pending_sec/attention), the age is null there too.
    """
    clear_seeded_skills(settings)
    queues = make_worker(settings).queues_health()
    # LSBN-S-21: in the single mode the snapshot of the queues has also the keys
    # of the OPERATIONS (3.9.0, LSBN-S-15).
    assert set(queues) == {
        "vector", "summary", "judge", "areas", "links", "nodes", "migration",
        "summarize", "title", "merge", "classify", "embed",
    }
    for name, stat in queues.items():
        assert stat == (
            {"pending": 0, "oldest_pending_sec": None, "attention": 0}
            if name == "migration"
            else {
                "pending": 0, "oldest_pending_sec": None,
                "waiting": 0, "attention": 0,
            }
        )


def test_judge_attention_only_age_visible(settings, monkeypatch) -> None:
    """The acceptance of LSBN-S-3 p.4: attention-only with a live slot — the age is visible.

    The age of the judge is counted over ALL the pending jobs (the attention work also waits
    for execution): without the removal of the attention filter the state `pending=0,
    waiting>0` with a live slot would give null contrary to the definition. The judge
    outage preserves the age through the gate (the same work in waiting).
    """
    _freeze(monkeypatch)
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    (job_id,) = _judge_job_ids(settings)
    _backdate(settings, "worker_jobs", job_id, 90)  # the work was created 90 s ago
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attention_at = ? WHERE id = ?",
            (_ts(0), job_id),
        )

    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 1
    assert stat["attention"] == 1
    assert isinstance(stat["oldest_pending_sec"], int)
    assert stat["oldest_pending_sec"] >= 89

    worker._breakers["judge"].note_failure(SlotOutcome.AUTH)  # the judge outage
    stat = worker.queues_health()["judge"]
    assert stat["pending"] == 0
    assert stat["waiting"] == 1
    assert stat["attention"] == 1
    assert isinstance(stat["oldest_pending_sec"], int)
    assert stat["oldest_pending_sec"] >= 89  # the age is the same — the work is the same
