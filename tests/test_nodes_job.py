"""lsb-0011: the `nodes` job — the `default` sweep and the reclassification after a merge.

The background `nodes` job sweeps the accumulated `default`: notes with a
ready markup (`hint_path` + `confidence` not below the auto-move threshold)
move WITHOUT a model call (the fast pool); notes without a markup but with a
ready summary are marked by the classifier (the classifier pool) within the
hard `JOB_NODES_CLASSIFIER_BUDGET`. A node absent from the registry is not
created (that is the promotion work — the `hint_unknown` event). The
`node_order_at` marker is an anti-loop: it is set at any sweep outcome, reset
by a `text`/`title` edit and by a merge.

lsb-0012: after a successful duplicate merge a `reclass` job is enqueued
(`worker_jobs(slot='nodes')`) and the `nodes` loop is woken by an event —
the merged note gets its node AGAIN (and is never demoted to `default`); a
job waiting for a ready summary stays pending and is not counted as a
progress. The units run on the host: the markup/summary are set by a direct
SQL, the classifier — a fake mock.

The move mechanics is one function `_apply_node_order`: the existing
classification path after summarization reuses it (the regression —
test_worker_classify).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest
from fakes import (
    FailingEmbedder,
    FailingSummarizer,
    FixedClassifier,
    FixedSummarizer,
    HashEmbedder,
)

from app.config import Settings, get_settings
from app.services.classifier import Classification
from app.services.jobs import BackoffState, build_job_specs, run_loop
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.worker import NODES_JOB, BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The schema on a test DB; the dimension 8 — the models do not take part in the sweep."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def make_worker(
    settings: Settings, classifier=None, promoter=None
) -> BackgroundWorker:
    """A worker with a summarizer: the registry holds all the jobs (including `nodes`)."""
    return BackgroundWorker(
        settings,
        HashEmbedder(DIM),
        FixedSummarizer("Фикс."),
        classifier=classifier,
        promoter=promoter,
    )


def nodes_spec(worker: BackgroundWorker, settings: Settings):
    """The `nodes` job spec from the framework registry."""
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    return specs[NODES_JOB]


def _run(spec) -> int:
    """One job run (its `process` is async: a synchronous SQL in a thread)."""
    return asyncio.run(spec.process())


def _ts(seconds_ago: int) -> str:
    """An ISO-8601 UTC stamp "N seconds ago" — the way the tables write it."""
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


async def _wait_until(predicate, timeout: float = 1.0) -> None:
    """Wait for the condition of the live loop (polling with yields)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("условие не наступило за отведённое время")


def patch_wait_event_timeout(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """An instant event wait timeout with a record of the requested pauses.

    The "by interval + an event" shape waits `wait_for(event.wait(),
    timeout)`: a real timeout (3600 s) would outlive the test — the wait is
    replaced by an instant `TimeoutError`, the pause is recorded, the loop
    grows the back-off.
    """
    delays: list[float] = []

    async def spy(awaitable, timeout=None, *args: object, **kwargs: object):
        awaitable.close()  # we do not await the event.wait() coroutine — as at a timeout
        delays.append(float(timeout))
        raise asyncio.TimeoutError

    monkeypatch.setattr(asyncio, "wait_for", spy)
    return delays


def _seed(settings: Settings, rows: list[tuple]) -> None:
    """Default notes by a direct SQL: (id, text, hint_path, confidence, updated_at)."""
    with session(settings) as conn, transaction(conn):
        for note_id, text, hint_path, confidence, updated_at in rows:
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, hint_path, "
                "confidence, updated_at) VALUES (?, ?, ?, 'default', ?, ?, ?)",
                (note_id, f"Заметка {note_id}", text, hint_path, confidence, updated_at),
            )


def _seed_unmarked(settings: Settings, rows: list[tuple]) -> None:
    """Notes without a markup by a direct SQL: (id, text, namespace, summary_status).

    `title` = "Note N"; `summary` = "Summary N" only at the `ok` status —
    empty at the summarization wait (that is how `merge_pair` writes them).
    """
    with session(settings) as conn, transaction(conn):
        for note_id, text, namespace, summary_status in rows:
            conn.execute(
                "INSERT INTO notes (id, title, text, namespace, summary, "
                "summary_status, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    note_id,
                    f"Заметка {note_id}",
                    text,
                    namespace,
                    f"Сводка {note_id}" if summary_status == "ok" else "",
                    summary_status,
                    _ts(0),
                ),
            )


def _jobs(settings: Settings, slot: str = NODES_JOB) -> list:
    """The queue rows of the slot (`worker_jobs`) — the order by id.

    LSBN-S-21: a job row carries the OPERATION name (`classify` — the
    reclassification), not the slot group name; we read both values.
    """
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, kind, note_id, status FROM worker_jobs "
            "WHERE slot IN (?, 'classify') ORDER BY id",
            (slot,),
        ).fetchall()


def _row(settings: Settings, note_id: int):
    with session(settings) as conn:
        return conn.execute(
            "SELECT namespace, hint_path, confidence, classified_at, "
            "node_order_at, vector_status FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()


def _node_order_records(caplog) -> list:
    """The `node_order` events from the job journal (FR-4.2)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "node_order"
    ]


# --- the registration and the schedule from the environment ---------------------


def test_nodes_job_is_registered(settings: Settings) -> None:
    """The job is registered by a spec: the queue, the interval, the batch, the shape, the snapshot."""
    spec = nodes_spec(make_worker(settings), settings)
    assert spec.queue == NODES_JOB
    assert spec.interval_sec == 3600 == settings.job_nodes_interval_sec
    assert spec.batch == 20 == settings.job_nodes_batch
    assert spec.enabled is True
    # The shape "by interval + the `nodes` event + a queue recheck"
    # (lsb-0012, pool 6 since 2026-09-20): the `nodes` signal wakes the loop
    # right after a merge, and `queue_empty` closes the lost wakeup window —
    # a takeable job does not wait for the interval.
    assert spec.wait_event is not None
    assert spec.queue_empty is not None
    assert spec.queue_stat is not None  # the queue snapshot for /health
    assert settings.job_nodes_classifier_budget == 10  # the model budget


def test_job_env_overrides_schedule(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The four job envs (FR-1.1/FR-1.2): the interval/the batch/the budget/the disable."""
    monkeypatch.setenv("JOB_NODES_INTERVAL_SEC", "45")
    monkeypatch.setenv("JOB_NODES_BATCH", "7")
    monkeypatch.setenv("JOB_NODES_CLASSIFIER_BUDGET", "5")
    monkeypatch.setenv("JOB_NODES_ENABLED", "false")
    get_settings.cache_clear()
    overridden = get_settings()
    spec = nodes_spec(make_worker(overridden), overridden)
    assert spec.interval_sec == 45
    assert spec.batch == 7
    assert overridden.job_nodes_classifier_budget == 5
    assert spec.enabled is False


# --- the fast pool: a move without a model --------------------------------------


def test_known_hint_moves_without_classifier(settings: Settings) -> None:
    """A hint_path exists, the node is registered → a move without a single model call."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "заметка про работу", "work", 0.95, _ts(0))])
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    assert _run(spec) == 1
    row = _row(settings, 1)
    assert row["namespace"] == "work"  # the move by the ready markup
    assert row["vector_status"] == "pending"  # a re-encoding into the new partition
    assert row["classified_at"] is not None  # the markup did not change by value
    assert row["node_order_at"] is not None  # the sweep marker is set
    assert classifier.calls == []  # the classifier was never called


def test_unknown_hint_kept_and_node_not_created(settings: Settings, caplog) -> None:
    """A hint_path to an unregistered node → kept/hint_unknown, the node is not created."""
    _seed(settings, [(1, "специфичная тема без узла", "work/newleaf", 0.9, _ts(0))])
    spec = nodes_spec(make_worker(settings), settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1
    row = _row(settings, 1)
    assert row["namespace"] == "default"  # we do not move it
    assert row["node_order_at"] is not None  # the marker is set (the anti-loop)
    assert NamespaceService(settings).exists("work") is False  # the node is not created
    records = _node_order_records(caplog)
    assert len(records) == 1
    assert records[0].job == NODES_JOB
    assert records[0].source == "sweep"
    assert records[0].outcome == "kept"
    assert records[0].reason == "hint_unknown"
    assert records[0].note_id == 1


def test_low_confidence_not_in_fast_pool(settings: Settings, caplog) -> None:
    """A confidence below the auto-move threshold → the note does not get into the sweep pool."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "неуверенная заметка", "work", 0.5, _ts(0))])
    spec = nodes_spec(make_worker(settings), settings)

    assert _run(spec) == 0
    assert _row(settings, 1)["namespace"] == "default"
    assert _row(settings, 1)["node_order_at"] is None  # not swept — no marker
    assert _node_order_records(caplog) == []


# --- the guard: an operator move in flight --------------------------------------


def test_operator_move_not_overwritten(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """The namespace changed between the decision and the UPDATE → rowcount 0 → kept/node_changed."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    NamespaceService(settings).create("other", "Другие заметки.")
    _seed(
        settings,
        [(1, "заметка, которую оператор уложил в полёте", "work", 0.95, _ts(0))],
    )
    worker = make_worker(settings)
    spec = nodes_spec(worker, settings)

    real_target = worker._auto_move_target  # the bound method before the substitution

    def mid_move(result):
        # The operator moves the note between the decision and the UPDATE.
        NoteService(settings, FailingEmbedder()).update(1, namespace="other")
        return real_target(result)

    monkeypatch.setattr(worker, "_auto_move_target", mid_move)
    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    assert _row(settings, 1)["namespace"] == "other"  # the background did not override the operator
    records = _node_order_records(caplog)
    assert len(records) == 1
    assert records[0].outcome == "kept"
    assert records[0].reason == "node_changed"


# --- the anti-loop and the budget ------------------------------------------------


def test_swept_note_not_reselected_and_edit_returns_it(settings: Settings) -> None:
    """A kept note does not eat the budget again; a text edit returns it."""
    _seed(settings, [(1, "заметка с неизвестным hint", "work/newleaf", 0.9, _ts(0))])
    spec = nodes_spec(make_worker(settings), settings)

    assert _run(spec) == 1
    assert _row(settings, 1)["node_order_at"] is not None
    assert _run(spec) == 0  # a swept one (including a kept one) is not selected again

    # A text edit resets the sweep marker (together with the grooming markup).
    NoteService(settings, FailingEmbedder()).update(1, "обновлённый текст заметки")
    assert _row(settings, 1)["node_order_at"] is None
    # A re-markup (as the classifier would do) returns it into the selection.
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET hint_path = 'work/newleaf', confidence = 0.9 WHERE id = 1"
        )
    assert _run(spec) == 1


def test_budget_limits_per_run_and_continues_backlog(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At most JOB_NODES_BATCH processed per run; the backlog continues."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    monkeypatch.setenv("JOB_NODES_BATCH", "2")
    monkeypatch.setenv("JOB_NODES_CLASSIFIER_BUDGET", "2")
    get_settings.cache_clear()
    overridden = get_settings()
    _seed(
        overridden,
        [
            (1, "старая", "work", 0.95, _ts(300)),
            (2, "средняя", "work", 0.95, _ts(200)),
            (3, "свежая", "work", 0.95, _ts(100)),
        ],
    )
    spec = nodes_spec(make_worker(overridden), overridden)
    assert spec.batch == 2

    assert _run(spec) == 2  # three notes in the queue — the batch cap holds
    assert _row(overridden, 3)["namespace"] == "work"  # the fresh ones first
    assert _row(overridden, 2)["namespace"] == "work"
    assert _row(overridden, 1)["namespace"] == "default"
    assert _run(spec) == 1  # the rest is swept by the next run
    assert _row(overridden, 1)["namespace"] == "work"
    assert _run(spec) == 0  # the backlog is empty


# --- the run order: the promotion before the sweep -------------------------------


class _CreatingPromoter:
    """A fake promotion: during the run it creates a node and reports it."""

    def __init__(self, settings: Settings, path: str) -> None:
        self._settings = settings
        self._path = path
        self.calls = 0

    def run(self, **kwargs) -> dict:
        # LSBN-S-21: in the single mode the promotion is called with the
        # operation flags (`judge_enabled`, `describe_enabled`).
        self.calls += 1
        NamespaceService(self._settings).create(self._path, "Рабочие заметки.")
        return {"created": [self._path], "merged": [], "rejected": []}


class _FailingPromoter:
    """A fake promotion failure: run() falls — the sweep still works (FR-3.2)."""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, **kwargs) -> dict:
        # LSBN-S-21: in the single mode the promotion is called with the operation flags.
        self.calls += 1
        raise RuntimeError("promotion boom")


def test_promotion_runs_before_sweep(settings: Settings) -> None:
    """A node created by the promotion in the same run is already visible to the sweep (FR-3.1)."""
    _seed(settings, [(1, "заметка про работу", "work", 0.95, _ts(0))])
    promoter = _CreatingPromoter(settings, "work")
    spec = nodes_spec(make_worker(settings, promoter=promoter), settings)

    # Before the run there is no node — without the promotion the note would stay kept/hint_unknown.
    assert NamespaceService(settings).exists("work") is False
    assert _run(spec) == 1
    assert promoter.calls == 1
    assert _row(settings, 1)["namespace"] == "work"


def test_promotion_failure_does_not_kill_sweep(settings: Settings, caplog) -> None:
    """A promotion failure does not drop the job: the sweep runs, a warning with job=nodes."""
    _seed(settings, [(1, "заметка с неизвестным hint", "work/newleaf", 0.9, _ts(0))])
    promoter = _FailingPromoter()
    spec = nodes_spec(make_worker(settings, promoter=promoter), settings)

    with caplog.at_level(logging.WARNING, logger="app"):
        assert _run(spec) == 1  # the sweep executed
    assert promoter.calls == 1
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "promotion_failed"
    ]
    assert failed and failed[0].job == NODES_JOB


# --- the queue snapshot (FR-2.2) -------------------------------------------------


def test_queue_stat_matches_direct_sql(settings: Settings) -> None:
    """The snapshot matches the direct SQL: the sweep candidates and the oldest age."""
    _seed(
        settings,
        [
            (1, "ждёт давно", "work", 0.95, _ts(120)),
            (2, "ждёт недавно", "work", 0.9, _ts(5)),
            (3, "низкая уверенность", "work", 0.5, _ts(0)),
            (4, "уже разобрана", "work", 0.95, _ts(0)),
        ],
    )
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET node_order_at = '2026-01-01T00:00:00Z' WHERE id = 4"
        )
    spec = nodes_spec(make_worker(settings), settings)

    stat = spec.queue_stat()
    assert stat["pending"] == 2  # the low confidence and the swept one are not counted
    assert stat["oldest_pending_sec"] == pytest.approx(120, abs=2)


def test_queue_stat_empty_is_null(settings: Settings) -> None:
    """An empty queue: pending 0, oldest_pending_sec — null."""
    spec = nodes_spec(make_worker(settings), settings)
    assert spec.queue_stat() == {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0
    }


@pytest.mark.asyncio
async def test_disabled_job_not_started_but_queue_visible(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JOB_NODES_ENABLED=false: the job does not start but the queue is visible in /health."""
    monkeypatch.setenv("JOB_NODES_ENABLED", "false")
    get_settings.cache_clear()
    disabled = get_settings()
    _seed(disabled, [(1, "кандидат обхода", "work", 0.95, _ts(0))])
    called: list[int] = []
    worker = make_worker(disabled)
    monkeypatch.setattr(
        worker, "process_nodes", lambda budget=None: called.append(1) or 0
    )
    spec = nodes_spec(worker, disabled)

    assert spec.enabled is False
    queues = worker.queues_health()  # the registry keeps the job
    assert "nodes" in queues
    assert queues["nodes"]["pending"] == 1  # the accumulation is visible even disabled

    await asyncio.wait_for(
        run_loop(spec, lambda: False, BackoffState(3600)), timeout=0.5
    )
    assert called == []  # a disabled job does not start


# --- the classifier pool of the sweep (lsb-0011-02, FR-2.3/FR-2.4) ---------------

def test_classifier_pool_moves_with_ready_summary(settings: Settings, caplog) -> None:
    """No markup + a ready summary → the classifier gets title+summary;
    a confident choice of an existing node → a move by one UPDATE."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "заметка про встречи", "default", "ok")])
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    assert classifier.calls[0][0] == "Заметка 1\nСводка 1"  # title + "\n" + summary
    assert classifier.calls[0][1]  # the known registry nodes are passed
    row = _row(settings, 1)
    assert row["namespace"] == "work"  # the move
    assert row["vector_status"] == "pending"  # a re-encoding into the new partition
    assert row["hint_path"] == "work" and row["confidence"] == 0.95
    assert row["classified_at"] is not None  # the markup is written by the same UPDATE
    assert row["node_order_at"] is not None  # the sweep marker
    records = _node_order_records(caplog)
    assert len(records) == 1
    assert records[0].source == "sweep"
    assert records[0].outcome == "moved"
    assert records[0].reason == "hint_exists"


def test_classifier_pool_low_confidence_keeps_default(settings: Settings, caplog) -> None:
    """An unsure choice → kept/low_confidence, the note stays in default."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "неуверенная заметка", "default", "ok")])
    classifier = FixedClassifier(Classification("work", 0.5))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    row = _row(settings, 1)
    assert row["namespace"] == "default"  # we do not move it
    assert row["node_order_at"] is not None  # the sweep happened (the anti-loop)
    assert _node_order_records(caplog)[0].reason == "low_confidence"


def test_classifier_pool_skips_unready_summary(settings: Settings, caplog) -> None:
    """The summary is not ready (the status/an empty one) → not into the pool, no marker."""
    _seed_unmarked(
        settings,
        [
            (1, "суммари в работе", "default", "pending"),
            (2, "пустая суммари при ok", "default", "ok"),
        ],
    )
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET summary = '' WHERE id = 2")
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 0

    assert classifier.calls == []  # not a single model call
    for note_id in (1, 2):
        assert _row(settings, note_id)["node_order_at"] is None
    assert _node_order_records(caplog) == []


def test_classifier_budget_limits_calls_per_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classifier calls per run — no more than the budget; the backlog continues."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    monkeypatch.setenv("JOB_NODES_CLASSIFIER_BUDGET", "3")
    get_settings.cache_clear()
    overridden = get_settings()
    _seed_unmarked(
        overridden,
        [(note_id, f"заметка {note_id}", "default", "ok") for note_id in range(1, 6)],
    )
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(overridden, classifier=classifier), overridden)

    assert overridden.job_nodes_classifier_budget == 3
    assert _run(spec) == 3  # the model budget holds the run
    assert len(classifier.calls) == 3
    assert _run(spec) == 2  # the rest is swept by the next run
    assert _run(spec) == 0


def test_classifier_failure_leaves_note_as_candidate(settings: Settings, caplog) -> None:
    """A classifier failure: no marker, the note is a sweep candidate again."""
    _seed_unmarked(settings, [(1, "заметка без узла", "default", "ok")])
    classifier = FixedClassifier(Classification("work", 0.95), fail=True)
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    with caplog.at_level(logging.WARNING, logger="app"):
        assert _run(spec) == 0  # a refusal is not a progress

    row = _row(settings, 1)
    assert row["namespace"] == "default" and row["node_order_at"] is None
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "classify_failed"
    ]
    assert failed and failed[0].job == NODES_JOB
    assert spec.queue_stat()["pending"] == 1  # the candidate stayed in the queue


# --- the after-merge jobs (lsb-0012, FR-1..FR-3) --------------------------------

def _enqueue_reclass(worker: BackgroundWorker, note_id: int) -> None:
    """Enqueue a `reclass` job the way the merge does it (FR-1.1)."""
    worker._ensure_job(NODES_JOB, "reclass", note_id)


def test_reclass_job_moves_merged_note(settings: Settings, caplog) -> None:
    """A ready summary + a confident choice of another node → a move (source=after_merge)."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("other", "Другие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "other", "ok")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    row = _row(settings, 1)
    assert row["namespace"] == "work"  # the early node is re-decided
    assert row["vector_status"] == "pending"
    assert row["node_order_at"] is not None
    records = _node_order_records(caplog)
    assert len(records) == 1
    assert records[0].source == "after_merge"
    assert records[0].outcome == "moved"
    assert records[0].reason == "hint_exists"
    assert [job["status"] for job in _jobs(settings)] == ["done"]  # the job is taken


def test_reclass_job_waits_for_ready_summary(settings: Settings, caplog) -> None:
    """The summary is not ready: the job stays pending, the counter does not count it."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "pending")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 0  # a deferred job is not a progress

    assert classifier.calls == []  # no decision over the truncation is made
    row = _row(settings, 1)
    assert row["namespace"] == "work"  # the early node is kept
    assert row["node_order_at"] is None and row["classified_at"] is None
    assert [job["status"] for job in _jobs(settings)] == ["pending"]  # it waits by the back-off
    records = _node_order_records(caplog)
    assert len(records) == 1
    assert records[0].reason == "summary_pending"
    assert records[0].source == "after_merge"


def test_reclass_result_default_does_not_demote(settings: Settings, caplog) -> None:
    """A `default` result → kept/result_default: the note is NOT demoted (FR-2.4)."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "ok")])
    classifier = FixedClassifier(Classification(None, 0.95))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    row = _row(settings, 1)
    assert row["namespace"] == "work"  # the early node is kept
    assert row["node_order_at"] is not None  # the sweep happened
    assert _node_order_records(caplog)[0].reason == "result_default"
    assert [job["status"] for job in _jobs(settings)] == ["done"]


def test_reclass_same_node_kept_without_revectorization(
    settings: Settings, caplog
) -> None:
    """The same node → kept/same_node, no extra re-vectorization."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "ok")])
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET vector_status = 'ok' WHERE id = 1")
    classifier = FixedClassifier(Classification("work", 0.95))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    row = _row(settings, 1)
    assert row["namespace"] == "work"
    assert row["vector_status"] == "ok"  # no move happened — the vector is not reset
    assert _node_order_records(caplog)[0].reason == "same_node"


def test_reclass_guard_keeps_operator_move(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """The node changed in flight → kept/node_changed, the operator is not overridden (FR-2.5)."""
    namespaces = NamespaceService(settings)
    for path in ("work", "other", "third"):
        namespaces.create(path, "Заметки узла.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "other", "ok")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    real_target = worker._auto_move_target  # the bound method before the substitution

    def mid_move(result):
        # The operator moves the note between the decision and the UPDATE.
        NoteService(settings, FailingEmbedder()).update(1, namespace="third")
        return real_target(result)

    monkeypatch.setattr(worker, "_auto_move_target", mid_move)
    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1

    assert _row(settings, 1)["namespace"] == "third"  # the background did not override the operator
    records = _node_order_records(caplog)
    assert records[0].outcome == "kept"
    assert records[0].reason == "node_changed"
    assert [job["status"] for job in _jobs(settings)] == ["done"]


def test_merge_jobs_first_and_shared_batch_budget(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The after-merge jobs go first; the sweep gets the rest of the common budget."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    monkeypatch.setenv("JOB_NODES_BATCH", "3")
    monkeypatch.setenv("JOB_NODES_CLASSIFIER_BUDGET", "1")
    get_settings.cache_clear()
    overridden = get_settings()
    # Two after-merge jobs (the same node → same_node) and three sweep candidates.
    _seed_unmarked(
        overridden,
        [(1, "объединённая", "work", "ok"), (2, "объединённая", "work", "ok")],
    )
    _seed(
        overridden,
        [
            (3, "свежий кандидат", "work", 0.95, _ts(0)),
            (4, "средний кандидат", "work", 0.95, _ts(10)),
            (5, "старый кандидат", "work", 0.95, _ts(20)),
        ],
    )
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(overridden, classifier=classifier)
    _enqueue_reclass(worker, 1)
    _enqueue_reclass(worker, 2)
    spec = nodes_spec(worker, overridden)

    assert _run(spec) == 3  # the common budget is spent by the jobs and the rest of the sweep
    assert [job["status"] for job in _jobs(overridden)] == ["done", "done"]
    assert _row(overridden, 3)["namespace"] == "work"  # the sweep: the fresh one first
    assert _row(overridden, 4)["namespace"] == "default"
    assert _row(overridden, 5)["namespace"] == "default"


def test_merge_then_reclass_moves_merged_note(settings: Settings) -> None:
    """The "merge → reclassification" scenario: the merged note gets its node again."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    notes.save("вторая отложенная заметка")
    summarizer = FixedSummarizer("Фикс.", merged="Объединённая заметка про встречу.")
    worker = BackgroundWorker(settings, HashEmbedder(DIM), summarizer)  # without a classifier
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert worker.process_merge_pending() == 1  # the merge happened
    assert [(job["kind"], job["status"]) for job in _jobs(settings)] == [
        ("reclass", "pending")
    ]
    assert worker.process_summary_pending() == 1  # the part summary is recomputed

    # The after-merge job is served BEFORE the default sweep (the priority,
    # FR-3.3): the same note is a classifier pool candidate, but the job goes
    # first.
    worker._classifier = FixedClassifier(Classification("work", 0.9))
    assert worker.process_nodes() == 1
    row = _row(settings, 3)  # F-23: the merge creates a PART (id=3) — reclass it
    assert row["namespace"] == "work"  # the node is received again
    assert [job["status"] for job in _jobs(settings)] == ["done"]


def test_merge_enqueues_reclass_job_and_wakes_nodes(settings: Settings) -> None:
    """A successful merge enqueues a `reclass` job and wakes the `nodes` loop (FR-1.1)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    notes.save("вторая отложенная заметка")
    summarizer = FixedSummarizer("Фикс.", merged="Объединённый текст.")
    worker = BackgroundWorker(settings, HashEmbedder(DIM), summarizer)
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2

    assert worker.process_merge_pending() == 1
    jobs = _jobs(settings)
    assert [(job["note_id"], job["kind"], job["status"]) for job in jobs] == [
        (3, "reclass", "pending")  # F-23: the job on the created part, not on the early one
    ]
    assert worker._nodes_event.is_set()  # the `nodes` event — the loop will wake at once


@pytest.mark.asyncio
async def test_nodes_event_wakes_loop_immediately(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The `nodes` signal wakes the loop immediately, without waiting the hourly interval."""
    worker = make_worker(settings)
    spec = nodes_spec(worker, settings)
    calls: list[int] = []

    def counting(budget: int | None = None) -> int:
        calls.append(1)
        return 0

    monkeypatch.setattr(worker, "process_nodes", counting)
    task = asyncio.create_task(
        run_loop(spec, lambda: False, BackoffState(spec.interval_sec))
    )
    try:
        await _wait_until(lambda: len(calls) >= 1)
        await asyncio.sleep(0.05)
        assert calls == [1]  # the interval is 3600 s: the loop itself will not wake
        worker.notify_nodes_pending()  # the merge enqueued the job
        await _wait_until(lambda: len(calls) >= 2, timeout=0.5)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# --- the `nodes` event: a ready summary wakes the loop (gate 2026-09-20) ---------


def test_summary_ready_wakes_nodes_event(settings: Settings) -> None:
    """A ready summary lifts the waiting `reclass` job — and wakes the loop.

    The 3.1.0 acceptance scenario (scenario 5): the job was enqueued by the
    merge while the merged note summary was not ready yet — it legitimately
    waits and is not counted as work. The summary brought to `ok`
    (`process_summary_pending`) makes the job takeable AND gives the
    `notify_nodes_pending` signal at once — without it the loop would wait
    for the end of the back-off pause.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "pending")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)
    assert spec.queue_empty() is True  # a summary-waiting job is not work

    assert worker.process_summary_pending() == 1  # the note is brought to 'ok'
    assert worker._nodes_event.is_set()  # the summary readiness signal
    assert spec.queue_empty() is False  # the job became takeable
    assert _run(spec) == 1
    assert classifier.calls != []  # the decision is made over the ready summary
    assert [job["status"] for job in _jobs(settings)] == ["done"]


def test_summary_failure_does_not_wake_nodes(settings: Settings) -> None:
    """A summarization failure: no signal, the `reclass` job waits by the back-off (NFR-3)."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    # LSBN-T-37: the text is longer than the short summary threshold — the note goes to the model.
    long_text = "объединённая заметка: " + "детали слияния и решения по встрече. " * 12
    _seed_unmarked(settings, [(1, long_text, "work", "pending")])
    worker = BackgroundWorker(settings, HashEmbedder(DIM), FailingSummarizer())
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    assert worker.process_summary_pending() == 0  # the models are unavailable, the status pending
    assert worker._nodes_event.is_set() is False  # the `nodes` loop was not woken
    assert spec.queue_empty() is True  # the job still waits for the summary
    assert spec.queue_stat()["pending"] == 0  # and is not counted as work
    assert [job["status"] for job in _jobs(settings)] == ["pending"]


def test_summary_run_without_work_does_not_wake_nodes(settings: Settings) -> None:
    """An empty summary job run does not wake the `nodes` loop (not on every run)."""
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "ok")])
    worker = make_worker(settings)
    _enqueue_reclass(worker, 1)

    assert worker.process_summary_pending() == 0  # the summary queue is empty
    assert worker._nodes_event.is_set() is False  # no signal


def test_merge_summary_ready_wakes_nodes_event(settings: Settings) -> None:
    """The full path: the merge enqueues a `reclass`, the ready summary wakes the loop.

    The second worker events are clean — exactly the summary readiness signal
    can be checked (in the first worker the event was set already by the
    merge).
    """
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    notes.save("вторая отложенная заметка")
    summarizer = FixedSummarizer("Фикс.", merged="Объединённый текст.")
    merger = BackgroundWorker(settings, HashEmbedder(DIM), summarizer)
    assert merger.process_pending() == 2
    assert merger.process_judge_pending() == 2
    assert merger.process_merge_pending() == 1  # the merge happened
    assert [job["status"] for job in _jobs(settings)] == ["pending"]  # it waits for the summary

    worker = BackgroundWorker(settings, HashEmbedder(DIM), summarizer)
    assert worker._nodes_event.is_set() is False
    assert worker.process_summary_pending() == 1  # the merged summary -> 'ok'
    assert worker._nodes_event.is_set()  # the `nodes` loop is woken


@pytest.mark.asyncio
async def test_summary_ready_wakes_nodes_loop_immediately(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ready summary wakes the `nodes` loop immediately — the job does not wait the interval.

    The loop has already gone to sleep by the back-off with a waiting
    `reclass` job (the interval is a day: it will not wake by itself). The
    background `summary` job brings the summary to 'ok' — and by the same
    action wakes `nodes`, so the job is served at once, not at the end of
    the pause (in the acceptance contour the base is 60 s, the growth to
    15 min — that very sticking of scenario 5).
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "pending")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)
    real_process = worker.process_nodes  # the bound method before the substitution
    calls: list[int] = []

    def counting(budget: int | None = None) -> int:
        calls.append(1)
        return real_process(budget)

    monkeypatch.setattr(worker, "process_nodes", counting)
    task = asyncio.create_task(
        run_loop(spec, lambda: False, BackoffState(spec.interval_sec))
    )
    try:
        await _wait_until(lambda: len(calls) >= 1)
        await asyncio.sleep(0.05)
        assert calls == [1]  # the interval is 3600 s: the loop sleeps, the job waits for the summary
        assert [job["status"] for job in _jobs(settings)] == ["pending"]

        assert worker.process_summary_pending() == 1  # the summary is ready — the signal
        await _wait_until(
            lambda: [job["status"] for job in _jobs(settings)] == ["done"],
            timeout=0.5,
        )
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert classifier.calls != []  # the job is served: the classifier is asked
    assert _row(settings, 1)["node_order_at"] is not None  # the sweep happened


# --- the queue snapshot (FR-2.2) -------------------------------------------------

def test_queue_stat_sums_jobs_and_sweep_pools(settings: Settings) -> None:
    """The snapshot: the takeable jobs + the candidates of both pools; the age — the oldest.

    A job waiting for a summary is not in the counter (the gate decision of
    2026-09-19): the job does not take it, the note is visible in the
    `summary` queue — see
    `test_queue_stat_skips_reclass_job_waiting_for_summary`.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "готовая разметка", "work", 0.95, _ts(300))])  # the fast pool
    _seed_unmarked(settings, [(2, "без разметки", "default", "ok")])  # the classifier one
    _seed_unmarked(settings, [(3, "ждёт суммари", "default", "pending")])  # not a candidate
    _seed_unmarked(settings, [(4, "объединена", "work", "ok")])  # ready for the decision
    worker = make_worker(settings)
    _enqueue_reclass(worker, 3)  # the job waits for a summary — not the run work
    _enqueue_reclass(worker, 4)  # the job with a ready summary — the run work
    spec = nodes_spec(worker, settings)

    stat = spec.queue_stat()
    assert stat["pending"] == 3  # 1 takeable job + 2 sweep candidates
    assert stat["oldest_pending_sec"] == pytest.approx(300, abs=5)


def test_queue_stat_ignores_classified_note_without_hint(settings: Settings) -> None:
    """A note with `classified_at` but without `hint_path` is not the sweep work (zero).

    A live base after the 3.1.0 upgrade: the notes were marked by the
    grooming BEFORE the `node_order_at` marker appeared (it is empty for
    them), `hint_path` is empty, `classified_at` is set. The sweep does not
    take such a note: the fast pool requires `hint_path IS NOT NULL`, the
    classifier one — `classified_at IS NULL`. The queue must return to zero
    (the 3.1.0 acceptance FAIL, the gate of 2026-09-19).
    """
    _seed_unmarked(settings, [(1, "размечена причёской", "default", "ok")])
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET classified_at = ?, hint_path = NULL, "
            "confidence = 0.9 WHERE id = 1",
            (_ts(60),),
        )
    spec = nodes_spec(make_worker(settings), settings)

    assert spec.queue_stat() == {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0
    }


def test_queue_stat_counts_both_pools_and_drains_after_run(
    settings: Settings,
) -> None:
    """Both pools are in the counter — and after a run the queue is empty again.

    The fast pool: `hint_path` + `confidence` not below the auto-move
    threshold; the classifier one: no markup but a ready non-empty summary.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "готовая разметка", "work", 0.95, _ts(10))])
    _seed_unmarked(settings, [(2, "без разметки", "default", "ok")])
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    assert spec.queue_stat()["pending"] == 2
    assert spec.queue_stat()["oldest_pending_sec"] is not None

    assert _run(spec) == 2  # both candidates are taken by one run
    assert spec.queue_stat() == {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0
    }


def _age_jobs(settings: Settings, seconds_ago: int) -> None:
    """Age the `nodes` slot jobs: the snapshot age is taken over `created_at`."""
    with session(settings) as conn, transaction(conn):
        # LSBN-S-21: a job row carries the operation name (`classify`).
        conn.execute(
            "UPDATE worker_jobs SET created_at = ?, updated_at = ? "
            "WHERE slot IN (?, 'classify') AND status = 'pending'",
            (_ts(seconds_ago), _ts(seconds_ago), NODES_JOB),
        )


def test_queue_stat_oldest_is_earliest_source(settings: Settings) -> None:
    """The oldest age — the minimal timestamp over the snapshot sources."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "готовая разметка", "work", 0.95, _ts(20))])  # a fresh candidate
    _seed_unmarked(settings, [(2, "объединена", "work", "ok")])
    worker = make_worker(settings)
    _enqueue_reclass(worker, 2)
    _age_jobs(settings, 400)  # the job waits longer than the candidate
    spec = nodes_spec(worker, settings)

    assert spec.queue_stat()["pending"] == 2
    assert spec.queue_stat()["oldest_pending_sec"] == pytest.approx(400, abs=5)


def test_queue_stat_skips_reclass_job_waiting_for_summary(
    settings: Settings,
) -> None:
    """A `reclass` job waiting for a summary is NOT the run work (arch §3.5).

    The `nodes` job cannot decide the node: the job stays pending and is not
    counted as a progress — so the queue does not count it either: otherwise
    the counter shows work the job does not have (the 3.1.0 acceptance FAIL:
    `pending=1` held for 7 minutes while the merged note waited for its
    summary). The note itself is visible in the `summary` queue; as soon as
    the summary is ready the job enters the counter.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "ждёт суммари", "work", "pending")])
    worker = make_worker(settings)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    assert spec.queue_stat() == {
        "pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0
    }

    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET summary_status = 'ok', "
            "summary = 'Готовая сводка' WHERE id = 1"
        )
    assert spec.queue_stat()["pending"] == 1


def test_queue_stat_counts_reclass_job_without_live_note(
    settings: Settings,
) -> None:
    """A `reclass` job without a live note is taken and served at once — in the counter."""
    worker = make_worker(settings)
    _enqueue_reclass(worker, 999)  # no note — nothing to decide
    spec = nodes_spec(worker, settings)

    assert spec.queue_stat()["pending"] == 1


# --- pool 6: the lost wakeup ------------------------------------------------------


def test_queue_empty_false_for_fast_pool_candidate(settings: Settings) -> None:
    """A fast pool candidate is work: the queue recheck does not let the loop sleep."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed(settings, [(1, "готовая разметка", "work", 0.95, _ts(0))])
    spec = nodes_spec(make_worker(settings), settings)

    assert spec.queue_empty() is False  # a move without a model — the job takes it now
    assert _run(spec) == 1
    assert spec.queue_empty() is True  # the queue drained together with the selection


def test_queue_empty_false_for_classifier_pool_candidate(settings: Settings) -> None:
    """A classifier pool candidate is work at a ready non-empty summary."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "без разметки", "default", "ok")])
    classifier = FixedClassifier(Classification("work", 0.95))
    spec = nodes_spec(make_worker(settings, classifier=classifier), settings)

    assert spec.queue_empty() is False
    assert _run(spec) == 1
    assert spec.queue_empty() is True


def test_queue_empty_false_for_takeable_reclass_job(settings: Settings) -> None:
    """A takeable `reclass` job (a ready non-empty summary) is work.

    Exactly this job hung pending >300 s at the 3.1.0 acceptance (scenario
    5): with the queue recheck the post-merge signal does not lose the job.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "ok")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)

    assert spec.queue_empty() is False
    assert _run(spec) == 1
    assert [job["status"] for job in _jobs(settings)] == ["done"]
    assert spec.queue_empty() is True


@pytest.mark.asyncio
async def test_pending_reclass_waiting_for_summary_does_not_spin_loop(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job whose note waits for a summary is NOT counted as work: the loop sleeps.

    `queue_empty` takes the same source as `queue_stat` (arch §3.7): a
    summary-waiting job does not make the queue non-empty (the note itself
    is visible in the `summary` queue) — instead of a busy-loop the loop
    goes into the event wait and grows the back-off, and the next probe will
    catch up the job. We do not call the classifier: the job has no work.
    """
    monkeypatch.setenv("JOB_NODES_INTERVAL_SEC", "60")  # the 3.1.0 acceptance interval
    get_settings.cache_clear()
    overridden = get_settings()
    NamespaceService(overridden).create("work", "Рабочие заметки.")
    _seed_unmarked(overridden, [(1, "объединённая заметка", "work", "pending")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(overridden, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, overridden)
    real_wait_for = asyncio.wait_for  # the test wait — before the attribute substitution
    delays = patch_wait_event_timeout(monkeypatch)  # we wait instantly, the pause is recorded
    state = BackoffState(60)

    await real_wait_for(run_loop(spec, lambda: len(delays) >= 2, state), timeout=2.0)
    assert spec.queue_empty() is True  # a summary-waiting job is not a queue
    assert [job["status"] for job in _jobs(overridden)] == ["pending"]  # it waits for the model
    assert classifier.calls == []  # no work — the model was not called
    assert delays[:2] == [60.0, 120.0]  # it went to sleep and grows the back-off


@pytest.mark.asyncio
async def test_lost_wakeup_window_closed(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Work that appeared before `clear()` is not lost: the job is taken at once.

    The race window is between the empty run and the event `clear()`: the
    merged note receives a ready summary, and the `notify_nodes_pending`
    signal is already set (without the queue recheck `clear()` would erase
    the signal, and the job would wait the interval/back-off — scenario 5 of
    the 3.1.0 acceptance). The `queue_empty` recheck after `clear()` sees
    the takeable job — the loop does NOT go to sleep and serves it right
    away.
    """
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_unmarked(settings, [(1, "объединённая заметка", "work", "pending")])
    classifier = FixedClassifier(Classification("work", 0.9))
    worker = make_worker(settings, classifier=classifier)
    _enqueue_reclass(worker, 1)
    spec = nodes_spec(worker, settings)
    assert spec.queue_empty() is True  # the summary is not ready yet — the work waits for the model

    real_process = worker.process_nodes  # the bound method before the substitution
    calls: list[int] = []

    def deliver(budget: int | None = None) -> int:
        # The signal arrives exactly in the window: the run returned 0, the `clear()` is still ahead.
        calls.append(1)
        if len(calls) == 1:
            with session(settings) as conn, transaction(conn):
                conn.execute(
                    "UPDATE notes SET summary_status = 'ok', "
                    "summary = 'Готовая сводка' WHERE id = 1"
                )
            worker.notify_nodes_pending()  # the merge set the signal
            return 0
        return real_process(budget)

    monkeypatch.setattr(worker, "process_nodes", deliver)
    slept_early: list[bool] = []  # whether the loop slept before the queue recheck

    async def spy_wait_for(awaitable, timeout=None, *args: object, **kwargs: object):
        awaitable.close()  # we do not await the event.wait() coroutine — as at a timeout
        slept_early.append(_jobs(settings)[0]["status"] == "pending")
        raise asyncio.TimeoutError

    real_wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    await real_wait_for(
        run_loop(
            spec,
            lambda: _jobs(settings)[0]["status"] == "done",
            BackoffState(spec.interval_sec),
        ),
        timeout=2.0,
    )
    assert slept_early == []  # not a single sleep: the job is served right away
    assert _jobs(settings)[0]["status"] == "done"
    assert spec.queue_empty() is True
