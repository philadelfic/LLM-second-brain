"""#12 (3.2.0): the `warnings` job — highlighting notes "probably out of place".

The job walks the PLACED notes (not `default` or already handled `nodes`),
compares the actual node with the classifier markup and **highlights**
the discrepancy — without automatic transfer (§13.5, FR-2.2). It distinguishes "not in
place" from "no node" (a candidate for the structure), does not highlight minor noise
"parent/child" (default) and low confidence, fits into the classifier call budget
and stays reliable when the slot fails. The auto rule `default`
(the `nodes` job, threshold 0.80) does not change.

Unit tests on the host: notes and markup are set by direct SQL, the classifier is a fake.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone

import pytest
from fakes import FixedClassifier, FixedSummarizer, HashEmbedder

from app.config import Settings, get_settings
from app.services.classifier import Classification
from app.services.jobs import build_job_specs
from app.services.namespaces import NamespaceService
from app.services.warnings import (
    KIND_NOTE_MISPLACED,
    KIND_NOTE_NO_NODE,
    WARNINGS_JOB,
    WarningsService,
)
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


def _ts(seconds_ago: int) -> str:
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _settings(
    test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch, **env: str
) -> Settings:
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    return _settings(test_env, monkeypatch)


def _worker(settings: Settings, classifier=None) -> BackgroundWorker:
    return BackgroundWorker(
        settings, HashEmbedder(DIM), FixedSummarizer("Фикс."), classifier=classifier
    )


def warnings_spec(worker: BackgroundWorker, settings: Settings):
    specs = {spec.name: spec for spec in build_job_specs(worker, settings)}
    return specs[WARNINGS_JOB]


def _run(spec) -> int:
    return asyncio.run(spec.process())


def _seed_note(
    settings: Settings,
    note_id: int,
    *,
    namespace: str = "work",
    summary: str = "Сводка",
    summary_status: str = "ok",
    node_order_at: str | None = None,
    warnings_at: str | None = None,
    updated_at: str | None = None,
) -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO notes (id, title, text, summary, summary_status, namespace, "
            "node_order_at, warnings_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                note_id,
                f"Заметка {note_id}",
                "текст заметки",
                summary,
                summary_status,
                namespace,
                node_order_at,
                warnings_at,
                updated_at or _ts(0),
            ),
        )


def _warnings(settings: Settings, subject_id: int) -> list:
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, kind, subject_type, subject_id, message, payload, status, "
            "resolved_at FROM warnings WHERE subject_id = ? ORDER BY id",
            (subject_id,),
        ).fetchall()


def _note(settings: Settings, note_id: int):
    with session(settings) as conn:
        return conn.execute(
            "SELECT namespace, warnings_at, updated_at FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()


def _events(caplog, event: str) -> list:
    return [r for r in caplog.records if getattr(r, "event", None) == event]


# --- registration and schedule ------------------------------------------------


def test_warnings_job_is_registered(settings: Settings) -> None:
    """The job is registered by a descriptor: queue, interval, batch, shape, slot."""
    spec = warnings_spec(
        _worker(settings, FixedClassifier(Classification("work", 0.9))), settings
    )
    assert spec.name == WARNINGS_JOB
    assert spec.queue == WARNINGS_JOB
    assert spec.interval_sec == 3600 == settings.job_warnings_interval_sec
    assert spec.batch == 20 == settings.job_warnings_batch
    assert spec.enabled is True
    assert spec.wait_event is None  # shape "by interval"
    assert spec.queue_empty is not None and spec.queue_stat is not None
    # LSBN-S-21: the job works through the `classify` operation (the same model as
    # the `nodes` job — the classifier).
    assert spec.slot == "classify"


def test_warnings_job_absent_without_classifier(settings: Settings) -> None:
    """Without a classifier (test mode) the job is inapplicable — it is not in the registry."""
    worker = BackgroundWorker(
        settings, HashEmbedder(DIM), FixedSummarizer("Фикс."), classifier=None
    )
    names = {spec.name for spec in build_job_specs(worker, settings)}
    assert WARNINGS_JOB not in names


# --- highlighting "not in place" and "no node" -------------------------------------


def test_misplaced_detected(settings: Settings) -> None:
    """A note in `work`, markup `home` with high confidence → `note_misplaced`."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("home", "Домашние заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("home", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    rows = _warnings(settings, 1)
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == KIND_NOTE_MISPLACED
    payload = json.loads(row["payload"])
    assert payload["namespace"] == "work"
    assert payload["hint_path"] == "home"
    assert payload["confidence"] == 0.9


def test_no_node_kind(settings: Settings) -> None:
    """`hint_path` of a node not in the registry → `note_no_node`, not "not in place"."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("work/newleaf", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    rows = _warnings(settings, 1)
    assert len(rows) == 1
    assert rows[0]["kind"] == KIND_NOTE_NO_NODE
    assert json.loads(rows[0]["payload"])["hint_path"] == "work/newleaf"


def test_root_child_not_warned_by_default(settings: Settings) -> None:
    """`work` versus `work/sbos2020` (shared root) — no warning."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("work/sbos2020", "Проект СБОС-2020.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("work/sbos2020", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1  # the note is handled, but it is minor noise
    assert _warnings(settings, 1) == []


def test_root_child_strict_warns(test_env, monkeypatch) -> None:
    """`WARNINGS_LEVEL_STRICT=true` → "parent/child" is highlighted."""
    settings = _settings(test_env, monkeypatch, WARNINGS_LEVEL_STRICT="true")
    assert settings.warnings_level_strict is True
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("work/sbos2020", "Проект СБОС-2020.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("work/sbos2020", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    rows = _warnings(settings, 1)
    assert len(rows) == 1 and rows[0]["kind"] == KIND_NOTE_MISPLACED


def test_low_confidence_skipped(settings: Settings) -> None:
    """`confidence` below the threshold → no warning (the note is handled)."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("home", "Домашние заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("home", 0.5))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    assert _warnings(settings, 1) == []
    assert _note(settings, 1)["warnings_at"] is not None


def test_default_notes_left_to_nodes(settings: Settings) -> None:
    """A fresh `default` note is not taken (it is handled by the `nodes` job)."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_note(settings, 1, namespace="default")
    classifier = FixedClassifier(Classification("work", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 0
    assert _warnings(settings, 1) == []
    assert _note(settings, 1)["warnings_at"] is None
    assert classifier.calls == []  # the model was not called at all


# --- resolution, no transfer, budget, slot refusal -------------------------


def test_equal_node_resolves(settings: Settings, caplog) -> None:
    """Markup matched the node → the open warning is resolved (`warning_resolved`)."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("home", "Домашние заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("home", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    assert _warnings(settings, 1)[0]["resolved_at"] is None

    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE notes SET namespace = 'home', warnings_at = NULL, "
            "updated_at = strftime('%Y-%m-%dT%H:%M:%SZ','now') WHERE id = 1"
        )
    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 1
    assert _warnings(settings, 1)[0]["resolved_at"] is not None
    assert len(_events(caplog, "warning_resolved")) == 1


def test_no_auto_move(settings: Settings) -> None:
    """After the run, the note's `namespace` and the node registry did not change (FR-2.2)."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("home", "Домашние заметки.")
    _seed_note(settings, 1, namespace="work")
    before = {
        node["path"] for node in NamespaceService(settings).list_all()["namespaces"]
    }
    classifier = FixedClassifier(Classification("home", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    assert _note(settings, 1)["namespace"] == "work"  # we do not transfer
    after = {
        node["path"] for node in NamespaceService(settings).list_all()["namespaces"]
    }
    assert after == before  # we do not create/move nodes


def test_classifier_budget_respected(test_env, monkeypatch) -> None:
    """`JOB_WARNINGS_CLASSIFIER_BUDGET=2` with 5 candidates → exactly 2 calls."""
    settings = _settings(
        test_env,
        monkeypatch,
        JOB_WARNINGS_BATCH="5",
        JOB_WARNINGS_CLASSIFIER_BUDGET="2",
    )
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    namespaces.create("home", "Домашние заметки.")
    for note_id in range(1, 6):
        _seed_note(settings, note_id, namespace="work", updated_at=_ts(note_id))
    classifier = FixedClassifier(Classification("home", 0.9))
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 2
    assert len(classifier.calls) == 2  # budget not exceeded
    unmarked = [i for i in range(1, 6) if _note(settings, i)["warnings_at"] is None]
    assert len(unmarked) == 3  # the rest wait for the next run


def test_classifier_failure_logged_pending(settings: Settings, caplog) -> None:
    """`ClassificationError` → an event with `outcome`, no marker is set (#39)."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(fail=True)
    spec = warnings_spec(_worker(settings, classifier), settings)

    with caplog.at_level(logging.INFO, logger="app"):
        assert _run(spec) == 0
    records = _events(caplog, "warnings_classifier_failed")
    assert len(records) == 1
    assert records[0].job == WARNINGS_JOB
    assert records[0].outcome == "off_contract"
    assert records[0].note_id == 1
    assert _note(settings, 1)["warnings_at"] is None  # retry on the next run


def test_marker_set_after_check(settings: Settings) -> None:
    """A successful pass sets `warnings_at >= updated_at` (anti-loop)."""
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки.")
    _seed_note(settings, 1, namespace="work")
    classifier = FixedClassifier(Classification("work", 0.9))  # markup matched
    spec = warnings_spec(_worker(settings, classifier), settings)

    assert _run(spec) == 1
    row = _note(settings, 1)
    assert row["warnings_at"] is not None
    assert row["warnings_at"] >= row["updated_at"]
