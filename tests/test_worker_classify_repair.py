"""The worker on the classify repair cycle (release 3.10.0, P-20, AC-40.8).

Stage 2 of the step (the fix-cycle 1 review, I-1): the THREE classify places
of the worker are pinned with the REAL ClassificationService on
httpx.MockTransport (two identical invalid answers in a row -> `no_progress`):

1. the grooming (`_classify_default_note`) — the quarantine freezes the
   note-carrier row for attention and the FROZEN note is not the grooming's
   work any more (the tray-W check: removing `_classify_carrier_frozen`
   reddens the test);
2. the reclass task (`_process_reclass_job`) — the task row is frozen for
   attention IMMEDIATELY and is not re-taken (the back-off-ladder mutation
   reddens the test);
3. the sweep (`_sweep_classifier`) — the quarantined note is frozen through
   `_quarantine_note` and leaves the sample (`_NODES_CLASSIFY_SELECT`), the
   neighbor goes on (the no-carrier mutation reddens the test).

The breaker of the `classify` operation is opened far away
(`CLASSIFY_PAUSE_AFTER`): these tests pin the carrier logic, not the breaker
contour (that one lives in test_operation_breaker_contour.py).
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fakes import FailingEmbedder, FixedSummarizer

from app.config import get_settings
from app.services.classifier import ClassificationService
from app.services.validators import Violation
from app.services.worker import (
    NODES_JOB,
    NODES_RECLASS_KIND,
    SUMMARIZE_JOB,
    TITLE_JOB,
    BackgroundWorker,
    _NODES_CLASSIFY_SELECT,
    _note_text_fingerprint,
)
from app.storage.db import init_db, session, transaction

MODEL = "test-summary-model"
NOTE = "СУБО 2020: реестр зарплат на сервере appsrv payroll"
VALID_NULL = '{"hint_path": null, "confidence": 0.5}'


def _settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # The unit pins the quarantine route, not the breaker contour: one
    # failure must NOT pause the `classify` operation here.
    monkeypatch.setenv("CLASSIFY_PAUSE_AFTER", "100")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def ok_body(content: str) -> dict:
    """The standard answer of /api/chat with the given content."""
    return {
        "model": MODEL,
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


class Recorder:
    """The scripted answers: one action per call, the last one repeats."""

    def __init__(self, actions: list) -> None:
        self.actions = actions
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        action = self.actions.pop(0) if len(self.actions) > 1 else self.actions[0]
        return action

    @property
    def calls(self) -> int:
        return len(self.requests)


def make_service(
    settings, actions: list
) -> tuple[ClassificationService, Recorder]:
    recorder = Recorder(actions)
    service = ClassificationService(
        settings, transport=httpx.MockTransport(recorder.handler)
    )
    return service, recorder


def _worker(settings, service: ClassificationService) -> BackgroundWorker:
    worker = BackgroundWorker(settings, FailingEmbedder(), classifier=service)
    worker._ensure_job_table()
    return worker


def _seed_note(
    settings,
    *,
    title: str | None,
    summary: str = "",
    summary_status: str = "pending",
    updated_at: str | None = None,
) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (namespace, title, text, summary, summary_status, "
            "updated_at) VALUES ('default', ?, ?, ?, ?, "
            "coalesce(?, strftime('%Y-%m-%dT%H:%M:%SZ','now')))",
            (title, NOTE, summary, summary_status, updated_at),
        )
        return int(cursor.lastrowid or 0)


def _note_row(settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT namespace, classified_at FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _carrier_row(settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT slot, kind, status, attempts, attention_at FROM worker_jobs "
            "WHERE slot = 'classify' AND kind = 'classify' AND note_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _op_carrier_row(settings, operation: str, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT slot, kind, status, attempts, attention_at, payload "
            "FROM worker_jobs WHERE slot = ? AND kind = ? AND note_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (operation, operation, note_id),
        ).fetchone()
    return dict(row) if row is not None else {}


def _edit_text(settings, note_id: int, text: str) -> None:
    with session(settings) as conn, transaction(conn):
        conn.execute("UPDATE notes SET text = ? WHERE id = ?", (text, note_id))


def _events(caplog: pytest.LogCaptureFixture, name: str) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == name
    ]


def _reclass_job(settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id, status, attempts, attention_at FROM worker_jobs "
            "WHERE kind = 'reclass' AND note_id = ? ORDER BY id DESC LIMIT 1",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


# --- the grooming: the quarantine freezes the carrier, a frozen note is
# --- not the grooming's work (the tray-W check) ----------------------------


def test_grooming_quarantine_freezes_carrier_and_retry_skips_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A repair quarantine in the grooming: the carrier row for attention and
    ZERO model calls on the retry — the frozen note waits for a human."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(settings, title="заметка для носителя")
    service, recorder = make_service(
        settings, [httpx.Response(200, json=ok_body("просто текст"))]
    )
    worker = _worker(settings, service)

    with caplog.at_level(logging.INFO):
        worker._classify_default_note(note_id, NOTE)

    # The claim went back, the answer did not change: no_progress, quarantine.
    assert recorder.calls == 2
    carrier = _carrier_row(settings, note_id)
    assert carrier.get("slot") == "classify" and carrier.get("kind") == "classify"
    assert carrier.get("status") == "pending"
    assert carrier.get("attention_at") is not None
    assert carrier.get("attempts") == settings.slot_max_attempts
    row = _note_row(settings, note_id)
    assert row["namespace"] == "default" and row["classified_at"] is None
    attention = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "job_attention"
    ]
    assert any(
        getattr(record, "note_id", None) == note_id
        and getattr(record, "attempts", None) == settings.slot_max_attempts
        for record in attention
    )

    # The frozen note is NOT the grooming's work: the retry makes NO calls.
    worker._classify_default_note(note_id, NOTE)
    assert recorder.calls == 2
    service.close()


# --- the sweep: the quarantined note leaves the sample ---------------------


def test_sweep_quarantine_carrier_takes_note_out_of_the_sample(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of two sweep candidates the first is quarantined: its carrier takes it
    out of `_NODES_CLASSIFY_SELECT` (the helper agrees), the second is parsed."""
    settings = _settings(tmp_path, monkeypatch)
    # The newest note is quarantined; the middle one is parsed; the oldest one
    # stays untouched (the budget 2) — the living control of the sample.
    control_id = _seed_note(
        settings,
        title="заметка вне бюджета",
        summary="готовая выжимка контроля",
        summary_status="ok",
        updated_at="2026-01-01T00:00:00Z",
    )
    parsed_id = _seed_note(
        settings,
        title="средняя заметка",
        summary="готовая выжимка средней",
        summary_status="ok",
        updated_at="2026-01-02T00:00:00Z",
    )
    frozen_id = _seed_note(
        settings,
        title="новая заметка",
        summary="готовая выжимка новой",
        summary_status="ok",
        updated_at="2026-01-03T00:00:00Z",
    )
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body(VALID_NULL)),
        ],
    )
    worker = _worker(settings, service)

    assert worker._sweep_classifier(2) == 1  # only the middle note was parsed
    assert recorder.calls == 3  # 2 rounds on the quarantined note + 1 on the middle

    carrier = _carrier_row(settings, frozen_id)
    assert carrier.get("status") == "pending"
    assert carrier.get("attention_at") is not None
    row = _note_row(settings, frozen_id)
    assert row["namespace"] == "default" and row["classified_at"] is None
    assert _note_row(settings, parsed_id)["classified_at"] is not None

    # ONE predicate: the single-note helper and the sample exclude the SAME
    # frozen note, while a plain candidate stays in the sample (M-1, the fix
    # cycle 1).
    assert worker._classify_carrier_frozen(frozen_id) is True
    assert worker._classify_carrier_frozen(parsed_id) is False
    assert worker._classify_carrier_frozen(control_id) is False
    with session(settings) as conn:
        ids = [
            int(item["id"])
            for item in conn.execute(_NODES_CLASSIFY_SELECT, (10,)).fetchall()
        ]
    assert ids == [control_id]
    service.close()


# --- the reclass task: attention immediately, no back-off ladder -----------


def test_reclass_quarantine_freezes_task_attention_immediately(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repair quarantine in a reclass task: the row is frozen for attention
    at once; the next run does NOT re-take it, the neighbor task goes done."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(
        settings, title="слитая заметка", summary="готовая выжимка",
        summary_status="ok",
    )
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body(VALID_NULL)),
        ],
    )
    worker = _worker(settings, service)
    worker._create_job(NODES_JOB, NODES_RECLASS_KIND, note_id)

    assert worker._process_reclass_jobs(5) == 0
    assert recorder.calls == 2

    job = _reclass_job(settings, note_id)
    assert job.get("status") == "pending"
    assert job.get("attention_at") is not None  # frozen NOW, no back-off ladder
    assert job.get("attempts") == settings.slot_max_attempts

    # The second run: the frozen row is not taken (`_pending_jobs` reads
    # `attention_at IS NULL` only); a neighbor task goes through.
    other_id = _seed_note(
        settings, title="соседняя заметка", summary="готовая выжимка соседней",
        summary_status="ok",
    )
    worker._create_job(NODES_JOB, NODES_RECLASS_KIND, other_id)
    assert worker._process_reclass_jobs(5) == 1
    assert recorder.calls == 3  # one call — the neighbor's, not a re-take
    assert _reclass_job(settings, note_id).get("attention_at") is not None
    assert _reclass_job(settings, other_id).get("status") == "done"
    service.close()


# --- the edit protocol of the carriers (fix-3, V-4): a text edit releases ---


def test_sweep_text_edit_releases_classify_carrier(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A text edit of a frozen note releases the classify carrier (`reason =
    edit`), the row closes and the next sweep classifies the note again."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(
        settings, title="заметка под карантином", summary="готовая выжимка",
        summary_status="ok",
    )
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body("просто текст")),
            httpx.Response(200, json=ok_body(VALID_NULL)),
        ],
    )
    worker = _worker(settings, service)
    caplog.set_level(logging.INFO, logger="app")

    assert worker._sweep_classifier(5) == 0  # no_progress -> quarantine
    assert recorder.calls == 2
    carrier = _op_carrier_row(settings, "classify", note_id)
    assert carrier["status"] == "pending" and carrier["attention_at"] is not None
    # The edit baseline is the NOTE text, not the model input (title+summary).
    assert json.loads(carrier["payload"])["note_text_fp"] == _note_text_fingerprint(
        NOTE
    )

    _edit_text(settings, note_id, "исправленный текст заметки")
    assert worker._sweep_classifier(5) == 1  # released and re-classified at once
    assert recorder.calls == 3
    carrier = _op_carrier_row(settings, "classify", note_id)
    assert carrier["status"] == "done" and carrier["attention_at"] is None
    released = _events(caplog, "job_attention_released")
    assert any(
        getattr(record, "reason", None) == "edit"
        and getattr(record, "note_id", None) == note_id
        for record in released
    )
    assert _note_row(settings, note_id)["classified_at"] is not None
    service.close()


def test_sweep_unchanged_text_keeps_classify_carrier(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No text edit -> no release call and no model call; the carrier stays."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(
        settings, title="неизменная заметка", summary="готовая выжимка",
        summary_status="ok",
    )
    service, recorder = make_service(
        settings, [httpx.Response(200, json=ok_body("просто текст"))]
    )
    worker = _worker(settings, service)
    caplog.set_level(logging.INFO, logger="app")

    assert worker._sweep_classifier(5) == 0
    calls = recorder.calls
    assert worker._sweep_classifier(5) == 0
    assert recorder.calls == calls  # the frozen note is not the sweep's work
    carrier = _op_carrier_row(settings, "classify", note_id)
    assert carrier["status"] == "pending" and carrier["attention_at"] is not None
    assert not _events(caplog, "job_attention_released")
    service.close()


def test_title_text_edit_releases_carrier(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A text edit of a title-freezing note releases the title carrier and the
    title is generated in the same run (`reason = edit`)."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(settings, title=None)
    summarizer = FixedSummarizer("Заголовок три слова")
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=summarizer)
    worker._ensure_job_table()
    worker._quarantine_note(TITLE_JOB, note_id, "format", Violation(kind="format"))
    caplog.set_level(logging.INFO, logger="app")

    _edit_text(settings, note_id, "исправленный текст без заголовка")
    assert worker.process_title_pending() == 1
    carrier = _op_carrier_row(settings, TITLE_JOB, note_id)
    assert carrier["status"] == "done" and carrier["attention_at"] is None
    released = _events(caplog, "job_attention_released")
    assert any(
        getattr(record, "reason", None) == "edit"
        and getattr(record, "note_id", None) == note_id
        for record in released
    )
    with session(settings) as conn:
        title = conn.execute(
            "SELECT title FROM notes WHERE id = ?", (note_id,)
        ).fetchone()["title"]
    assert title is not None


def test_title_unchanged_text_keeps_carrier(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No text edit -> the title carrier stays, no title and no model call."""
    settings = _settings(tmp_path, monkeypatch)
    note_id = _seed_note(settings, title=None)
    summarizer = FixedSummarizer("Заголовок три слова")
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=summarizer)
    worker._ensure_job_table()
    worker._quarantine_note(TITLE_JOB, note_id, "format", Violation(kind="format"))
    caplog.set_level(logging.INFO, logger="app")

    assert worker.process_title_pending() == 0
    assert summarizer.calls == []
    carrier = _op_carrier_row(settings, TITLE_JOB, note_id)
    assert carrier["status"] == "pending" and carrier["attention_at"] is not None
    assert not _events(caplog, "job_attention_released")


def test_summarize_text_edit_release_regression(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The summarize edit protocol still works: an edit releases the carrier,
    no edit keeps it (the pre-fix behavior must not regress)."""
    settings = _settings(tmp_path, monkeypatch)
    edited_id = _seed_note(settings, title="редактируемая заметка")
    frozen_id = _seed_note(settings, title="замороженная заметка")
    summarizer = FixedSummarizer("фикс-суммари.")
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=summarizer)
    worker._ensure_job_table()
    worker._quarantine_note(SUMMARIZE_JOB, edited_id, "empty", Violation(kind="empty"))
    worker._quarantine_note(SUMMARIZE_JOB, frozen_id, "empty", Violation(kind="empty"))
    caplog.set_level(logging.INFO, logger="app")

    _edit_text(settings, edited_id, "исправленный текст редактируемой заметки")
    assert worker.process_summary_pending() == 1  # only the edited note
    released = _events(caplog, "job_attention_released")
    assert any(
        getattr(record, "reason", None) == "edit"
        and getattr(record, "note_id", None) == edited_id
        for record in released
    )
    assert not any(
        getattr(record, "note_id", None) == frozen_id for record in released
    )
    edited = _op_carrier_row(settings, SUMMARIZE_JOB, edited_id)
    assert edited["status"] == "done" and edited["attention_at"] is None
    frozen = _op_carrier_row(settings, SUMMARIZE_JOB, frozen_id)
    assert frozen["status"] == "pending" and frozen["attention_at"] is not None
