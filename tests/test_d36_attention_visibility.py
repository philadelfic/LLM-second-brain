"""The frozen work must be visible in the queue (LSBN-D-36, the QA-7 defect).

The acceptance QA-7 (the report of the S-20 re-acceptance, §5): a summary longer
than the limit → three repair rounds → `repair_result=quarantine` → the job goes
to `job_attention (rounds_exhausted)`. The behavior itself is BY DESIGN (the
operator decides — the ruling R-2: the branch `rounds_exhausted`/attention is not
touched). The DEFECT was the visibility: the frozen job stays `status='pending'`
with `attention_at`, and the frozen note is excluded from the `pending` counter
(the carrier predicate) — so `/health.queues` showed nothing at all
(`queues.summarize.pending=0`, `attention=0`) and the work was invisible in the
queue.

The fix is the surface of observability: the frozen carriers of an operation are
counted in the `attention` counter of its queue (`waiting` — the attentioned
ones, the framework's shape), so the frozen work is visible in `/health.queues`
exactly as the merge/judge queues show their frozen jobs.

The unit on the host: a unit without a network.
"""

from __future__ import annotations

import pytest
from fakes import FailingEmbedder, FixedSummarizer

from app.config import Settings, get_settings
from app.services.summary import SummaryError
from app.services.validators import Violation
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction


class QuarantiningSummarizer:
    """The summarizer of the QA-7 scenario: the repair loop runs out of rounds."""

    def summarize(self, text, *, note_id=None):
        raise SummaryError(
            "too long",
            stop_reason="rounds_exhausted",
            rounds=3,
            violation=Violation(kind="too_long", need=150, got=162),
        )

    def title(self, text, *, note_id=None):
        raise SummaryError(
            "too long",
            stop_reason="rounds_exhausted",
            rounds=3,
            violation=Violation(kind="too_long", need=150, got=162),
        )

    def merge(self, *args, **kwargs):
        raise SummaryError("merge", stop_reason="rounds_exhausted", rounds=3)

    def split(self, *args, **kwargs):
        raise SummaryError("split", stop_reason="rounds_exhausted", rounds=3)

    def close(self) -> None:
        """The interface of the summarizer service."""


def _settings(tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _worker(settings: Settings, summarizer=None) -> BackgroundWorker:
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=summarizer)
    worker._ensure_job_table()
    return worker


def _seed_note(
    settings: Settings,
    *,
    title: str | None = "заготовленный заголовок",
    text: str = "текст заметки для носителя",
    summary: str = "",
    summary_status: str = "pending",
) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (namespace, title, text, summary, summary_status) "
            "VALUES (?, ?, ?, ?, ?)",
            ("default", title, text, summary, summary_status),
        )
        return int(cursor.lastrowid or 0)


def test_rounds_exhausted_summarize_job_is_visible_in_the_queue(
    tmp_path, monkeypatch
) -> None:
    """QA-7: the frozen summarize job is counted in `queues.summarize.attention`."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, QuarantiningSummarizer())
    _seed_note(settings, text="текст заметки " * 50)

    worker.process_summary_pending()

    queues = worker.queues_health()
    assert queues["summarize"]["pending"] == 0  # the frozen note is not takeable
    assert queues["summarize"]["attention"] == 1  # but it IS visible
    assert queues["summarize"]["waiting"] == 1  # the attentioned ones are waiting
    assert queues["summarize"]["oldest_pending_sec"] is not None
    # The legacy aggregate of the cycle sees the same frozen work.
    assert queues["summary"]["attention"] == 1
    # The operation surface and the queue surface agree.
    assert worker.slots_health()["summarize"]["attention"] == 1


def test_the_frozen_note_stays_pending_and_is_not_lost(tmp_path, monkeypatch) -> None:
    """The branch itself is unchanged (R-2): the job stays pending with attention."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, QuarantiningSummarizer())
    note_id = _seed_note(settings, text="текст заметки " * 50)

    worker.process_summary_pending()

    with session(settings) as conn:
        row = conn.execute(
            "SELECT status, attention_at, last_outcome FROM worker_jobs "
            "WHERE slot = 'summarize' AND kind = 'summarize' AND note_id = ?",
            (note_id,),
        ).fetchone()
        note = conn.execute(
            "SELECT summary_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
    assert row["status"] == "pending"  # by design — the operator decides
    assert row["attention_at"] is not None
    assert row["last_outcome"] == "rounds_exhausted"
    assert note["summary_status"] == "pending"  # nothing was saved


def test_the_released_carrier_leaves_the_queue(tmp_path, monkeypatch) -> None:
    """The operator's retry — the frozen work returns to the queue as new."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, QuarantiningSummarizer())
    note_id = _seed_note(settings, text="текст заметки " * 50)
    worker.process_summary_pending()
    assert worker.queues_health()["summarize"]["attention"] == 1

    with session(settings) as conn:
        job_id = int(
            conn.execute(
                "SELECT id FROM worker_jobs WHERE slot = 'summarize' "
                "AND kind = 'summarize' AND note_id = ?",
                (note_id,),
            ).fetchone()["id"]
        )
    assert worker.release_attention(job_id)["released"] is True

    queues = worker.queues_health()
    assert queues["summarize"]["attention"] == 0
    assert queues["summarize"]["pending"] == 1  # the note is the work again
    assert queues["summary"]["attention"] == 0


def test_the_title_and_classify_carriers_are_visible_in_their_queues(
    tmp_path, monkeypatch
) -> None:
    """The other two carrier operations: the frozen work is visible too."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, FixedSummarizer("Фикс-суммари."))
    title_id = _seed_note(settings, title=None)
    classify_id = _seed_note(
        settings, summary="готовое саммари", summary_status="ok"
    )

    worker._quarantine_note("title", title_id, "format", Violation(kind="format"))
    worker._quarantine_note("classify", classify_id, "label", Violation(kind="label"))

    queues = worker.queues_health()
    assert queues["title"]["pending"] == 0
    assert queues["title"]["attention"] == 1
    assert queues["title"]["waiting"] == 1
    assert queues["classify"]["attention"] == 1
    assert queues["classify"]["waiting"] == 1
    assert worker.slots_health()["title"]["attention"] == 1
    assert worker.slots_health()["classify"]["attention"] == 1


def test_the_queue_counters_are_untouched_without_a_frozen_carrier(
    tmp_path, monkeypatch
) -> None:
    """No carrier — the counters are as before (the fix adds nothing to them)."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, FixedSummarizer("Фикс-суммари."))
    _seed_note(settings, text="текст заметки " * 50)

    queues = worker.queues_health()
    assert queues["summarize"]["pending"] == 1
    assert queues["summarize"]["attention"] == 0
    assert queues["summarize"]["waiting"] == 0
    assert queues["title"]["pending"] == 0
    assert queues["title"]["attention"] == 0
    assert queues["classify"]["attention"] == 0


def test_the_health_surface_shows_the_frozen_work(client, token) -> None:
    """`/health.queues` — the frozen work is visible to the operator."""
    response = client.post(
        "/notes",
        json={"text": "текст заметки " * 50, "title": "Заметка для очереди"},
        headers={"Authorization": f"Bearer {token}"},
    )
    note_id = int(response.json()["id"])
    worker = client.app.state.worker
    worker._quarantine_note(
        "summarize", note_id, "rounds_exhausted", Violation(kind="too_long")
    )

    body = client.get("/health").json()
    assert body["queues"]["summarize"]["attention"] == 1
    assert body["queues"]["summarize"]["waiting"] == 1
    # The operator handle sees the same task (the surface of the listing).
    attention = client.get(
        "/jobs/attention", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert attention["total"] == 1
    assert attention["jobs"][0]["note_id"] == note_id
