"""The background worker (Phases 3-4): batches, the back-off, the loop, a graceful stop.

ARCH §3.4: two independent queues (pending_vector since Phase 3,
pending_summary since Phase 4); the back-off 30s → x2 → max 15 min —
separately per queue; a success in a queue resets only its interval. In the
API tests the loop lives inside TestClient (offline); here — a unit over
batches/intervals + asyncio loop tests with PENDING_RETRY_SEC=0.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fakes import (
    FailingEmbedder,
    FailingSummarizer,
    FixedClassifier,
    FixedSummarizer,
    HashEmbedder,
    RecordingDedup,
    vectorize_notes,
)

from app.config import get_settings
from app.services.classifier import Classification
from app.services.jobs import MAX_INTERVAL_SEC, next_interval
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage import vectors
from app.storage.db import init_db, session, transaction


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # LSBN-T-37 (3.6.3): this suite checks the model path of the summary —
    # the short text rule is off here; its own suite is
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def fast(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Like settings but with PENDING_RETRY_SEC=0 — the loop without pauses."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # LSBN-T-37 (3.6.3): this suite checks the model path of the summary —
    # the short text rule is off here; its own suite is
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def slow(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Like settings but with PENDING_RETRY_SEC=1 — the intervals are distinguishable in time."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # LSBN-T-37 (3.6.3): this suite checks the model path of the summary —
    # the short text rule is off here; its own suite is
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("PENDING_RETRY_SEC", "1")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def make_worker(settings, embedding, summarizer=None) -> BackgroundWorker:
    return BackgroundWorker(settings, embedding, summarizer)


def _wait_until(fn, timeout: float = 5.0) -> bool:
    """Polling an observable state (a field/a counter), not blind pauses.

    lsbdef-0009/0010: waiting for a worker event (a back-off interval, a
    queue counter, a DB record) is a deterministic replacement for a time
    race.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if fn():
            return True
        time.sleep(0.05)
    return False


# --- batches ----------------------------------------------------------------------


def test_process_pending_vectorizes_batch(settings) -> None:
    notes = NoteService(settings, FailingEmbedder())
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    for text in texts:  # FailingEmbedder → pending without vectors
        notes.save(text)
    worker = make_worker(settings, HashEmbedder(8))
    assert worker.process_pending() == 2
    with session(settings) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM notes WHERE vector_status = 'ok'"
        ).fetchone()[0] == 2
        assert vectors.count(conn) == 2
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(texts[0]), abs=1e-6
        )


def test_process_pending_empty_queue(settings) -> None:
    assert make_worker(settings, HashEmbedder(8)).process_pending() == 0


def test_process_failure_keeps_pending(settings) -> None:
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка без сервера")
    worker = make_worker(settings, FailingEmbedder())
    assert worker.process_pending() == 0
    with session(settings) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = 1"
        ).fetchone()
        assert row["vector_status"] == "pending"
        assert vectors.count(conn) == 0


def test_process_skips_trash(settings) -> None:
    """Trash is not vectorized further: the queue is active notes only."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("удалим меня до воркера")
    notes.delete(1)
    notes.save("остаюсь в очереди до самого воркера")
    worker = make_worker(settings, HashEmbedder(8))
    assert worker.process_pending() == 1
    with session(settings) as conn:
        assert vectors.get_vector(conn, 1) is None  # trash gets no vector
        assert vectors.get_vector(conn, 2) is not None


def test_process_respects_limit(settings) -> None:
    notes = NoteService(settings, FailingEmbedder())
    for number in range(3):
        notes.save(f"заметка очереди {number} с индивидуальной темой")
    worker = make_worker(settings, HashEmbedder(8))
    assert worker.process_pending(limit=2) == 2
    assert worker.process_pending(limit=2) == 1
    assert worker.process_pending() == 0


class MidFlightUpdateEmbedder(HashEmbedder):
    """A fake race: while the worker encodes a batch, one note is updated
    (pool 1, an analog of MidFlightUpdateSummarizer for the embedding loop)."""

    def __init__(self, dim: int, notes_service, note_id: int, new_text: str) -> None:
        super().__init__(dim)
        self._notes = notes_service
        self._note_id = note_id
        self._new_text = new_text

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result = super().embed_texts(texts)
        self._notes.update(self._note_id, self._new_text)  # the text changes here
        return result


class MidFlightTitleEmbedder(HashEmbedder):
    """A fake race over the title: while the worker encodes a batch, the
    note title changes (pool 1, lsb-0001 FR-1.1: the guard extended to title).

    An analog of MidFlightUpdateEmbedder but only the title changes (an
    update with a valid title would overwrite the text too): a direct row
    edit in the DB — an imitation of a title generation/an operator edit
    between the read and the vector write.
    """

    def __init__(self, dim: int, settings, note_id: int, new_title: str) -> None:
        super().__init__(dim)
        self._settings = settings
        self._note_id = note_id
        self._new_title = new_title

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result = super().embed_texts(texts)
        # The title changes between the worker read and the vector write.
        with session(self._settings) as conn, transaction(conn):
            conn.execute(
                "UPDATE notes SET title = ? WHERE id = ?",
                (self._new_title, self._note_id),
            )
        return result


def test_process_pending_race_with_update(settings) -> None:
    """A race with memory_update: a stale vector is not written, no judge job
    is created; the other notes of the batch are vectorized normally (pool 1)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("старый текст, который изменят во время кодирования")
    notes.save("вторая заметка партии, не тронутая гонкой")
    racy = MidFlightUpdateEmbedder(
        8, notes, 1, "новый текст, записанный прямо во время кодирования"
    )
    worker = make_worker(settings, racy)
    assert worker.process_pending() == 1  # only the second one is actually vectorized
    with session(settings) as conn:
        row1 = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row1["vector_status"] == "pending"  # the race: it stayed pending
        assert vectors.get_vector(conn, 1) is None  # no stale vector
        row2 = conn.execute("SELECT * FROM notes WHERE id = 2").fetchone()
        assert row2["vector_status"] == "ok"
        assert vectors.get_vector(conn, 2) is not None
        # a judge job only for the actually vectorized one (id=2)
        jobs = conn.execute(
            "SELECT note_id FROM worker_jobs "
            "WHERE slot='judge' AND kind='dedup' ORDER BY note_id"
        ).fetchall()
        assert [j["note_id"] for j in jobs] == [2]


def test_process_pending_race_retry_vectorizes_new_text(settings) -> None:
    """A retry: the next batch encodes the new text → ok, the vector of the
    new text, a judge job created (pool 1)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("старый текст, который изменят во время кодирования")
    notes.save("вторая заметка партии, не тронутая гонкой")
    racy = MidFlightUpdateEmbedder(
        8, notes, 1, "новый текст, записанный прямо во время кодирования"
    )
    worker = make_worker(settings, racy)
    worker.process_pending()  # the first race: id=1 stayed pending
    # the retry: id=1 is already encoded over the new text
    assert worker.process_pending() == 1
    with session(settings) as conn:
        row = conn.execute("SELECT * FROM notes WHERE id = 1").fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(
                "новый текст, записанный прямо во время кодирования"
            ),
            abs=1e-6,
        )
        jobs = conn.execute(
            "SELECT note_id FROM worker_jobs "
            "WHERE slot='judge' AND kind='dedup' ORDER BY note_id"
        ).fetchall()
        assert [j["note_id"] for j in jobs] == [1, 2]


def test_process_pending_race_with_title_change(settings) -> None:
    """A race over the title (pool 1, lsb-0001 FR-1.1): the title changed
    between the read and the write → the guard (`title IS ?`) does not let
    the stale vector through: the status stays pending, no vector and no
    judge job; the next batch encodes already with the new title
    (title+text)."""
    notes = NoteService(settings, FailingEmbedder())
    text = "текст заметки, название которой сменят во время кодирования"
    notes.save(text, title="Старое название")
    worker = make_worker(
        settings, MidFlightTitleEmbedder(8, settings, 1, "Новое название")
    )
    assert worker.process_pending() == 0  # the guard: the stale vector is not written
    with session(settings) as conn:
        row = conn.execute(
            "SELECT vector_status, title FROM notes WHERE id = 1"
        ).fetchone()
        assert row["vector_status"] == "pending"  # the race: it stayed pending
        assert row["title"] == "Новое название"  # the title change did go through
        assert vectors.get_vector(conn, 1) is None  # no stale vector
    # no judge jobs: the vector is not ready (the table is created by the
    # worker lazily — there were no vectorizations here, we create it
    # manually as _create_job does)
    worker._ensure_job_table()
    with session(settings) as conn:
        jobs = conn.execute(
            "SELECT COUNT(*) FROM worker_jobs "
            "WHERE slot='judge' AND kind='dedup'"
        ).fetchone()[0]
        assert jobs == 0
    # the retry: the encoding is already with the new title (title+text)
    assert make_worker(settings, HashEmbedder(8)).process_pending() == 1
    with session(settings) as conn:
        assert vectors.get_vector(conn, 1) == pytest.approx(
            HashEmbedder(8).embed(f"Новое название\n{text}"), abs=1e-6
        )


# --- back-off ----------------------------------------------------------------------


def test_next_interval_formula() -> None:
    assert next_interval(30.0, 30) == 60.0
    assert next_interval(480.0, 30) == 900.0  # 960 truncated by the cap
    assert next_interval(900.0, 30) == 900.0
    assert next_interval(MAX_INTERVAL_SEC, 30) == MAX_INTERVAL_SEC


def test_worker_starts_at_configured_interval(settings) -> None:
    worker = make_worker(settings, HashEmbedder(8))
    assert worker.interval == 30.0
    assert worker.summary_interval == 30.0  # the summary queue has its own counter
    assert worker.interval != MAX_INTERVAL_SEC


# --- the live loop (asyncio) ------------------------------------------------------


@pytest.mark.asyncio
async def test_run_catches_pending_and_resets_interval(fast) -> None:
    """The worker loop catches the pending and returns the interval to the start."""
    notes = NoteService(fast, FailingEmbedder())
    notes.save("отложенный текст для цикла воркера")
    worker = make_worker(fast, HashEmbedder(8))
    task = asyncio.create_task(worker.run())
    status = None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with session(fast) as conn:
            status = conn.execute(
                "SELECT vector_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status == "ok"
    # a success reset the interval to the start one (PENDING_RETRY_SEC=0)
    assert worker.interval == float(fast.pending_retry_sec)


@pytest.mark.asyncio
async def test_stop_terminates_idle_loop(fast) -> None:
    """A soft stop: a loop with an empty queue finishes by itself, without CancelledError."""
    worker = make_worker(fast, HashEmbedder(8))
    task = asyncio.create_task(worker.run())
    worker.stop()
    await asyncio.wait_for(task, timeout=2.0)  # does not fall, does not hang
    assert task.done() and task.cancelled() is False


# --- the application lifecycle ------------------------------------------------


@pytest.fixture
def fast_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """A safety worker interval of 1 s — the "clock" of its start run.

    lsbdef-0009: the test needs an observable sign that "the embedding loop
    passed its start run" — that is the growth of its back-off interval. The
    fixture is declared in the test BEFORE `client`: pytest sets the fixtures
    in the parameter order, so the environment is applied before the app
    assembly (otherwise the interval would be 30 s).
    """
    monkeypatch.setenv("PENDING_RETRY_SEC", "1")
    get_settings.cache_clear()


def test_app_lifespan_starts_and_stops_worker(client, test_env) -> None:
    """create_app: the worker lives in the lifespan and is shut down correctly (TestClient)."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["embedding_ok"] is None  # no attempts were made


def test_save_makes_no_embedding_attempt(fast_backoff, client, token) -> None:
    """Phase 8: the save does not encode synchronously — embedding_ok stays
    None (no encoding attempts), the note sits in the pending_vector queue.

    lsbdef-0009: before saving we wait for an observable worker state — the
    embedding loop passed its start run and went into waiting (its safety
    interval grew). Without this wait the request raced the start run: a
    note picked by it gave a real (failed) encoding attempt, and /health
    returned embedding_ok=false — a false red of the full run.
    """
    worker = client.app.state.worker
    start_interval = float(get_settings().pending_retry_sec)
    assert _wait_until(lambda: worker.interval > start_interval), (
        "embedding-петля не ушла в ожидание — стартовый прогон не завершён"
    )
    client.post(
        "/notes",
        # Phase 11, follow-up 5b: REST strict — a POST without a title → 422;
        # by the client contract we pass a valid title (≤5 words).
        json={"text": "заметка до health-опроса", "title": "Заметка health"},
        headers={"Authorization": f"Bearer {token}"},
    )
    body = client.get("/health").json()
    assert body["embedding_ok"] is None  # no encoding attempts were made
    assert body["pending_vector"] == 1  # the vector queue — to the worker

# --- the summary queue (Phase 4, mode "B") ----------------------------------------


class MidFlightUpdateSummarizer(FixedSummarizer):
    """A fake race: while the worker generates, the note is updated (ARCH §4.5)."""

    def __init__(self, notes_service, note_id: int, new_text: str) -> None:
        super().__init__("Суммари старого текста.")
        self._notes = notes_service
        self._note_id = note_id
        self._new_text = new_text

    def summarize(self, text: str, *, note_id: int | None = None) -> str:
        result = super().summarize(text)
        self._notes.update(self._note_id, self._new_text)  # the text changes here
        return result


def test_process_summary_fills_pending(settings) -> None:
    notes = NoteService(settings, FailingEmbedder())  # save → all the statuses pending
    saved = notes.save("заметка, ждущая суммаризацию фоновым воркером")
    worker = make_worker(
        settings, HashEmbedder(8), FixedSummarizer("Суммари одним предложением.")
    )
    assert worker.process_summary_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status FROM notes WHERE id = ?",
            (saved["id"],),
        ).fetchone()
        assert row["summary"] == "Суммари одним предложением."
        assert row["summary_status"] == "ok"


def test_process_summary_caps_model_answer_at_limit(settings) -> None:
    """A model answer longer than the limit is saved truncated (the 3.1.0
    gate, 2026-09-19): in the DB — ≤ MAX_SUMMARY_CHARS at a word boundary
    with an ellipsis, in the outputs — exactly it (the ready one), not a
    fallback slice of the note text."""
    notes = NoteService(settings, FailingEmbedder())
    saved = notes.save("заметка, ждущая суммаризацию фоновым воркером")
    long_answer = "Плотный ответ модели по заметке. " * 12  # ~370 chars
    assert len(long_answer) > settings.max_summary_chars
    worker = make_worker(settings, HashEmbedder(8), FixedSummarizer(long_answer))
    assert worker.process_summary_pending() == 1
    with session(settings) as conn:
        summary = conn.execute(
            "SELECT summary FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()["summary"]
    assert len(summary) <= settings.max_summary_chars
    assert summary.endswith("…")
    assert long_answer.startswith(summary[:-1])  # a prefix of the answer, not an invention
    assert long_answer[len(summary) - 1].isspace()  # cut at a word boundary
    fetched = notes.get([saved["id"]])["notes"][0]
    assert fetched["summary"] == summary
    assert fetched["summary_status"] == "ok"


def test_process_summary_empty_queue(settings) -> None:
    worker = make_worker(settings, HashEmbedder(8), FixedSummarizer())
    assert worker.process_summary_pending() == 0
    assert worker.summary_interval == float(settings.pending_retry_sec)


def test_process_summary_failure_keeps_pending(settings) -> None:
    """A generation failure: the status/the signature untouched, the output has the fallback truncation."""
    notes = NoteService(settings, FailingEmbedder())
    saved = notes.save("заметка при отказе суммаризатора")
    fake = FailingSummarizer()
    worker = make_worker(settings, FailingEmbedder(), fake)
    assert worker.process_summary_pending() == 0
    assert fake.calls == ["заметка при отказе суммаризатора"]  # the attempt happened
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status FROM notes WHERE id = ?",
            (saved["id"],),
        ).fetchone()
        assert row["summary"] == ""
        assert row["summary_status"] == "pending"
    # the output before readiness: the fallback truncation + pending (FR-1/FR-3)
    fetched = notes.get([saved["id"]])["notes"][0]
    assert fetched["summary"] == "заметка при отказе суммаризатора"
    assert fetched["summary_status"] == "pending"


def test_process_summary_skips_trash(settings) -> None:
    """Trash is not summarized further: the queue is active notes only."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("удалим до суммаризации")
    notes.delete(1)
    notes.save("остаюсь в суммаризационной очереди")
    worker = make_worker(settings, FailingEmbedder(), FixedSummarizer("Суммари живых."))
    assert worker.process_summary_pending() == 1
    with session(settings) as conn:
        statuses = {
            row["id"]: (row["summary"], row["summary_status"])
            for row in conn.execute(
                "SELECT id, summary, summary_status FROM notes ORDER BY id"
            ).fetchall()
        }
        assert statuses[1] == ("", "pending")  # trash: the queue did not touch it
        assert statuses[2] == ("Суммари живых.", "ok")


def test_process_summary_respects_limit(settings) -> None:
    notes = NoteService(settings, FailingEmbedder())
    for number in range(3):
        notes.save(f"заметка суммаризации {number}, тема отдельная")
    worker = make_worker(settings, FailingEmbedder(), FixedSummarizer("С."))
    assert worker.process_summary_pending(limit=2) == 2
    assert worker.process_summary_pending(limit=2) == 1
    assert worker.process_summary_pending() == 0


def test_process_summary_race_with_update(settings) -> None:
    """A race with memory_update: a summary of the old text does not overwrite the fresh note."""
    notes = NoteService(settings, FailingEmbedder())
    saved = notes.save("старый текст, который изменят во время генерации")
    racy = MidFlightUpdateSummarizer(
        notes, saved["id"], "новый текст, записанный прямо во время генерации"
    )
    worker = make_worker(settings, FailingEmbedder(), racy)
    assert worker.process_summary_pending() == 0  # the text changed — no record
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status FROM notes WHERE id = ?",
            (saved["id"],),
        ).fetchone()
        assert row["summary"] == ""
        assert row["summary_status"] == "pending"  # it will be caught up as a common pending
    # the note will still be summarized later over the new text
    worker._summarizer = FixedSummarizer("Свежее суммари нового текста.")
    assert worker.process_summary_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status FROM notes WHERE id = ?",
            (saved["id"],),
        ).fetchone()
        assert row["summary"] == "Свежее суммари нового текста."
        assert row["summary_status"] == "ok"


def test_process_summary_without_summarizer(settings) -> None:
    """DI None (the Phase 3 test mode): the queue is not served, no fall."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка без суммаризатора в воркере")
    assert make_worker(settings, HashEmbedder(8)).process_summary_pending() == 0
    with session(settings) as conn:
        assert conn.execute(
            "SELECT summary_status FROM notes WHERE id = 1"
        ).fetchone()[0] == "pending"


@pytest.mark.asyncio
async def test_run_catches_pending_summary(fast) -> None:
    """The worker loop catches the pending_summary up to ok (mode "B" works)."""
    notes = NoteService(fast, FailingEmbedder())
    notes.save("отложенный текст для суммаризации циклом")
    worker = make_worker(fast, FailingEmbedder(), FixedSummarizer("Суммари цикла."))
    task = asyncio.create_task(worker.run())
    status = None
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with session(fast) as conn:
            row = conn.execute(
                "SELECT summary, summary_status FROM notes WHERE id = 1"
            ).fetchone()
            status = row["summary_status"]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status == "ok"
    assert row["summary"] == "Суммари цикла."
    # a success reset the interval to the start one (PENDING_RETRY_SEC=0)
    assert worker.summary_interval == float(fast.pending_retry_sec)


@pytest.mark.asyncio
async def test_run_summary_survives_non_slug_domain_hint(fast) -> None:
    """Pool 2: a garbage classifier output (a non-slug domain_hint →
    NamespaceValidationError from _auto_move_target) does not kill the
    summary loop: the loop keeps working, the following notes are
    summarized normally."""
    notes = NoteService(fast, FailingEmbedder())
    notes.save("заметка с мусорной разметкой классификатора")
    classifier = FixedClassifier(Classification("Работа", 0.9))
    worker = BackgroundWorker(
        fast, FailingEmbedder(), FixedSummarizer("Суммари цикла."), classifier=classifier
    )
    task = asyncio.create_task(worker.run())
    # the first note: the summarization is done, the classification fell (contained)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with session(fast) as conn:
            status = conn.execute(
                "SELECT summary_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    assert status == "ok"
    with session(fast) as conn:
        row = conn.execute(
            "SELECT namespace FROM notes WHERE id = 1"
        ).fetchone()
        assert row["namespace"] == "default"  # no move happened
    # the loop is alive: the second note is summarized too
    notes.save("вторая заметка после сбоя классификатора")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with session(fast) as conn:
            status2 = conn.execute(
                "SELECT summary_status FROM notes WHERE id = 2"
            ).fetchone()[0]
        if status2 == "ok":
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status2 == "ok"


@pytest.mark.asyncio
async def test_backoff_independent_per_queue(slow) -> None:
    """ARCH §3.4: the back-off is independent — a vectorization failure does not disturb the summarization."""
    notes = NoteService(slow, FailingEmbedder())
    notes.save("заметка для независимости очередей воркера")
    worker = make_worker(slow, FailingEmbedder(), FailingSummarizer())
    task = asyncio.create_task(worker.run())
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and worker.interval <= 1.0:
        await asyncio.sleep(0.05)
    assert worker.interval > 1.0  # the vector queue is in the back-off
    # we "fix" the summarizer on the fly: the summary loop drains its queue
    worker._summarizer = FixedSummarizer("Позднее, но успешное суммари.")
    # No. 39: the summarization failures opened the summary slot pause (the
    # back-off cap) — having "fixed" the slot we release the break the same
    # way a successful hit does.
    # LSBN-S-21: the breakers are per operation: the summary operation is
    # `summarize`.
    worker._breakers["summarize"].note_success()
    status = None
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline:
        with session(slow) as conn:
            status = conn.execute(
                "SELECT summary_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        # lsbdef-0010: a success is seen by the observable state — an 'ok'
        # record in the DB AND a reset interval of its own queue. The loop
        # resets the interval only AFTER the record commit (and may not make
        # it before task.cancel() — then an instant assert read an
        # intermediate state: under the load of the full run 2.0 != 1.0).
        if status == "ok" and worker.summary_interval == float(
            slow.pending_retry_sec
        ):
            break
        await asyncio.sleep(0.05)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status == "ok"
    # a success reset only the interval counter of its own queue
    assert worker.summary_interval == float(slow.pending_retry_sec)
    assert worker.interval > float(slow.pending_retry_sec)  # the vector one is still growing


# --- Phase 11 (decision no. 10): the per slot loops, the title dogen, the dependencies ---


class BlockingEmbedder(HashEmbedder):
    """An embedder blocking the embedding loop (the loop parallelism check)."""

    def __init__(self, dim: int, delay: float = 0.5) -> None:
        super().__init__(dim)
        self.delay = delay

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        time.sleep(self.delay)
        return super().embed_texts(texts)


class ConcurrentTrackingSummarizer(FixedSummarizer):
    """A summarizer tracking the maximal call concurrency.

    The summary loop processes the notes sequentially (one task at a time
    per slot endpoint) — max_active must stay 1.
    """

    def __init__(self) -> None:
        super().__init__()
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def summarize(self, text: str, *, note_id: int | None = None) -> str:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            return super().summarize(text)
        finally:
            with self._lock:
                self.active -= 1


def test_judge_interval_starts_at_configured(settings) -> None:
    """Its own independent loop = its own back-off counter (decision no. 10)."""
    worker = make_worker(settings, HashEmbedder(8))
    assert worker.judge_interval == float(settings.pending_retry_sec)


def test_title_dogen_generates_and_saves_valid(settings) -> None:
    """The title dogen (decision no. 9): a migration note (title IS NULL) →
    a thinking summary slot call → a valid result written verbatim.
    3.10.0 (P-16): there is no mechanical trimming anymore — the title form
    (≤5 words, no markdown/quotes) is held by the validator and the repair
    in the same thread (tests/test_title_repair.py); the worker writes only
    a valid one."""
    notes = NoteService(settings, FailingEmbedder())
    saved = notes.save("заметка без названия")  # the legacy path → title=NULL
    worker = make_worker(
        settings,
        HashEmbedder(8),
        FixedSummarizer("один два три четыре пять"),
    )
    assert worker.process_title_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT title FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
    assert row["title"] == "один два три четыре пять"  # a valid one — verbatim
    assert len(row["title"].split()) == 5


def test_title_dogen_skips_notes_with_title(settings) -> None:
    """New notes always have a title — the dogen does not touch them (only NULL)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка с названием", title="Есть название")
    worker = make_worker(settings, HashEmbedder(8), FixedSummarizer("генерация"))
    assert worker.process_title_pending() == 0
    with session(settings) as conn:
        row = conn.execute("SELECT title FROM notes WHERE id = 1").fetchone()
    assert row["title"] == "Есть название"


def test_title_dogen_failure_keeps_null(settings) -> None:
    """A generation failure (NFR-3): the title stays NULL, a retry by the back-off."""
    notes = NoteService(settings, FailingEmbedder())
    saved = notes.save("заметка без названия")
    worker = make_worker(settings, HashEmbedder(8), FailingSummarizer())
    assert worker.process_title_pending() == 0
    with session(settings) as conn:
        row = conn.execute(
            "SELECT title FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
    assert row["title"] is None


def test_title_write_invalidates_full_vector(settings, caplog) -> None:
    """lsb-0001 FR-1.1: a title write invalidates the full vector — the
    title takes part in the encoding, a vector over the bare text goes
    stale.

    A note with a ready vector ('ok') and a NULL title → a title dogen: the
    title is written, notes_vec is detached (None), the status pending; the
    next batch encodes already with the title (title+text), the status
    'ok'. The event log honestly reports the invalidation fact
    (vector_invalidated)."""
    notes = NoteService(settings, FailingEmbedder())
    text = "текст заметки, название догенерирует воркер"
    saved = notes.save(text)  # the legacy path: title=NULL, the vectorization is background
    assert vectorize_notes(settings, HashEmbedder(8)) == 1  # a vector over the bare text
    embedder = HashEmbedder(8)
    with session(settings) as conn:
        assert vectors.get_vector(conn, saved["id"]) == pytest.approx(
            embedder.embed(text), abs=1e-6
        )
    worker = make_worker(
        settings, embedder, FixedSummarizer("Сгенерированное название")
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_title_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT title, vector_status FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
        assert row["title"] == "Сгенерированное название"
        assert row["vector_status"] == "pending"  # the vector went stale — re-encode
        assert vectors.get_vector(conn, saved["id"]) is None  # notes_vec is detached
    invalidated = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "title_generated"
    ]
    assert invalidated and invalidated[-1].vector_invalidated is True
    # the next batch: the encoding is already with the title (title+text)
    assert worker.process_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, saved["id"]) == pytest.approx(
            embedder.embed(f"Сгенерированное название\n{text}"), abs=1e-6
        )


def test_title_write_without_vector_stays_pending(settings, caplog) -> None:
    """A title dogen of a note WITHOUT a ready vector (pending): the title
    is written, there is nothing to drop (there was no vector), the status
    stays pending; the log honestly says vector_invalidated=False; the next
    batch encodes already with the title (title+text)."""
    notes = NoteService(settings, FailingEmbedder())
    text = "текст заметки без названия и без вектора"
    saved = notes.save(text)
    worker = make_worker(settings, HashEmbedder(8), FixedSummarizer("Позднее название"))
    with session(settings) as conn:
        assert vectors.get_vector(conn, saved["id"]) is None  # there was no vector at all
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_title_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT title, vector_status FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()
        assert row["title"] == "Позднее название"
        assert row["vector_status"] == "pending"  # the status did not slip
        assert vectors.get_vector(conn, saved["id"]) is None  # no vector
    invalidated = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "title_generated"
    ]
    assert invalidated and invalidated[-1].vector_invalidated is False
    # the next batch: the encoding is already with the title (title+text)
    assert worker.process_pending() == 1
    with session(settings) as conn:
        assert vectors.get_vector(conn, saved["id"]) == pytest.approx(
            HashEmbedder(8).embed(f"Позднее название\n{text}"), abs=1e-6
        )


def test_judge_job_created_after_vector(settings) -> None:
    """The dependency dispatcher (decision no. 10): a judge job appears ONLY
    after the note vector is ready (the embedding loop)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка для проверки зависимости")
    worker = make_worker(settings, HashEmbedder(8))
    # before the vectorization there are no judge jobs
    assert worker.process_judge_pending() == 0
    worker.process_pending()  # the vectorization → a judge job
    assert worker.process_judge_pending() == 1  # a judge job appeared


def test_merge_job_created_after_judge_verdict(settings) -> None:
    """The dependency dispatcher (decision no. 10): a merge job is created
    ONLY after the judge verdict (the judge loop) and goes into the summary
    slot."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer(merged="слитый текст"),
        RecordingDedup(candidates=[(1, 0.95)]),
    )
    worker.process_pending()
    # before the judge verdict there are no merge jobs
    assert worker.process_merge_pending() == 0
    worker.process_judge_pending()  # the verdict → a merge job
    assert worker.process_merge_pending() == 1


def test_merge_parts_carry_own_title(settings) -> None:
    """F-23 (item 1): every part has its own title — the early title is not
    inherited anymore; the originals go to the trash, the text lives in the
    part."""
    notes = NoteService(settings, FailingEmbedder())
    first = notes.save("ранняя заметка про бэкапы", title="Ранняя заметка")
    notes.save("поздняя заметка про деплои", title="Поздняя заметка")
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        FixedSummarizer(merged="слитый текст"),
        RecordingDedup(candidates=[(first["id"], 0.95)]),
    )
    worker.process_pending()
    worker.process_judge_pending()
    worker.process_merge_pending()
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, title, text, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(r["title"], r["deleted_at"] is not None) for r in rows[:2]] == [
        ("Ранняя заметка", True),
        ("Поздняя заметка", True),
    ]  # the originals in the trash with their own titles
    assert rows[2]["title"] == "Объединённая заметка"  # the part title from the merge
    assert rows[2]["text"] == "слитый текст" and rows[2]["deleted_at"] is None


def test_summary_loop_serializes_jobs(settings) -> None:
    """The serialization of the jobs of one slot: the summary loop processes
    the notes one by one (one task at a time per slot endpoint)."""
    notes = NoteService(settings, FailingEmbedder())
    for number in range(3):
        notes.save(f"заметка суммаризации {number}, тема отдельная")
    summarizer = ConcurrentTrackingSummarizer()
    worker = make_worker(settings, FailingEmbedder(), summarizer)
    assert worker.process_summary_pending() == 3
    assert summarizer.max_active == 1  # never more than one task


@pytest.mark.asyncio
async def test_embedding_loop_does_not_block_summary(fast) -> None:
    """The parallelism of different endpoints: the embedding loop (blocked)
    does not wait for the summary loop — the summarization catches up
    independently."""
    notes = NoteService(fast, FailingEmbedder())
    notes.save("заметка для параллельности петель")
    worker = make_worker(
        fast, BlockingEmbedder(8, delay=0.5), FixedSummarizer("Суммари параллельно.")
    )
    task = asyncio.create_task(worker.run())
    status = None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        with session(fast) as conn:
            status = conn.execute(
                "SELECT summary_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert status == "ok"  # the summary loop did not wait for the embedding loop


def test_classification_after_summarization(settings) -> None:
    """The dependency dispatcher (decision no. 10): the classification only
    after the summarization of the same note (the summary loop)."""
    NamespaceService(settings).create("work", "Рабочие заметки.")
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка про рабочие процессы")
    classifier = FixedClassifier(Classification("work", 0.95))
    worker = BackgroundWorker(
        settings, HashEmbedder(8), FixedSummarizer(), classifier=classifier
    )
    assert classifier.calls == []  # before the summarization there is no classification
    worker.process_summary_pending()  # the summarization → the classification
    assert len(classifier.calls) == 1


# --- the loop supervisor (pool 4) --------------------------------------------------


class FlakyEmbedder(HashEmbedder):
    """An embedder: the first two calls — an UNEXPECTED RuntimeError, then
    it works.

    Pool 4: the loop supervisor check — a RuntimeError (not an
    EmbeddingError, a "loud" failure) in an embedding loop iteration does
    not kill the coroutine. Two failures in a row give a stable observation
    window of the grown back-off interval (after one failure the interval
    has time to be reset by a successful retry).
    """

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls <= 2:
            raise RuntimeError("непредвиденный сбой кодирования")
        return super().embed_texts(texts)


@pytest.mark.asyncio
async def test_embedding_loop_survives_unexpected_failure(slow) -> None:
    """Pool 4: a RuntimeError in an embedding loop iteration does not kill
    the loop — a warning, a pause by the back-off (the interval grew), a
    repeated embedder call, the note is vectorized in the end; stop()
    finishes the loop."""
    notes = NoteService(slow, FailingEmbedder())
    notes.save("заметка для проверки супервизора embedding-петли")
    embedder = FlakyEmbedder(8)
    worker = make_worker(slow, embedder)
    task = asyncio.create_task(worker.run())
    deadline = time.monotonic() + 6.0
    # the first calls fell with RuntimeError → the loop is in the back-off, the interval grew
    while time.monotonic() < deadline and embedder.calls < 2:
        await asyncio.sleep(0.01)
    assert embedder.calls >= 2
    while (
        time.monotonic() < deadline
        and worker.interval <= float(slow.pending_retry_sec)
    ):
        await asyncio.sleep(0.01)
    assert worker.interval > float(slow.pending_retry_sec)  # the interval grew
    # the loop survived: the note is vectorized in the end
    status = None
    while time.monotonic() < deadline:
        with session(slow) as conn:
            status = conn.execute(
                "SELECT vector_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    assert status == "ok"
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


class FlakySummarizer(FixedSummarizer):
    """A summarizer: the first call — an UNEXPECTED RuntimeError, then it
    works.

    Pool 4: the summary loop supervisor check. The counter is `attempts`
    (not `calls`): `calls` of FixedSummarizer is the text journal, we do not
    overwrite it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    def summarize(self, text: str, *, note_id: int | None = None) -> str:
        self.attempts += 1
        if self.attempts == 1:
            raise RuntimeError("непредвиденный сбой суммаризации")
        return super().summarize(text)


@pytest.mark.asyncio
async def test_summary_loop_survives_unexpected_failure(fast) -> None:
    """Pool 4: a RuntimeError in a summary loop iteration does not kill the
    loop — a warning, a repeated summarizer call, the note is summarized in
    the end; stop() finishes the loop."""
    notes = NoteService(fast, FailingEmbedder())
    notes.save("заметка для проверки супервизора summary-петли", title="Заметка")
    summarizer = FlakySummarizer()
    worker = make_worker(fast, FailingEmbedder(), summarizer)
    task = asyncio.create_task(worker.run())
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and summarizer.attempts < 2:
        await asyncio.sleep(0.01)
    assert summarizer.attempts >= 2  # the loop survived the failure
    status = None
    while time.monotonic() < deadline:
        with session(fast) as conn:
            status = conn.execute(
                "SELECT summary_status FROM notes WHERE id = 1"
            ).fetchone()[0]
        if status == "ok":
            break
        await asyncio.sleep(0.01)
    assert status == "ok"  # the repeated iteration finished the summarization
    worker.stop()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


# --- pool 5: the worker_jobs hygiene (an index, a retention, a one-time DDL) --------


def _jobs_ts(days_ago: float) -> str:
    """A timestamp in the worker_jobs.updated_at format shifted by days_ago days."""
    moment = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _seed_worker_job(
    settings, note_id: int, status: str, updated_at: str, kind: str = "merge"
) -> None:
    """Insert a worker_jobs row with an explicit status/updated_at."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id, status, updated_at) "
            "VALUES ('summary', ?, ?, ?, ?)",
            (kind, note_id, status, updated_at),
        )


def test_ensure_job_table_creates_queue_index_once(settings) -> None:
    """Pool 5: after _ensure_job_table the worker_jobs index is present in
    sqlite_master; a repeated call creates no duplicates."""
    worker = make_worker(settings, HashEmbedder(8))
    worker._ensure_job_table()
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_worker_jobs_queue'"
        ).fetchall()
        assert [row["name"] for row in rows] == ["idx_worker_jobs_queue"]
    worker._ensure_job_table()  # a repeated call — IF NOT EXISTS, no duplicates
    with session(settings) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' "
            "AND name = 'idx_worker_jobs_queue'"
        ).fetchone()[0]
        assert count == 1


def test_purge_done_jobs_removes_only_stale_done(settings, caplog) -> None:
    """Pool 5: the retention — only done jobs older than 7 days are purged;
    the fresh done and the pending are untouched; a jobs_purged event in
    the log."""
    worker = make_worker(settings, HashEmbedder(8))
    worker._ensure_job_table()
    _seed_worker_job(settings, 1, "done", _jobs_ts(8))      # an old done → purge
    _seed_worker_job(settings, 2, "done", _jobs_ts(0))      # a fresh done → keep
    _seed_worker_job(settings, 3, "pending", _jobs_ts(8))   # an old pending → keep
    with caplog.at_level(logging.INFO, logger="app"):
        worker._purge_done_jobs()
    with session(settings) as conn:
        remaining = conn.execute(
            "SELECT note_id, status FROM worker_jobs ORDER BY note_id"
        ).fetchall()
    assert [(row["note_id"], row["status"]) for row in remaining] == [
        (2, "done"),
        (3, "pending"),
    ]
    purged = [
        r for r in caplog.records if getattr(r, "event", None) == "jobs_purged"
    ]
    assert purged and purged[-1].count == 1  # exactly one purged (the old done)


def test_purge_done_jobs_noop_when_nothing_stale(settings, caplog) -> None:
    """Pool 5: no old done — jobs_purged is not logged, the rows are intact."""
    worker = make_worker(settings, HashEmbedder(8))
    worker._ensure_job_table()
    _seed_worker_job(settings, 1, "done", _jobs_ts(0))
    with caplog.at_level(logging.INFO, logger="app"):
        worker._purge_done_jobs()
    with session(settings) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM worker_jobs"
        ).fetchone()[0] == 1
    assert not [
        r for r in caplog.records if getattr(r, "event", None) == "jobs_purged"
    ]


class BatchRecordEmbedder(HashEmbedder):
    """A hash embedder recording the embed_texts batch sizes."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__(dim)
        self.batch_sizes: list[int] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        return super().embed_texts(texts)


def test_process_pending_respects_embedding_batch_size(
    settings, monkeypatch
) -> None:
    """Pool 5: the notes loop without an explicit limit is cut by
    EMBEDDING_BATCH_SIZE (not by a fixed constant): the batches are exactly
    the configured batch."""
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "3")
    get_settings.cache_clear()
    small = get_settings()  # the same DB_PATH, batch=3
    notes = NoteService(small, FailingEmbedder())
    for number in range(5):
        notes.save(f"заметка {number} для batch notes-петли")
    embedder = BatchRecordEmbedder(8)
    worker = make_worker(small, embedder)
    assert worker.process_pending() == 3  # the first batch exactly by the batch
    assert embedder.batch_sizes == [3]
    assert worker.process_pending() == 2  # the rest — the next batch
    assert embedder.batch_sizes == [3, 2]


# --- pool 6: the lost wakeup -------------------------------------------------------


@pytest.mark.asyncio
async def test_summary_loop_rechecks_queue_before_sleep(slow) -> None:
    """Pool 6 (the lost wakeup): a notify arriving DURING a batch processing
    is not lost — before `clear()+wait` the loop rechecks the queue
    (_summarize_queue_empty) and continues without waiting the interval.

    LSBN-S-21: in the single mode the summary loop is split — the summary
    loop has its own `summarize` job (its own signal and its own queue).
    """
    worker = make_worker(slow, FailingEmbedder(), FixedSummarizer("Суммари цикла."))
    real_batch = worker.process_summary_pending
    inserted = False

    def racy_batch(limit=None):
        nonlocal inserted
        result = real_batch(limit)
        if not inserted:
            inserted = True
            # "the notify arrived during the drain": the queue at the read
            # moment was empty (it would return 0), but during the process a
            # note + a signal were added.
            NoteService(slow, FailingEmbedder()).save(
                "заметка, добавленная прямо во время обработки партии",
                title="Новая заметка",
            )
            worker.notify_summary_pending()
        return result

    worker.process_summary_pending = racy_batch
    orig_wait_for = asyncio.wait_for

    def spy_wait_for(coro, timeout=None, *args, **kwargs):
        # The loop must not sleep while there is unprocessed work in the queue.
        with session(slow) as conn:
            pending = conn.execute(
                "SELECT 1 FROM notes WHERE id = 1 AND summary_status = 'pending'"
            ).fetchone()
        if pending:
            raise AssertionError("summary loop slept with pending work (lost wakeup)")
        return orig_wait_for(coro, timeout, *args, **kwargs)

    asyncio.wait_for = spy_wait_for
    try:
        task = asyncio.create_task(worker._run_summarize())
        status = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with session(slow) as conn:
                row = conn.execute(
                    "SELECT summary_status FROM notes WHERE id = 1"
                ).fetchone()
            if row is not None and row["summary_status"] == "ok":
                status = row["summary_status"]
                break
            await asyncio.sleep(0.01)
        worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert status == "ok"  # the catch-up without sleep; otherwise an AssertionError in the spy
    finally:
        asyncio.wait_for = orig_wait_for


@pytest.mark.asyncio
async def test_judge_loop_rechecks_queue_before_sleep(slow) -> None:
    """Pool 6 (the lost wakeup) for the judge loop: a notify during a batch
    processing is not lost — before the sleep the queue recheck
    (_judge_queue_empty) gives the work ONE immediate run (no. 39, no39-05:
    a run without a progress is no reason to spin idle: next — the
    back-off)."""
    worker = make_worker(slow, HashEmbedder(8))
    calls = {"n": 0}

    def racy_batch(limit=None):
        calls["n"] += 1
        if calls["n"] == 1:
            # the notify arrived while the loop drained (the queue at the
            # read is empty, 0) — we add a judge job + a signal.
            worker._create_job("judge", "dedup", 999)
            worker.notify_judge_pending()
            return 0
        # The immediate lost-wakeup run really takes the job — and it alone:
        # next the queue is empty and the loop sleeps by the back-off.
        if calls["n"] == 2:
            with session(slow) as conn, transaction(conn):
                conn.execute(
                    "UPDATE worker_jobs SET status = 'done' "
                    "WHERE slot = 'judge' AND kind = 'dedup' AND status = 'pending'"
                )
            return 1
        return 0

    worker.process_judge_pending = racy_batch
    orig_wait_for = asyncio.wait_for

    def spy_wait_for(coro, timeout=None, *args, **kwargs):
        with session(slow) as conn:
            pending_jobs = conn.execute(
                "SELECT COUNT(*) FROM worker_jobs WHERE "
                "slot = 'judge' AND kind = 'dedup' AND status = 'pending'"
            ).fetchone()[0]
        if pending_jobs:
            raise AssertionError("judge loop slept with pending work (lost wakeup)")
        return orig_wait_for(coro, timeout, *args, **kwargs)

    asyncio.wait_for = spy_wait_for
    try:
        task = asyncio.create_task(worker._run_judge())
        # the loop continued WITHOUT sleep: the repeated iteration comes at once.
        deadline = time.monotonic() + 2.0
        while calls["n"] < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        assert calls["n"] >= 2
    finally:
        asyncio.wait_for = orig_wait_for


@pytest.mark.asyncio
async def test_embedding_loop_rechecks_queue_before_sleep(slow) -> None:
    """Pool 6 (the lost wakeup) for the embedding loop (LSBN-T-30): a
    notify arriving BETWEEN the empty run and the event `clear()` is not
    lost — before `clear()+wait` the loop rechecks the queue
    (`_embedding_queue_empty`) and gives the takeable work ONE immediate
    run WITHOUT waiting the timeout (the loop interval is
    PENDING_RETRY_SEC, on an idle system the back-off grows to 15 min: a
    fresh note would wait for its vector just as long).

    D-35 (the ruling of 2026-11-27): the wait over an untaken work is now
    INTERRUPTIBLE — a new note signal wakes the loop within the no39-05
    threshold (PENDING_RETRY_SEC), without waiting the grown ladder; the
    former pin "with work the loop did not go into waiting at all" is
    replaced by this contract."""
    worker = make_worker(slow, FailingEmbedder())
    calls: list[float] = []  # the moments of the process_pending runs (monotonic)

    def racy_batch(limit=None):
        calls.append(time.monotonic())
        if len(calls) == 1:
            # the notify arrived while the loop drained (the run returned 0):
            # the note is committed and the signal is set — but the next
            # `clear()` would erase it; the only chance not to lose the
            # alarm is the queue recheck (LSBN-T-30).
            NoteService(slow, FailingEmbedder()).save(
                "заметка, добавленная прямо во время прогона векторизации",
                title="Заметка во время прогона",
            )
            worker.notify_embedding_pending()
        return 0

    worker.process_pending = racy_batch
    # We grow the ladder manually (as after a long outage): the old behavior
    # would wait for the next signal the whole ladder interval, the new one
    # — the no39-05 threshold (1 s).
    worker._backoff["embedding"].interval = 30.0
    task = asyncio.create_task(worker._run_embedding_single())
    try:
        # the loop continued WITHOUT sleep: the immediate lost-wakeup run
        # comes at once (not after the PENDING_RETRY_SEC interval).
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        # The signal is ALREADY consumed (run (B) happened), the loop holds
        # an interruptible wait over the untaken work — a fresh note wakes
        # it.
        NoteService(slow, FailingEmbedder()).save(
            "заметка после ухода петли в ожидание", title="Заметка в ожидании"
        )
        worker.notify_embedding_pending()
        deadline = time.monotonic() + 2.0
        while len(calls) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
    finally:
        worker.stop()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert len(calls) >= 3
    # The second run — an immediate lost-wakeup, much faster than the
    # interval (1 s): without the recheck the signal would be erased by
    # `clear()` and the loop would wait the interval.
    assert calls[1] - calls[0] < 0.5
    # The third — a signal through the interruptible wait: the no39-05
    # threshold (1 s), not the ladder (30 s) and not "as before" (a bare
    # sleep for the whole ladder).
    assert calls[2] - calls[1] < 5.0


# --- the job framework (lsb-0014-02): the job field in the loop events -------------


def test_jobs_purged_event_carries_job_embedding(settings, caplog) -> None:
    """The embedding job events carry the mandatory job field (FR-1.4)."""
    worker = make_worker(settings, HashEmbedder(8))
    worker._ensure_job_table()
    _seed_worker_job(settings, 1, "done", _jobs_ts(8))  # an old done → to be purged
    with caplog.at_level(logging.INFO, logger="app"):
        worker._purge_done_jobs()
    purged = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "jobs_purged"
    ]
    assert [record.job for record in purged] == ["embedding"]


def test_summary_failed_event_carries_job_summary(settings, caplog) -> None:
    """The summary job events carry the mandatory job field (FR-1.4)."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка при отказе суммаризатора в summary-джобе")
    worker = make_worker(settings, FailingEmbedder(), FailingSummarizer())
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_summary_pending() == 0
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "summary_failed"
    ]
    # LSBN-S-21: the job field carries the OPERATION name (`summarize`).
    assert [record.job for record in failed] == ["summarize"]


def test_fresh_worker_instance_picks_up_pending(settings) -> None:
    """A restart: a pending in the DB is picked up by a new worker instance (FR-1.5).

    The move onto the framework keeps nothing in the process memory: the
    jobs live in the note statuses and in `worker_jobs` — a fresh worker
    (as after a container restart) serves them from zero, without a shared
    state with the former one.
    """
    notes = NoteService(settings, FailingEmbedder())
    notes.save("заметка, ждущая нового экземпляра воркера")
    first = make_worker(settings, FailingEmbedder())  # an encoding failure
    assert first.process_pending() == 0  # the job stayed pending
    second = make_worker(settings, HashEmbedder(8))  # a new process (a restart)
    assert second.process_pending() == 1  # picked up from zero
    assert second.process_judge_pending() == 1  # the judge job from the DB too
