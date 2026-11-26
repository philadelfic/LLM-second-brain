"""A bounded shutdown (LSBN-D-16): SIGTERM must kill the process.

Prod 12.11: uvicorn stopped the HTTP listener at 18:56:32Z, but the worker's thread,
blocked on an LLM call (asyncio.to_thread, a read timeout up to 900 s),
kept the process alive for 20+ more minutes — the container is "Up", HTTP is dead,
restart=unless-stopped did not fire, there is no alert (a silent memory failure).
The fix (app/shutdown.py + the lifespan in app/main.py): the loops are cancelled before
"Application shutdown complete", the SHUTDOWN_TIMEOUT_SEC budget waits for the tasks,
the grace waits for the busy executor threads, then a forced exit
(the shutdown_forced event in the journal, code 0). SQLite is transactional:
what is committed survives a restart, the pending statuses catch up (ARCH §3.4).

Three checks from the defect spec:
- the completion in a timeout: a hung batch does not hold the shutdown longer than the budget;
- after the shutdown the listener/the worker are dead: the background tasks are done, there are no
  busy executor threads, no forced exit is needed;
- a repeated start without data loss: the note and the queues are in place.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

import app.shutdown as shutdown
from app.config import get_settings
from app.main import create_app
from app.services.worker import BackgroundWorker
from app.storage.db import init_db
from fakes import clear_seeded_skills


def _build_client() -> TestClient:
    """An application over the conftest test DB (like the client fixture, but manually)."""
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return TestClient(create_app())


def test_stuck_worker_batch_forces_exit_within_budget(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The completion in a timeout: the worker's thread, hung on an LLM call,
    does not hold the shutdown — shutdown_forced and a forced exit (code 0)."""
    entered = threading.Event()
    release = threading.Event()
    forced_done = threading.Event()

    def stuck_summary(self: BackgroundWorker) -> int:
        entered.set()
        release.wait(timeout=30)
        return 0

    monkeypatch.setattr(
        BackgroundWorker, "process_summary_pending", stuck_summary
    )
    monkeypatch.setattr(shutdown, "THREAD_GRACE_SEC", 0.3)
    forced: list[int] = []

    def seam(code: int) -> None:
        forced.append(code)
        forced_done.set()  # the helper releases the lock — the portal teardown does not wait for the thread

    monkeypatch.setattr(shutdown, "_force_exit", seam)
    helper = threading.Thread(
        target=lambda: (forced_done.wait(15), release.set())
    )
    helper.start()

    try:
        with _build_client() as client:
            assert client.get("/health").status_code == 200
            # The summary loop reached the blocked call (the one that in prod
            # hung on the HTTP call to the slot).
            assert entered.wait(timeout=15)
            started = time.monotonic()
        elapsed = time.monotonic() - started
        assert forced == [0]
        assert elapsed < 15, (
            f"остановка уперлась в зависший поток: {elapsed:.1f} с"
        )
        assert any(
            getattr(record, "event", None) == "shutdown_forced"
            for record in caplog.records
        )
    finally:
        release.set()  # we do not drag the blocked thread into the neighbouring tests
        helper.join(timeout=15)


def test_clean_shutdown_leaves_no_loops_or_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After the shutdown the worker is dead: all the background tasks are finished, there are no
    executor threads left, no forced exit was needed."""
    monkeypatch.setattr(shutdown, "THREAD_GRACE_SEC", 0.3)
    forced: list[int] = []
    monkeypatch.setattr(shutdown, "_force_exit", forced.append)

    with _build_client() as client:
        assert client.get("/health").status_code == 200
        tasks = client.app.state.background_tasks

    assert forced == []
    assert all(task is None or task.done() for task in tasks)
    # Not a single busy executor thread — the worker does not write to the journal
    # after the shutdown (in prod on 12.11 it wrote until 19:16Z).
    for _ in range(50):
        if not shutdown._busy_executor_threads():
            break
        time.sleep(0.1)
    assert shutdown._busy_executor_threads() == []


def test_restart_after_shutdown_keeps_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repeated start without data loss: the note and the pending queues are alive
    after the shutdown (including a forced one)."""
    monkeypatch.setattr(shutdown, "THREAD_GRACE_SEC", 0.3)
    forced: list[int] = []
    monkeypatch.setattr(shutdown, "_force_exit", forced.append)
    headers = {"Authorization": "Bearer test-secret-token"}

    with _build_client() as first:
        saved = first.post(
            "/notes",
            json={
                "text": "заметка, переживающая рестарт (LSBN-D-16)",
                "author": "test",
                "title": "Restart survival",
            },
            headers=headers,
        )
        assert saved.status_code == 201, saved.text
        note_id = saved.json()["id"]

    with _build_client() as second:
        health = second.get("/health")
        assert health.status_code == 200
        got = second.get(f"/notes/{note_id}", headers=headers)
        assert got.status_code == 200
        body = got.json()
        assert body["text"] == "заметка, переживающая рестарт (LSBN-D-16)"
        # The work is not lost: the vector still waits for the slot (in the tests the LLM
        # is unavailable) — the queue is honestly visible in /health.
        queues = health.json()["queues"]
        assert queues["vector"]["pending"] == 1


def test_shutdown_timeout_sec_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configuration (NFR-6): the default 30 s, the range 1..30."""
    from app.config import load_settings

    required = {
        "EMBEDDING_BASE_URL": "http://localhost:11434",
        "SUMMARY_BASE_URL": "http://localhost:11434",
        "SUMMARY_MODEL": "lfm2.5:latest",
        "JUDGE_BASE_URL": "http://localhost:11434",
        "JUDGE_MODEL": "lfm2.5:latest",
        "MCP_AUTH_TOKEN": "test-secret-token",
    }
    for name, value in required.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("SHUTDOWN_TIMEOUT_SEC", raising=False)
    assert load_settings().shutdown_timeout_sec == 30
    monkeypatch.setenv("SHUTDOWN_TIMEOUT_SEC", "1")
    assert load_settings().shutdown_timeout_sec == 1
    for bad in ("0", "31", "-5"):
        monkeypatch.setenv("SHUTDOWN_TIMEOUT_SEC", bad)
        with pytest.raises(Exception, match="shutdown_timeout_sec"):
            load_settings()
