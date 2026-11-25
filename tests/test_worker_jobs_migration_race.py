"""The race of the lazy `worker_jobs` migration (lsbdef-0013, LSBN-D-6; arch §5.2/§6.8).

`_ensure_job_table` is called from the synchronous SQL loops of the jobs (through
`asyncio.to_thread`) and in parallel the startup attention reset (`run`) —
a check-then-act on the bare flag `_jobs_table_ready` let two threads
run an ALTER at the same time: the second one failed with `duplicate column name` and brought down
the loop iteration (`job loop iteration failed`) and the startup check
(`job_attention_reset_failed`). The 3.2.0 prod deploy, 2026-10-13.

Migration under a lock + a tolerant ALTER: two threads on the old schema (before 3.2.0,
without the attention columns) — neither throws, the schema is complete.
The second test — the startup attention reset (`_startup_attention_reset`) itself
competes for the migration with two migrators: as on prod, where its symptom
was `job_attention_reset_failed`.
"""

from __future__ import annotations

import threading

import pytest

from app.config import get_settings
from app.services.worker import SLOT_CONFIG_META_KEY, BackgroundWorker
from app.storage.db import init_db, session, transaction

# How many attempts to catch the race on the same old schema: the window
# "the flag is checked → the ALTER is executed" is narrow (a few sqlite operations),
# each round recreates the old schema and gives the pair of threads a new chance.
RACE_ROUNDS = 20


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # The startup path of the second test is switched off entirely by this variable
    # (app/config.py, `slot_attention_reset_on_start`): we fix it as enabled,
    # so that the value from the run environment does not cut the path silently.
    monkeypatch.setenv("SLOT_ATTENTION_RESET_ON_START", "true")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


def _create_old_schema(settings) -> None:
    """The old schema (before 3.2.0): worker_jobs without the attention columns."""
    with session(settings) as conn, transaction(conn):
        conn.execute("DROP TABLE IF EXISTS worker_jobs")
        conn.execute(
            "CREATE TABLE worker_jobs ("
            "  id         INTEGER PRIMARY KEY,"
            "  slot       TEXT NOT NULL,"
            "  kind       TEXT NOT NULL,"
            "  note_id    INTEGER NOT NULL,"
            "  payload    TEXT,"
            "  status     TEXT NOT NULL DEFAULT 'pending',"
            "  created_at TEXT NOT NULL,"
            "  updated_at TEXT NOT NULL"
            ")"
        )


def _columns(settings) -> set[str]:
    with session(settings) as conn:
        return {row["name"] for row in conn.execute(
            "PRAGMA table_info(worker_jobs)"
        ).fetchall()}


def _indexes(settings) -> set[str]:
    with session(settings) as conn:
        return {row["name"] for row in conn.execute(
            "PRAGMA index_list(worker_jobs)"
        ).fetchall()}


def test_migration_race_two_threads(settings) -> None:
    """Two threads migrate the old schema at the same time — zero exceptions."""
    worker = BackgroundWorker(settings, _NoopEmbedder())
    errors: list[BaseException] = []

    for _ in range(RACE_ROUNDS):
        _create_old_schema(settings)
        worker._jobs_table_ready = False  # both threads see "there was no migration"

        barrier = threading.Barrier(2)

        def _migrate() -> None:
            try:
                barrier.wait()
                worker._ensure_job_table()
            except BaseException as exc:  # noqa: BLE001 — we collect the race, we do not crash
                errors.append(exc)

        threads = [
            threading.Thread(target=_migrate, name=f"migrator-{n}")
            for n in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert errors == []
    # the schema is complete: 4 attention columns (№39) + the selection index
    # "requires intervention"
    assert {
        "attempts",
        "last_outcome",
        "last_error",
        "attention_at",
    } <= _columns(settings)
    assert "idx_worker_jobs_attention" in _indexes(settings)


def test_startup_attention_reset_races_migration(settings) -> None:
    """The startup attention reset competes for the migration with two migrators.

    On prod (3.2.0, 2026-10-13) the job loops (the synchronous SQL through
    `asyncio.to_thread`) and the startup attention reset (the `run` loop) at the same time
    saw the unmigrated schema — the startup check fell off
    (`job_attention_reset_failed`). Here the same competition: three threads on
    `threading.Barrier(3)` — two migrators (`_ensure_job_table`) and
    `_startup_attention_reset`, whose `_reset_attention_for_slot("*", "startup")`
    itself calls `_ensure_job_table` — the third participant of the race. The configuration
    fingerprint is removed before each round, so that the reset goes by the working
    path (check → reset → write the fingerprint), and not by a matching
    fingerprint.
    """
    worker = BackgroundWorker(settings, _NoopEmbedder())
    errors: list[BaseException] = []
    released: list[int] = []

    for _ in range(RACE_ROUNDS):
        _create_old_schema(settings)
        worker._jobs_table_ready = False  # all three see "there was no migration"
        # without a fingerprint the check goes to the attention reset — the working path
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "DELETE FROM meta WHERE key = ?", (SLOT_CONFIG_META_KEY,)
            )

        barrier = threading.Barrier(3)

        def _migrate() -> None:
            try:
                barrier.wait()
                worker._ensure_job_table()
            except BaseException as exc:  # noqa: BLE001 — we collect the race, we do not crash
                errors.append(exc)

        def _startup_reset() -> None:
            try:
                barrier.wait()
                released.append(worker._startup_attention_reset())
            except BaseException as exc:  # noqa: BLE001 — we collect the race, we do not crash
                errors.append(exc)

        threads = [
            threading.Thread(target=_migrate, name=f"migrator-{n}")
            for n in range(2)
        ]
        threads.append(
            threading.Thread(
                target=_startup_reset, name="startup-attention-reset"
            )
        )
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert errors == []  # in particular `job_attention_reset_failed` does not happen
    # the working path was executed in every round (not cut off by the flag,
    # nor by a matching fingerprint) and returned an int without an exception
    assert worker._attention_resets.get("startup") == RACE_ROUNDS
    assert all(isinstance(n, int) for n in released)
    assert len(released) == RACE_ROUNDS
    # the schema is complete: 4 attention columns (№39) + the selection index
    # "requires intervention"
    assert {
        "attempts",
        "last_outcome",
        "last_error",
        "attention_at",
    } <= _columns(settings)
    assert "idx_worker_jobs_attention" in _indexes(settings)
    # the configuration fingerprint is written by the startup check
    with session(settings) as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (SLOT_CONFIG_META_KEY,)
        ).fetchone()
    assert row is not None


class _NoopEmbedder:
    """An embedder stub: the schema migration does not touch the encoder."""

    def embed(self, text: str) -> list[float]:
        return []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return []

    def close(self) -> None:
        return None
