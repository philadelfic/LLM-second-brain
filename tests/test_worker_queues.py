"""The observability of the queues and the idempotent enqueuing of jobs (lsb-0014-03).

FR-2.2: `/health.queues` — for each queue the number of pending and the age of
the oldest (`null` — the queue is empty). The sources of the queues are different (the pending
statuses of the notes, the sum over `ALL_AREAS`, `worker_jobs`), so the queue
describes itself in the job (`JobSpec.queue_stat`), and `queues_health` assembles
the object from the registry — SQL only, without calls to the models. FR-2.5:
`_ensure_job` enqueues the job idempotently (a pending one with the same
slot/kind/note_id is not duplicated), the existing `_create_job` (judge/merge)
works as before.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    clear_seeded_skills,
)

from app.config import get_settings
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

DIM = 8


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A DB without seed records: only the test itself fills the queues."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    # LSBN-T-37 (3.6.3): this set checks the model path of the summary — the rule
    # of the short text is disabled here; its own set is
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return settings


def make_worker(settings, embedding=None) -> BackgroundWorker:
    """A worker with a summarizer: the registry has all five jobs (summary included)."""
    return BackgroundWorker(
        settings,
        embedding if embedding is not None else HashEmbedder(DIM),
        FixedSummarizer("Фикс-суммари."),
    )


def _ts(seconds_ago: int) -> str:
    """An ISO-8601 UTC stamp of "N seconds ago" — as the tables write it."""
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _backdate(settings, table: str, row_id: int, seconds_ago: int) -> None:
    """Age a table row: the age of the oldest job is checked explicitly."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            f"UPDATE {table} SET updated_at = ?, created_at = ? WHERE id = ?",
            (_ts(seconds_ago), _ts(seconds_ago), row_id),
        )


def _seed_pending_areas() -> None:
    """One pending record in each area (as the area services write them)."""
    with session(get_settings()) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO skills (name, description, steps, text) "
            "VALUES ('Деплой релиза', 'как катить релиз', 'шаги', 'текст')"
        )
        conn.execute(
            "INSERT INTO terms (term, term_norm, context, context_norm, definition) "
            "VALUES ('ГЗ', 'гз', 'студенты МГУ', 'студенты мгу', 'госэкзамен')"
        )
        conn.execute(
            "INSERT INTO user_facts (name, body) VALUES ('Часовой пояс', 'Москва')"
        )


def _assert_stat(actual: dict, expected: dict) -> None:
    """A snapshot of the queue = a direct SQL: pending exactly, the age to a second of precision.

    The snapshot and the direct SQL are taken at different moments, so the age is compared with
    a tolerance of 1 second (the second boundary).
    """
    assert actual["pending"] == expected["pending"]
    if expected["oldest_pending_sec"] is None:
        assert actual["oldest_pending_sec"] is None
    else:
        assert actual["oldest_pending_sec"] == pytest.approx(
            expected["oldest_pending_sec"], abs=1
        )


def _sql_note_stat(settings, status_column: str) -> dict:
    """A direct SQL over the notes queue — the reference for the snapshot."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS pending, "
            "MAX(CAST(strftime('%s','now') AS INTEGER) - "
            "CAST(strftime('%s', updated_at) AS INTEGER)) AS oldest_pending_sec "
            "FROM notes WHERE deleted_at IS NULL "
            f"AND {status_column} = 'pending'"
        ).fetchone()
    pending = int(row["pending"])
    oldest = row["oldest_pending_sec"]
    return {
        "pending": pending,
        "oldest_pending_sec": None if pending == 0 or oldest is None else int(oldest),
    }


def _sql_judge_stat(settings) -> dict:
    """A direct SQL over the judge queue in worker_jobs — the reference for the snapshot."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS pending, "
            "MAX(CAST(strftime('%s','now') AS INTEGER) - "
            "CAST(strftime('%s', created_at) AS INTEGER)) AS oldest_pending_sec "
            "FROM worker_jobs WHERE slot = 'judge' AND status = 'pending'"
        ).fetchone()
    pending = int(row["pending"])
    oldest = row["oldest_pending_sec"]
    return {
        "pending": pending,
        "oldest_pending_sec": None if pending == 0 or oldest is None else int(oldest),
    }


def _sql_links_stat(settings) -> dict:
    """A direct SQL over the links computation queue (the links_at marker) — the reference."""
    with session(settings) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS pending, "
            "MAX(CAST(strftime('%s','now') AS INTEGER) - "
            "CAST(strftime('%s', updated_at) AS INTEGER)) AS oldest_pending_sec "
            "FROM notes WHERE deleted_at IS NULL AND vector_status = 'ok' "
            "AND links_at IS NULL"
        ).fetchone()
    pending = int(row["pending"])
    oldest = row["oldest_pending_sec"]
    return {
        "pending": pending,
        "oldest_pending_sec": None if pending == 0 or oldest is None else int(oldest),
    }


def _sql_areas_stat(settings) -> dict:
    """A direct SQL over the areas (the sum of pending, the maximum of the age) — the reference."""
    pending = 0
    oldest: int | None = None
    with session(settings) as conn:
        for table in ("skills", "terms", "user_facts"):
            row = conn.execute(
                "SELECT COUNT(*) AS pending, "
                "MAX(CAST(strftime('%s','now') AS INTEGER) - "
                "CAST(strftime('%s', updated_at) AS INTEGER)) AS oldest_pending_sec "
                f"FROM {table} WHERE vector_status = 'pending' "
                "AND deleted_at IS NULL"
            ).fetchone()
            pending += int(row["pending"])
            value = row["oldest_pending_sec"]
            if value is not None:
                oldest = int(value) if oldest is None else max(oldest, int(value))
    return {
        "pending": pending,
        "oldest_pending_sec": None if pending == 0 else oldest,
    }


def _job_rows(settings) -> list:
    """The rows of worker_jobs in the id order (for the idempotency checks)."""
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, slot, kind, note_id, payload, status "
            "FROM worker_jobs ORDER BY id"
        ).fetchall()


# --- the queue snapshots (/health.queues, FR-2.2) --------------------------------


def test_queues_health_empty_queues_are_null(settings) -> None:
    """The empty queues: pending 0, the age of the oldest — null.

    The object contains all the observable queues (vector/summary/judge/areas/
    links/nodes + migration, M2 3.4.0); the `expiration` queue has none and is not
    observable. The snapshot of the migration is its own form (3 keys, without
    waiting: pending/oldest_pending_sec/attention): there was no migration, there is no
    migration_notes table.

    The operations mode (LSBN-S-21: the mode of the slot is a constant) adds the keys of the
    operations (3.9.0, LSBN-S-15): `summarize`/`title`/`merge`/`classify`/
    `embed` — the counter of the key equals the counter of its operation.
    """
    queues = make_worker(settings).queues_health()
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


def test_queues_health_matches_direct_sql(settings) -> None:
    """The snapshot of each queue matches the direct SQL over the test DB."""
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая заметка очереди вектора")
    notes.save("вторая заметка очереди вектора")
    _seed_pending_areas()
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    worker._create_job("judge", "dedup", 2)
    # The oldest jobs: the note id=1, the skills area id=1, the judge work id=1.
    _backdate(settings, "notes", 1, 120)
    _backdate(settings, "skills", 1, 45)
    _backdate(settings, "worker_jobs", 1, 30)

    queues = worker.queues_health()

    assert set(queues) == {
        "vector", "summary", "judge", "areas", "links", "nodes", "migration",
        "summarize", "title", "merge", "classify", "embed",
    }
    _assert_stat(queues["vector"], _sql_note_stat(settings, "vector_status"))
    _assert_stat(queues["summary"], _sql_note_stat(settings, "summary_status"))
    _assert_stat(queues["judge"], _sql_judge_stat(settings))
    _assert_stat(queues["areas"], _sql_areas_stat(settings))
    _assert_stat(queues["links"], _sql_links_stat(settings))
    # The migration queue (M2 3.4.0): there was no migration in the test DB — it is empty,
    # the age is null (its own snapshot form — 3 keys: pending,
    # oldest_pending_sec, attention).
    assert queues["migration"] == {
        "pending": 0, "oldest_pending_sec": None, "attention": 0,
    }
    # The explicit expectations — the snapshot counts exactly its own state.
    assert queues["vector"]["pending"] == 2
    assert queues["summary"]["pending"] == 2
    assert queues["judge"]["pending"] == 2
    assert queues["areas"]["pending"] == 3
    assert queues["vector"]["oldest_pending_sec"] >= 119
    assert queues["areas"]["oldest_pending_sec"] >= 44
    assert queues["judge"]["oldest_pending_sec"] >= 29


def test_pending_grows_and_oldest_increases_when_models_unavailable(
    settings,
) -> None:
    """The models are unavailable: pending grows, the age of the oldest increases.

    The legacy fields `pending_vector`/`pending_summary` give the same numbers as the
    queues `vector`/`summary` (FR-2.2 + the backward compatibility of /health).
    """
    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    _backdate(settings, "notes", 1, 120)
    worker = make_worker(settings, FailingEmbedder())

    first = worker.queues_health()
    assert first["vector"]["pending"] == 1
    assert first["vector"]["oldest_pending_sec"] >= 119
    # A run without the models — 0 processed: the job stays pending (no progress).
    assert worker.process_pending() == 0

    notes.save("вторая отложенная заметка")
    notes.save("третья отложенная заметка")
    _backdate(settings, "notes", 1, 300)  # the oldest waits longer
    second = worker.queues_health()

    assert second["vector"]["pending"] == 3
    assert second["summary"]["pending"] == 3
    assert second["vector"]["oldest_pending_sec"] > first["vector"]["oldest_pending_sec"]
    legacy = notes.health_counts()
    assert legacy["pending_vector"] == second["vector"]["pending"]
    assert legacy["pending_summary"] == second["summary"]["pending"]


def test_health_returns_queues_with_pending_work(client, token) -> None:
    """/health gives the queues: a saved note waits in vector and summary.

    The models are unavailable in the test environment — the note stays pending, and this
    is visible both in the legacy fields and in the queue snapshots (FR-2.2).
    """
    client.post(
        "/notes",
        json={"text": "заметка для наблюдаемости очередей: снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; снимок очередей и старейшая заметка ждёт; ", "title": "Заметка очереди"},
        headers={"Authorization": f"Bearer {token}"},
    )
    body = client.get("/health").json()
    assert body["pending_vector"] == 1
    assert body["pending_summary"] == 1
    # The queue snapshots give the same numbers as the legacy fields (plus you see how long it waits).
    assert body["queues"]["vector"]["pending"] == body["pending_vector"]
    assert body["queues"]["summary"]["pending"] == body["pending_summary"]
    assert body["queues"]["vector"]["oldest_pending_sec"] is not None
    assert body["queues"]["summary"]["oldest_pending_sec"] is not None


# --- the idempotent enqueuing of a job (_ensure_job, FR-2.5) -------------------


def test_ensure_job_does_not_duplicate_pending(settings) -> None:
    """Two calls for one note → one pending row (the key slot/kind/note_id)."""
    worker = make_worker(settings)
    worker._ensure_job("summary", "reclaim", 7, payload='{"from": 1}')
    worker._ensure_job("summary", "reclaim", 7)
    worker._ensure_job("summary", "reclaim", 8)  # another note — its own job
    worker._ensure_job("judge", "reclaim", 7)  # another slot — its own job

    rows = _job_rows(settings)
    assert [(row["slot"], row["kind"], row["note_id"]) for row in rows] == [
        ("summary", "reclaim", 7),
        ("summary", "reclaim", 8),
        ("judge", "reclaim", 7),
    ]
    assert rows[0]["payload"] == '{"from": 1}'  # the existing job is not overwritten
    assert {row["status"] for row in rows} == {"pending"}


def test_ensure_job_creates_new_after_done(settings) -> None:
    """After `_mark_job_done` a new call creates the job again."""
    worker = make_worker(settings)
    worker._ensure_job("summary", "reclaim", 7)
    worker._mark_job_done(_job_rows(settings)[0]["id"])
    worker._ensure_job("summary", "reclaim", 7)

    assert [row["status"] for row in _job_rows(settings)] == ["done", "pending"]


def test_create_job_still_inserts_each_call(settings) -> None:
    """A dedup regression: the judge/merge path (`_create_job`) did not become idempotent."""
    worker = make_worker(settings)
    worker._create_job("judge", "dedup", 1)
    worker._create_job("judge", "dedup", 1)
    assert len(_job_rows(settings)) == 2
