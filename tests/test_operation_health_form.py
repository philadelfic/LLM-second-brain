"""`/health.slots` and `/health.queues` by OPERATIONS (release 3.9.0, LSBN-S-15).

The key of `/health.slots` is the OPERATION (the ten of the registry);
/`/health.queues` keeps the old job keys and adds the keys of the operations;
the fields `slot_mode` and `slot_migration_pending` are visible.

Release 3.10.0 (LSBN-S-21): the mode of the slot layer is ONE (`operation`) —
the `legacy` form of `/health` does not exist any more, `slot_mode` always
answers `operation`, and the DEPRECATED aggregates of the old slot groups are
GONE with the groups themselves: `/health.slots` carries the operation keys
ONLY (a change of the contract of health — the external monitors that read
`/health.slots.embedding`/`summary`/`judge` stop seeing those keys).

The criteria of the step:
  1. the key of `/health.slots` is the operation — an entry for every operation
     of the registry (ten) and NOTHING else;
  2. `/health.queues` — the old job keys stay, the operation keys are added, the
     counters of a key are the counters of its operation;
  3. `slot_mode` and `slot_migration_pending`;
  4. the consumers (the healthcheck and the MCP slot hint) work;
  5. no secrets in the answer.

A unit without a network: the models are unreachable (the test environment),
the health assembly calls no models anyway.
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from fakes import (
    FixedClassifier,
    FixedSummarizer,
    HashEmbedder,
    ScriptedJudge,
    clear_seeded_skills,
)
from mcp.types import CallToolResult, TextContent

from app.config import get_settings
from app.main import create_app
from app.services.notes import NoteService
from app.services.operations import OPERATION_REGISTRY
from app.services.slot_outcome import SlotOutcome
from app.services.worker import (
    BackgroundWorker,
    ensure_worker_jobs_schema,
    migrate_slots,
)
from app.storage.db import init_db, session
from app.transport.mcp import SlotHintMiddleware

#: The dimension of the test embedder (the fakes).
DIM = 8

#: The legacy slot keys of `/health.slots` — GONE with the groups (LSBN-S-21).
LEGACY_SLOT_KEYS = ("embedding", "summary", "judge", "decision")

#: The legacy job keys of `/health.queues` (the consumers of the old form).
LEGACY_QUEUE_KEYS = (
    "vector",
    "summary",
    "judge",
    "areas",
    "nodes",
    "migration",
    "warnings",
)

#: The queue keys of the operations (the `operation` mode).
OPERATION_QUEUE_KEYS = ("title", "summarize", "merge", "judge", "embed", "classify")

#: The fields of a slot's entry — the form of `SlotStat` (the canon 6.4).
SLOT_FIELDS = {
    "ok",
    "last_outcome",
    "paused_until",
    "attention",
    "last_finish_reason",
    "last_budget",
    "last_budget_source",
    "last_had_thinking",
    "last_answer_budget",
    "last_reasoning_budget",
    "last_sent_budget",
}


def _app(monkeypatch, tmp_path, name: str, mode: str):
    """The environment of the snapshot: the app in the given mode.

    The areas job is off — its vectorization would make a model attempt in the
    background (a racy `embedding_ok` in the snapshot). The seeded skill is
    cleared (the state of the test fixture of the project).
    """
    monkeypatch.setenv("DB_PATH", str(tmp_path / f"{name}.db"))
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / f"{name}-backups"))
    monkeypatch.setenv("JOB_AREAS_ENABLED", "false")
    monkeypatch.delenv("SLOT_MODEL", raising=False)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    ensure_worker_jobs_schema(settings)
    return settings


def _settings(tmp_path, monkeypatch, *, mode: str = "operation"):
    """The settings of the worker-level test: own database, the mode."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "worker.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    monkeypatch.delenv("SLOT_MODEL", raising=False)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    ensure_worker_jobs_schema(settings)
    return settings


def _worker(settings):
    """The worker with the fakes behind the operations (no background loops)."""
    return BackgroundWorker(
        settings,
        HashEmbedder(DIM),
        FixedSummarizer(),
        judge=ScriptedJudge(),
        classifier=FixedClassifier(),
    )


@pytest.fixture
def operation_client(test_env, tmp_path, monkeypatch):
    """The app in the `operation` mode (the flag of the release)."""
    _app(monkeypatch, tmp_path, "operation", "operation")
    with TestClient(create_app()) as client:
        client.app.state.services.notes.set_summary_notifier(None)
        client.app.state.services.notes.set_vector_notifier(None)
        yield client


# --- criterion 1: the keys are the operations --------------------------------


def test_every_operation_of_the_registry_has_an_entry(operation_client) -> None:
    """In the `operation` mode there is an entry for every operation (ten)."""
    slots = operation_client.get("/health").json()["slots"]
    for operation in OPERATION_REGISTRY:
        assert operation in slots, operation
    assert len(OPERATION_REGISTRY) == 10


# --- criterion 2: the deprecated aggregates are gone -------------------------


def test_the_legacy_keys_are_gone_from_the_slots_block(operation_client) -> None:
    """The old slot keys are NOT in `/health.slots` any more.

    LSBN-S-21 (3.10.0): the deprecated aggregates went with the slot groups —
    the block carries the operation keys only. It is a change of the contract of
    health: an external monitor that reads `/health.slots.embedding`/
    `summary`/`judge` stops seeing these keys.
    """
    slots = operation_client.get("/health").json()["slots"]
    for group in LEGACY_SLOT_KEYS:
        if group in ("judge", "decision"):
            continue  # the names of the operations of their own
        assert group not in slots, group


def test_the_failure_of_one_operation_stays_in_its_own_entry(operation_client) -> None:
    """A failure of the `merge` operation: its own entry, the neighbours are
    untouched."""
    worker = operation_client.app.state.worker
    worker._breakers["merge"].note_failure(SlotOutcome.AUTH)
    slots = operation_client.get("/health").json()["slots"]
    assert slots["merge"]["last_outcome"] == "auth"
    # The neighbours of the operation are untouched.
    assert slots["summarize"]["last_outcome"] is None
    assert slots["title"]["last_outcome"] is None
    assert slots["judge"]["last_outcome"] is None



# --- criterion 3: the queues ------------------------------------------------


def test_the_queues_keep_the_old_keys_and_add_the_operation_keys(
    operation_client,
) -> None:
    """The old job keys stay; the operation keys are added."""
    queues = operation_client.get("/health").json()["queues"]
    for key in LEGACY_QUEUE_KEYS:
        assert key in queues, key
    for key in OPERATION_QUEUE_KEYS:
        assert key in queues, key


def test_the_counters_of_the_operation_keys_are_their_operations(
    test_env, tmp_path, monkeypatch
) -> None:
    """The counters of a key are the counters of its operation.

    The worker without the background loops (the loops would take the tasks
    and the counters would race): the work of every operation is counted.
    """
    settings = _settings(tmp_path, monkeypatch, mode="operation")
    worker = _worker(settings)
    notes = NoteService(settings)
    # The work: a note without a title, a note with a title, a merge job, a
    # dedup job and a reclass task.
    long_text = "Заметка для проверки счётчиков очередей. " * 20
    without_title = notes.save(long_text)
    notes.save(long_text, title="Очередь")
    worker._create_job("summary", "merge", without_title["id"])
    worker._create_job("judge", "dedup", without_title["id"])
    worker._create_job("nodes", "reclass", without_title["id"])

    queues = worker.queues_health()
    with session(settings) as conn:
        title = conn.execute(
            "SELECT COUNT(*) AS c FROM notes WHERE deleted_at IS NULL "
            "AND title IS NULL"
        ).fetchone()["c"]
        summarize = conn.execute(
            "SELECT COUNT(*) AS c FROM notes WHERE deleted_at IS NULL "
            "AND summary_status = 'pending'"
        ).fetchone()["c"]
        merge = conn.execute(
            "SELECT COUNT(*) AS c FROM worker_jobs WHERE kind = 'merge' "
            "AND status = 'pending'"
        ).fetchone()["c"]
        dedup = conn.execute(
            "SELECT COUNT(*) AS c FROM worker_jobs WHERE kind = 'dedup' "
            "AND status = 'pending'"
        ).fetchone()["c"]
        reclass = conn.execute(
            "SELECT COUNT(*) AS c FROM worker_jobs WHERE kind = 'reclass' "
            "AND status = 'pending'"
        ).fetchone()["c"]
    assert queues["title"]["pending"] == title == 1
    assert queues["summarize"]["pending"] == summarize == 1
    assert queues["merge"]["pending"] == merge == 1
    assert queues["judge"]["pending"] == dedup == 1
    assert queues["classify"]["pending"] == reclass == 1
    # The `embed` operation — the notes and the areas.
    assert queues["embed"]["pending"] == (
        queues["vector"]["pending"] + queues["areas"]["pending"]
    )
    # The legacy keys stay — the `summary` key is the historical aggregate:
    # the notes awaiting a title OR a summary (each note once) plus the merge
    # jobs.
    with session(settings) as conn:
        legacy_notes = conn.execute(
            "SELECT COUNT(*) AS c FROM notes WHERE deleted_at IS NULL "
            "AND (title IS NULL OR summary_status = 'pending')"
        ).fetchone()["c"]
    assert queues["summary"]["pending"] == legacy_notes + merge


# --- criterion 4: the mode and the migration counter ------------------------


def test_slot_mode_is_the_actual_mode(operation_client) -> None:
    """`slot_mode` — the mode of the slot layer, as it is.

            LSBN-S-21 (3.10.0): the mode is one — the answer is always
            `operation`.
    """
    assert operation_client.get("/health").json()["slot_mode"] == "operation"


def test_the_health_form_is_the_operational_one(operation_client) -> None:
    """The `/health` form — operational: a snapshot of the top-level keys.

            LSBN-S-21 (3.10.0): the health snapshot in the legacy form is removed (there is
            no form), the operational form stays: the `slot_mode` key is in place
            (external monitors read it) and always answers `operation`;
            `slot_migration_pending` stays (the migration of `worker_jobs.slot`
            is still needed). There are no keys from the legacy (the outdated group
            aggregates) in the answer.
    """
    body = operation_client.get("/health").json()
    # The top level: the keys of the operational form.
    assert set(body) == {
        "status",
        "version",
        "embedding_ok",
        "summarizer_ok",
        "judge_ok",
        "decision_ok",
        "notes_count",
        # LSBN-F-29 (FR-7): the state counters.
        "notes_active",
        "notes_trash_user",
        "notes_trash_merge",
        "notes_trash_other",
        "vectors_active",
        "vectors_trash",
        "vectors_orphan",
        "note_chars_limit",
        "dedup_enabled",
        "pending_vector",
        "pending_summary",
        "queues",
        "slots",
        "operations",
        "areas",
        "warnings",
        "decision",
        "update",
        "backups",
        "migration",
        "slot_mode",
        "slot_migration_pending",
    }
    assert body["slot_mode"] == "operation"
    assert "slot_migration_pending" in body
    # There are no outdated group-aggregate keys in the answer.
    assert "slot_model" not in body
    for entry in body["slots"].values():
        assert "deprecated" not in entry
        assert "operations" not in entry


def test_slot_migration_pending_is_one_before_the_migration_and_zero_after(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    """The counter of the pending migration: 1 before, 0 after (idempotent).

    LSBN-S-21 (3.10.0, S-19d9): the check is deterministic — the worker is
    NOT started (the start migration of the contour would race the insert of
    the legacy row), the counter is read directly; the migration is called
    explicitly, the second call moves nothing and writes no second journal
    record.
    """
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    # A row with the OLD value of the slot ('summary' — the merge task).
    with session(settings) as conn:
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id, status) "
            "VALUES ('summary', 'merge', 1, 'pending')"
        )
    assert worker.slot_migration_pending() == 1

    caplog.set_level(logging.INFO, logger="app")
    counters = migrate_slots(settings)
    assert counters["migrated"] == 1
    assert worker.slot_migration_pending() == 0
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "slot_migrated"
    ]
    assert len(events) == 1

    # The second call: nothing moves and no second journal record.
    again = migrate_slots(settings)
    assert again["migrated"] == 0
    assert worker.slot_migration_pending() == 0
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "slot_migrated"
    ]
    assert len(events) == 1


@pytest.mark.asyncio
async def test_the_start_of_the_worker_migrates_the_legacy_rows(
    tmp_path,
    monkeypatch,
) -> None:
    """The real start of the worker (the migration is NOT mocked): 0 after.

    The counter after the start is the criterion of the step — the start
    migration of the contour moves the legacy rows on its own.
    """
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings)
    with session(settings) as conn:
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id, status) "
            "VALUES ('summary', 'merge', 1, 'pending')"
        )
    assert worker.slot_migration_pending() == 1
    # The job specs are empty — the loops do not start (the migration does).
    monkeypatch.setattr(
        "app.services.worker.build_job_specs", lambda *args, **kwargs: ()
    )
    await worker.run()
    assert worker.slot_migration_pending() == 0
    with session(settings) as conn:
        slots = [
            row["slot"]
            for row in conn.execute("SELECT slot FROM worker_jobs").fetchall()
        ]
    assert slots == ["merge"]


def test_the_counter_is_visible(operation_client) -> None:
    """The field is visible — the consumer sees what happens."""
    body = operation_client.get("/health").json()
    assert body["slot_mode"] == "operation"
    assert body["slot_migration_pending"] == 0


# --- criterion 5: the consumers are not broken --------------------------------


def test_the_healthcheck_works(operation_client) -> None:
    """The healthcheck (the docker one) — 200 and the operation keys."""
    response = operation_client.get("/health")
    assert response.status_code == 200
    slots = response.json()["slots"]
    for key in OPERATION_REGISTRY:
        assert key in slots, key


class _Ctx:
    """A minimal MCP request context: the middleware reads only the method."""

    method = "tools/call"


def _result() -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="{}")],
        structured_content={"items": []},
        is_error=False,
    )


async def _call(mw: SlotHintMiddleware) -> CallToolResult:
    async def call_next(ctx) -> CallToolResult:
        return _result()

    return await mw(_Ctx(), call_next)


@pytest.mark.asyncio
async def test_the_mcp_slot_hint_works(operation_client) -> None:
    """The MCP slot hint — it names the slot (the operation)."""
    settings = get_settings()
    operation_worker = operation_client.app.state.worker
    operation_worker._breakers["title"].note_failure(SlotOutcome.AUTH)
    out = await _call(SlotHintMiddleware(settings, operation_worker))
    assert "title" in out.structured_content["hint"]


# --- criterion 6: no secrets -------------------------------------------------


def test_no_secrets_in_the_health_form(
    operation_client, monkeypatch, tmp_path
) -> None:
    """No keys and no addresses in the answer — the old checks plus the new."""
    monkeypatch.setenv("MERGE_BASE_URL", "http://merge-private:11434")
    monkeypatch.setenv("MERGE_API_KEY", "sk-merge-test")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "secrets.db"))
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as fresh:
            raw = fresh.get("/health").text
            body = fresh.get("/health").json()
    finally:
        get_settings.cache_clear()
    assert "merge-private" not in raw
    assert "sk-merge-test" not in raw
    assert "base_url" not in raw
    assert "api_key" not in raw
    # The new fields carry no addresses and no keys either.
    assert "base_url" not in json.dumps(body["slots"])
    assert "api_key" not in json.dumps(body["slots"])
    assert body["slot_mode"] == "operation"
