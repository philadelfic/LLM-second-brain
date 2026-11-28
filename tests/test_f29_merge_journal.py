"""LSBN-F-29: the merge journal — a record in the logs area for every merge,
written in the merge's own transaction.

The journal lives INSIDE the logs area (the owner's decision): the record
says what was merged with what, points at the snapshots of both sides (the
versions before the merge) and carries the metrics of the merge. The record
is written on the merge's connection — a rollback of the merge rolls the
record back too.

The tests here: the content of the record (P-5), the atomicity (P-5), the
findability (P-5) and the helper for the unmerge (P-6).
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services import history
from app.services.logs import (
    HINT_NO_MERGE_SNAPSHOT,
    MERGE_LOG_ACTION_PREFIX,
    LogsService,
    find_merge_entry,
)
from app.services.notes import NoteService
from app.storage.db import init_db, session

DIM = 8


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def notes(settings):
    return NoteService(settings, HashEmbedder(DIM))


def _records(settings) -> list[dict]:
    with session(settings) as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM assistant_logs ORDER BY id"
            ).fetchall()
        ]


def _merge(notes, older_text="ранняя", newer_text="поздняя"):
    """A merge into parts — the live path of the worker."""
    older_id = notes.save(older_text)["id"]
    newer_id = notes.save(newer_text)["id"]
    outcome = notes.merge_into_parts(
        older_id,
        newer_id,
        [("Слитая", "Обе заметки слились в одну часть.")],
        metrics={
            "cosine": 0.9123,
            "model": "test-merge-model",
            "judge_model": "test-judge-model",
            "verdict": "judge DUPLICATE",
        },
    )
    assert outcome["merged"] is True
    return older_id, newer_id


# --- P-5: the content of the record -----------------------------------------


def test_merge_writes_exactly_one_record(notes, settings) -> None:
    """A merge — exactly one record in the logs area."""
    _merge(notes)
    records = _records(settings)
    assert len(records) == 1
    record = records[0]
    assert record["action"].startswith(MERGE_LOG_ACTION_PREFIX)
    assert record["entity"] == "note"
    assert record["vector_status"] == "pending"
    assert record["source"] == "job:merge"


def test_record_fields_follow_the_contract(notes, settings) -> None:
    """Every field of the contract (FR-10): the action, the reason with the
            metrics, the object, the version before the merge, the references
            to both snapshots, the outcome, the verification and the source.
    """
    older_id, newer_id = _merge(notes)
    record = _records(settings)[0]
    assert record["action"] == f"merge: note {older_id} ← note {newer_id}"
    assert "judge DUPLICATE" in record["reason"]
    assert "cosine=0.9123" in record["reason"]
    assert "model=test-merge-model" in record["reason"]
    assert "judge_model=test-judge-model" in record["reason"]
    assert "prompt=parts-by-delimiter@" in record["reason"]
    assert record["entity"] == "note"
    assert record["entity_id"] == older_id
    assert record["entity_version"] is not None
    assert f"note:{older_id}@" in record["entity_ref"]
    assert f"note:{newer_id}@" in record["entity_ref"]
    assert "part(s)" in record["outcome"]
    assert "both originals in trash" in record["outcome"]
    assert record["verified"] == "pre-merge versions readable"
    assert record["source"].startswith("job:")


def test_record_points_at_the_pre_merge_snapshots(notes, settings) -> None:
    """FR-11: the version of the record — the head version of the earlier
            note BEFORE the merge; the references — both snapshots.
    """
    older_id, newer_id = _merge(notes)
    record = _records(settings)[0]
    v_older = int(record["entity_version"])
    with session(settings) as conn:
        before_older = history.reconstruct(
            conn,
            history.ENTITY_NOTE,
            older_id,
            v_older,
            inline_max=settings.history_delta_inline_max,
        )
        before_newer = history.reconstruct(
            conn,
            history.ENTITY_NOTE,
            newer_id,
            int(record["entity_ref"].split("note:")[2].split("@")[1].split(";")[0]),
            inline_max=settings.history_delta_inline_max,
        )
    assert before_older is not None
    assert before_older["text"] == "ранняя"
    assert before_newer is not None
    assert before_newer["text"] == "поздняя"


def test_record_without_history_has_no_version(notes, settings, monkeypatch) -> None:
    """HISTORY_ENABLED=false — the record is there, but without a version and
            with the standard verification text (FR-11).
    """
    monkeypatch.setenv("HISTORY_ENABLED", "false")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    notes = NoteService(settings, HashEmbedder(DIM))
    _merge(notes)
    record = _records(settings)[0]
    assert record["entity_version"] is None
    assert "@" not in record["entity_ref"]
    assert record["verified"] == "history disabled — no snapshots"


def test_record_is_rolled_back_with_the_merge(notes, settings, monkeypatch) -> None:
    """FR-9: an exception after the record — neither the record nor the
            changed notes stay (the same transaction).
    """
    from app.services import logs

    real_write = logs.write_merge_entry

    def failing_write(conn, *args, **kwargs):
        real_write(conn, *args, **kwargs)
        raise RuntimeError("the merge fails after the journal write")

    monkeypatch.setattr(logs, "write_merge_entry", failing_write)
    older_id = notes.save("ранняя")["id"]
    newer_id = notes.save("поздняя")["id"]
    with pytest.raises(RuntimeError):
        notes.merge_into_parts(
            older_id, newer_id, [("Слитая", "текст части")]
        )
    assert _records(settings) == []
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(r["id"], r["deleted_at"]) for r in rows] == [
        (older_id, None),
        (newer_id, None),
    ]


def test_failed_merge_writes_no_record(notes, settings) -> None:
    """merged=False — no record and no partial mutations (FR-9)."""
    missing_id = 10_000_001
    newer_id = notes.save("поздняя")["id"]
    outcome = notes.merge_into_parts(
        missing_id, newer_id, [("Слитая", "текст части")]
    )
    assert outcome["merged"] is False
    assert _records(settings) == []


def test_record_is_findable(notes, settings) -> None:
    """FR-12: the record is found by the sense search (the FTS branch — no
            vectorization wait), by the listing slice and by the source slice.
    """
    older_id, _ = _merge(notes)
    service = LogsService(settings)
    found = service.search("merge note")
    assert any(row["id"] == _records(settings)[0]["id"] for row in found["results"])
    listed = service.list(entity="note", entity_id=older_id)
    assert listed["total"] == 1
    by_source = service.list(source="job:merge")
    assert by_source["total"] == 1


def test_merge_pair_writes_a_record(notes, settings) -> None:
    """The pair path (merge_pair) writes a record too — with the survivor's
            outcome (FR-9/FR-10).
    """
    older_id = notes.save("ранняя")["id"]
    newer_id = notes.save("поздняя")["id"]
    outcome = notes.merge_pair(older_id, "слитый текст", newer_id)
    assert outcome["merged"] is True
    record = _records(settings)[0]
    assert record["entity_id"] == older_id
    assert "survivor" in record["outcome"]
    assert "absorbed note in trash" in record["outcome"]


def test_the_worker_merge_writes_the_journal_and_one_stdout_event(
    settings, caplog
) -> None:
    """The live path (the worker's merge): the journal record appears with the
            metrics, and the stdout carries exactly one `dedup_merged` event
            (FR-14 — the journal is the source of truth, the stdout is the tail).
    """
    import logging

    from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder

    from app.services.dedup import DeduplicationService
    from app.services.notes import NoteService
    from app.services.worker import BackgroundWorker

    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    notes.save("вторая отложенная заметка")
    worker = BackgroundWorker(
        settings, HashEmbedder(DIM), FixedSummarizer(), dedup=DeduplicationService(settings)
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 1

    records = _records(settings)
    assert len(records) == 1
    record = records[0]
    assert record["action"].startswith("merge: note ")
    assert record["entity"] == "note"
    assert record["source"] == "job:merge"
    assert record["entity_version"] is not None
    # The metrics of the merge — the reason of the record.
    assert "cosine=" in record["reason"]
    assert "model=" in record["reason"]
    assert "judge_model=" in record["reason"]
    # FR-14: the stdout carries exactly one event of the merge.
    merged = [
        rec
        for rec in caplog.records
        if getattr(rec, "event", None) == "dedup_merged"
    ]
    assert len(merged) == 1


def test_the_judged_merge_writes_the_journal_with_the_verdict(
    settings, caplog
) -> None:
    """The judged path (the judge answered DUPLICATE): the journal carries the
            verdict of the pair — "judge DUPLICATE" (the fallback without a
            judge reads "cosine fallback").
    """
    import logging

    from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, ScriptedJudge

    from app.services.notes import NoteService
    from app.services.worker import BackgroundWorker

    notes = NoteService(settings, FailingEmbedder())
    notes.save("первая отложенная заметка")
    notes.save("вторая отложенная заметка")
    worker = BackgroundWorker(
        settings,
        HashEmbedder(DIM),
        FixedSummarizer(),
        judge=ScriptedJudge([True]),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 1

    records = _records(settings)
    assert len(records) == 1
    assert records[0]["reason"].startswith("judge DUPLICATE")
    assert "cosine=" in records[0]["reason"]


# --- P-6: the base for the unmerge -----------------------------------------


def test_find_merge_entry_returns_the_record(notes, settings) -> None:
    """A merged note — the helper returns its record."""
    older_id, _ = _merge(notes)
    entry = find_merge_entry(settings, older_id)
    assert entry is not None
    assert entry["entity_version"] is not None
    assert f"note:{older_id}@" in entry["entity_ref"]
    assert "part(s)" in entry["outcome"]
    assert entry["created_at"]


def test_find_merge_entry_without_a_record(notes, settings) -> None:
    """A note merged BEFORE the journal existed — no record: the hint is
            ready to be shown (FR-13).
    """
    plain_id = notes.save("обычная заметка")["id"]
    assert find_merge_entry(settings, plain_id) is None
    assert len(HINT_NO_MERGE_SNAPSHOT) <= 200
    assert "no merge record" in HINT_NO_MERGE_SNAPSHOT


def test_find_merge_entry_without_a_version(notes, settings, monkeypatch) -> None:
    """A record without a version (the snapshots were not readable) — the
            helper returns the record; the version is None (FR-13).
    """
    monkeypatch.setenv("HISTORY_ENABLED", "false")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    notes = NoteService(settings, HashEmbedder(DIM))
    older_id, _ = _merge(notes)
    entry = find_merge_entry(settings, older_id)
    assert entry is not None
    assert entry["entity_version"] is None
