"""Storm regression on a sliced source (LSBN-T-35, G1; LSBN-D-14).

Production 3.6.1: one long note sliced into N parts sharing an
`origin_note_id`. The parts are vector-close BY CONSTRUCTION, so the background dedup
considered them duplicates of each other: the judge confirmed "duplicate", the merge path went to
the model, the model's answers did not fit the JSON contract (`off_contract`), the summary slot
went into a pause, the pairs returned to the queue — a storm of merge attempts.

Here the whole background pipeline is checked THREE cycles in a row ("batch → pause →
next batch") on 12 parts of one source with the worst judge (answers
"DUPLICATE" to any question): no question to the judge, no merge call, no
merge job, no slot pause, attention = 0, all parts alive and their
text unchanged. Without the own-origin rule (3.6.1) the test is red: the parts become
candidates, the judge says "duplicate", the merge path rewrites the parts.
"""

from __future__ import annotations

import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    HashEmbedder,
    ScriptedJudge,
    cosine,
)

from app.config import get_settings
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker, _embed_input
from app.storage.db import init_db, session

ORIGIN_ID = 999  # source of the slicing: all parts share the same one
PARTS = 12  # group size: up to 181 parts occurred in the field
CYCLES = 3  # "batch → pause → next batch"

#: Common body of the parts: the longer the shared text, the closer the part vectors
#: (this is exactly how the storm arises on production volume).
BODY = (
    "Ежедневный бэкап кластера: проверяем снимок и журнал репликации, сверяем "
    "размеры с предыдущим днём, чиним расхождения, заносим результат в журнал "
    "дежурств и уведомляем ответственного инженера. Проверка идёт утром и "
    "вечером, расхождения фиксируются отдельной записью."
)


def _part(index: int) -> tuple[str, str]:
    """A part of the slice: self-contained text with the shared source context."""
    return (
        f"Бэкап кластера, часть {index + 1}",
        f"Часть {index + 1}. Порядок действий для этой части: {BODY}",
    )


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _events(caplog, event: str) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == event
    ]


def _off_contract_rows(settings) -> int:
    """Jobs whose last outcome is off_contract (storm counter)."""
    with session(settings) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM worker_jobs "
                "WHERE last_outcome = 'off_contract'"
            ).fetchone()[0]
        )


def _merge_jobs(settings) -> int:
    with session(settings) as conn:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM worker_jobs WHERE kind = 'merge'"
            ).fetchone()[0]
        )


def _notes_state(settings) -> list[dict]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, text, origin_note_id, vector_status, deleted_at "
            "FROM notes ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def test_storm_on_a_split_source_is_not_reproduced(dim8, caplog) -> None:
    """12 parts of one source, three background cycles, the judge always says "DUPLICATE"."""
    embedder = HashEmbedder(8)
    parts = [_part(index) for index in range(PARTS)]
    # Storm premise: the parts are close enough that without the own-origin rule
    # each would be a candidate for each (otherwise the test is green for the wrong reason).
    vectors = [embedder.embed(_embed_input(title, text)) for title, text in parts]
    worst = min(
        cosine(first, second)
        for number, first in enumerate(vectors)
        for second in vectors[number + 1 :]
    )
    assert worst >= dim8.dedup_candidate_similarity

    notes = NoteService(dim8, FailingEmbedder())
    saved = notes.save_migration_parts(ORIGIN_ID, "default", parts)
    part_ids = [int(part["id"]) for part in saved["parts"]]
    assert len(part_ids) == PARTS

    judge = ScriptedJudge(default=True)  # any question — "DUPLICATE" (worst case)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, embedder, summarizer, judge=judge)

    with caplog.at_level(logging.INFO, logger="app"):
        for cycle in range(CYCLES):
            # "batch": vectors → judge → merge path; the next iteration is a new
            # batch (this is how the background lives: one batch per iteration, a pause between).
            worker.process_pending()
            worker.process_judge_pending()
            worker.process_merge_pending()
            assert worker.attention_count() == 0, f"attention после цикла {cycle}"

    # The model was not asked even once: neither the judge nor merge.
    assert judge.judge_calls == []
    assert summarizer.merge_calls == []
    # No merge jobs created — the summary queue does not grow from this group.
    assert _merge_jobs(dim8) == 0
    # The "off contract" counter and summary slot pauses do not grow.
    assert _off_contract_rows(dim8) == 0
    assert _events(caplog, "slot_paused") == []
    assert _events(caplog, "dedup_judge_failed") == []
    assert _events(caplog, "dedup_merge_failed") == []
    # LSBN-S-21: the merge operation record — under its name (`merge`).
    health = worker.slots_health()["merge"]
    assert health["paused_until"] is None
    assert health["attention"] == 0
    # D-32: a clean breaker of a built service = `ok` is True before the first
    # attempt. The point of the test is NOT the `ok` value — it is that the merge
    # path was NEVER called (the neighbouring checks of judge_calls/merge_calls).
    assert health["ok"] is True
    queues = worker.queues_health()
    assert queues["judge"]["pending"] == 0  # judge queue drained
    assert queues["judge"]["attention"] == 0
    assert queues["summary"]["attention"] == 0

    # All parts alive, text unchanged, group preserved, vectors ready.
    state = _notes_state(dim8)
    assert [row["id"] for row in state] == part_ids
    assert [row["text"] for row in state] == [text for _, text in parts]
    assert {row["origin_note_id"] for row in state} == {ORIGIN_ID}
    assert all(row["deleted_at"] is None for row in state)
    assert all(row["vector_status"] == "ok" for row in state)
