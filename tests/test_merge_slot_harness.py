"""A substitute slot provider: the merge failure modes in production (LSBN-T-35, G2).

In production the merge path failed not with the "network", but with the answers of the model: (a) a text
instead of a JSON object, (b) an empty `content` with a non-empty reasoning (the answer budget is eaten
by `thinking`), (c) an answer cut by the output limit (`finish_reason=length`).
Not one of these failure modes was reproduced by a test — it was only observed in battle.

Here the substitute provider says exactly these three answers at the WIRE level
(`httpx.MockTransport`): the real `LLMClient`, the real `SummaryService`,
the real merge loop of the worker — only the answer of the model is substituted. The failure
contract is checked on a pair of ORDINARY notes (`origin_note_id IS NULL`, that is
the barrier "one origin" is not involved): the data is not lost, the pair gets into
the retry/attention by the existing contract, the repeats are limited and freeze.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fakes import FailingEmbedder, HashEmbedder

from app.config import get_settings
from app.services.notes import NoteService
from app.services.summary import SummaryService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session

SLOT_MAX_ATTEMPTS = 3  # the SLOT_MAX_ATTEMPTS of the test: fast and without the slot pauses
SLOT_PAUSE_AFTER = 2  # the slot pause comes earlier than the attention (the attention threshold is higher)

#: A failure mode → the expected outcome of the slot (the contract #39/#50).
#: LSBN-S-21: the answer contract of the merge operation — a free text with a delimiter
#: (`parts-by-delimiter`), therefore the "prose" and the "cut JSON" PASS the parsing
#: (it is a part of the answer, not a failure). A broken answer breaks the CALL of the client: an empty
#: content. The failure modes:
#:   prose — an empty answer without reasoning (the model answered into the void);
#:   empty-reasoning — an empty answer with reasoning and `stop` (spec 6.7, P-13:
#:                   this is `empty` / `empty_with_thinking`, not an eaten budget);
#:   cut — an empty answer cut by the output limit.
EXPECTED_OUTCOME = {
    "prose": "empty",  # the content is empty, there is no answer
    "empty-reasoning": "empty",  # stop + empty content: empty_with_thinking
    "cut": "truncated",  # the answer is cut by the output limit
}

TEXTS = [
    "Ежедневный бэкап кластера: проверяем снимок и журнал репликации утром.",
    "Ежедневный бэкап кластера: проверяем снимок и журнал репликации вечером.",
]


class BrokenMergeProvider:
    """A substitute provider of the summary slot: the answers that the broken model gave.

    The same instance answers all the chat requests of the slot (the transport is common
    for the operations summarize/title/merge/split). The log of `requests` — the bodies of the requests:
    the test checks that the repeats are limited and that after the attention the slot is silent.
    """

    def __init__(self, mode: str) -> None:
        if mode not in EXPECTED_OUTCOME:
            raise ValueError(f"неизвестный режим отказа: {mode}")
        self.mode = mode
        self.requests: list[dict] = []

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content or b"{}"))
        return httpx.Response(200, json=self._answer())

    def _answer(self) -> dict:
        """The answer of the ollama-compatible chat route (the only path of the slot)."""
        if self.mode == "prose":
            # An empty answer: the answer contract (a free text) parses any
            # text, the CALL breaks — an empty content (LSBN-S-21).
            return _chat("")
        if self.mode == "empty-reasoning":
            return _chat(
                "",
                thinking=(
                    "Сначала разберу обе части, выделю общие факты и соберу "
                    "самодостаточные части..."
                ),
            )
        # cut: the answer is cut by the output limit — the content is empty, `done_reason`
        # = length (the answer budget is exhausted).
        return _chat("", done_reason="length")


def _chat(
    content: str, *, thinking: str | None = None, done_reason: str = "stop"
) -> dict:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if thinking is not None:
        message["thinking"] = thinking
    return {
        "model": "broken-merge",
        "message": message,
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 120,
        "eval_count": 40,
    }


@pytest.fixture
def slot_env(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SLOT_MAX_ATTEMPTS", str(SLOT_MAX_ATTEMPTS))
    monkeypatch.setenv("SLOT_PAUSE_AFTER", str(SLOT_PAUSE_AFTER))
    # LSBN-S-21: the addresses belong to the OPERATIONS (one slot mode) — without them
    # the client of the operation does not know the addresses.
    monkeypatch.setenv("MERGE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SUMMARIZE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("TITLE_BASE_URL", "http://127.0.0.1:1")
    # Release 3.10.0 (LSBN-E-2, P-03): the bench checks the OUTCOMES of the `capped` mode
    # (the limit is sent, "the budget is eaten by the reasoning" — as before); the default
    # mode is `unlimited`.
    monkeypatch.setenv("MERGE_BUDGET_MODE", "capped")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _merge_job(worker: BackgroundWorker, settings, note_id: int, older_id: int) -> int:
    """A merge job in the summary queue — as the judge loop puts it."""
    worker._create_job(
        "summary", "merge", note_id, payload=json.dumps({"older_id": older_id})
    )
    with session(settings) as conn:
        # LSBN-S-21: the row of the job carries the name of the OPERATION (`merge`), and not the name
        # of the slot group (one slot mode).
        row = conn.execute(
            "SELECT id FROM worker_jobs WHERE slot = 'merge' AND kind = 'merge' "
            "AND note_id = ? ORDER BY id DESC",
            (note_id,),
        ).fetchone()
    assert row is not None
    return int(row["id"])


def _job_state(settings, job_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT status, attention_at, attempts, last_outcome "
            "FROM worker_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _alive_texts(settings) -> list[str]:
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT text FROM notes WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
    return [row["text"] for row in rows]


def _events(caplog, event: str) -> list:
    return [
        record for record in caplog.records if getattr(record, "event", None) == event
    ]


@pytest.mark.parametrize("mode", sorted(EXPECTED_OUTCOME))
def test_broken_merge_answer_keeps_the_pair_and_stops(slot_env, mode, caplog) -> None:
    """A broken answer of the model: both notes are alive, the pair is in the attention, the repeats are finite."""
    provider = BrokenMergeProvider(mode)
    notes = NoteService(slot_env, FailingEmbedder())
    older_id = int(notes.save(TEXTS[0])["id"])
    note_id = int(notes.save(TEXTS[1])["id"])
    summarizer = SummaryService(slot_env, transport=provider.transport)
    worker = BackgroundWorker(slot_env, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, slot_env, note_id, older_id)

    with caplog.at_level(logging.WARNING, logger="app"):
        for _ in range(SLOT_MAX_ATTEMPTS):
            # 0 — not a single job is CLOSED: the pair stayed pending for a repeat.
            assert worker.process_merge_pending() == 0
            # NFR-3: a broken answer does not spoil the data — both notes are alive.
            assert _alive_texts(slot_env) == TEXTS
        calls_at_attention = len(provider.requests)

        state = _job_state(slot_env, job_id)
        assert state["status"] == "pending"  # the job stayed in the queue
        assert state["attention_at"] is not None  # but it waits for a human
        assert state["attempts"] == SLOT_MAX_ATTEMPTS
        assert state["last_outcome"] == EXPECTED_OUTCOME[mode]

        # The pair is frozen: the next cycles do not take it and do not call the model.
        for _ in range(3):
            assert worker.process_merge_pending() == 0
        assert len(provider.requests) == calls_at_attention

    # The repeat is finite: one attempt per cycle (the auto-repeat of the budget — not more than two).
    assert SLOT_MAX_ATTEMPTS <= calls_at_attention <= 2 * SLOT_MAX_ATTEMPTS
    failures = _events(caplog, "dedup_merge_failed")
    assert len(failures) == SLOT_MAX_ATTEMPTS
    assert {record.outcome for record in failures} == {EXPECTED_OUTCOME[mode]}
    assert {record.older_id for record in failures} == {older_id}
    assert {record.note_id for record in failures} == {note_id}

    # The data is intact: two notes, the texts are not changed, the merge parts did not appear.
    assert _alive_texts(slot_env) == TEXTS
    with session(slot_env) as conn:
        assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 2
        origins = conn.execute(
            "SELECT DISTINCT origin_note_id FROM notes"
        ).fetchall()
    assert [row[0] for row in origins] == [None]  # an ordinary pair, not the parts of a slicing

    # The attention is visible both to the operator and to /health — with the reason of the slot failure.
    attention = worker.attention_jobs()
    assert len(attention) == 1
    assert attention[0]["job_id"] == job_id
    assert attention[0]["outcome"] == EXPECTED_OUTCOME[mode]
    assert attention[0]["attempts"] == SLOT_MAX_ATTEMPTS
    # LSBN-S-21: the record of the merge operation — under its name (`merge`).
    health = worker.slots_health()["merge"]
    assert health["attention"] == 1
    # LSBN-S-21: the queue of the merge operation — its own (`merge`); the pair is in the attention
    # (waits for a human), and not in pending.
    merge_queue = worker.queues_health()["merge"]
    assert merge_queue["pending"] == 0
    assert merge_queue["attention"] == 1
    if mode == "cut":
        # The reason is visible without the log: the answer of the model is cut by the output limit.
        assert health["last_finish_reason"] == "length"
    else:
        assert health["last_finish_reason"] != "length"
