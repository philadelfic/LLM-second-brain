"""title on the shared repair loop (P-16, AC-39.10 — the title).

The service runs the title job through `repair()` with the title validator
(≤ title_max_words words, no markdown, no quotes): a violation comes back as
a claim in the same thread; the title is written ONLY when it is valid — the
mechanical trimming (`_truncate_title`) is deleted. A cycle quarantine raises
`SummaryError` with the loop's numbers; the WORKER freezes the note-carrier
row (attention immediately, the title stays NULL, FR-40.15), the batch moves
on (FR-40.8) and a frozen note is not taken again (FR-40.9).

The provider is scripted (httpx.MockTransport, one host per operation), so the
numbers come from the code, not from a live model. No network.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fakes import FailingEmbedder

from app.config import Settings, get_settings
from app.services.summary import SummaryService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

TITLE_HOST = "title.e2.local"


@dataclass
class _ScriptedProvider:
    """A scripted ollama-compatible provider: canned answers per operation."""

    answers: dict[str, list[str]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    bodies: list[dict[str, Any]] = field(default_factory=list)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        self.calls[operation] = self.calls.get(operation, 0) + 1
        self.bodies.append(json.loads(request.content.decode("utf-8")))
        scripted = self.answers.get(operation) or [""]
        content = scripted[min(self.calls[operation] - 1, len(scripted) - 1)]
        return httpx.Response(
            200,
            json={
                "model": "scripted-e2",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 120,
                "eval_count": 40,
            },
        )


def _settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str
) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("TITLE_BASE_URL", f"http://{TITLE_HOST}:1")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    # Leave the cache EMPTY (as make_settings in test_summary_service does):
    # a later test without its own env must re-resolve the settings, not
    # inherit this file's mock hosts and MAX_ROUNDS.
    get_settings.cache_clear()
    return resolved


def _worker(settings: Settings, provider: _ScriptedProvider) -> BackgroundWorker:
    service = SummaryService(settings, transport=provider.transport)
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=service)
    worker._ensure_job_table()
    return worker


def _seed_note(settings: Settings, text: str) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (namespace, title, text, summary, summary_status) "
            "VALUES ('default', NULL, ?, '', 'ok')",
            (text,),
        )
        return int(cursor.lastrowid or 0)


def _title_of(settings: Settings, note_id: int) -> str | None:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT title FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
    return row["title"] if row is not None else None


def _carrier(settings: Settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT slot, kind, note_id, payload, status, attempts, attention_at "
            "FROM worker_jobs WHERE slot = 'title' AND kind = 'title' "
            "AND note_id = ? ORDER BY id DESC LIMIT 1",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


SIX_WORDS = "выпуск релиза команда подводит итоги недели"
assert len(SIX_WORDS.split()) == 6


def test_six_words_quarantined_valid_note_written(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """6 words — a claim; after the rounds are exhausted the title is NOT
    written, attention is set after the first pass; the second note of the
    batch gets its own valid title; the frozen one is not taken again
    (FR-40.9)."""
    settings = _settings(tmp_path, monkeypatch, TITLE_MAX_ROUNDS="2")
    valid = "план миграции базы"
    # Calls 1-2 — the frozen note's rounds (the same answer: no progress);
    # call 3 — the second note of the batch.
    provider = _ScriptedProvider({"title": [SIX_WORDS, SIX_WORDS, valid]})
    frozen_id = _seed_note(settings, "заметка без первого названия")
    other_id = _seed_note(settings, "заметка без второго названия")
    worker = _worker(settings, provider)

    done = worker.process_title_pending()

    assert provider.calls["title"] == 3
    assert _title_of(settings, frozen_id) is None  # nothing written
    carrier = _carrier(settings, frozen_id)
    assert carrier, "no title carrier row"
    assert carrier["attention_at"]  # attention after the FIRST pass
    assert carrier["attempts"] == settings.slot_max_attempts
    payload = json.loads(carrier["payload"])
    assert payload["kind"] == "too_many_words"
    assert payload["need"] == 5
    assert payload["got"] == 6
    assert payload["rounds"] == 2
    assert done == 1
    assert _title_of(settings, other_id) == valid  # the batch went on (FR-40.8)

    # FR-40.9: the frozen note is not the loop's work while the carrier stands.
    calls_before = provider.calls["title"]
    assert worker.process_title_pending() == 0
    assert provider.calls["title"] == calls_before


def test_markdown_verdict_claim_then_valid_verbatim(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A markdown verdict (`**Verdict: DONE**` wording, spec 6.2) is a claim;
    the valid answer of the second round is written VERBATIM (no trimming
    anymore)."""
    settings = _settings(tmp_path, monkeypatch)
    provider = _ScriptedProvider({"title": ["**Вердикт: DONE**", "итоги релиза"]})
    note_id = _seed_note(settings, "заметка с наездами на формат")
    worker = _worker(settings, provider)

    done = worker.process_title_pending()

    assert done == 1
    assert provider.calls["title"] == 2
    assert _title_of(settings, note_id) == "итоги релиза"  # verbatim, no trim
    assert _carrier(settings, note_id) == {}  # repaired — no carrier
    # FR-40.1: the second call continues the thread — exactly four messages.
    messages = provider.bodies[1]["messages"]
    assert len(messages) == 4
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "**Вердикт: DONE**"
    assert messages[3]["role"] == "user"


class _RoundsCapture(logging.Handler):
    """The collector of the `app.rounds` records (the proof of M-4)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if getattr(r, "event", None) == name]


def test_repair_job_record_carries_note_id(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-4 (review G1): the `repair_job` record of the title job carries
    `note_id` - the quarantine of the title can be tied to the note by the
    address, not by the time of the event."""
    settings = _settings(tmp_path, monkeypatch)
    provider = _ScriptedProvider({"title": ["план миграции базы"]})
    note_id = _seed_note(settings, "заметка без названия")
    worker = _worker(settings, provider)

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        worker.process_title_pending()
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    jobs = rounds.events("repair_job")
    assert len(jobs) == 1
    assert getattr(jobs[0], "note_id", None) == note_id
    assert not hasattr(jobs[0], "older_id")
