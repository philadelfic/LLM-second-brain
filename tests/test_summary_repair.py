"""summarize on the shared repair loop (P-15, AC-40.17; also 39.8, 40.7-40.9, 40.15).

The service runs the summarize job through `repair()`: a violation comes back
as a claim and the SAME thread is continued (4 messages on round 2, FR-40.1);
the valid answer is saved verbatim (the cap stays at the save point — P-15b is
a separate surface). A cycle quarantine raises `SummaryError` with the loop's
numbers; the WORKER freezes the note-carrier row (`_quarantine_note`,
attention immediately — FR-40.15), the batch moves on (FR-40.8) and a frozen
note is not taken again while the carrier stands (FR-40.9).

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
from app.services import repair_stats
from app.services.summary import SummaryService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

SUMMARIZE_HOST = "summarize.e2.local"


def _cyrillic(length: int, seed: str = "а") -> str:
    """A cyrillic text of EXACTLY `length` characters ending with a letter (no
    edge whitespace: the validator measures the NORMALIZED answer)."""
    base = f"Ретроспектива{seed}: команда сверила журнал репликации и план."
    text = (base + " ") * (length // len(base) + 1)
    text = text[:length].rstrip()
    return text + "я" * (length - len(text))


class _TimeoutProvider:
    """A provider whose chat hangs past the read deadline (httpx raises)."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        raise httpx.ReadTimeout("scripted: the read deadline passed")


class _EatenBudgetProvider:
    """`length` + empty content under a SENT num_predict limit (spec 6.7)."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return httpx.Response(
            200,
            json={
                "model": "scripted-e2",
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 120,
                "eval_count": 500,
            },
        )


@dataclass
class _ScriptedProvider:
    """A scripted ollama-compatible provider: canned answers per operation.

    `answers[op]` — the answers in the order of the calls; the last one
    repeats when the calls run out (the model does not learn).
    """

    answers: dict[str, list[str]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    bodies: list[dict[str, Any]] = field(default_factory=list)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        self.calls[operation] = self.calls.get(operation, 0) + 1
        self.bodies.append(json_body(request))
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


def json_body(request: httpx.Request) -> dict[str, Any]:
    """The decoded request body (the messages of the thread are asserted)."""
    return json.loads(request.content.decode("utf-8"))


def _settings(
    tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str
) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("SUMMARIZE_BASE_URL", f"http://{SUMMARIZE_HOST}:1")
    # The model path for every note: the short-note short-circuit is a separate
    # rule (its default covers the texts of this test).
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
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
            "VALUES ('default', 'заголовок', ?, '', 'pending')",
            (text,),
        )
        return int(cursor.lastrowid or 0)


def _note_row(settings: Settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT id, text, summary, summary_status FROM notes WHERE id = ?",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _carrier(settings: Settings, note_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT slot, kind, note_id, payload, status, attempts, "
            "last_outcome, attention_at FROM worker_jobs "
            "WHERE slot = 'summarize' AND kind = 'summarize' AND note_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (note_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


class _RoundsCapture(logging.Handler):
    """The records of the `app.rounds` channel, whatever the propagation."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self, name: str) -> list[logging.LogRecord]:
        return [r for r in self.records if getattr(r, "event", None) == name]


NOTE_TEXT = (
    "Интеграция офиса: ретроспектива продукта назначена на 12 сентября 2026 "
    "года на 14:00 в переговорной Браво. Участники: продуктовая команда из "
    "четырёх человек, фасилитатор — Олег. Повестка: итоги релиза 1.4, решения "
    "по переезду на кластер pg15-prod, план найма на осень. Риски и действия "
    "вынесены в отдельный трекер; повтор ежемесячно."
)
assert len(NOTE_TEXT) > 150  # the model path, not the short-note short-circuit


def test_213_chars_repaired_to_140_and_saved_verbatim(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """AC-40.17: 213 → 140 — two calls, 140 characters saved, two repair_round
    records, the note text is not changed."""
    settings = _settings(tmp_path, monkeypatch)
    over = _cyrillic(213, seed="а")
    good = _cyrillic(140, seed="б")
    provider = _ScriptedProvider({"summarize": [over, good]})
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _worker(settings, provider)

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        with caplog.at_level(logging.DEBUG):
            done = worker.process_summary_pending()
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    assert done == 1
    assert provider.calls["summarize"] == 2
    row = _note_row(settings, note_id)
    assert row["summary"] == good  # the valid answer verbatim: 140 ≤ cap
    assert len(row["summary"]) == 140
    assert row["summary_status"] == "ok"
    assert row["text"] == NOTE_TEXT  # nothing touched the note text
    assert len(rounds.events("repair_round")) == 2
    results = rounds.events("repair_result")
    assert len(results) == 1
    assert getattr(results[0], "rounds") == 2
    assert getattr(results[0], "carrier") == "attention"
    # FR-40.1: the follow-up call is the SAME thread — exactly four messages.
    second_body = provider.bodies[1]
    messages = second_body["messages"]
    assert len(messages) == 4
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == over
    assert messages[3]["role"] == "user"
    assert "150" in messages[3]["content"]  # the claim names the limit
    # no carrier row: the job ended `ok`
    assert _carrier(settings, note_id) == {}


def test_quarantine_freezes_carrier_and_batch_continues(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.7/40.8/40.9/40.15: an unrepaired note is frozen — no summary, the
    text unchanged, attention after the FIRST pass; the second note of the
    batch is processed; the frozen note is not taken again."""
    settings = _settings(tmp_path, monkeypatch, SUMMARIZE_MAX_ROUNDS="2")
    stubborn = _cyrillic(213, seed="в")  # the same answer twice: no progress
    good = "подытог второй заметки"
    # Calls 1-2 — the frozen note's rounds; call 3 — the second note of the batch.
    provider = _ScriptedProvider({"summarize": [stubborn, stubborn, good]})
    frozen_id = _seed_note(settings, NOTE_TEXT)
    other_id = _seed_note(settings, NOTE_TEXT + " Дополнение по бюджету.")
    worker = _worker(settings, provider)

    done = worker.process_summary_pending()

    assert provider.calls["summarize"] == 3  # 2 rounds of the frozen + 1 of the other
    frozen = _note_row(settings, frozen_id)
    assert frozen["summary"] == ""  # nothing saved...
    assert frozen["text"] == NOTE_TEXT  # ...and nothing trimmed
    assert frozen["summary_status"] == "pending"
    carrier = _carrier(settings, frozen_id)
    assert carrier, "no carrier row for the frozen note"
    assert carrier["attention_at"]  # attention after the FIRST pass (FR-40.15)
    assert carrier["status"] == "pending"
    assert carrier["attempts"] == settings.slot_max_attempts
    payload = json.loads(carrier["payload"])
    assert payload["rounds"] == 2
    assert payload["kind"] == "too_long"
    assert payload["need"] == 150
    assert payload["got"] == 213
    other = _note_row(settings, other_id)
    assert other["summary"] == good  # FR-40.8: the batch went on
    assert other["summary_status"] == "ok"
    assert done == 1  # only the second note counts

    # FR-40.9: a frozen note is not the loop's work while the carrier stands.
    calls_before = provider.calls["summarize"]
    assert worker.process_summary_pending() == 0
    assert provider.calls["summarize"] == calls_before


def test_empty_answer_gets_a_claim_round_not_a_retry(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.13: empty content at done_reason=stop is a violation of the
    repair cycle — round 2 continues the SAME thread with the `empty` claim
    (4 messages), not a SummaryError back-off retry. The `runaway` counter
    does not move on an empty answer."""
    settings = _settings(tmp_path, monkeypatch, SUMMARIZE_MAX_ROUNDS="2")
    provider = _ScriptedProvider({"summarize": ["", "короткое суммари"]})
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _worker(settings, provider)
    repair_stats.reset()

    done = worker.process_summary_pending()

    assert provider.calls["summarize"] == 2
    assert done == 1
    row = _note_row(settings, note_id)
    assert row["summary"] == "короткое суммари"
    assert row["summary_status"] == "ok"
    messages = provider.bodies[1]["messages"]
    assert len(messages) == 4  # the claim thread: system, user, assistant, claim
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "(пустой ответ)"  # the empty answer, quoted by its marker
    assert messages[3]["role"] == "user"
    assert messages[3]["content"]  # the claim is there
    assert repair_stats.snapshot()["counters"]["runaway"] == 0


def test_timeout_is_one_call_and_quarantine(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.14: a hard timeout — exactly ONE call, the cycle classifies it
    (`timeout`) and quarantines: the note is frozen for attention, the batch
    is released. The transport refusal does not land in `runaway`."""
    settings = _settings(tmp_path, monkeypatch)
    provider = _TimeoutProvider()
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _worker(settings, provider)
    repair_stats.reset()

    assert worker.process_summary_pending() == 0

    assert provider.calls == 1
    row = _note_row(settings, note_id)
    assert row["summary"] == "" and row["summary_status"] == "pending"
    carrier = _carrier(settings, note_id)
    assert carrier, "no carrier row: the timeout was not quarantined"
    assert carrier["attention_at"]
    counters = repair_stats.snapshot()["counters"]
    assert counters["timeout"] == 1
    assert counters["runaway"] == 0


def test_budget_eaten_is_one_call_and_quarantine(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FR-40.14 / spec 6.7: `length` with an empty content under a SENT limit —
    `budget_eaten_by_reasoning`: one call, the quarantine carrier applied,
    not a back-off retry and not a `runaway`."""
    settings = _settings(tmp_path, monkeypatch, SUMMARIZE_NUM_PREDICT="500")
    provider = _EatenBudgetProvider()
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _worker(settings, provider)
    repair_stats.reset()

    assert worker.process_summary_pending() == 0

    assert provider.calls == 1
    carrier = _carrier(settings, note_id)
    assert carrier, "no carrier row: the eaten budget was not quarantined"
    assert carrier["attention_at"]
    counters = repair_stats.snapshot()["counters"]
    assert counters["budget_eaten_by_reasoning"] == 1
    assert counters["runaway"] == 0


def test_validator_crash_is_reported_and_batch_moves_on(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """NFR-11 (review I-3): a validator crash (RepairError inside the loop)
    does not break the queue: the service translates it to `SummaryError`
    (`stop_reason=off_contract`), the worker writes `summary_failed` (the
    breaker sees the refusal), the second note of the batch is processed and
    the failed attempt is visible in /health."""
    settings = _settings(tmp_path, monkeypatch)
    provider = _ScriptedProvider({"summarize": ["нормальное суммари"]})
    first_id = _seed_note(settings, NOTE_TEXT)
    second_id = _seed_note(settings, NOTE_TEXT + " Продолжение по бюджету.")
    worker = _worker(settings, provider)
    from app.services import summary as summary_module

    original = summary_module.validate_summarize
    crashed: list[bool] = []

    def boom(content, ctx):
        # The wiring bug fires ONCE (the first note); the second note of the
        # batch must be served by the real validator.
        if not crashed:
            crashed.append(True)
            raise RuntimeError("validator wiring bug")
        return original(content, ctx)

    monkeypatch.setattr(summary_module, "validate_summarize", boom)
    with caplog.at_level(logging.WARNING, logger="app"):
        done = worker.process_summary_pending()  # must not raise

    assert done == 1  # only the second note
    failed = [
        r for r in caplog.records if getattr(r, "event", None) == "summary_failed"
    ]
    assert len(failed) == 1
    assert getattr(failed[0], "outcome", "") == "off_contract"
    # The failure is visible to the breaker via the `summary_failed` event
    # above. `last_attempt_ok` reflects the LAST attempt: the crash fired
    # once and the second note succeeded, so it is True after the run (it
    # was False right after the failing note — summarize() sets it).
    assert worker._summarizer.last_attempt_ok is not None
    first = _note_row(settings, first_id)
    assert first["summary_status"] == "pending" and first["summary"] == ""
    assert _carrier(settings, first_id) == {}  # off_contract is not a quarantine
    second = _note_row(settings, second_id)
    assert second["summary_status"] == "ok"

def test_repair_job_record_carries_note_id(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M-4 (review G1): the `repair_job` record carries the address of the
    job - summarize passes `note_id`, the journal shows it; a quarantine can
    be tied to the note not only by the time of `summary_failed`."""
    settings = _settings(tmp_path, monkeypatch)
    good = _cyrillic(140, seed="б")
    provider = _ScriptedProvider({"summarize": [good]})
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _worker(settings, provider)

    rounds = _RoundsCapture()
    logging.getLogger("app.rounds").addHandler(rounds)
    try:
        worker.process_summary_pending()
    finally:
        logging.getLogger("app.rounds").removeHandler(rounds)

    jobs = rounds.events("repair_job")
    assert len(jobs) == 1
    assert getattr(jobs[0], "note_id", None) == note_id
    assert not hasattr(jobs[0], "older_id")
