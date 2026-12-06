"""D-38: the `off_contract` counter of `/health.operations` counts the events.

T-35 (layer B, D-2): the journal showed 13 `off_contract` events (7
`summary_failed`, 4 `dedup_merge_deferred`, 2 others) while
`/health.operations.*.counters.off_contract` read 0 - the metric was blind to
the failures. The increment goes into the slice of the OWNING operation (the
same counters the repair outcomes use), so:

* N events of an operation -> the counter of the operation = N;
* the sum of the blocks is still the global snapshot (P-R1).

The provider is scripted (httpx.MockTransport); the merge path uses the fakes
of the worker. No network.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from fakes import (
    FailingEmbedder,
    HashEmbedder,
    MergeFailingSummarizer,
)

from app.config import Settings, get_settings
from app.services import repair_stats
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.operations import GENERATIVE_OPERATIONS, operations_health
from app.services.summary import SummaryService
from app.services.warnings import WarningsService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db

SUMMARIZE_HOST = "summarize.e2.local"

NOTE_TEXT = (
    "Интеграция офиса: ретроспектива продукта назначена на 12 сентября 2026 "
    "года на 14:00 в переговорной Браво. Участники: продуктовая команда из "
    "четырёх человек, фасилитатор — Олег. Повестка: итоги релиза 1.4, решения "
    "по переезду на кластер pg15-prod, план найма на осень. Риски и действия "
    "вынесены в отдельный трекер; повтор ежемесячно."
)
assert len(NOTE_TEXT) > 150  # the model path, not the short-note short-circuit


def _cyrillic(length: int, seed: str = "а") -> str:
    """A cyrillic text of EXACTLY `length` characters (the validator measures
    the normalized answer)."""
    base = f"Ретроспектива{seed}: команда сверила журнал репликации и план."
    text = (base + " ") * (length // len(base) + 1)
    text = text[:length].rstrip()
    return text + "я" * (length - len(text))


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


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("SUMMARIZE_BASE_URL", f"http://{SUMMARIZE_HOST}:1")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    get_settings.cache_clear()
    return resolved


@pytest.fixture(autouse=True)
def _clean_counters():
    """The counters are global - every test starts clean."""
    repair_stats.reset()
    yield
    repair_stats.reset()


def _seed_note(settings: Settings, text: str) -> int:
    notes = NoteService(settings, FailingEmbedder())
    return int(notes.save(text)["id"])


def _summary_worker(settings: Settings, provider: _ScriptedProvider) -> BackgroundWorker:
    service = SummaryService(settings, transport=provider.transport)
    worker = BackgroundWorker(settings, FailingEmbedder(), summarizer=service)
    worker._ensure_job_table()
    return worker


def _counters(settings: Settings, operation: str) -> dict[str, int]:
    return dict(operations_health(settings)[operation]["counters"])


def test_the_summary_quarantine_is_counted_in_the_summary_block(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """D-38: a contract failure of the summary is counted in the block of the
    `summarize` operation - the metric read 0 while the journal showed it."""
    provider = _ScriptedProvider({"summarize": [_cyrillic(213), _cyrillic(213)]})
    note_id = _seed_note(settings, NOTE_TEXT)
    worker = _summary_worker(settings, provider)

    with caplog.at_level(logging.WARNING, logger="app"):
        done = worker.process_summary_pending()

    assert done == 0  # the note was quarantined
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "summary_failed"
    ]
    assert len(events) == 1
    assert getattr(events[0], "outcome") == "off_contract"
    counters = _counters(settings, "summarize")
    assert counters["off_contract"] == 1
    assert counters["repair_quarantine"] == 1  # the job's own outcome
    assert note_id  # the note of the event


def test_n_events_count_n(settings: Settings, caplog: pytest.LogCaptureFixture) -> None:
    """D-38: N events of the journal -> the counter of the operation = N."""
    provider = _ScriptedProvider({"summarize": [_cyrillic(213), _cyrillic(213)]})
    for index in range(3):
        _seed_note(settings, f"{NOTE_TEXT} Дополнение {index}.")
    worker = _summary_worker(settings, provider)

    with caplog.at_level(logging.WARNING, logger="app"):
        worker.process_summary_pending()

    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "summary_failed"
    ]
    assert len(events) == 3
    assert _counters(settings, "summarize")["off_contract"] == 3


def test_the_merge_deferral_is_counted_in_the_merge_block(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """D-38: the merge's contract refusal (the pair is deferred) is counted in
    the block of the `merge` operation."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(settings, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = MergeFailingSummarizer(merged="частичный текст без полноты")
    summarizer.fail = False
    summarizer.incomplete = True
    worker = BackgroundWorker(
        settings,
        HashEmbedder(8),
        summarizer,
        warnings=WarningsService(
            settings, classifier=None, namespaces=NamespaceService(settings)
        ),
    )
    worker._ensure_job_table()

    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 1  # deferred and dropped

    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merge_deferred"
    ]
    assert len(events) == 1
    assert getattr(events[0], "outcome") == "off_contract"
    assert _counters(settings, "merge")["off_contract"] == 1


def test_the_validator_crash_is_counted_once(
    settings: Settings, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D-38: one event - one increment. The validator crash is counted by the
    repair cycle (the outcome of the job); the event must not double it."""
    provider = _ScriptedProvider({"summarize": ["нормальное суммари"]})
    _seed_note(settings, NOTE_TEXT)
    worker = _summary_worker(settings, provider)
    from app.services import summary as summary_module

    def boom(content, ctx):
        raise RuntimeError("validator wiring bug")

    monkeypatch.setattr(summary_module, "validate_summarize", boom)
    with caplog.at_level(logging.WARNING, logger="app"):
        worker.process_summary_pending()

    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "summary_failed"
    ]
    assert len(events) == 1
    assert getattr(events[0], "outcome") == "off_contract"
    counters = _counters(settings, "summarize")
    assert counters["off_contract"] == 1  # NOT 2


def test_the_sum_of_the_blocks_is_the_global_snapshot(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    """D-38 + P-R1: the increment keeps the invariant - the sum of the blocks
    of the operations is the global snapshot of the counters."""
    provider = _ScriptedProvider({"summarize": [_cyrillic(213), _cyrillic(213)]})
    _seed_note(settings, NOTE_TEXT)
    worker = _summary_worker(settings, provider)

    with caplog.at_level(logging.WARNING, logger="app"):
        worker.process_summary_pending()

    global_snapshot = repair_stats.snapshot()
    total: Counter[str] = Counter()
    for operation in GENERATIVE_OPERATIONS:
        total.update(operations_health(settings)[operation]["counters"])
    assert total == Counter(global_snapshot["counters"])
    assert global_snapshot["counters"]["off_contract"] == 1
