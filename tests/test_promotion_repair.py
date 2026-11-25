"""The promotion services on the shared repair cycle (release 3.10.0, P-21).

AC-39.10: a description of 3 sentences is a claim, nothing is saved; `MERGE`
without a path is a claim; after the quarantine the candidate has neither a
description nor a verdict; ONE `repair()` drives both `describe` and
`structure_judge` (`carrier = "none"` — OQ-3, spec 6.5).
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fakes import HashEmbedder, ScriptedStructureJudge

from app.config import get_settings
from app.observability import ROUNDS_LOGGER
from app.services.namespaces import NamespaceService
from app.services.promotion import (
    DescriptionService,
    DescriberError,
    PromotionService,
    StructureJudgeError,
    StructureJudgeService,
    Verdict,
)
from app.storage.db import init_db, session, transaction

THRESHOLD = 15
DIM = 8
MODEL = "test-model"


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    for prefix in ("DESCRIBE", "JUDGE"):
        monkeypatch.setenv(f"{prefix}_MODEL", MODEL)
        monkeypatch.setenv(f"{prefix}_BASE_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


class JournalCapture(logging.Handler):
    """The records of the `app.rounds` channel (the journal of the rounds)."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(dict(record.__dict__))

    def by_event(self, event: str) -> list[dict]:
        return [row for row in self.records if row.get("event") == event]


@pytest.fixture
def journal():
    logger = logging.getLogger(ROUNDS_LOGGER)
    capture = JournalCapture()
    logger.addHandler(capture)
    try:
        yield capture
    finally:
        logger.removeHandler(capture)


def _chat_transport(contents: list[str], requests: list[dict]):
    """An ollama chat transport answering `contents` in order (the last repeats)."""
    answered: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.read().decode()))
        index = min(len(answered), len(contents) - 1)
        answered.append(contents[index])
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": contents[index]},
                "done": True,
                "done_reason": "stop",
            },
        )

    return httpx.MockTransport(handler)


def _seed_group(settings, count: int = THRESHOLD) -> None:
    """Default notes with the markup `work/subo` (the trigger's input)."""
    with session(settings) as conn, transaction(conn):
        for i in range(count):
            conn.execute(
                "INSERT INTO notes (text, summary, summary_status, namespace, "
                "hint_path, confidence, classified_at) "
                "VALUES (?, ?, 'ok', 'default', 'work/subo', 0.7, ?)",
                (
                    f"заметка {i} про СУБО",
                    f"суммари {i} по СУБО",
                    "2026-09-03T00:00:00Z",
                ),
            )


def _promotions(settings) -> list:
    with session(settings) as conn:
        return conn.execute("SELECT * FROM promotions").fetchall()


# --- describe ----------------------------------------------------------------


class TestDescribeRepair:
    def test_three_sentences_are_a_claim_and_a_quarantine(
        self, settings, journal
    ) -> None:
        """3 sentences → the claim `too_many_sentences`; after the rounds — no text."""
        three = "Первое предложение. Второе предложение. Третье предложение."
        requests: list[dict] = []
        service = DescriptionService(
            settings, _chat_transport([three], requests)
        )
        try:
            with pytest.raises(DescriberError) as caught:
                service.describe(["суммари"], "subo", "work")
        finally:
            service.close()
        error = caught.value
        # the same answer twice — no progress (spec 6.4): the cycle stops at round 2
        assert error.stop_reason == "no_progress"
        assert error.rounds == 2
        assert error.violation is not None
        assert error.violation.kind == "too_many_sentences"
        assert (error.violation.need, error.violation.got) == (2, 3)
        assert service.last_attempt_ok is False
        # the claim of the first violation went into the thread of round 2
        assert len(requests) == 2
        followup = requests[1]["messages"][-1]
        assert followup["role"] == "user"
        assert "сократи" in followup["content"]
        # one shared cycle: 1 repair_job / N repair_round / 1 repair_result
        jobs = journal.by_event("repair_job")
        results = journal.by_event("repair_result")
        assert [job["slot"] for job in jobs] == ["describe"]
        assert len(journal.by_event("repair_round")) == 2
        assert results[0]["carrier"] == "none"
        assert results[0]["outcome"] == "quarantine"
        assert results[0]["stop_reason"] == "no_progress"

    def test_a_short_description_passes_in_one_round(self, settings) -> None:
        """A valid description is returned verbatim (the silent trim is gone)."""
        requests: list[dict] = []
        service = DescriptionService(
            settings, _chat_transport(["Заметки про СУБО 2020."], requests)
        )
        try:
            description = service.describe(["суммари"], "subo", "work")
        finally:
            service.close()
        assert description == "Заметки про СУБО 2020."
        assert len(requests) == 1
        assert service.last_attempt_ok is True


# --- structure_judge ---------------------------------------------------------


class TestStructureJudgeRepair:
    def test_merge_without_a_path_is_a_claim(self, settings, journal) -> None:
        """`MERGE` without a target → the claim `missing_path`, no verdict."""
        requests: list[dict] = []
        service = StructureJudgeService(
            settings, _chat_transport(["MERGE"], requests)
        )
        try:
            with pytest.raises(StructureJudgeError) as caught:
                service.review("Описание.", "subo", "work", [], None, None)
        finally:
            service.close()
        error = caught.value
        assert error.stop_reason == "no_progress"
        assert error.violation is not None
        assert error.violation.kind == "missing_path"
        assert service.last_attempt_ok is False
        followup = requests[1]["messages"][-1]
        assert "MERGE <путь>" in followup["content"]
        jobs = journal.by_event("repair_job")
        results = journal.by_event("repair_result")
        assert [job["slot"] for job in jobs] == ["structure_judge"]
        assert results[0]["carrier"] == "none"
        assert results[0]["stop_reason"] == "no_progress"

    def test_a_verdict_is_repaired_in_the_same_cycle(self, settings, journal) -> None:
        """Round 1 gives garbage, round 2 gives `MERGE work` — one cycle, one verdict."""
        requests: list[dict] = []
        service = StructureJudgeService(
            settings, _chat_transport(["не знаю", "MERGE work"], requests)
        )
        try:
            verdict = service.review("Описание.", "subo", "work", [], None, None)
        finally:
            service.close()
        assert verdict.action == "merge" and verdict.target == "work"
        assert len(requests) == 2
        assert journal.by_event("repair_result")[0]["outcome"] == "repair_ok"


# --- the candidate after the quarantine ---------------------------------------


class TestTheCandidateAfterQuarantine:
    def test_a_quarantined_description_leaves_the_candidate_untouched(
        self, settings
    ) -> None:
        """3 sentences → nothing created, no verdict, no promotions record."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings)
        requests: list[dict] = []
        describer = DescriptionService(
            settings,
            _chat_transport(
                ["Первое. Второе. Третье."], requests
            ),
        )
        judge = ScriptedStructureJudge(default=Verdict("create"))
        promoter = PromotionService(
            settings,
            embedding=HashEmbedder(DIM),
            describer=describer,
            judge=judge,
            namespaces=NamespaceService(settings),
        )
        try:
            report = promoter.run()
        finally:
            describer.close()
        assert report == {"created": [], "merged": [], "rejected": []}
        assert judge.review_calls == []  # no description — no verdict
        assert NamespaceService(settings).get("work/subo") is None
        assert _promotions(settings) == []
        assert promoter.candidates() != []  # a retry is at the next run
        failures = promoter.describer_failures
        assert len(failures) == 1
        assert failures[0]["error"].stop_reason == "no_progress"
        assert promoter.last_attempt_ok is False

    def test_a_quarantined_verdict_leaves_the_candidate_untouched(self, settings) -> None:
        """`MERGE` without a path → nothing created and no verdict recorded."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings)
        requests: list[dict] = []
        judge = StructureJudgeService(settings, _chat_transport(["MERGE"], requests))
        promoter = PromotionService(
            settings,
            embedding=HashEmbedder(DIM),
            describer=_FixedDescriber("Описание раздела про СУБО 2020."),
            judge=judge,
            namespaces=NamespaceService(settings),
        )
        try:
            report = promoter.run()
        finally:
            judge.close()
        assert report == {"created": [], "merged": [], "rejected": []}
        assert NamespaceService(settings).get("work/subo") is None
        assert _promotions(settings) == []
        assert promoter.candidates() != []
        failures = promoter.judge_failures
        assert len(failures) == 1
        assert failures[0]["error"].violation.kind == "missing_path"
        assert promoter.last_attempt_ok is True  # the description itself was fine


class _FixedDescriber:
    """A valid one-sentence description (the interface of the Describer)."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.last_attempt_ok: bool | None = None

    def describe(self, summaries: list[str], slug: str, domain: str) -> str:
        self.last_attempt_ok = True
        return self._text

    def close(self) -> None:
        pass

    def probe(self) -> str:
        return "ok"
