"""E2E of mode "B" through REST + the background worker (Phase 4, step 3).

The end-to-end wiring of the frame: save/update return immediately (the
summarization comes only from the worker), the worker catches up
pending_summary; `/health` keeps `summarizer_ok`/`pending_summary`; the
issuances — the fallback truncation until ready, the real summary after the
catch-up (get/list/search). Since Phase 8 the vectorization is background as
well (the save does not wait for the embed). No external network is needed:
`app.main.build_services` is replaced by a DI assembly with a fake summarizer
(FixedSummarizer/FailingSummarizer), the vectorization — a live
EmbeddingService on loopback:1 (the standard degradation of Phase 2/3, it
does not distract from Phase 4).

The MCP tools go through the same service layer — the FR-4/FR-5 contracts
(`summary_pending: true`) are covered here by their REST twins.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator

import pytest
from fakes import FailingSummarizer, FixedClassifier, FixedSummarizer
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services import (
    DeduplicationService,
    EmbeddingService,
    NamespaceService,
    NoteService,
    PromotionService,
    SearchService,
    Services,
)
from app.services.backup import BackupService
from app.services.judge import JudgeService
from app.services.terms import TermsService
from app.services.user_facts import UserFactsService

AUTH = "Bearer test-secret-token"

NOTE_TEXT = (
    "Интеграция офиса: ретроспектива продукта назначена на 12 сентября 2026 "
    "года на 14:00 в переговорной Браво. Участники: продуктовая команда из "
    "четырёх человек, фасилитатор — Олег. Повестка: итоги релиза 1.4, решения "
    "по переезду на кластер pg15-prod, план найма на осень. Риски и действия "
    "вынесены в отдельный трекер; повтор ежемесячно, во второй вторник. "
    "Отдельным блоком — разбор инцидентов квартала, бюджет на обучение "
    "команды в следующем году и календарь релизов до конца марта."
)

assert len(NOTE_TEXT) > 150  # the fallback truncation by MAX_SUMMARY_CHARS is visible
assert len(NOTE_TEXT) > 400  # LSBN-T-37: a text longer than the threshold — the model path here


def _make_client(
    monkeypatch: pytest.MonkeyPatch, summarizer, retry_sec: str = "0",
    notify: bool = True,
) -> TestClient:
    """The application with a DI replacement of build_services; retry_sec sets the
    pace of the worker: 0 — an instant catch-up (for polling), 30 — the
    worker sleeps (the deterministic "before ready" checks without races
    with the background catch-up). `notify=False` disables the summarization
    notifier — the worker is not woken up right at the save."""
    monkeypatch.setenv("PENDING_RETRY_SEC", retry_sec)
    get_settings.cache_clear()

    def builder(settings) -> Services:
        embedding = EmbeddingService(settings)  # loopback:1 → offline (standard)
        dedup = DeduplicationService(settings)
        namespaces = NamespaceService(settings)  # Phase 10: the namespace registry
        return Services(
            notes=NoteService(settings, embedding, dedup),
            search=SearchService(settings, embedding),
            embedding=embedding,
            dedup=dedup,
            summary=summarizer,
            judge=JudgeService(settings),  # loopback:1: unreachable — Step 3.2
            backup=BackupService(settings),  # Phase 5: the snapshot loop in the lifespan
            namespaces=namespaces,
            classifier=FixedClassifier(),  # Phase 10, Step 4: the markup (the common classification)
            # Phase 10, Step 5: the trigger without the describer/judge — it does not start
            # (the container must be complete; the FixedClassifier markup is the common one,
            # the hint group does not grow up to the threshold).
            promotion=PromotionService(
                settings, embedding=embedding, namespaces=namespaces
            ),
            # 3.0.0: the "user" area is mandatory in the container (lsb-0009-02)
            # — there are no fakes in it, the embedder is the common one (the save does not call it).
            user_facts=UserFactsService(settings, embedding=embedding),
            # 3.0.0: the terms area is mandatory in the container (lsb-0008-02)
            # — there are no fakes in it, the embedder is the common one (the save does not call it).
            terms=TermsService(settings, embedding=embedding),
            links=None,
        )

    monkeypatch.setattr("app.main.build_services", builder)
    client = TestClient(create_app())
    if not notify:
        client.app.state.services.notes.set_summary_notifier(None)
    return client


@pytest.fixture
def ok_app(monkeypatch) -> Iterator[TestClient]:
    """The application with a successful fixed summarizer (the lifespan is alive)."""
    with _make_client(
        monkeypatch, FixedSummarizer("Ретроспектива 12 сентября в 14:00.")
    ) as test_client:
        yield test_client


@pytest.fixture
def paused_app(monkeypatch) -> Iterator[TestClient]:
    """The application where the worker sleeps (retry 30 s): the deterministic
    "before ready" checks — without races with the background catch-up."""
    with _make_client(
        monkeypatch, FixedSummarizer("Ретроспектива 12 сентября в 14:00."), "30",
        notify=False,
    ) as test_client:
        # The settlement: let the loops reach the sleep (a back-off of 30 s). The save,
        # if it happens
        # in the FIRST iteration of the summary loop (before it falls asleep),
        # is processed immediately — and the "pause" flakes under the load:
        # the note turns out to be 'ok' instead of pending (phase 2, the approval of
        time.sleep(0.5)
        yield test_client


@pytest.fixture
def dead_app(monkeypatch) -> Iterator[TestClient]:
    """The application with a failing summarizer (the degradation, the back-off)."""
    with _make_client(monkeypatch, FailingSummarizer()) as test_client:
        yield test_client


def _create(client: TestClient, token: str, text: str) -> dict:
    """The creation of a note through REST by the client contract (the decision №9,
    the follow-up 5b): the title is mandatory (≤5 words) — otherwise 422."""
    response = client.post(
        "/notes", json={"text": text, "title": "Ретроспектива офиса"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _health(client: TestClient) -> dict:
    return client.get("/health").json()


def _wait_until(fn: Callable[[], bool], timeout: float = 5.0) -> bool:
    """The polling of the background worker event (it spins with PENDING_RETRY_SEC=0)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if fn():
            return True
        time.sleep(0.05)
    return False


# --- the save does not block, the summarization is background only --------------


def test_save_returns_immediately_in_mode_b(paused_app, token) -> None:
    """The contract of mode "B": the save answers immediately, the worker has not tried yet."""
    result = _create(paused_app, token, NOTE_TEXT)
    # Phase 8: the contract without a warning — the vectorization is background as well.
    assert {"id", "stored", "summary_pending"} <= set(result)
    note = paused_app.get(
        "/notes/1", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert note["summary_status"] == "pending"
    # the fallback truncation until ready: the first MAX_SUMMARY_CHARS characters
    assert note["summary"] == NOTE_TEXT[:150]
    assert note["summary"] != ""
    body = _health(paused_app)
    assert body["pending_summary"] == 1  # the note stands in the queue for the summarization
    assert body["pending_vector"] == 1  # and in the queue for the vectorization as well (Phase 8)
    assert body["summarizer_ok"] is None  # the worker has not generated yet


def test_notifier_wakes_worker_without_blocking_save(monkeypatch, token) -> None:
    """The notifier: the save answers immediately (it does not block), but the worker
    catches up immediately — even with a large back-off (retry 30 s)."""
    with _make_client(
        monkeypatch, FixedSummarizer("Ретроспектива 12 сентября в 14:00."), "30",
        notify=True,
    ) as test_client:
        # The settlement: let the summary loop reach wait(). The save, if it happens
        # in the FIRST iteration of the loop (before clear()), loses the notify — the
        # loop goes into a 30 s
        # back-off and the "instant catch-up" test flakes under the load of a full
        time.sleep(0.5)
        result = _create(test_client, token, NOTE_TEXT)
        assert result["summary_pending"] is True  # the save did not wait for the summarization
        # the worker catches up at once (the notifier), without waiting for the 30 s back-off
        assert _wait_until(
            lambda: test_client.get(
                "/notes/1", headers={"Authorization": f"Bearer {token}"}
            ).json()["summary_status"] == "ok",
            # 10 s with a margin; the essence of the test — "without waiting for the 30 s back-off" — is kept.
            timeout=10.0,
        )


def test_worker_backfills_summary_and_health(ok_app, token) -> None:
    """The worker brings pending → ok; /health reflects the source and the empty queue."""
    _create(ok_app, token, NOTE_TEXT)
    assert _wait_until(
        lambda: _health(ok_app)["pending_summary"] == 0
        and _health(ok_app)["summarizer_ok"] is True
    )
    note = ok_app.get("/notes/1", headers={"Authorization": f"Bearer {token}"}).json()
    assert note["summary_status"] == "ok"
    assert note["summary"] == "Ретроспектива 12 сентября в 14:00."
    assert len(note["summary"]) <= 150


def test_summary_visible_in_get_list_search(ok_app, token) -> None:
    """After the catch-up all the issuances give the real summary instead of the truncation."""
    _create(ok_app, token, NOTE_TEXT)
    expected = "Ретроспектива 12 сентября в 14:00."
    assert _wait_until(
        lambda: ok_app.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()["summary_status"] == "ok"
    )
    got = ok_app.get("/notes/1", headers={"Authorization": f"Bearer {token}"}).json()
    assert got["summary"] == expected

    listed = ok_app.get(
        "/notes", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert listed["items"][0]["summary"] == expected
    assert listed["items"][0]["summary_status"] == "ok"
    assert "text" not in listed["items"][0]

    found = ok_app.get(
        "/search",
        params={"q": "ретроспектива"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    (hit,) = found["results"]
    assert hit["summary"] == expected
    assert hit["summary_status"] == "ok"
    assert hit["snippet"].startswith("Интеграция офиса")
    assert "warning" in found  # the offline vectorization: the FTS-only search


def test_update_resets_to_pending(paused_app, token) -> None:
    """memory_update: the summary of the old text is invalid → pending + fallback
    (deterministically: the worker is paused, the catch-up is in the next test)."""
    _create(paused_app, token, NOTE_TEXT)
    updated = paused_app.put(
        "/notes/1",
        json={"text": "Полностью переписанный текст после решения о найме"},
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    assert updated == {"id": 1, "updated": True, "summary_pending": True}
    note = paused_app.get(
        "/notes/1", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert note["summary_status"] == "pending"
    assert note["summary"] == "Полностью переписанный текст после решения о найме"
    assert _health(paused_app)["pending_summary"] == 1


def test_update_backfilled_by_worker(ok_app, token) -> None:
    """After the update the worker catches up the summary already by the new text."""
    _create(ok_app, token, NOTE_TEXT)
    ok_app.put(
        "/notes/1",
        json={"text": "Полностью переписанный текст после решения о найме"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert _wait_until(
        lambda: ok_app.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()["summary_status"] == "ok"
    )


# --- the failure of the summarizer: fallback + pending + a retry -----------------


def test_failure_keeps_fallback_and_pending(dead_app, token) -> None:
    """A generation failure: the truncation stays, the status is pending, the health — False."""
    _create(dead_app, token, NOTE_TEXT)
    assert _wait_until(lambda: _health(dead_app)["summarizer_ok"] is False)
    body = _health(dead_app)
    assert body["pending_summary"] == 1  # the queue is not cleared
    note = dead_app.get(
        "/notes/1", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert note["summary_status"] == "pending"
    assert note["summary"] == NOTE_TEXT[:150]  # the fallback truncation
    assert note["summary"] != ""


def test_failure_is_retried_by_worker(dead_app, token) -> None:
    """The queue is not abandoned on a failure: the worker keeps trying (the
    back-off).

    lsbdef-0010: we wait for an observable state — the worker's attempt
    counter has reached two, and not "plus one from the snapshot": with
    PENDING_RETRY_SEC=0 the queue is drained instantly, and by the moment of
    the snapshot the summary slot gap could already have opened (three
    non-transient failures → a pause of 900 s). Then there is no next attempt
    in the window of the test, the "before" snapshot gets stale and the test
    goes red falsely. Before the gap of the attempts opens there are surely
    at least three attempts — the state is observable.
    """
    _create(dead_app, token, NOTE_TEXT)
    assert _wait_until(lambda: _health(dead_app)["summarizer_ok"] is False)
    fake = dead_app.app.state.services.summary  # FailingSummarizer (DI)
    # the next attempt is not later than the back-off (PENDING_RETRY_SEC=0 — instantly)
    assert _wait_until(lambda: len(fake.calls) >= 2, timeout=3.0)
    note = dead_app.get(
        "/notes/1", headers={"Authorization": f"Bearer {token}"}
    ).json()
    assert note["summary_status"] == "pending"  # still not caught up


def test_failure_logs_summary_failed_event(dead_app, token, caplog) -> None:
    """The tail of Phase 5: a generation failure — a WARNING event=summary_failed
    (note_id).

    The observability of the degradation: a silent `continue` cannot be told
    apart from an empty queue in the logs; now the worker says loudly WHAT
    and FOR WHICH note it failed to generate (the observability of the E2E
    finding F1).

    lsbdef-0010: we wait for the log event ITSELF (an observable state), and
    not for a new attempt "plus one from the snapshot": with
    PENDING_RETRY_SEC=0 the summary slot gap could open before the snapshot
    (a pause of 900 s) — there would be no new event in the window of the
    test. The caplog context is opened BEFORE the save: the event of the
    first failure is caught deterministically (it is always there — there are
    three failures before the gap).
    """
    with caplog.at_level(logging.WARNING, logger="app"):
        _create(dead_app, token, NOTE_TEXT)
        assert _wait_until(lambda: _health(dead_app)["summarizer_ok"] is False)
        # the worker spins with PENDING_RETRY_SEC=0 — the failure event is instant
        assert _wait_until(
            lambda: any(
                r.__dict__.get("event") == "summary_failed" for r in caplog.records
            ),
            timeout=3.0,
        ), "нет WARNING event=summary_failed при отказе генерации"
    events = [
        r for r in caplog.records if r.__dict__.get("event") == "summary_failed"
    ]
    assert events, "нет WARNING event=summary_failed при отказе генерации"
    assert events[0].levelno == logging.WARNING
    assert events[0].__dict__.get("note_id") == 1


def test_mcp_and_rest_share_summary_outputs(ok_app, token) -> None:
    """One service layer (ARCH §1): REST and the MCP tools give one behaviour."""
    _create(ok_app, token, NOTE_TEXT)
    assert _wait_until(
        lambda: ok_app.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()["summary_status"] == "ok"
    )
    # the MCP tools must see the same string through the services directly
    services = ok_app.app.state.services
    result = services.notes.list()
    assert result["items"][0]["summary"] == "Ретроспектива 12 сентября в 14:00."
    assert result["items"][0]["summary_status"] == "ok"