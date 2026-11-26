"""Queue of requests to Ollama (F1, Oleg's decision 2026-08-30 after Phase 8 E2E).

The server handles **one generation at a time** — all HTTP calls to one
base_url are serialized by the `ollama_slot` (app/services/ollama_gate.py):
waiting in the application queue does not consume client read timeouts
(httpx ticks only after the real send — an E2E finding: a judge with a
30 s timeout burned out while standing in the Ollama queue behind a merge generation).

We check: the slot mechanics (same URLs — in a row, different — in parallel)
and the coverage of all external calls by the services (embed_texts/summarize/merge/
judge), including the main E2E case — the judge and the summarizer on one
base_url never hit the server simultaneously.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from app.config import get_settings
from app.services.embedding import EmbeddingService
from app.services.judge import JudgeService
from app.services.ollama_gate import ollama_slot
from app.services.summary import SummaryService


class _ConcurrencyProbe:
    """Handler transport: counts the maximum of concurrent HTTP calls."""

    def __init__(self, body: dict) -> None:
        self._body = body
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)  # thread overlap window
        with self._lock:
            self.active -= 1
        return httpx.Response(200, json=self._body)


def _run_pair(barrier: threading.Barrier, first, second) -> None:
    """Two tasks at once (barrier before start), wait for both."""
    def wrap(fn):
        def run():
            barrier.wait()
            fn()
        return run
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(wrap(first))
        second_future = pool.submit(wrap(second))
        first_future.result(timeout=5)
        second_future.result(timeout=5)


# --- slot mechanics ------------------------------------------------------------


def test_slot_serializes_same_url() -> None:
    """Same base_url: the second acquisition waits for the first (one request at a time)."""
    barrier = threading.Barrier(2)
    state = {"active": 0, "max": 0}
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        with ollama_slot("http://ollama-a"):
            with lock:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            time.sleep(0.05)
            with lock:
                state["active"] -= 1

    _run_pair(barrier, worker, worker)
    assert state["max"] == 1


def test_slot_parallel_different_urls() -> None:
    """Different base_urls are independent slots: the servers do not block each other."""
    barrier = threading.Barrier(2)
    state = {"active": 0, "max": 0}
    lock = threading.Lock()

    def worker(url: str):
        def run() -> None:
            barrier.wait()
            with ollama_slot(url):
                with lock:
                    state["active"] += 1
                    state["max"] = max(state["max"], state["active"])
                time.sleep(0.05)
                with lock:
                    state["active"] -= 1
        return run

    _run_pair(barrier, worker("http://ollama-a"), worker("http://ollama-b"))
    assert state["max"] == 2


# --- services go through the slot ---------------------------------------------------


def test_embed_texts_go_through_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """All encodings (notes queue, chunks, search) go through the server slot."""
    # LSBN-S-21: the operation's address is its own (`EMBED_BASE_URL`).
    monkeypatch.setenv("EMBED_BASE_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    settings = get_settings()
    probe = _ConcurrencyProbe({"embeddings": [[0.1] * settings.embedding_dim]})
    service = EmbeddingService(settings, transport=probe)
    barrier = threading.Barrier(2)
    _run_pair(
        barrier,
        lambda: service.embed_texts(["один"]),
        lambda: service.embed_texts(["два"]),
    )
    assert probe.max_active == 1


def test_chat_calls_share_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Summarizer and judge on one base_url: one /api/chat at a time (E2E case).

    In TEST_ENV the summarization operation address == the judge operation address —
    as in prod (localhost): merge (summarizer) and verdict (judge)
    queue up rather than compete for the single server slot.

    LSBN-S-21: the slot mode is one — addresses belong to OPERATIONS
    (`SUMMARIZE_BASE_URL`, `JUDGE_BASE_URL`).
    """
    monkeypatch.setenv("SUMMARIZE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("JUDGE_BASE_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.summarize_base_url == settings.judge_base_url
    body = {"message": {"role": "assistant", "content": "**NOT DUPLICATE**"}}
    probe = _ConcurrencyProbe(body)
    summarizer = SummaryService(settings, transport=probe)
    judge = JudgeService(settings, transport=probe)
    barrier = threading.Barrier(2)
    _run_pair(
        barrier,
        lambda: summarizer.summarize("заметка"),
        lambda: judge.judge("новая", "кандидат"),
    )
    assert probe.max_active == 1
    assert judge.last_attempt_ok is True


def test_servers_are_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vectorization (.113) and summarization (.112) are different servers: in parallel.

    LSBN-S-21: addresses belong to OPERATIONS (`EMBED_BASE_URL`,
    `SUMMARIZE_BASE_URL`).
    """
    monkeypatch.setenv("EMBED_BASE_URL", "http://embed-server:11434")
    monkeypatch.setenv("SUMMARIZE_BASE_URL", "http://chat-server:11434")
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.embed_base_url != settings.summarize_base_url

    embed_probe = _ConcurrencyProbe({"embeddings": [[0.1] * settings.embedding_dim]})
    chat_probe = _ConcurrencyProbe(
        {"message": {"role": "assistant", "content": "суммари"}}
    )
    shared = {"active": 0, "max": 0}
    lock = threading.Lock()
    overlap = threading.Barrier(2)  # both threads are guaranteed in the active zone

    class _Shared:
        def __init__(self, inner: _ConcurrencyProbe) -> None:
            self._inner = inner

        def __call__(self, request: httpx.Request) -> httpx.Response:
            with lock:
                shared["active"] += 1
                shared["max"] = max(shared["max"], shared["active"])
            overlap.wait()  # determinism: both calls overlap
            try:
                return self._inner(request)
            finally:
                with lock:
                    shared["active"] -= 1

    embedding = EmbeddingService(settings, transport=_Shared(embed_probe))
    summarizer = SummaryService(settings, transport=_Shared(chat_probe))
    barrier = threading.Barrier(2)
    _run_pair(
        barrier,
        lambda: embedding.embed_texts(["заметка"]),
        lambda: summarizer.summarize("заметка"),
    )
    assert shared["max"] == 2