"""The tests of the search of the «Assistant logs» area (LSBN-F-10, f10-03).

Arch assistant-logs §6.1/§8/§13.2/§13.12: `LogsService.search` — a hybrid
vec0-KNN + FTS5(BM25) → RRF on the shared primitives, but with the area's **own** SQL
(the isolation: only the tables `assistant_logs*`), with the slices by the object/the version
of the object/the session/the source/the absolute dates. A refusal of the embedder does not break the search:
FTS-only + `WARNING_FTS_ONLY` (NFR-3); a distant vector is cut off by the gate
`score_threshold`; the `action` in the output is cut to `logs_search_excerpt_chars`;
an empty query — `HINT_SHORT_QUERY`, an empty result — `HINT_NO_RESULTS`
(the area constants), a relative date — `HINT_DATE_ABSOLUTE`.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.config import Settings, get_settings
from app.services.areas import HINT_NO_RESULTS, HINT_SHORT_QUERY
from app.services.logs import (
    HINT_DATE_ABSOLUTE,
    HINT_DATE_RANGE,
    LogsService,
    LogValidationError,
)
from app.services.search import WARNING_FTS_ONLY
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session
from fakes import FailingEmbedder, HashEmbedder

DIM = 8

REASON = "общий повод для замера скорости"
ACTION = "перенёс слот эмбеддингов на mainsrv"


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    """The schema in the test DB; dimension 8 — the model does not take part."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def embedding() -> HashEmbedder:
    """A deterministic embedder (no network is needed)."""
    return HashEmbedder(DIM)


@pytest.fixture
def logs(settings: Settings, embedding: HashEmbedder) -> LogsService:
    """The area service with a DI embedder: the hybrid works without a network."""
    return LogsService(settings, embedding=embedding)


def _save(logs: LogsService, action: str = ACTION, **extra: object) -> int:
    """Write a log and return the id (the form — valid by default)."""
    result = logs.save(action, REASON, **extra)
    assert result["created"] is True
    return int(result["id"])


def _index(settings: Settings, embedding) -> None:
    """Catch up with the vectorization queue of the area — as the worker does in prod."""
    assert BackgroundWorker(settings, embedding).process_pending_areas() >= 1


def _set_created(settings: Settings, log_id: int, moment: str) -> None:
    """Set the `created_at` of the record manually (a check of the slices by the date)."""
    with session(settings) as conn:
        conn.execute(
            "UPDATE assistant_logs SET created_at = ? WHERE id = ?",
            (moment, log_id),
        )


class TestHybrid:
    def test_hybrid_returns_hits(
        self, settings: Settings, embedding: HashEmbedder, logs: LogsService
    ) -> None:
        """A search by the meaning returns the nearest log with a score, the order by RRF."""
        relevant = _save(logs, action=ACTION)
        _save(logs, action="поправил README в репозитории")
        _index(settings, embedding)
        result = logs.search("слот эмбеддингов mainsrv")
        assert result["results"], result
        assert result["warning"] is None and "hint" not in result
        assert result["results"][0]["id"] == relevant
        scores = [hit["score"] for hit in result["results"]]
        assert all(score > 0 for score in scores)
        assert scores == sorted(scores, reverse=True)
        first = result["results"][0]
        assert set(first) == {
            "id",
            "action",
            "entity",
            "entity_id",
            "created_at",
            "score",
            # f10-04 (§11): the state of the link object (there is no link — an external one).
            "entity_state",
        }

    def test_fts_only_warning(
        self, settings: Settings, embedding: HashEmbedder
    ) -> None:
        """A refusal of the embedder → the results are not empty (the FTS matches), a warning FTS-only."""
        _save(LogsService(settings), action=ACTION)
        failing = LogsService(settings, embedding=FailingEmbedder())
        result = failing.search("эмбеддингов mainsrv")
        assert result["warning"] == WARNING_FTS_ONLY
        assert result["results"], result
        assert result["results"][0]["action"].startswith("перенёс")

    def test_action_is_excerpt(
        self, settings: Settings, embedding: HashEmbedder, logs: LogsService
    ) -> None:
        """The body in the search is cut to logs_search_excerpt_chars (FR-2.3)."""
        long_action = "обрезать " + "х" * 400
        _save(logs, action=long_action)
        _index(settings, embedding)
        result = logs.search("обрезать")
        assert result["results"], result
        excerpt = result["results"][0]["action"]
        assert len(excerpt) == settings.logs_search_excerpt_chars
        assert excerpt == long_action[: settings.logs_search_excerpt_chars]

    def test_score_threshold_gate(
        self, test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A distant vector (below score_threshold) does not get into the output."""
        monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
        # The threshold 1.0: vec0 would always return the nearest record — without the gate
        # «empty» would become unreachable with a non-empty table.
        monkeypatch.setenv("SCORE_THRESHOLD", "1.0")
        get_settings.cache_clear()
        settings = get_settings()
        init_db(settings)
        embedding = HashEmbedder(DIM)
        logs = LogsService(settings, embedding=embedding)
        _save(logs, action=ACTION)
        _index(settings, embedding)
        # A query without the common trigrams: neither the FTS nor the vector (the cosine < 1.0).
        result = logs.search("zzzqqq", entity="skill", entity_id=77)
        assert result["results"] == []
        assert result["hint"] == HINT_NO_RESULTS
        assert result["warning"] is None  # the embedder is alive, the threshold is simply not passed


class TestSlices:
    def test_filter_entity_and_id(self, logs: LogsService) -> None:
        """`entity`+`entity_id` — a reverse query «why did the object change»."""
        first = _save(logs, entity="skill", entity_id=5)
        other = _save(logs, entity="skill", entity_id=6)
        third = _save(logs, entity="skill", entity_id=5)
        result = logs.search(REASON, entity="skill", entity_id=5)
        found = {hit["id"] for hit in result["results"]}
        assert found == {first, third}
        assert other not in found
        for hit in result["results"]:
            assert hit["entity"] == "skill" and hit["entity_id"] == 5

    def test_filter_entity_version(self, logs: LogsService) -> None:
        """`entity_version` narrows it to one version of the object."""
        _save(logs, entity="note", entity_id=9, entity_version=1)
        second = _save(logs, entity="note", entity_id=9, entity_version=2)
        result = logs.search(
            REASON, entity="note", entity_id=9, entity_version=2
        )
        assert [hit["id"] for hit in result["results"]] == [second]

    def test_filter_session_and_source(self, logs: LogsService) -> None:
        """The slices by `session` and `source` (including the background `job:nodes`)."""
        agent = _save(logs, session="agent-1", source="mcp")
        job = _save(logs, session="agent-2", source="job:nodes")
        by_session = logs.search(REASON, session="agent-1")
        assert [hit["id"] for hit in by_session["results"]] == [agent]
        by_source = logs.search(REASON, source="job:nodes")
        assert [hit["id"] for hit in by_source["results"]] == [job]

    def test_date_range_absolute(
        self, settings: Settings, logs: LogsService
    ) -> None:
        """`date_from`/`date_to` (ISO) cut off by the UTC day, inclusive."""
        early = _save(logs)
        target = _save(logs)
        _set_created(settings, early, "2026-01-01T12:00:00Z")
        _set_created(settings, target, "2026-01-02T23:59:59Z")
        result = logs.search(REASON, date_from="2026-01-02", date_to="2026-01-02")
        assert [hit["id"] for hit in result["results"]] == [target]
        # Inclusive and by the lower bound of the day (a form without a time).
        result = logs.search(REASON, date_from="2026-01-02")
        assert [hit["id"] for hit in result["results"]] == [target]
        with pytest.raises(LogValidationError) as exc:
            logs.search(REASON, date_from="2026-02-01", date_to="2026-01-01")
        assert str(exc.value) == HINT_DATE_RANGE

    def test_relative_date_refused(self, logs: LogsService) -> None:
        """A relative date wording → HINT_DATE_ABSOLUTE (§13.12)."""
        for bad in ("1d", "за неделю", "2026/01/02"):
            with pytest.raises(LogValidationError) as exc:
                logs.search(ACTION, date_from=bad)
            assert str(exc.value) == HINT_DATE_ABSOLUTE

    def test_unknown_entity_refused(self, logs: LogsService) -> None:
        """The `entity` dictionary is the same as of the record (§5.4)."""
        with pytest.raises(LogValidationError):
            logs.search(ACTION, entity="unknown")

    def test_version_needs_id(self, logs: LogsService) -> None:
        """`entity_version` without `entity_id` — a refusal (the coupling §7.3)."""
        with pytest.raises(LogValidationError):
            logs.search(ACTION, entity_version=2)


class TestEmpty:
    def test_empty_and_short_query_hints(self, logs: LogsService) -> None:
        """Empty → HINT_NO_RESULTS; an empty query → HINT_SHORT_QUERY."""
        empty = logs.search("   ")
        assert empty == {
            "results": [],
            "warning": None,
            "hint": HINT_SHORT_QUERY,
        }
        nothing = logs.search("несуществующее слово")
        assert nothing["results"] == []
        assert nothing["hint"] == HINT_NO_RESULTS

    def test_top_k_ceiling(self, logs: LogsService) -> None:
        """`top_k` outside 1..MAX_TOP_K — a domain refusal (as in the areas)."""
        with pytest.raises(LogValidationError) as exc:
            logs.search(ACTION, top_k=99)
        assert str(exc.value) == "top_k: expected 1..20, got 99"


class TestIsolation:
    def test_search_sql_isolation(self) -> None:
        """The search SQL addresses only `assistant_logs*` (§13.2/§13.4)."""
        source = Path("app/services/logs.py").read_text(encoding="utf-8")
        assert "assistant_logs_fts" in source and "assistant_logs_vec" in source
        for foreign in (
            "notes",
            "skills",
            "terms",
            "user_facts",
            "record_versions",
            "warnings",
        ):
            assert not re.search(
                rf"(?:FROM|INTO|UPDATE|JOIN)\s+{foreign}", source
            ), foreign
