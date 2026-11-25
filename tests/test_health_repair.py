"""The repair part of `/health.operations` (release 3.10.0, P-23, LSBN-F-42).

The criteria of the step (AC-42.1):
  1. the eight generative operations carry the fields of spec 6.9;
  2. the counters are the SIX outcomes of the CODE (`off_contract` included -
     the fork QA-E-1: the canon of spec 6.9 still names five);
  3. the numbers agree with the journal of the rounds;
  4. `GET /health` without a token - 200.

A unit without a network: the models are unreachable (the test environment),
and the assembly of the health calls no model.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fakes import clear_seeded_skills

from app.config import get_settings
from app.main import create_app
from app.services import operations, repair_stats
from app.services.operations import GENERATIVE_OPERATIONS, operations_health
from app.services.round_journal import RoundJournal
from app.services.worker import ensure_worker_jobs_schema
from app.storage.db import init_db

#: The six counters of the CODE (design 4.7 + the sixth outcome of the fork
#: QA-E-1); the canon of spec 6.9 still names five.
CODE_COUNTERS = {
    "repair_ok",
    "repair_quarantine",
    "runaway",
    "timeout",
    "budget_eaten_by_reasoning",
    "off_contract",
}

#: The fields of the repair part (spec 6.9).
REPAIR_FIELDS = {
    "budget_mode",
    "budget_mode_reason",
    "context_tokens",
    "context_source",
    "max_rounds",
    "watchdog_sec",
    "rounds_last",
    "rounds_avg",
    "last_repair_reason",
    "last_repair_detail",
    "counters",
}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """The settings of the snapshot: own database, no background areas job."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "health.db"))
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setenv("JOB_AREAS_ENABLED", "false")
    get_settings.cache_clear()
    value = get_settings()
    init_db(value)
    clear_seeded_skills(value)
    ensure_worker_jobs_schema(value)
    return value


@pytest.fixture
def health_client(settings):
    """The application - the health answers without a token (NFR-2)."""
    with TestClient(create_app(settings)) as client:
        client.app.state.services.notes.set_summary_notifier(None)
        client.app.state.services.notes.set_vector_notifier(None)
        yield client


@pytest.fixture(autouse=True)
def _clean_counters():
    """The counters and the mirror are global - every test starts clean."""
    repair_stats.reset()
    operations._repair_mirror().reset()
    yield
    repair_stats.reset()
    operations._repair_mirror().reset()


# --- criterion 1: the fields of spec 6.9 -------------------------------------


def test_the_eight_generative_operations_carry_the_repair_fields(settings):
    """Every generative operation carries the fields of spec 6.9.

    The eight are the operations with a validator (the canon of the decision
    of P-06b: `GENERATIVE_OPERATIONS`); `embed` (a vector) and `decision` (a
    probability) have no repair cycle.
    """
    assert len(GENERATIVE_OPERATIONS) == 8
    block = operations_health(settings)
    for operation in GENERATIVE_OPERATIONS:
        entry = block[operation]
        missing = REPAIR_FIELDS - set(entry)
        assert not missing, f"{operation}: {sorted(missing)}"
        assert entry["budget_mode"] in ("unlimited", "capped")
        assert entry["sent_budget"] >= 0
        assert entry["max_rounds"] >= 1


def test_embed_has_no_repair_fields(settings):
    """`embed` has no repair part (design 4.7) - but its budget is visible."""
    entry = operations_health(settings)["embed"]
    assert "counters" not in entry
    assert "rounds_last" not in entry
    assert "watchdog_sec" not in entry
    assert entry["budget_mode"] == "capped"
    assert entry["sent_budget"] >= 0


def test_the_defects_are_only_of_the_summary(settings):
    """The defects belong to the summary alone (design 4.7)."""
    block = operations_health(settings)
    assert block["summarize"]["defects"]["cap_summary"] == 0
    assert "defects" not in block["title"]


def test_the_soft_deadline_is_inactive_without_the_samples(settings):
    """The soft deadline is off until the operator sets it or the samples come.

    The base of the soft deadline is `<OP>_WATCHDOG_SEC`; without it and
    without three successful calls the soft wall does not act (spec 6.7).
    """
    entry = operations_health(settings)["summarize"]
    assert entry["watchdog_sec"] is None


# --- criterion 2: the counters are the six of the CODE -----------------------


def test_the_counters_are_the_six_outcomes_of_the_code(settings):
    """The counters of the code: six, `off_contract` included (QA-E-1)."""
    counters = operations_health(settings)["summarize"]["counters"]
    assert set(counters) == CODE_COUNTERS
    assert all(value == 0 for value in counters.values())


def test_every_outcome_increases_exactly_one_counter(settings):
    """One outcome - one counter (I-9): the counter of the health agrees."""
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 2, stop_reason="rounds_exhausted"
    )
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1)
    counters = operations_health(settings)["summarize"]["counters"]
    assert counters["repair_quarantine"] == 1
    assert counters["repair_ok"] == 1
    assert counters["runaway"] == 0
    assert counters["timeout"] == 0
    assert counters["budget_eaten_by_reasoning"] == 0
    assert counters["off_contract"] == 0
    assert sum(counters.values()) == 2


# --- criterion 3: the numbers agree with the journal -------------------------


def test_the_last_job_comes_from_the_journal(settings):
    """The rounds and the last reason come from the journal of the rounds.

    The terminal record of the journal (spec 6.10) is the source: the rounds
    of the last job, the reason of the last repair and its detail.
    """
    journal = RoundJournal(())
    journal.result(
        job="job-1",
        slot="summarize",
        rounds=2,
        outcome=repair_stats.OUTCOME_REPAIR_OK,
        violation=SimpleNamespace(kind="too_long", need=150, got=213, part=None),
    )
    repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 2)
    entry = operations_health(settings)["summarize"]
    assert entry["rounds_last"] == 2
    assert entry["last_repair_reason"] == "too_long"
    assert entry["last_repair_detail"] == {
        "kind": "too_long",
        "need": 150,
        "got": 213,
        "part": None,
    }
    assert entry["counters"]["repair_ok"] == 1


def test_the_stop_reason_of_the_last_job(settings):
    """A quarantine: the reason is the stop reason of the job."""
    journal = RoundJournal(())
    journal.result(
        job="job-2",
        slot="summarize",
        rounds=3,
        outcome=repair_stats.OUTCOME_QUARANTINE,
        stop_reason="rounds_exhausted",
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 3, stop_reason="rounds_exhausted"
    )
    entry = operations_health(settings)["summarize"]
    assert entry["last_repair_reason"] == "rounds_exhausted"
    assert entry["rounds_last"] == 3
    assert entry["counters"]["repair_quarantine"] == 1


def test_a_valid_answer_has_no_reason(settings):
    """A valid answer in the first round - no reason of the repair."""
    journal = RoundJournal(())
    journal.result(
        job="job-3",
        slot="summarize",
        rounds=1,
        outcome=repair_stats.OUTCOME_OK,
    )
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1)
    entry = operations_health(settings)["summarize"]
    assert entry["last_repair_reason"] is None
    assert entry["last_repair_detail"] is None
    assert entry["rounds_last"] == 1


# --- criterion 4: the health answers without a token -------------------------


def test_health_without_a_token_is_200(health_client):
    """`GET /health` without a token - 200 (NFR-2, the healthcheck)."""
    response = health_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    for operation in GENERATIVE_OPERATIONS:
        entry = body["operations"][operation]
        assert set(entry["counters"]) == CODE_COUNTERS
        assert entry["budget_mode"] in ("unlimited", "capped")
        assert "sent_budget" in entry
