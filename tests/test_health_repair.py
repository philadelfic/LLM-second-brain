"""The repair part of `/health.operations` (release 3.10.0, P-23, LSBN-F-42).

The criteria of the step (AC-42.1):
  1. the eight generative operations carry the fields of spec 6.9;
  2. the counters are the SEVEN outcomes of the CODE (`off_contract` and the
     transport counter of release 3.10.0 included - the fork QA-E-1: the
     canon of spec 6.9 still names five);
  3. the numbers agree with the journal of the rounds;
  4. `GET /health` without a token - 200.

A unit without a network: the models are unreachable (the test environment),
and the assembly of the health calls no model.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from fakes import clear_seeded_skills

from app.config import get_settings
from app.main import create_app
from app.services import llm_client, repair_stats
from app.services.operations import GENERATIVE_OPERATIONS, operations_health
from app.services.round_journal import RoundJournal
from app.services.worker import ensure_worker_jobs_schema
from app.storage.db import init_db

#: The seven counters of the CODE (design 4.7 + the sixth outcome of the fork
#: QA-E-1 + the transport counter of release 3.10.0); the canon of spec 6.9
#: still names five.
CODE_COUNTERS = {
    "repair_ok",
    "repair_quarantine",
    "runaway",
    "timeout",
    "budget_eaten_by_reasoning",
    "off_contract",
    "transport",
}

#: The default context window of an operation (`slot_budget`).
DEFAULT_CONTEXT_TOKENS = 32768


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
    """The counters and the mirror are global - every test starts clean.

    The degradation of the budget mode (the state of the process) and the
    samples of the watchdog are global too - they are cleaned before and
    after the test (I-1, nit 3).
    """
    repair_stats.reset()
    llm_client.reset_budget_degradation()
    llm_client.reset_watchdog()
    yield
    repair_stats.reset()
    llm_client.reset_budget_degradation()
    llm_client.reset_watchdog()


# --- criterion 1: the fields of spec 6.9 -------------------------------------


def test_the_eight_generative_operations_carry_the_repair_fields(settings):
    """Every generative operation carries the fields of spec 6.9.

    The eight are the operations with a validator (the canon of the decision
    of P-06b: `GENERATIVE_OPERATIONS`); `embed` (a vector) and `decision` (a
    probability) have no repair cycle.
    """
    assert len(GENERATIVE_OPERATIONS) == 8
    from fakes import _expected_fields

    block = operations_health(settings)
    for operation in GENERATIVE_OPERATIONS:
        entry = block[operation]
        missing = _expected_fields(operation) - set(entry)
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
    """The defects belong to the summary alone (design 4.7).

    I-2: the composition is the kinds of the violations; `cap_summary` is not
    emitted - the writer of that counter does not exist in the branch (P-15b),
    a zero of a counter nobody writes is a lie.
    """
    block = operations_health(settings)
    assert block["summarize"]["defects"] == {}
    assert "defects" not in block["title"]


def test_the_defects_are_the_kinds_of_the_violations(settings):
    """The composition of the defects is fixed (I-2, M-1/M4).

    Release 3.10.0 (Р-1): the counter of the kinds is counted per slot - the
    block shows the violations of ITS operation, not the violations of the
    whole process.
    """
    repair_stats.note_defect("too_long", slot="summarize")
    repair_stats.note_defect("low_coverage", slot="summarize")
    block = operations_health(settings)
    assert block["summarize"]["defects"] == {"too_long": 1, "low_coverage": 1}
    assert "cap_summary" not in block["summarize"]["defects"]
    assert "defects" not in block["title"]


def test_the_budget_mode_is_the_effective_one(settings, monkeypatch):
    """I-1: the mode of the budget is the EFFECTIVE one.

    The provider rejected a request of the operation without a limit: the
    call goes in `capped` for the lifetime of the process - the health must
    show the same mode and the reason `provider_rejected_unlimited`
    (spec 6.6, design 4.7).
    """
    entry = operations_health(settings)["summarize"]
    assert entry["budget_mode"] == "unlimited"
    assert entry["budget_mode_reason"] is None

    monkeypatch.setattr(llm_client, "_CAPPED_OPERATIONS", {"summarize"})
    entry = operations_health(settings)["summarize"]
    assert entry["budget_mode"] == "capped"
    assert entry["budget_mode_reason"] == "provider_rejected_unlimited"


def test_the_budget_mode_and_its_reason_follow_the_configuration(
    settings, monkeypatch
):
    """The mode of the budget and its reason are the values of the canon (6.6)."""
    monkeypatch.setenv("SUMMARIZE_BUDGET_MODE", "capped")
    get_settings.cache_clear()
    entry = operations_health(get_settings())["summarize"]
    assert entry["budget_mode"] == "capped"
    assert entry["budget_mode_reason"] == "operator_flag"


def test_the_average_of_the_rounds_is_the_mean_of_the_jobs(settings):
    """M-1/M3: the average of the rounds is a number, not a zero."""
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 2, slot="summarize")
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE,
        1,
        stop_reason="rounds_exhausted",
        slot="summarize",
    )
    entry = operations_health(settings)["summarize"]
    assert entry["rounds_avg"] == 1.5


def test_the_active_soft_deadline_is_visible(settings, monkeypatch):
    """M-1/M5: the soft deadline is a number when it acts (spec 6.7)."""
    monkeypatch.setenv("SUMMARIZE_WATCHDOG_SEC", "1")
    get_settings.cache_clear()
    entry = operations_health(get_settings())["summarize"]
    assert entry["watchdog_sec"] == 30.0


def test_the_window_and_the_rounds_come_from_the_specification(settings):
    """M-1/M6/M11: the window and the rounds of the cycle are the values."""
    entry = operations_health(settings)["summarize"]
    assert entry["context_tokens"] == DEFAULT_CONTEXT_TOKENS
    assert entry["context_source"] == "default"
    assert entry["max_rounds"] == 3


def test_the_soft_deadline_is_inactive_without_the_samples(settings):
    """The soft deadline is off until the operator sets it or the samples come.

    The base of the soft deadline is `<OP>_WATCHDOG_SEC`; without it and
    without three successful calls the soft wall does not act (spec 6.7).
    """
    entry = operations_health(settings)["summarize"]
    assert entry["watchdog_sec"] is None


# --- criterion 2: the counters are the seven of the CODE ---------------------


def test_the_counters_are_the_seven_outcomes_of_the_code(settings):
    """The counters of the code: seven, `off_contract` and `transport`."""
    counters = operations_health(settings)["summarize"]["counters"]
    assert set(counters) == CODE_COUNTERS
    assert all(value == 0 for value in counters.values())


def test_every_outcome_increases_exactly_one_counter(settings):
    """One outcome - one counter (I-9): the counter of the health agrees."""
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE,
        2,
        stop_reason="rounds_exhausted",
        slot="summarize",
    )
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1, slot="summarize")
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
    repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 2, slot="summarize")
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
        repair_stats.OUTCOME_QUARANTINE,
        3,
        stop_reason="rounds_exhausted",
        slot="summarize",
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
    repair_stats.finish_job(repair_stats.OUTCOME_OK, 1, slot="summarize")
    entry = operations_health(settings)["summarize"]
    assert entry["last_repair_reason"] is None
    assert entry["last_repair_detail"] is None
    assert entry["rounds_last"] == 1


# --- M-2 (P-23): the last job comes from the writer-side state ---------------


def test_the_last_job_is_read_from_the_state_not_from_the_log(settings):
    """M-2 (P-23): the three fields of the last job come from the state of the
    counters, NOT from the channel of the rounds.

    The channel `app.rounds` inherits LOG_LEVEL: above INFO its records do not
    reach the reader, and the fields of the health froze. The writer-side
    state is written by the writer of the terminal record (the journal), so
    the fields are the same in a quiet process.
    """
    logger = logging.getLogger("app.rounds")
    previous = logger.level
    logger.setLevel(logging.WARNING)  # the channel is quiet - no record at all
    try:
        journal = RoundJournal(())
        journal.result(
            job="job-quiet",
            slot="summarize",
            rounds=2,
            outcome=repair_stats.OUTCOME_REPAIR_OK,
            violation=SimpleNamespace(kind="too_long", need=150, got=213, part=None),
        )
        repair_stats.finish_job(repair_stats.OUTCOME_REPAIR_OK, 2, slot="summarize")
        entry = operations_health(settings)["summarize"]
    finally:
        logger.setLevel(previous)
    assert entry["rounds_last"] == 2
    assert entry["last_repair_reason"] == "too_long"
    assert entry["last_repair_detail"] == {
        "kind": "too_long",
        "need": 150,
        "got": 213,
        "part": None,
    }

def test_the_transport_outcome_is_the_same_in_the_counter_and_the_mirror(settings):
    """The transport failure: the counter of the state and the reason of the
    health name the SAME outcome (release 3.10.0: the transport is its own
    counter - NOT the runaway).
    """
    journal = RoundJournal(())
    journal.result(
        job="job-transport",
        slot="summarize",
        rounds=1,
        outcome=repair_stats.OUTCOME_QUARANTINE,
        stop_reason=None,
    )
    repair_stats.finish_job(
        repair_stats.OUTCOME_QUARANTINE, 1, stop_reason=None, slot="summarize"
    )
    entry = operations_health(settings)["summarize"]
    assert entry["counters"]["transport"] == 1
    assert entry["last_repair_reason"] == "transport"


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

# --- M-4/M-5 (release 3.10.0): the ceiling does not follow the mode; the read is pure


def test_the_sent_budget_is_the_configured_ceiling(settings, monkeypatch):
    """M-4: sent_budget is the operation's configured ceiling (spec 6.9).

    budget_mode flips unlimited -> capped by the operator flag, and the
    ceiling stays: in unlimited the limit is not sent to the provider at all
    (the pair budget_mode + sent_budget must not read as "the limit of THIS
    request" - the gate decision).
    """
    unlimited = operations_health(settings)["summarize"]
    monkeypatch.setenv("SUMMARIZE_BUDGET_MODE", "capped")
    get_settings.cache_clear()
    capped = operations_health(get_settings())["summarize"]
    assert unlimited["budget_mode"] == "unlimited"
    assert capped["budget_mode"] == "capped"
    assert capped["budget_mode_reason"] == "operator_flag"
    assert unlimited["sent_budget"] == capped["sent_budget"] > 0


def test_the_health_read_is_idempotent(settings):
    """M-5: two consecutive /health reads give the identical snapshot."""
    first = operations_health(settings)["summarize"]
    second = operations_health(settings)["summarize"]
    assert first == second


def test_the_read_of_health_does_not_write_the_watchdog(settings, monkeypatch):
    """M-5: the read is pure - the explicit base is not registered.

    With <OP>_WATCHDOG_SEC the deadline is computed from the base (the value
    is preserved), but the base does not appear in the process state: only a
    real call registers it (watchdog_deadline(register_base=False)).
    """
    monkeypatch.setenv("SUMMARIZE_WATCHDOG_SEC", "1")
    get_settings.cache_clear()
    entry = operations_health(get_settings())["summarize"]
    assert entry["watchdog_sec"] == 30.0
    assert "summarize" not in llm_client.watchdog_snapshot()
