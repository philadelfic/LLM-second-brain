"""Live acceptance of the criteria 1 and 2 (and D-33) on the contour `lsb-test`.

The criteria of the step S-20 (`plan/step-s20-acceptance-operation-mode.md`):

  * criterion 1 — the contour starts in the mode `operation`: /health answers 200,
    `slot_mode == "operation"`, `/health.slots` — the OPERATIONS (the slot groups
    are gone since 3.10.0), `/health.queues` — the keys of the operations;
  * criterion 2 — the models of the operations are applied: EVERY operation of
    `/health.operations` has `source == "op"` and its OWN model — the model of a
    slot GROUP must not be substituted anywhere (the debt of `plan/code-map.md`,
    item 3);
  * D-33 — the channel `decision` is present in `/health.operations` with
    model/provider/source/paused (in the report of the first acceptance the
    decision channel was missing there — QA-4).

The checks are READ ONLY: the contour is not switched, nothing is written. The
file is SKIPPED when the contour is not reachable — the contour is the subject
of the acceptance, not a fixture of the unit suite.

Run:  LSB_CONTOUR_URL=http://127.0.0.1:8081 pytest tests/qa_s20_criterion_01_02_health_surface.py -q
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request

import pytest

CONTOUR_URL = os.environ.get("LSB_CONTOUR_URL", "http://127.0.0.1:8081").rstrip("/")
CONTAINER = os.environ.get("LSB_CONTOUR_CONTAINER", "lsb-test")

# The registry of the operations of release 3.10.0 (the slot groups are gone).
OPERATIONS = (
    "summarize", "title", "merge", "split", "classify", "describe",
    "judge", "structure_judge", "embed", "decision",
)

# The env name of an operation — `<OPERATION>_MODEL`. The `decision` channel has
# its own name in the contour, but its env name is the ordinary one.
def op_env_name(operation: str, suffix: str) -> str:
    return f"{operation.upper()}_{suffix}"


def _health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{CONTOUR_URL}/health", timeout=10) as response:
            if response.status != 200:
                return None
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None


def _container_env() -> dict[str, str] | None:
    if shutil.which("docker") is None:
        return None
    try:
        out = subprocess.run(
            ["docker", "exec", CONTAINER, "printenv"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    env: dict[str, str] = {}
    for line in out.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            env[key] = value
    return env


@pytest.fixture(scope="module")
def health() -> dict:
    snapshot = _health()
    if snapshot is None:
        pytest.skip(f"the contour {CONTOUR_URL} does not answer /health")
    return snapshot


@pytest.fixture(scope="module")
def container_env() -> dict[str, str]:
    env = _container_env()
    if env is None:
        pytest.skip(f"the container {CONTAINER} is not reachable (docker)")
    return env


# ==== criterion 1 ==============================================================
def test_criterion_01_health_answers_and_slot_mode_is_operation(health: dict) -> None:
    """criterion 1: HTTP 200 and slot_mode == 'operation'."""
    assert health.get("status") == "ok"
    assert health.get("slot_mode") == "operation", health.get("slot_mode")


def test_criterion_01_slots_are_the_operations(health: dict) -> None:
    """criterion 1: /health.slots carries the OPERATIONS (not the slot groups)."""
    slots = health.get("slots") or {}
    assert set(slots) == set(OPERATIONS), sorted(slots)
    for name, stat in slots.items():
        missing = {"ok", "last_outcome", "paused_until", "attention"} - set(stat)
        assert not missing, f"{name}: no {sorted(missing)}"


def test_criterion_01_queues_carry_the_operations(health: dict) -> None:
    """criterion 1: /health.queues — the keys of the operations are there."""
    queues = health.get("queues") or {}
    for operation in ("summarize", "title", "merge", "embed", "classify"):
        assert operation in queues, f"the queue of the operation {operation} is absent"
        stat = queues[operation]
        assert "pending" in stat and "waiting" in stat and "attention" in stat


# ==== criterion 2 ==============================================================
def test_criterion_02_every_operation_is_source_op(health: dict) -> None:
    """criterion 2: every operation of /health.operations has source == 'op'."""
    operations = health.get("operations") or {}
    assert set(operations) == set(OPERATIONS), sorted(operations)
    for name, stat in operations.items():
        assert stat.get("source") == "op", f"{name}: source={stat.get('source')!r}"
        assert stat.get("model"), f"{name}: no model"


def test_criterion_02_the_model_of_every_operation_is_its_own(health: dict,
                                                               container_env: dict[str, str]) -> None:
    """criterion 2: the model of an operation is the model of THAT operation.

    The group models must not be substituted: the model of an operation is read
    from the env of that operation (`<OPERATION>_MODEL`) and has to be equal to
    the model the contour reports.
    """
    operations = health.get("operations") or {}
    for name in OPERATIONS:
        env_key = op_env_name(name, "MODEL")
        assert env_key in container_env, f"the env of the operation {name} is absent: {env_key}"
        assert operations[name].get("model") == container_env[env_key], (
            f"{name}: /health reports {operations[name].get('model')!r}, "
            f"the env {env_key}={container_env[env_key]!r}"
        )


def test_criterion_02_the_group_models_are_not_substituted(container_env: dict[str, str]) -> None:
    """criterion 2: there is no group model/env at all in the contour.

    The slot groups (`summary`, `embedding`) are gone since 3.10.0: the env of a
    group must not be present, otherwise the group model could be substituted
    for the model of an operation. The vector parameters (`EMBEDDING_DIM`,
    `EMBEDDING_BATCH_SIZE`, `EMBEDDING_CONCURRENT_REQUESTS`) have no
    per-operation analogue and are pinned — they are not models.
    """
    forbidden = {
        key for key in container_env
        if key.startswith("SUMMARY_") or key.startswith("EMBEDDING_MODEL")
        or key.startswith("EMBEDDING_BASE_URL")
    }
    assert not forbidden, f"the group env is present: {sorted(forbidden)}"


# ==== D-33 =====================================================================
def test_d33_the_decision_channel_is_in_operations(health: dict) -> None:
    """D-33: /health.operations carries the channel `decision`."""
    decision = (health.get("operations") or {}).get("decision")
    assert decision is not None, "the channel 'decision' is absent in /health.operations"
    assert decision.get("model"), decision
    assert decision.get("provider"), decision
    assert decision.get("source") == "op", decision
    assert "paused" in decision, decision


def test_d33_the_decision_channel_matches_its_env(health: dict,
                                                  container_env: dict[str, str]) -> None:
    """D-33: the decision channel reports the model of DECISION_MODEL."""
    decision = (health.get("operations") or {})["decision"]
    assert decision["model"] == container_env.get("DECISION_MODEL"), decision
