"""The readiness surface of scenario 0 of the acceptance runner (LSBN-D-34).

The re-acceptance of S-20 (26.11.2026, run №2) was red in the TOOLING, not in
the product: scenario 0 of `scripts/e2e_release32.py` walked the legacy slot
GROUPS of `/health.slots` (`SLOTS = ("embedding", "summary", "judge",
"decision")`), but release 3.10.0 cut the groups out of the contour (LSBN-S-21)
— the surface is the OPERATIONS (`summarize`, `title`, `merge`, `judge`,
`embed`, `classify`, `decision`). The runner read the two absent groups as two
false reds (PASS 176 / FAIL 2, the exit code of the runner 1).

What is checked here (offline, on a FAKE `/health` — the runner itself needs a
live contour and is NOT run in this file):

  1. the health surface of scenario 0 passes on the operation set and reports
     NO red;
  2. the health surface of scenario 0 is an HONEST red when the expected
     operations are absent from `/health.slots` (the check must not be
     vacuous);
  3. scenario 0 expects the operations only — the groups `embedding`/`summary`
     are not expected at all, and `judge`/`decision` are checked once, in the
     operation block (no duplicates).

Run:  pytest tests/test_acceptance_runner_scenario0.py -q
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "e2e_release32.py"

# The fields every entry of `/health.slots` must carry (the observability and
# the diagnostics of the operation).
SLOT_FIELDS = ("ok", "last_outcome", "paused_until", "attention",
               "last_finish_reason", "last_budget", "last_budget_source",
               "last_had_thinking")


def _load_runner() -> Any:
    """Import the acceptance runner as a module (its `main` is guarded)."""
    spec = importlib.util.spec_from_file_location("e2e_release32_scenario0", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner() -> Any:
    return _load_runner()


def _fake_health(runner: Any, operations: list[str] | None = None) -> dict:
    """A `/health` snapshot of the contour of the ONE mode (the operations).

    `operations` — the operations the contour reports in `/health.slots`;
    `None` means the full set of the runner.
    """
    if operations is None:
        operations = list(runner.OPERATION_SLOTS)
    queues = {}
    for queue in list(runner.HEALTH_QUEUES) + list(runner.OPERATION_QUEUES):
        queues[queue] = {"pending": 0, "waiting": 0, "attention": 0}
    slots = {operation: {field: None for field in SLOT_FIELDS}
             for operation in operations}
    return {"status": "ok", "queues": queues, "slots": slots}


def _run_surface(runner: Any, snapshot: dict) -> tuple[int, int]:
    """Run the health surface of scenario 0 on a snapshot — (PASS, FAIL)."""
    runner.reset_counters()
    runner.scenario(0, "the health surface of scenario 0 (offline)")
    runner.check_health_surface(snapshot)
    return runner.PASS, runner.FAIL


def _check_names(runner: Any, snapshot: dict) -> list[str]:
    """The names of the checks the surface of scenario 0 performs."""
    names: list[str] = []
    original = runner.check

    def spy(name: str, ok: bool, detail: str = "") -> None:
        names.append(name)
        original(name, ok, detail)

    runner.check = spy  # type: ignore[assignment]
    try:
        _run_surface(runner, snapshot)
    finally:
        runner.check = original  # type: ignore[assignment]
    return names


# ==== the surface of scenario 0 ================================================


def test_d34_the_surface_passes_on_the_operation_set(runner: Any) -> None:
    """D-34: a `/health` of the one mode (the operations) is green."""
    passed, failed = _run_surface(runner, _fake_health(runner))
    assert failed == 0, runner.FAILURES
    expected = (len(runner.HEALTH_QUEUES) + len(runner.OPERATION_QUEUES)
                + len(runner.OPERATION_SLOTS))
    assert passed == expected, f"passed={passed}, expected={expected}"


def test_d34_the_surface_is_an_honest_red_without_the_operations(runner: Any) -> None:
    """D-34: the check is not vacuous — absent operations are a red."""
    snapshot = _fake_health(runner, operations=["summarize"])
    passed, failed = _run_surface(runner, snapshot)
    assert failed > 0, "the missing operations did not read as a red"
    assert any("the operation" in name for name in runner.FAILURES), (
        runner.FAILURES
    )
    assert passed > 0, "the whole surface went red — the queues are still checked"


def test_d34_the_legacy_groups_are_not_expected_any_more(runner: Any) -> None:
    """D-34: scenario 0 expects the OPERATIONS, not the legacy groups.

    The groups `embedding`/`summary` are not in `/health.slots` of the contour
    since 3.10.0; `judge`/`decision` are operations and are checked once, in
    the operation block.
    """
    source = inspect.getsource(runner.scenario_0_context)
    assert "for slot in SLOTS:" not in source, (
        "scenario 0 still walks the legacy slot groups"
    )

    names = _check_names(runner, _fake_health(runner))
    assert not [name for name in names
                if name.startswith("/health.slots reports embedding")]
    assert not [name for name in names
                if name.startswith("/health.slots reports summary")]
    assert names.count("/health.slots reports the operation judge "
                       "(ok/last_outcome/paused_until/attention/diagnostics)") == 1
    assert names.count("/health.slots reports the operation decision "
                       "(ok/last_outcome/paused_until/attention/diagnostics)") == 1
