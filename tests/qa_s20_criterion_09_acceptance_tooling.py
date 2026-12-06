"""Acceptance of the criterion 9 (the acceptance tooling) — the regressions of
the fix waves D-30, D-31 and D-24.

The criterion of the step S-20:

  * criterion 9 — the acceptance scenarios pass; a red is reported with its
    cause (the product vs the tooling).

In the first acceptance (26.11.2026) the criterion was RED because of the
TOOLING, not the product:

  * D-30 — the registry of the probe notes of the outage branches was named by
    the slot GROUP (`note_outage_embedding`, `note_outage_summary`) while the
    branch looked the notes up by the OPERATION (`note_outage_summarize`): the
    runner died with `KeyError: 'note_outage_summarize'` and the scenarios 2..9
    never ran at all;
  * D-31 — the gate of the contour addressed the proxy of the structural judge
    as `lsb-test-model-proxy-structure_judge` (an underscore) while the contour
    calls it `lsb-test-model-proxy-structure-judge` (a dash): the outage branch
    of the structural judge died on `container ... is unknown to docker`;
  * D-24 — the expected version of the contour was compared with the RELEASE
    LABEL, so a contour of another version read as a false red; the expectation
    is now read from the version label of the IMAGE (dynamically).

These checks are OFFLINE: the runner is imported as a module (its `main` is
guarded) and the gate is executed in the `--dry-run` mode (no container is
touched).

Run:  pytest tests/qa_s20_criterion_09_acceptance_tooling.py -q
"""

from __future__ import annotations

import importlib.util
import inspect
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "e2e_release32.py"
GATE = ROOT / "scripts" / "slot_gate.sh"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required for the gate")


def _load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("e2e_release32_qa_s20", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner() -> Any:
    return _load_runner()


def _gate_dry_run(*args: str) -> str:
    out = subprocess.run([str(GATE), *args, "--dry-run"], capture_output=True,
                         text=True, timeout=60, check=False, cwd=str(ROOT))
    assert out.returncode == 0, f"the gate refused the dry run: {out.stderr}"
    return out.stdout


# ==== D-30: the probe notes of the outage branches are named by the operation ==
def test_d30_the_probe_notes_are_registered_by_the_operation(runner: Any) -> None:
    """D-30: the registry holds the keys of the OPERATIONS."""
    runner.CFG["prefix"] = "qa-s20"
    runner.configure_probe_data("qa", 1)
    for key in ("note_outage_summarize", "note_outage_embed", "note_outage_judge"):
        assert key in runner.RUN, f"the key {key} is not registered: {sorted(runner.RUN)}"


def test_d30_the_group_names_are_gone(runner: Any) -> None:
    """D-30: the keys of the slot GROUPS are not registered any more."""
    runner.CFG["prefix"] = "qa-s20"
    runner.configure_probe_data("qa", 1)
    for key in ("note_outage_embedding", "note_outage_summary"):
        assert key not in runner.RUN, f"the group key {key} is still registered"


def test_d30_the_lookup_of_the_outage_branch_does_not_raise_keyerror(runner: Any) -> None:
    """D-30: the reproduction of the crash of the first acceptance.

    The branch of the outage looked the note up by the name of the operation:
    `RUN[f"note_outage_{op}"]`. The registry and the lookup must agree — the
    runner died with `KeyError: 'note_outage_summarize'` on scenario 2.
    """
    runner.CFG["prefix"] = "qa-s20"
    runner.configure_probe_data("qa", 1)
    for operation in ("summarize", "embed", "judge"):
        key = f"note_outage_{operation}"
        assert key in runner.RUN, f"KeyError: {key!r} — the outage branch would die"


def test_d30_the_outage_branch_reads_the_registry_by_the_operation(runner: Any) -> None:
    """D-30: the source of the branch looks the note up by the operation."""
    source = inspect.getsource(runner._outage_for_slot)
    assert 'RUN[f"note_outage_{op}"]' in source, (
        "the outage branch does not look the probe note up by the operation"
    )
    assert 'RUN[f"note_outage_{slot}"]' not in source, (
        "the outage branch still looks the probe note up by the slot group"
    )


# ==== D-31: the gate addresses the proxy of the contour ========================
def test_d31_the_proxy_of_the_structural_judge_has_a_dash() -> None:
    """D-31: `structure_judge` -> `lsb-test-model-proxy-structure-judge`."""
    out = _gate_dry_run("off", "structure_judge")
    assert "lsb-test-model-proxy-structure-judge" in out, out
    assert "structure_judge" not in out, out


def test_d31_the_decision_channel_has_its_own_proxy() -> None:
    """D-31: the decision channel -> `lsb-test-model-proxy-dec`."""
    out = _gate_dry_run("off", "decision")
    assert "lsb-test-model-proxy-dec" in out, out


def test_d31_every_operation_of_the_registry_is_addressed() -> None:
    """D-31: every operation of the registry has its own proxy in the contour."""
    out = _gate_dry_run("off", "all")
    for operation in ("summarize", "title", "merge", "split", "classify",
                      "describe", "judge", "structure-judge", "embed"):
        assert f"lsb-test-model-proxy-{operation}" in out, f"{operation} is absent: {out}"


# ==== D-24: the expected version of the contour is read dynamically ===========
def test_d24_the_expected_version_comes_from_the_label_of_the_image(runner: Any) -> None:
    """D-24: without an explicit value the expectation is the label of the image."""
    version, source = runner.expected_contour_version(None, "3.9.0")
    assert version == "3.9.0"
    assert "image" in source, source


def test_d24_the_explicit_value_wins(runner: Any) -> None:
    """D-24: the explicit value (LSB_EXPECT_VERSION / --expect-version) wins."""
    version, source = runner.expected_contour_version("3.10.0", "3.9.0")
    assert version == "3.10.0"
    assert "explicit" in source, source


def test_d24_an_unknown_expectation_is_not_a_red(runner: Any) -> None:
    """D-24: an unknown expectation is SKIPPED with a WARN, never a red."""
    version, _ = runner.expected_contour_version(None, None)
    assert version is None
