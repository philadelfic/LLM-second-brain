"""The recovery window and the expected version of the acceptance runner (LSBN-D-23, LSBN-D-24).

Two reds of the acceptance TOOLING read as defects of the product — the same
class as D-1/D-2 of the 3.9.0 acceptance:

  * LSBN-D-23 — the recovery after a broken slot was given the global guard
    `E2E_WAIT_SEC` (120 s), but the recovery on the test contour takes ~302 s
    (the backoff of the breaker: the slot is probed after 30 → 40 → 80 → 160 s).
    A guard shorter than the recovery reads as a false FAIL. The window is now
    derived from the pause of the slot: `min(1800, max(600, 12 * pause))`.
    The window is a GUARD ONLY — the criteria (the slot answers again, the queue
    is drained, `waiting` is empty) stay the same.

  * LSBN-D-24 — the version of the contour was compared with the RELEASE LABEL
    (the name of the release folder, `3.8.1`), so a contour of another version
    (3.9.0) read as a false FAIL. The expected version now comes from the
    explicit value (`LSB_EXPECT_VERSION` / `--expect-version`), otherwise from
    the version label of the image; if neither is known, the check is SKIPPED
    with a WARN — an unknown expectation must not read as a red.

The pure functions of the runner are checked here; the runner itself needs a
live contour and is NOT run in this file.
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
RUNNER_SH = ROOT / "scripts" / "acceptance_run.sh"


def _load_runner() -> Any:
    """Import the acceptance runner as a module (its `main` is guarded)."""
    spec = importlib.util.spec_from_file_location("e2e_release32_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner() -> Any:
    return _load_runner()


# ==== LSBN-D-23: the recovery window =========================================


@pytest.mark.parametrize(
    ("pause", "expected"),
    [
        (30, 600),     # the pause of the test contour
        (900, 1800),   # a long pause — the upper bound
        (0, 600),      # no pause at all — the lower bound
        (10, 600),     # a short pause — the lower bound holds
        (50, 600),
        (100, 1200),
        (150, 1800),   # exactly the upper bound
        (200, 1800),   # beyond it — the upper bound holds
    ],
)
def test_the_recovery_window_is_derived_from_the_slot_pause(
    runner: Any, pause: float, expected: float
) -> None:
    assert runner.recovery_timeout_sec(pause) == expected


def test_the_recovery_window_covers_the_observed_recovery(runner: Any) -> None:
    """The recovery was observed on the 302nd second — the window must cover it."""
    assert runner.recovery_timeout_sec(30) >= 302


def test_the_slot_pause_is_read_from_the_environment_of_the_runner(
    runner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LSB_SLOT_PAUSE_SEC", "45")
    assert runner.slot_pause_sec() == 45.0


def test_the_slot_pause_falls_back_to_the_default(runner: Any,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """No variable — the default of the contour (30 s)."""
    monkeypatch.delenv("LSB_SLOT_PAUSE_SEC", raising=False)
    assert runner.slot_pause_sec() == 30.0


def test_an_unreadable_slot_pause_falls_back_to_the_default(
    runner: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken value must not crash the run — the default holds."""
    monkeypatch.setenv("LSB_SLOT_PAUSE_SEC", "not-a-number")
    assert runner.slot_pause_sec() == 30.0


def test_the_post_fix_waits_of_scenario_3_use_the_recovery_window(runner: Any) -> None:
    """The waits after the fix are guarded by the recovery window, not by 120 s."""
    source = inspect.getsource(runner.scenario_3_auth_branch)
    assert "recovery_timeout_sec(slot_pause_sec())" in source
    # three post-fix waits: the slot answers again, the queue drains, `waiting` is empty
    assert source.count("timeout=recovery") == 3


def test_scenario_3_does_not_use_the_slot_resumed_marker_as_a_criterion(
    runner: Any
) -> None:
    """The fix hook recreates the container — the breaker (and the marker) is lost."""
    source = inspect.getsource(runner.scenario_3_auth_branch)
    assert 'log_slot_event("slot_resumed"' not in source


def test_the_runner_passes_the_pause_of_the_slot_from_the_container() -> None:
    """The runner hands the pause of the contour to the runner (LSBN-D-23)."""
    source = RUNNER_SH.read_text(encoding="utf-8")
    assert "docker exec lsb-test printenv SLOT_PAUSE_SEC" in source
    assert "-e LSB_SLOT_PAUSE_SEC=" in source


# ==== LSBN-D-24: the expected version of the contour =========================


def test_the_explicit_expected_version_wins_over_the_image_label(runner: Any) -> None:
    version, source = runner.expected_contour_version("3.9.0", "3.8.0")
    assert version == "3.9.0"
    assert "explicit" in source


def test_the_image_label_is_used_when_no_explicit_value_is_given(runner: Any) -> None:
    version, source = runner.expected_contour_version("", "3.9.0")
    assert version == "3.9.0"
    assert "image label" in source


def test_the_version_check_is_skipped_when_nothing_is_known(runner: Any) -> None:
    """No explicit value and no label — the check is SKIPPED (not red)."""
    version, source = runner.expected_contour_version(None, None)
    assert version is None
    assert source == "unknown"


def test_an_empty_label_is_not_an_expected_version(runner: Any) -> None:
    version, _source = runner.expected_contour_version("", "")
    assert version is None


def test_the_release_label_is_not_the_expected_version_of_the_contour() -> None:
    """The release label is the name of the release folder — not the version."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'default=os.environ.get("LSB_EXPECT_VERSION", "")' in source
    assert 'os.environ.get("LSB_EXPECT_VERSION", RELEASE)' not in source


def test_an_unknown_expected_version_warns_and_skips_the_check() -> None:
    """The runner says plainly that the check was skipped — it does not paint red."""
    source = SCRIPT.read_text(encoding="utf-8")
    assert "the expected version is unknown — the version check is skipped" in source


def test_the_labels_are_read_before_the_version_check(runner: Any) -> None:
    """The version label of the image must be known when the check runs."""
    source = inspect.getsource(runner.scenario_0_context)
    labels_at = source.index("labels = await image_labels()")
    check_at = source.index("expected_contour_version(")
    assert labels_at < check_at
