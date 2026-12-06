"""The frozen baseline of merge/split (release 3.10.0, P-10, LSBN-F-39).

The release moves merge and split onto the common repair loop (P-18, wave 3).
The promise of the transition period (spec 6.11) is measured against the
baseline of the untouched code: the number of model calls, the validity
outcome and the coverage of the pair 2000 + 2000.

The reference is frozen in `tests/fixtures/e2/merge_split_baseline.json`. The
measurement is re-run here and compared with it — a change of the numbers
means a change of the behaviour of merge/split, and the change must be a
deliberate one (the fixture is updated in the same commit).
"""

from __future__ import annotations

import json
from pathlib import Path

from e2_baseline import baseline_document, scenario_settings

FIXTURE = Path(__file__).parent / "fixtures" / "e2" / "merge_split_baseline.json"


def test_merge_split_baseline_matches_the_frozen_reference(monkeypatch) -> None:
    """The measurement of the pair 2000 + 2000 is the frozen one."""
    settings = scenario_settings(monkeypatch)
    measured = baseline_document(settings)
    reference = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert measured["pair_chars"] == reference["pair_chars"]
    assert measured["note_limit"] == reference["note_limit"]
    assert measured["scenarios"] == reference["scenarios"]


def test_the_baseline_scenarios_cover_both_outcomes(monkeypatch) -> None:
    """The baseline holds both outcomes: the complete answer and the refused one."""
    settings = scenario_settings(monkeypatch)
    measured = baseline_document(settings)
    scenarios = {item["scenario"]: item for item in measured["scenarios"]}
    assert set(scenarios) == {
        "merge_valid",
        "merge_incomplete",
        "split_valid",
        "split_incomplete",
    }
    assert scenarios["merge_valid"]["outcome"] == "ok"
    assert scenarios["merge_valid"]["model_calls"]["merge"] == 1
    assert scenarios["merge_incomplete"]["outcome"] == "incomplete"
    assert scenarios["merge_incomplete"]["model_calls"]["merge"] == 2
    assert scenarios["merge_valid"]["coverage"] == 1.0
    assert scenarios["split_valid"]["coverage"] == 1.0
    assert scenarios["merge_incomplete"]["coverage"] < 1.0
    assert scenarios["split_incomplete"]["coverage"] < 0.3
