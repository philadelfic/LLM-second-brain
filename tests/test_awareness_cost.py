"""The guard test of the "cost of awareness" (LSBN-S-2, release 3.4.0).

The metric: **(the fixed block + the output per step) × the number of steps** (the 3.4.0 brief:
the read cache is zero — the OWUI fix 15.10.2026, the fixed block is paid for on
every step). It is computed by `scripts/measure_awareness_cost.py` over the A/B/C places
of the LSBN-F-11 measurement; one encoder per project — `injection_budget`.

Guard 1 (the composition and the formula, no I/O): the three parts are present and consistent —
the fixed block = A + B + embedded; the average of a step = the sum of the call samples;
the total = (the fixed part + the average) × the steps.

Guard 2 (a regression): the "before" total on the reference environment (a temporary empty DB,
the built-in acceptance samples) does not grow beyond the 2 % tolerance. The ceiling
was rebased at the 3.4.0 final (26.10.2026, DEF-1): a reduction of the output
(F-13/F-16) must LOWER it — an improvement passes freely; a deliberate
increase (a new rule in the instructions) — by editing the constant with a record
of the reason in the release progress journal, not silently.
"""

from __future__ import annotations

from scripts.measure_awareness_cost import compute_awareness_cost, totals

#: The ceiling (the reference environment, steps=10). HISTORY: "before" 79100T (25.10.2026,
#: the release start; the fix 7383T + 527T) → the 3.4.0 final 82530T (26.10.2026:
#: +the fixed block from the schemas/instructions F-13/F-16/F-34, the output on the paired positions
#: fell — see development-docs releases/3.4.0/reports/awareness-after) →
#: 26.10 (late), the 3.4.0 cluster (S-1 the description+note_chars_limit in /health;
#: M2 the notes parameter, split, the migration queue): 82530→84260 — the second
#: revision, the release composition changed → the next revision is not before 3.5.0.
#: 31.10.2026 (3.5.0, LSBN-F-26): 84260→88500 — the third rebasing,
#: the reason — the logs_export handle (the description+schema in place B, the measurement 88080T);
#: the decision "we take the feature into the wave, the place — 3.5.0" — the author 18.10.2026. Any further
#: growth of the fixed block — only through BL-6 ("squeeze the fixed block").
#: The tolerance +2 % — the serialization noise.
GUARD_TOTAL_STEPS_10 = 88500
GUARD_TOLERANCE = 1.02


def _fake_measurement() -> dict:
    """A minimal measurement of the A/B/C places to check the formula (no MCP/DB)."""
    return {
        "phase": "before",
        "place_a": {"total": {"tokens": 1000}},
        "place_b": {"total_block": {"tokens": 2000}},
        "place_c": {
            "samples": [
                {"name": "search", "tool": "memory_search", "tokens": 300,
                 "bytes": 900},
                {"name": "list", "tool": "memory_list", "tokens": 500,
                 "bytes": 1500},
                {"name": "l0", "tool": "embedded", "tokens": 400, "bytes": 1200},
            ]
        },
    }


def test_formula_three_parts() -> None:
    """The composition: the fixed block = A + B + embedded; the average and the total agree."""
    cost = compute_awareness_cost(_fake_measurement())
    fixed = cost["fixed_block"]
    assert fixed["instructions_tokens"] == 1000
    assert fixed["tool_surface_tokens"] == 2000
    assert fixed["embedded_tokens"] == 400
    assert fixed["total_tokens"] == 3400
    # The output per step — only the call samples (embedded is not included in it).
    assert [row["tool"] for row in cost["per_call"]] == [
        "memory_search", "memory_list"
    ]
    assert cost["per_step_mean_tokens"] == 400  # (300 + 500) // 2
    row = totals(cost, 10)
    assert row["total_tokens"] == (3400 + 400) * 10
    assert row["steps"] == 10


def test_guard_regression_ceiling() -> None:
    """A regression: the "before" total (steps=10, the reference) is not above the ceiling with a 2 % tolerance."""
    from scripts.measure_injected_text import collect_measurement

    cost = compute_awareness_cost(collect_measurement(phase="before"))
    row = totals(cost, 10)
    assert row["total_tokens"] <= int(GUARD_TOTAL_STEPS_10 * GUARD_TOLERANCE), (
        f"цена осведомлённости выросла: {row['total_tokens']}T против "
        f"потолка {GUARD_TOTAL_STEPS_10}T (перебазирован 26.10.2026, "
        "DEF-1) — рост "
        "фиксированного блока или выдачи сверх допуска; если повышение "
        "осознанное, подними GUARD_TOTAL_STEPS_10 с записью причины в "
        "progress-3.4.0.md"
    )
