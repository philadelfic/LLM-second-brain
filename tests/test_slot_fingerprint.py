"""The slot configuration fingerprint (lsbdef0008-02/-03, release 3.2.0; arch §5, §8, §13.8).

A pure function: the composition of the configuration the answer quality of a
slot depends on — provider, model, model type, "think / do not think" (THINK),
the output budget, the declared context, the client timeout and the safety
cap, plus the decision slot parameters. A change of any term is a "reason
gone": the worker start compares the fingerprint with the one stored in `meta`
and releases `attention_at` (the block 2 mechanism; here — the composition
only). THINK and the timeout are in because a change of "think / do not
think" and a change of the timeout change the call outcome (`timeout` instead
of an answer), i.e. that is also a reason, not a formatting detail: the live
case of 30.09-01.10.2026 — the slots were held at `JUDGE_THINK=false` + a
small budget, and a reasoning edit did not unfreeze the pairs. The secrets
(`*_API_KEY`) are not in the fingerprint: it lives in `meta` and gets into
the journal events.

Release 3.10.0 (LSBN-S-21): there is no slot mode — there is only one
(`operation`), and in it the group layer is out of the chain: only what
ACTS is in the fingerprint. Hence the composition is `FINGERPRINT_FIELDS`
(without the group `summary_*`), and an inert group value does NOT change
the fingerprint. The composition is exactly one — there is no composition
picking function in the code.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings, get_settings
from app.services.slot_budget import (
    FINGERPRINT_DEFAULTS,
    FINGERPRINT_FIELDS,
    slot_config_fingerprint,
)

# The set and the order of the fingerprint terms are part of the contract
# (lsbdef0008-03): THINK right after the model type, the timeout right after
# the declared context.
EXPECTED_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "slot_max_output_tokens",
    "slot_prompt_reserve_tokens",
    # LSBN-T-33: the reasoning budget (the global slot level).
    "slot_reasoning_num_predict",
    "judge_model",
    "judge_provider",
    "judge_model_type",
    "judge_think",
    "judge_num_predict",
    "judge_context_tokens",
    "judge_timeout_sec",
    "judge_reasoning_num_predict",
    # LSBN-F-34: the flat operation fields (7 per generative operation, 3 for
    # embed) — an operation env edit is also a "reason gone".
    "summarize_model",
    "summarize_provider",
    "summarize_model_type",
    "summarize_think",
    "summarize_num_predict",
    "summarize_context_tokens",
    "summarize_timeout_sec",
    "summarize_reasoning_num_predict",
    "title_model",
    "title_provider",
    "title_model_type",
    "title_think",
    "title_num_predict",
    "title_context_tokens",
    "title_timeout_sec",
    "title_reasoning_num_predict",
    "merge_model",
    "merge_provider",
    "merge_model_type",
    "merge_think",
    "merge_num_predict",
    "merge_context_tokens",
    "merge_timeout_sec",
    "merge_reasoning_num_predict",
    "split_model",
    "split_provider",
    "split_model_type",
    "split_think",
    "split_num_predict",
    "split_context_tokens",
    "split_timeout_sec",
    "split_reasoning_num_predict",
    "classify_model",
    "classify_provider",
    "classify_model_type",
    "classify_think",
    "classify_num_predict",
    "classify_context_tokens",
    "classify_timeout_sec",
    "classify_reasoning_num_predict",
    "describe_model",
    "describe_provider",
    "describe_model_type",
    "describe_think",
    "describe_num_predict",
    "describe_context_tokens",
    "describe_timeout_sec",
    "describe_reasoning_num_predict",
    "structure_judge_model",
    "structure_judge_provider",
    "structure_judge_model_type",
    "structure_judge_think",
    "structure_judge_num_predict",
    "structure_judge_context_tokens",
    "structure_judge_timeout_sec",
    "structure_judge_reasoning_num_predict",
    "embed_model",
    "embed_provider",
    "embed_timeout_sec",
    "decision_enabled",
    "decision_model",
    "decision_threshold",
    "decision_uncertainty_zone",
    # Release 3.10.0 (LSBN-E-2, P-22): the budget knobs of the eight generative
    # operations — the repair rounds and the budget mode.
    "summarize_max_rounds",
    "summarize_budget_mode",
    "title_max_rounds",
    "title_budget_mode",
    "merge_max_rounds",
    "merge_budget_mode",
    "split_max_rounds",
    "split_budget_mode",
    "classify_max_rounds",
    "classify_budget_mode",
    "describe_max_rounds",
    "describe_budget_mode",
    "judge_max_rounds",
    "judge_budget_mode",
    "structure_judge_max_rounds",
    "structure_judge_budget_mode",
)


def _settings(tmp_path, monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return get_settings()


def _carrier(settings: Settings, **overrides: object) -> SimpleNamespace:
    """A carrier of the fingerprint fields (the decision parameters — before the F-12 block).

    The `DECISION_*` fields arrive as their own block (LSBN-F-12), so the
    fingerprint reads them via `getattr` with the arch §8 defaults, and the
    test feeds the same values by a carrier — changing the decision parameters
    without the slot itself.
    """
    values = {
        name: getattr(settings, name, FINGERPRINT_DEFAULTS.get(name, ""))
        for name in FINGERPRINT_FIELDS
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _parts(fingerprint: str) -> dict[str, str]:
    """The fingerprint → the terms by the field names (the order is set by the fingerprint composition)."""
    return dict(zip(FINGERPRINT_FIELDS, fingerprint.split("|"), strict=True))


def test_fingerprint_stable(tmp_path, monkeypatch) -> None:
    """The same settings → the same string (determinism)."""
    settings = _settings(tmp_path, monkeypatch)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(settings)
    same = _settings(tmp_path, monkeypatch)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(same)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(
        _carrier(settings)
    )


def test_fingerprint_composition(tmp_path, monkeypatch) -> None:
    """The composition and the order of the fingerprint terms (lsbdef0008-03; arch §5/§13.8).

    Release 3.10.0 (LSBN-S-21): the composition is ONE — the acting operation
    fields (the group `summary_*` are out of the chain and out of the
    fingerprint). The field order is part of the contract and does NOT change.
    """
    assert FINGERPRINT_FIELDS == EXPECTED_FINGERPRINT_FIELDS
    settings = _settings(tmp_path, monkeypatch)
    assert list(_parts(slot_config_fingerprint(settings))) == list(
        FINGERPRINT_FIELDS
    )
    # LSBN-S-21 (3.10.0): the group fields left the composition together with
    # the slot layer — the composition is one, and it matches the full list.
    assert not [name for name in FINGERPRINT_FIELDS if name.startswith("summary_")]


def test_fingerprint_changes_with_budget_and_context(tmp_path, monkeypatch) -> None:
    """The output budget, the context, the reserve and the safety cap are in the fingerprint."""
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    budget = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_NUM_PREDICT="1024")
    )
    context = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_CONTEXT_TOKENS="8192")
    )
    cap = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SLOT_MAX_OUTPUT_TOKENS="4096")
    )
    reserve = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SLOT_PROMPT_RESERVE_TOKENS="1024")
    )
    # LSBN-T-33: the reasoning budget (the global and the operation one) is a
    # term too: without it an edit would not release the "needs attention"
    # jobs.
    reasoning = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SLOT_REASONING_NUM_PREDICT="4096")
    )
    op_reasoning = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, MERGE_REASONING_NUM_PREDICT="4096")
    )
    assert len({base, budget, context, cap, reserve, reasoning, op_reasoning}) == 7
    assert _parts(reasoning)["slot_reasoning_num_predict"] == "4096"
    assert _parts(op_reasoning)["merge_reasoning_num_predict"] == "4096"


def test_fingerprint_changes_with_model_type(tmp_path, monkeypatch) -> None:
    """The model type of every generative slot changes the fingerprint."""
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    summary = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_MODEL_TYPE="reasoning")
    )
    judge = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, JUDGE_MODEL_TYPE="reasoning")
    )
    assert len({base, summary, judge}) == 3


def test_fingerprint_changes_with_think(tmp_path, monkeypatch) -> None:
    """A change of "think / do not think" changes the fingerprint (the defect of 12.10.2026, FR-2.3).

    Without THINK in the fingerprint a reasoning edit did not release the
    attention: the pairs frozen during the temporary `JUDGE_THINK=false` +
    small budget workaround stayed "needs attention" without manual actions.
    """
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    summary_off = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_THINK="false")
    )
    judge_on = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, JUDGE_THINK="true", JUDGE_NUM_PREDICT="4096")
    )
    assert len({base, summary_off, judge_on}) == 3
    # bool is rendered as True/False (not 1/0) — a human reads the fingerprint in the journal
    assert _parts(base)["summarize_think"] == "None"
    assert _parts(summary_off)["summarize_think"] == "False"
    assert _parts(judge_on)["judge_think"] == "True"


def test_fingerprint_changes_with_timeout(tmp_path, monkeypatch) -> None:
    """A change of the client timeout changes the fingerprint (the defect of 12.10.2026).

    The timeout is part of the "reason": a call that fell into `timeout`
    instead of an answer is cured not by editing the pair but by a change of
    the slot configuration (arch §13.4).
    """
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    summary = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_TIMEOUT_SEC="120")
    )
    judge = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, JUDGE_TIMEOUT_SEC="60")
    )
    assert len({base, summary, judge}) == 3
    assert _parts(summary)["summarize_timeout_sec"] == "120"
    assert _parts(judge)["judge_timeout_sec"] == "60"


def test_fingerprint_changes_with_operation_env(tmp_path, monkeypatch) -> None:
    """The flat operation env changes the fingerprint (LSBN-F-34, the brief decision no. 7).

    A MERGE_MODEL/TITLE_TIMEOUT_SEC edit is also a "reason gone": without the
    operation terms a change of one process's configuration would not release
    the "needs attention" jobs (lsbdef0008-02).
    """
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    merged = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, MERGE_MODEL="merge-x")
    )
    timeout = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, TITLE_TIMEOUT_SEC="120")
    )
    assert merged != base
    assert timeout != base
    assert _parts(merged)["merge_model"] == "merge-x"
    assert _parts(timeout)["title_timeout_sec"] == "120"


def test_fingerprint_has_no_operation_secrets() -> None:
    """The operation keys and addresses are absent from the fingerprint (LSBN-F-34)."""
    assert not [name for name in FINGERPRINT_FIELDS if name.endswith("api_key")]
    assert not [name for name in FINGERPRINT_FIELDS if name.endswith("base_url")]


def test_fingerprint_changes_with_decision_params(tmp_path, monkeypatch) -> None:
    """Enabling the decision and its thresholds change the fingerprint.

    "An enabled decision returns the hopeless jobs to work by itself"
    (lsbdef-0008 FR-2.3) is achievable only if its parameters are part of the
    fingerprint.
    """
    settings = _settings(tmp_path, monkeypatch)
    base = slot_config_fingerprint(_carrier(settings))
    threshold = slot_config_fingerprint(_carrier(settings, decision_threshold=0.9))
    enabled = slot_config_fingerprint(_carrier(settings, decision_enabled=True))
    model = slot_config_fingerprint(_carrier(settings, decision_model="systemone"))
    zone = slot_config_fingerprint(
        _carrier(settings, decision_uncertainty_zone=0.15)
    )
    assert len({base, threshold, enabled, model, zone}) == 5
    assert (
        FINGERPRINT_DEFAULTS["decision_enabled"],
        FINGERPRINT_DEFAULTS["decision_threshold"],
        FINGERPRINT_DEFAULTS["decision_uncertainty_zone"],
    ) == (False, 0.5, 0.05)


def test_fingerprint_has_no_secrets(tmp_path, monkeypatch) -> None:
    """The access keys are not in the fingerprint (it is written to `meta` and to the journal)."""
    settings = _settings(
        tmp_path,
        monkeypatch,
        SUMMARY_API_KEY="sk-secret-summary",
        JUDGE_API_KEY="sk-secret-judge",
        SUMMARIZE_THINK="false",
        JUDGE_TIMEOUT_SEC="120",
    )
    fingerprint = slot_config_fingerprint(settings)
    assert "sk-secret" not in fingerprint
    assert not [name for name in FINGERPRINT_FIELDS if name.endswith("api_key")]


# --- the composition of the one mode (LSBN-S-19, fix cycle 1; LSBN-S-21) ------


def test_the_fingerprint_composition_holds_only_what_acts(
    tmp_path, monkeypatch
) -> None:
    """The fingerprint holds only what really acts.

    A change of the INERT `SUMMARY_MODEL` (the slot layer is out of the chain)
    must not release the jobs' attention — only a change of what acts counts
    as a "reason gone".
    """
    operation = _settings(tmp_path, monkeypatch)
    # The composition is one (the mode is one — 3.10.0): no composition picking function.
    assert not [name for name in FINGERPRINT_FIELDS if name.startswith("summary_")]
    # The inert group fields are out of the composition; the acting ones are in.
    assert "summary_model" not in FINGERPRINT_FIELDS
    assert "judge_model" in FINGERPRINT_FIELDS  # JUDGE_* is an operation
    assert "summarize_model" in FINGERPRINT_FIELDS
    assert "slot_max_output_tokens" in FINGERPRINT_FIELDS
    # A change of an inert fingerprint value does NOT change it.
    inert = _settings(tmp_path, monkeypatch, SUMMARY_MODEL="other-model")
    assert slot_config_fingerprint(inert) == slot_config_fingerprint(operation)
    # A change of an acting (operation) value — changes it.
    active = _settings(tmp_path, monkeypatch, MERGE_MODEL="merge-x")
    assert slot_config_fingerprint(active) != slot_config_fingerprint(operation)
    judge = _settings(tmp_path, monkeypatch, JUDGE_MODEL="judge-x")
    assert slot_config_fingerprint(judge) != slot_config_fingerprint(operation)


def test_the_composition_is_one_and_the_mode_is_gone() -> None:
    """The composition is exactly one — the code has neither a composition picker nor a mode.

    LSBN-S-21 (3.10.0): there is no slot mode, so the fingerprint composition
    is one. The guard: no composition picking function (`fingerprint_fields`),
    no second composition (`OPERATION_FINGERPRINT_FIELDS`), no group fields
    in it.
    """
    import app.services.slot_budget as budget

    assert not hasattr(budget, "fingerprint_fields")
    assert not hasattr(budget, "OPERATION_FINGERPRINT_FIELDS")
    assert not hasattr(budget, "LEGACY_ONLY_FINGERPRINT_FIELDS")
    # `slot_model()`/`operation_mode()` — the mode constants in `operations.py`
    # (P1): the mode is one, no values are picked.
    from app.services.operations import operation_mode, slot_model
    from app.config import Settings

    assert slot_model(Settings()) == "operation"
    assert operation_mode(Settings()) is True
