"""The validator framework contract (P-06, LSBN-F-39 / E-2, spec 6.1/6.3):
the normalization, the empty answer, the deterministic claims."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services import validators as validators_module
from app.services.prompts import CLAIM_TEMPLATES, JUDGE_MARKERS
from app.services.validators import (
    ValidationContext,
    Violation,
    format_claim,
    normalize_answer,
    validate,
    validate_answer,
)


def _ctx(**overrides) -> ValidationContext:
    fields = {
        "operation": "summarize",
        "contract": "text",
        "sources": (
            "Заметка о настройке сервера и хранении данных в памяти.",
        ),
    }
    fields.update(overrides)
    return ValidationContext(**fields)


def test_claim_is_deterministic_and_carries_numbers():
    violation = Violation("too_long", need=150, got=213)
    ctx = _ctx(max_summary_chars=150)
    first = format_claim(violation, ctx)
    second = format_claim(violation, ctx)
    assert first == second
    assert "213" in first
    assert "150" in first


def test_claim_numbers_for_word_and_coverage_kinds():
    words = format_claim(Violation("too_many_words", need=5, got=7), _ctx())
    assert "7" in words
    assert "5" in words
    coverage = format_claim(Violation("low_coverage", need=1.0, got=0.86), _ctx()
    )
    assert "0.86" in coverage
    assert "1.00" in coverage


def test_empty_variants_give_empty_kind():
    for answer in ("", "   ", "**", "* * _ _ *"):
        violations = validate(answer, _ctx())
        assert len(violations) == 1
        assert violations[0].kind == "empty"
        assert violations[0].detail
        assert len(violations[0].detail) <= 160


def test_verdict_value_none_on_violation_and_set_on_pass():
    ctx = _ctx()
    verdict = validate_answer("Один короткий ответ.", ctx)
    assert verdict.violations == ()
    assert verdict.value == "Один короткий ответ."
    verdict = validate_answer("", ctx)
    assert verdict.violations[0].kind == "empty"
    assert verdict.value is None


def test_normalize_text_keeps_the_wrap():
    assert normalize_answer("**text**", "text") == "**text**"


def test_normalize_marker_strips_one_wrap():
    assert normalize_answer("**MARK**", "marker") == "MARK"
    assert normalize_answer("__MARK__", "marker") == "MARK"
    assert normalize_answer("`MARK`", "marker") == "MARK"


def test_normalize_label_strips_wrap_and_fences():
    answer = '**```json\n{"a": 1}\n```**'
    assert normalize_answer(answer, "label") == '{"a": 1}'


def test_normalize_label_strips_bare_fences():
    # Review I-3: the fence opens even without a ** wrap around it - the
    # single-backtick wrap must not eat the opening fence marker.
    assert normalize_answer('```json\n{"a": 1}\n```', "label") == '{"a": 1}'
    assert normalize_answer('```\n{"a": 1}\n```', "label") == '{"a": 1}'


def test_detail_truncated_to_160():
    violation = Violation("format", need=0, got=1, detail="x" * 300)
    assert len(violation.detail) == 160


def test_claim_templates_cover_all_kinds():
    expected = {
        "empty",
        "empty_with_thinking",
        "too_long",
        "too_many_words",
        "wrong_language",
        "no_parts",
        "part_too_long",
        "too_many_parts",
        "short_part",
        "low_coverage",
        "not_json",
        "bad_schema",
        "bad_confidence",
        "bad_path",
        "too_many_sentences",
        "bad_marker",
        "missing_path",
    }
    assert expected <= set(CLAIM_TEMPLATES)


def test_judge_markers_come_from_the_prompt_constant():
    ctx = ValidationContext(operation="judge", contract="marker")
    claim = format_claim(Violation("bad_marker", need=1, got=0, detail="none found"), ctx
    )
    assert JUDGE_MARKERS[0] in claim
    assert JUDGE_MARKERS[1] in claim


def test_no_judge_marker_literals_in_the_validator_source():
    source = Path(validators_module.__file__).read_text(encoding="utf-8")
    for marker in JUDGE_MARKERS:
        assert marker not in source


def test_unknown_operation_is_a_loud_error():
    with pytest.raises(ValueError):
        validate("anything", _ctx(operation="embed", contract="probability"))
