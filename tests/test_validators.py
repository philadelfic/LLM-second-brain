"""Per-operation validator units (P-07/P-08/P-09/P-10b, LSBN-F-39, spec 6.2).

The fixtures follow the T-42 card shape: for every validator - a pass, a
measurable limit crossed, garbage, an empty answer.
"""

from __future__ import annotations

from app.services import validators as validators_module
from app.services.validators import ValidationContext, validate, validate_answer


def _summarize_ctx(**overrides) -> ValidationContext:
    fields = {
        "operation": "summarize",
        "contract": "text",
        "sources": (
            "Заметка о настройке сервера резервного копирования и хранении "
            "ежедневных снимков данных.",
        ),
        "max_summary_chars": 150,
    }
    fields.update(overrides)
    return ValidationContext(**fields)


def test_summarize_empty_answer():
    violations = validate("", _summarize_ctx())
    assert [v.kind for v in violations] == ["empty"]
    assert violations[0].detail


# --- P-07: summarize and title -------------------------------------------------


def test_summarize_too_long_first_violation_numbers():
    violations = validate("а" * 213, _summarize_ctx())
    assert violations[0].kind == "too_long"
    assert violations[0].need == 150
    assert violations[0].got == 213


def test_summarize_valid_passes_verbatim():
    answer = (
        "Снапшоты снимаются ежедневно, ротация держит семь копий, "
        "восстановление идёт из последней копии."
    )
    verdict = validate_answer(answer, _summarize_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer


def test_summarize_wrong_language():
    answer = "The scheduler keeps daily snapshots and rotates them weekly."
    violations = validate(answer, _summarize_ctx())
    assert violations[0].kind == "wrong_language"
    assert violations[0].need == 0.5
    assert violations[0].got <= 0.5


def test_summarize_language_skipped_for_a_short_note():
    ctx = _summarize_ctx(sources=("Коротко.",))
    assert validate("Totally different words here", ctx) == []


def test_summarize_mixed_answer_passes():
    answer = "Планировщик хранит снапшоты в S3 и держит ротацию семь суток."
    assert validate(answer, _summarize_ctx()) == []


def _title_ctx(**overrides) -> ValidationContext:
    fields = {"operation": "title", "contract": "text", "title_max_words": 5}
    fields.update(overrides)
    return ValidationContext(**fields)


def test_title_too_many_words():
    violations = validate("один два три четыре пять шесть", _title_ctx())
    assert violations[0].kind == "too_many_words"
    assert violations[0].need == 5
    assert violations[0].got == 6


def test_title_valid_passes():
    verdict = validate_answer("Планировщик бэкапов", _title_ctx())
    assert verdict.violations == ()
    assert verdict.value == "Планировщик бэкапов"


def test_title_markdown_is_format_violation():
    violations = validate("**Заголовок**", _title_ctx())
    assert violations[0].kind == "format"
    assert violations[0].got >= 2
    assert violations[0].detail == "markdown"


def test_title_quotes_are_format_violation():
    violations = validate("«Заголовок»", _title_ctx())
    assert violations[0].kind == "format"
    assert violations[0].got == 2
    assert violations[0].detail == "quotes"


def test_title_empty():
    assert [v.kind for v in validate("   ", _title_ctx())] == ["empty"]


# --- P-08: judge and structure_judge --------------------------------------------


def _marker_ctx(operation: str) -> ValidationContext:
    return ValidationContext(operation=operation, contract="marker")


def test_judge_framing_passes_positive_marker():
    verdict = validate_answer("**DUPLICATE**", _marker_ctx("judge"))
    assert verdict.violations == ()
    assert verdict.value is True


def test_judge_negative_marker_value_false():
    assert validate_answer("NOT DUPLICATE", _marker_ctx("judge")).value is False
    assert validate_answer("**NOT DUPLICATE**", _marker_ctx("judge")).value is False


def test_judge_double_marker_is_bad_marker():
    violations = validate("DUPLICATE DUPLICATE", _marker_ctx("judge"))
    assert violations[0].kind == "bad_marker"
    assert violations[0].need == 1
    assert violations[0].got == 2


def test_judge_explanation_is_format_violation():
    violations = validate("DUPLICATE because the details match", _marker_ctx("judge"))
    assert violations[0].kind == "format"
    assert violations[0].need == 0
    assert violations[0].got > 0


def test_judge_no_marker_is_bad_marker():
    violations = validate("I think these texts differ", _marker_ctx("judge"))
    assert violations[0].kind == "bad_marker"
    assert violations[0].got == 0


def test_judge_markers_come_from_the_constant(monkeypatch):
    monkeypatch.setattr(validators_module, "JUDGE_MARKERS", ("NOPE", "YEP"))
    assert validate_answer("YEP", _marker_ctx("judge")).value is True
    assert validate_answer("**NOPE**", _marker_ctx("judge")).value is False
    assert validate("MAYBE", _marker_ctx("judge"))[0].kind == "bad_marker"


def test_structure_judge_create_passes():
    verdict = validate_answer("CREATE", _marker_ctx("structure_judge"))
    assert verdict.violations == ()
    assert verdict.value == ("create", None)


def test_structure_judge_framing_and_case_pass():
    assert validate_answer("**reject**", _marker_ctx("structure_judge")).value == (
        "reject",
        None,
    )


def test_structure_judge_merge_with_path_passes():
    verdict = validate_answer("MERGE work/projects", _marker_ctx("structure_judge"))
    assert verdict.violations == ()
    assert verdict.value == ("merge", "work/projects")


def test_structure_judge_merge_without_path():
    violations = validate("MERGE", _marker_ctx("structure_judge"))
    assert violations[0].kind == "missing_path"
    assert violations[0].detail


def test_structure_judge_two_commands_is_format_violation():
    violations = validate("CREATE MERGE x", _marker_ctx("structure_judge"))
    assert violations[0].kind == "format"
    assert violations[0].need == 1
    assert violations[0].got == 2


def test_structure_judge_bad_marker():
    violations = validate("создать заметку", _marker_ctx("structure_judge"))
    assert violations[0].kind == "bad_marker"
    assert violations[0].detail


# --- P-09: classify and describe -------------------------------------------------

_CLASSIFY_PATHS = frozenset({"work/projects", "work/archive"})


def _classify_ctx(**overrides) -> ValidationContext:
    fields = {
        "operation": "classify",
        "contract": "label",
        "known_paths": _CLASSIFY_PATHS,
    }
    fields.update(overrides)
    return ValidationContext(**fields)


def test_classify_valid_json_passes():
    answer = '{"hint_path": "work/projects", "confidence": 0.8}'
    verdict = validate_answer(answer, _classify_ctx())
    assert verdict.violations == ()
    assert verdict.value == {"hint_path": "work/projects", "confidence": 0.8}


def test_classify_fences_pass():
    answer = '```json\n{"hint_path": null, "confidence": 0.1}\n```'
    verdict = validate_answer(answer, _classify_ctx())
    assert verdict.violations == ()
    assert verdict.value == {"hint_path": None, "confidence": 0.1}


def test_classify_missing_confidence_is_bad_schema():
    violations = validate('{"hint_path": "work/projects"}', _classify_ctx())
    assert violations[0].kind == "bad_schema"
    assert "confidence" in violations[0].detail


def test_classify_confidence_out_of_range():
    violations = validate(
        '{"hint_path": null, "confidence": 1.5}', _classify_ctx()
    )
    assert violations[0].kind == "bad_confidence"
    assert violations[0].got == 1.5


def test_classify_unknown_path_is_bad_path():
    violations = validate(
        '{"hint_path": "unknown/path", "confidence": 0.5}', _classify_ctx()
    )
    assert violations[0].kind == "bad_path"
    assert violations[0].detail == "unknown/path"


def test_classify_path_compared_after_normalization():
    answer = '{"hint_path": "  /Work/Projects/ ", "confidence": 0.5}'
    assert validate(answer, _classify_ctx()) == []


def test_classify_not_json():
    violations = validate("definitely not a json answer", _classify_ctx())
    assert violations[0].kind == "not_json"


def test_classify_empty():
    assert [v.kind for v in validate("**", _classify_ctx())] == ["empty"]


def _describe_ctx(**overrides) -> ValidationContext:
    fields = {"operation": "describe", "contract": "text"}
    fields.update(overrides)
    return ValidationContext(**fields)


def test_describe_three_sentences():
    answer = "Первое предложение. Второе предложение. Третье предложение."
    violations = validate(answer, _describe_ctx())
    assert violations[0].kind == "too_many_sentences"
    assert violations[0].need == 2
    assert violations[0].got == 3


def test_describe_list_is_format_violation():
    answer = "- первый пункт\n- второй пункт"
    violations = validate(answer, _describe_ctx())
    assert violations[0].kind == "format"
    assert violations[0].got == 2


def test_describe_valid_passes():
    answer = "Здесь живут заметки о бэкапах и ротации снимков."
    verdict = validate_answer(answer, _describe_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer


def test_describe_empty():
    assert [v.kind for v in validate("", _describe_ctx())] == ["empty"]
