"""Per-operation validator units (P-07/P-08/P-09/P-10b, LSBN-F-39, spec 6.2).

The fixtures follow the T-42 card shape: for every validator - a pass, a
measurable limit crossed, garbage, an empty answer.
"""

from __future__ import annotations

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
