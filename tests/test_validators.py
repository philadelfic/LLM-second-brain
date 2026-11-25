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
