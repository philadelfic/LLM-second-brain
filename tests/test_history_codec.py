"""History delta codecs (№41, task no41-01): format §5.2, reconstruction.

A delta is one JSON object "field → representation of the new value": a short
field is encoded with the whole value, a long one (≥ `HISTORY_DELTA_INLINE_MAX`) —
with line-wise replacement `{"__lines__": [[i, j, [lines]], …]}` over non-`equal` opcodes
of `difflib.SequenceMatcher`; `null` — the field is removed. Reconstruction is one algorithm
`apply_delta` returning the value byte-for-byte (FR-2.2/FR-2.3).
"""

from __future__ import annotations

import json

from app.config import get_settings
from app.services.history import apply_delta, encode_delta

LONG_TEXT_LINES = 400  # deliberately longer than the threshold: one line ≈ 10 chars


def _long_text() -> str:
    """Text longer than the delta-encoding threshold (one line ≈ 10 chars)."""
    return "\n".join(f"строка {index}" for index in range(LONG_TEXT_LINES))


def test_delta_roundtrip_long_text() -> None:
    """Edit one word in a long text: a delta without the full text, byte-for-byte."""
    inline_max = get_settings().history_delta_inline_max
    previous = {"text": _long_text()}
    current = {"text": previous["text"].replace("строка 7", "строка семь", 1)}
    assert len(current["text"]) >= inline_max

    delta, changed = encode_delta(previous, current, inline_max=inline_max)

    assert changed == ["text"]
    assert "__lines__" in delta["text"]
    # The delta does not store the full text: neither in the record itself nor in JSON as a whole.
    assert current["text"] not in json.dumps(delta, ensure_ascii=False)
    assert len(json.dumps(delta, ensure_ascii=False)) < len(current["text"])
    # Reconstruction is byte-for-byte.
    assert apply_delta(dict(previous), delta) == current


def test_delta_short_field_verbatim() -> None:
    """A short field is encoded with the whole value (no line-wise form)."""
    delta, changed = encode_delta(
        {"title": "Старое название", "namespace": "default"},
        {"title": "Новое название", "namespace": "default"},
        inline_max=2048,
    )

    assert changed == ["title"]
    assert delta == {"title": "Новое название"}


def test_delta_repeat_same_field() -> None:
    """One field is edited twice: baseline + two deltas reconstruct both versions."""
    baseline = {"text": "первая\nвторая\nтретья"}
    second = {"text": "первая\nВТОРАЯ\nтретья"}
    third = {"text": "первая\nВТОРАЯ\nТРЕТЬЯ"}

    delta_2, _ = encode_delta(baseline, second, inline_max=1)
    delta_3, _ = encode_delta(second, third, inline_max=1)

    # `apply_delta` mutates the dict in place (algorithm §5.2) — copies for comparison.
    restored_2 = apply_delta(dict(baseline), delta_2)
    restored_3 = apply_delta(dict(restored_2), delta_3)
    assert restored_2 == second
    assert restored_3 == third


def test_delta_field_removed_is_null() -> None:
    """Removal of a field is encoded as `null`, reconstruction gives `None`."""
    delta, changed = encode_delta(
        {"example": "был текст", "name": "имя"},
        {"example": None, "name": "имя"},
        inline_max=2048,
    )

    assert changed == ["example"]
    assert delta == {"example": None}
    assert apply_delta({"example": "был текст"}, delta) == {"example": None}


def test_changed_fields_list() -> None:
    """`changed` is a list of changed fields, the order is stable (field order)."""
    previous = {"name": "a", "description": "b", "steps": "c"}
    current = {"name": "a", "description": "B", "steps": "C"}

    delta, changed = encode_delta(previous, current, inline_max=2048)

    assert changed == ["description", "steps"]
    assert list(delta) == ["description", "steps"]
