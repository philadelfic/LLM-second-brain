"""Per-operation validator units (P-07/P-08/P-09/P-10b, LSBN-F-39, spec 6.2).

The fixtures follow the T-42 card shape: for every validator - a pass, a
measurable limit crossed, garbage, an empty answer.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from app.services import validators as validators_module
from app.services.validators import ValidationContext, validate, validate_answer


def _summarize_ctx(**overrides) -> ValidationContext:
    fields = {
        "operation": "summarize",
        "contract": "text",
        "sources": (
            (
                "Заметка о настройке сервера резервного копирования и хранении "
                "ежедневных снимков данных."
            ),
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


def test_summarize_language_skipped_for_latin_dominant_note():
    # The pilot refinement of Q-4(a) (25.11): the language check applies ONLY
    # to a cyrillic-dominant note. A latin-dominant note (code, identifiers;
    # LATIN well over CYRILLIC letters) gets no wrong_language violation even
    # for a fully Russian summary.
    note = (
        "backup_server(snapshot_path, retention_days) { rotate(storage); } "
        "// ежедневные снимки данных сервера хранятся неделю"
    )
    counts = Counter(validators_module._script(ch) for ch in note if ch.isalpha())
    assert counts["LATIN"] > counts["CYRILLIC"]
    assert validators_module._language_share(note, "Выжимка на русском.") is None
    ctx = _summarize_ctx(sources=(note,))
    assert validate("Снапшоты вращаются, хранится семь копий.", ctx) == []


def test_summarize_language_skipped_when_scripts_tie():
    # No strictly dominant script in the note - the check is skipped (Q-4).
    note = "ж" * 15 + "x" * 15
    assert validators_module._language_share(note, "Ответ на русском.") is None
    assert validate("Ответ на русском языке.", _summarize_ctx(sources=(note,))) == []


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


def test_structure_judge_merge_path_markdown_cleaned():
    # Review I-2: the path token is cleaned of markdown markup the way the
    # former live parser (`promotion._parse`) did - the clean path goes into the
    # value, the verdict is not lost to a repair round.
    for answer in ("MERGE **work/projects**", "MERGE `work/projects`"):
        verdict = validate_answer(answer, _marker_ctx("structure_judge"))
        assert verdict.violations == (), answer
        assert verdict.value == ("merge", "work/projects"), answer


def test_structure_judge_merge_only_markup_is_missing_path():
    violations = validate("MERGE **", _marker_ctx("structure_judge"))
    assert violations[0].kind == "missing_path"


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
    verdict = validate_answer(answer, _classify_ctx())
    assert verdict.violations == ()
    assert verdict.value == {"hint_path": "work/projects", "confidence": 0.5}


def test_classify_value_carries_the_canonical_known_path():
    # Review I-4: the parsed value carries the canonical known path (the way
    # the live classifier._parse returns the registry path), not the raw
    # string - the service saves exactly the parsed value (I-8).
    verdict = validate_answer(
        '{"hint_path": "Work/Projects/", "confidence": 0.5}', _classify_ctx()
    )
    assert verdict.violations == ()
    assert verdict.value == {"hint_path": "work/projects", "confidence": 0.5}


def test_classify_nan_confidence_is_bad_confidence():
    # Review M-1: NaN is not a number within 0..1 - the live parser rejects
    # it (`0.0 <= conf <= 1.0` is False for NaN), so must the validator.
    violations = validate('{"hint_path": null, "confidence": NaN}', _classify_ctx())
    assert violations[0].kind == "bad_confidence"


def test_classify_fenced_array_is_not_json():
    # Review I-3/M-6: a fenced JSON array is not_json - the same verdict as
    # the unfenced one (the live parser rejects both).
    fenced = '```json\n[{"hint_path": "work/projects", "confidence": 0.5}]\n```'
    bare = '[{"hint_path": "work/projects", "confidence": 0.5}]'
    for answer in (fenced, bare):
        assert validate(answer, _classify_ctx())[0].kind == "not_json", answer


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


def test_describe_answer_without_sentences_is_violation():
    # Review I-1: an answer with no sentences ("...", "!!!", ". . .") is a
    # violation - the former `_trim` (promotion.py) raised on the same answers
    # ("a description without sentences").
    for answer in ("...", "!!!", ". . ."):
        violations = validate(answer, _describe_ctx())
        assert violations, answer
        assert violations[0].kind == "empty", answer
        assert 0 < len(violations[0].detail) <= 160, answer


def test_describe_valid_passes():
    answer = "Здесь живут заметки о бэкапах и ротации снимков."
    verdict = validate_answer(answer, _describe_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer


def test_describe_empty():
    assert [v.kind for v in validate("", _describe_ctx())] == ["empty"]


# --- P-10b: merge and split -------------------------------------------------------


_DELIM = "=== PART ==="


def _parts_ctx(operation: str, sources: tuple[str, ...], max_note_chars: int = 2000):
    return ValidationContext(
        operation=operation,
        contract="parts-by-delimiter",
        sources=sources,
        max_note_chars=max_note_chars,
    )


def test_merge_empty_answer_is_no_parts():
    violations = validate("", _parts_ctx("merge", ("текст один", "текст два")))
    assert [v.kind for v in violations] == ["no_parts"]
    assert violations[0].need == 1
    assert violations[0].got == 0


def test_merge_part_too_long_numbers():
    source_a = "заметка о версии 12345 и сборке 67890"
    source_b = "порт 8080 и путь /etc/app"
    part1 = "заметка о версии 12345 и сборке 67890, порт 8080 и путь /etc/app"
    part2 = "z" * 5312
    answer = part1 + "\n" + _DELIM + "\n" + part2
    ctx = _parts_ctx("merge", (source_a, source_b), max_note_chars=5000)
    violations = validate(answer, ctx)
    assert violations[0].kind == "part_too_long"
    assert violations[0].parts == (2,)
    assert violations[0].part == 2
    assert violations[0].need == 5000
    assert violations[0].got == 312
    claim = validators_module.format_claim(violations[0], ctx)
    assert "2" in claim
    assert "5312" in claim
    assert "5000" in claim


def test_coverage_floor_split_passes_merge_flags_low_coverage():
    source = "заметка о версии 12345 и сборке 67890 с портом 8080. " * 20
    part1 = "заметка о версии 12345 и сборке 67890. " * 12
    part2 = "сборке 67890 с портом. " * 12
    answer = part1.rstrip() + "\n" + _DELIM + "\n" + part2.rstrip()
    split_ctx = _parts_ctx("split", (source,))
    assert validate(answer, split_ctx) == []
    merge_ctx = _parts_ctx("merge", (source,))
    violations = validate(answer, merge_ctx)
    assert violations[0].kind == "low_coverage"
    assert violations[0].need == 1.0
    assert abs(violations[0].got - 6 / 7) < 1e-9
    claim = validators_module.format_claim(violations[0], merge_ctx)
    assert "0.86" in claim
    assert "1.00" in claim


def test_split_too_many_parts():
    source = ("слово " * 500).strip()
    part = "общий текст части без деталей " * 15
    answer = ("\n" + _DELIM + "\n").join([part] * 6)
    ctx = _parts_ctx("split", (source,), max_note_chars=1000)
    violations = validate(answer, ctx)
    assert violations[0].kind == "too_many_parts"
    assert violations[0].need == 5
    assert violations[0].got == 6


def test_split_short_part_numbers():
    source = (
        "заметка о настройке резервного копирования и хранении снимков " * 5
    ).strip()
    long_part = "полная часть заметки о настройке резервного копирования " * 6
    scrap = "мусор"
    answer = long_part.rstrip() + "\n" + _DELIM + "\n" + scrap
    ctx = _parts_ctx("split", (source,))
    violations = validate(answer, ctx)
    assert violations[0].kind == "short_part"
    assert violations[0].need == 100
    assert violations[0].got == 95
    assert violations[0].parts == (2,)


def test_part_limit_reported_before_coverage():
    source = ("заметка о версии 12345 с длинным описанием процессов " * 8).strip()
    part1 = "другое содержание вовсе без фактов " * 10
    part2 = "z" * 2500
    answer = part1.rstrip() + "\n" + _DELIM + "\n" + part2
    ctx = _parts_ctx("merge", (source,))
    violations = validate(answer, ctx)
    assert violations[0].kind == "part_too_long"


def test_parts_i8_no_violations_value_is_parsed_parts():
    src = "заметка о версии 12345 и сборке 67890 порт 8080 путь etc app"
    part1 = "заметка о версии 12345 и сборке 67890. " * 4
    part2 = "порт 8080 путь etc app. " * 5
    answer = part1.rstrip() + "\n" + _DELIM + "\n" + part2.rstrip()
    merge_verdict = validate_answer(answer, _parts_ctx("merge", (src,)))
    assert merge_verdict.violations == ()
    assert merge_verdict.value[0].startswith("заметка о версии")
    assert validate_answer(answer, _parts_ctx("split", (src,))).violations == ()


# --- P-11: the T-42 fixtures (tests/fixtures/e2) ---------------------------------


_FIXTURES_DIR = Path(__file__).parent / "fixtures" / "e2"


def _fixture(name: str) -> str:
    return (_FIXTURES_DIR / name).read_text(encoding="utf-8")


def test_fixture_summarize_valid_passes():
    answer = _fixture("summarize_valid.txt")
    verdict = validate_answer(answer, _summarize_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer.strip()


def test_fixture_summarize_long_carries_card_numbers():
    ctx = _summarize_ctx()
    violations = validate(_fixture("summarize_long.txt"), ctx)
    assert violations[0].kind == "too_long"
    assert violations[0].need == 150
    assert violations[0].got == 213
    claim = validators_module.format_claim(violations[0], ctx)
    assert claim == validators_module.format_claim(violations[0], ctx)
    for number in ("213", "150", "63"):
        assert number in claim


def test_fixture_summarize_english_is_wrong_language():
    violations = validate(_fixture("summarize_english.txt"), _summarize_ctx())
    assert violations[0].kind == "wrong_language"
    assert violations[0].need == 0.5
    assert isinstance(violations[0].got, float)
    assert violations[0].got <= 0.5


def test_fixture_summarize_empty():
    violations = validate(_fixture("summarize_empty.txt"), _summarize_ctx())
    assert [v.kind for v in violations] == ["empty"]
    assert 0 < len(violations[0].detail) <= 160


def test_fixture_title_junk_markdown_is_format():
    answer = _fixture("title_junk_markdown.txt")
    ctx = _title_ctx()
    violations = validate(answer, ctx)
    assert violations[0].kind == "format"
    assert violations[0].need == 0
    assert violations[0].got >= 2
    assert violations[0].detail == "markdown"
    claim = validators_module.format_claim(violations[0], ctx)
    assert claim == validators_module.format_claim(violations[0], ctx)
    assert "markdown" in claim


def _parts_of(answer: str) -> list[str]:
    return [segment.strip() for segment in answer.split(_DELIM) if segment.strip()]


def _valid_parts_sources() -> tuple[str, ...]:
    return tuple(_parts_of(_fixture("parts_valid.txt")))


def test_fixture_parts_valid_passes_for_merge_and_split():
    answer = _fixture("parts_valid.txt")
    sources = _valid_parts_sources()
    assert len(sources) == 2
    merge_verdict = validate_answer(answer, _parts_ctx("merge", sources))
    assert merge_verdict.violations == ()
    assert merge_verdict.value == list(sources)
    split_verdict = validate_answer(answer, _parts_ctx("split", sources))
    assert split_verdict.violations == ()
    assert split_verdict.value == list(sources)


def test_fixture_parts_broken_is_no_parts():
    answer = _fixture("parts_broken.txt")
    for operation in ("merge", "split"):
        ctx = _parts_ctx(operation, ("текст",))
        violations = validate(answer, ctx)
        assert [v.kind for v in violations] == ["no_parts"]
        assert violations[0].need == 1
        assert violations[0].got == 0
        assert 0 < len(violations[0].detail) <= 160
        claim = validators_module.format_claim(violations[0], ctx)
        assert claim == validators_module.format_claim(violations[0], ctx)
        assert _DELIM in claim


def test_fixture_parts_part_over_limit_numbers():
    answer = _fixture("parts_part_over_limit.txt")
    ctx = _parts_ctx("merge", ("исходник один", "исходник два"))
    violations = validate(answer, ctx)
    assert violations[0].kind == "part_too_long"
    assert violations[0].parts == (2,)
    assert violations[0].part == 2
    assert violations[0].need == 2000
    assert violations[0].got == 500
    assert violations[0].detail == "2=2500"
    claim = validators_module.format_claim(violations[0], ctx)
    for number in ("2", "2500", "2000"):
        assert number in claim


def test_fixture_classify_without_confidence_is_bad_schema():
    answer = _fixture("classify_no_confidence.json")
    ctx = _classify_ctx()
    violations = validate(answer, ctx)
    assert violations[0].kind == "bad_schema"
    assert violations[0].detail == "confidence"
    claim = validators_module.format_claim(violations[0], ctx)
    assert claim == validators_module.format_claim(violations[0], ctx)
    assert "confidence" in claim


def test_fixture_structure_judge_marker_not_in_set():
    answer = _fixture("structure_judge_bad_marker.txt")
    ctx = _marker_ctx("structure_judge")
    violations = validate(answer, ctx)
    assert violations[0].kind == "bad_marker"
    assert 0 < len(violations[0].detail) <= 160
    claim = validators_module.format_claim(violations[0], ctx)
    assert claim == validators_module.format_claim(violations[0], ctx)
    assert "Маркер не из набора" in claim


def test_marker_operations_empty_answers():
    for operation in ("judge", "structure_judge"):
        violations = validate("", _marker_ctx(operation))
        assert [v.kind for v in violations] == ["empty"]
        assert 0 < len(violations[0].detail) <= 160


def test_split_empty_answer_is_no_parts():
    violations = validate("", _parts_ctx("split", ("текст",)))
    assert [v.kind for v in violations] == ["no_parts"]
    assert violations[0].need == 1
    assert violations[0].got == 0


def test_parts_answer_of_only_delimiters_is_no_parts():
    # Review M-3 (P-11): an answer of the delimiters alone reaches the
    # SummaryError branch of _validate_parts - no non-empty part after the
    # split; the live parser (`summary`) fails the same answer the same way.
    answer = _DELIM + "\n" + _DELIM
    for operation in ("merge", "split"):
        violations = validate(answer, _parts_ctx(operation, ("текст",)))
        assert [v.kind for v in violations] == ["no_parts"], operation
        assert violations[0].detail == (
            "no non-empty part after the delimiter split"
        ), operation


def test_part_too_long_claim_keeps_true_numbers_for_many_parts():
    # Review M-2: the pairs detail is capped to the 160-char budget without
    # cutting a pair in half - the claim lists the first parts with their
    # true lengths and summarizes the rest, no false "0 chars" numbers.
    part = ("слово " * 36).rstrip()
    answer = ("\n" + _DELIM + "\n").join([part] * 30)
    ctx = _parts_ctx("merge", ("исходник один",), max_note_chars=100)
    violations = validate(answer, ctx)
    assert violations[0].kind == "part_too_long"
    assert violations[0].parts == tuple(range(1, 31))
    detail = violations[0].detail
    assert len(detail) <= 160
    pairs = validators_module._parse_pairs(detail)
    assert pairs and all(length == len(part) for _, length in pairs)
    extra = validators_module._extra_pairs(detail)
    assert len(pairs) + extra == 30
    claim = validators_module.format_claim(violations[0], ctx)
    assert "— 0 симв" not in claim
    for number, length in pairs:
        assert f"Часть {number} — {length} симв" in claim
    if extra:
        assert f"ещё в {extra} частях" in claim


def test_i8_parsed_value_matches_expected_for_every_operation():
    answer = _fixture("summarize_valid.txt")
    verdict = validate_answer(answer, _summarize_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer.strip()

    verdict = validate_answer("Планировщик бэкапов", _title_ctx())
    assert verdict.violations == ()
    assert verdict.value == "Планировщик бэкапов"

    assert validate_answer("NOT DUPLICATE", _marker_ctx("judge")).value is False
    assert validate_answer("DUPLICATE", _marker_ctx("judge")).value is True

    verdict = validate_answer("MERGE work/projects", _marker_ctx("structure_judge"))
    assert verdict.violations == ()
    assert verdict.value == ("merge", "work/projects")

    verdict = validate_answer(
        '{"hint_path": "work/projects", "confidence": 0.8}', _classify_ctx()
    )
    assert verdict.violations == ()
    assert verdict.value == {"hint_path": "work/projects", "confidence": 0.8}

    answer = "Здесь живут заметки о бэкапах."
    verdict = validate_answer(answer, _describe_ctx())
    assert verdict.violations == ()
    assert verdict.value == answer

    answer = _fixture("parts_valid.txt")
    sources = _valid_parts_sources()
    assert validate_answer(answer, _parts_ctx("merge", sources)).value == list(sources)
    assert validate_answer(answer, _parts_ctx("split", sources)).value == list(sources)


# --- the violation-kind matrix: numbers or a detail up to 160 (FR-39.3) ----------


_MEASURABLE_KINDS = frozenset(
    {
        "too_long",
        "too_many_words",
        "too_many_sentences",
        "too_many_parts",
        "part_too_long",
        "short_part",
        "low_coverage",
        "wrong_language",
        "bad_confidence",
    }
)


def _sweep_cases():
    low_facts_source = ("заметка о версии 12345 и порту 8080 " * 10).strip()
    low_facts_part1 = (
        "первая часть пересказа основного смысла заметки без чисел и без "
        "технических подробностей, только общий текст содержания."
    )
    low_facts_part2 = (
        "вторая часть пересказа продолжает общий смысл исходного текста, "
        "конкретные значения и адреса здесь не упоминаются вовсе."
    )
    low_facts_answer = low_facts_part1 + "\n" + _DELIM + "\n" + low_facts_part2
    merge_low_source = (
        "планировщик бэкапов хранит версии 12345 и 67890 в журнале архива"
    )
    merge_low_part = "совершенно иной пересказ без совпадений по смыслу " * 6
    too_many_source = ("слово " * 500).strip()
    too_many_part = "общий текст части без деталей " * 15
    short_source = (
        "заметка о настройке резервного копирования и хранении снимков " * 5
    ).strip()
    short_long_part = "полная часть заметки о настройке резервного копирования " * 6
    return [
        (
            "summarize-too_long",
            "too_long",
            _fixture("summarize_long.txt"),
            _summarize_ctx(),
        ),
        (
            "summarize-wrong_language",
            "wrong_language",
            _fixture("summarize_english.txt"),
            _summarize_ctx(),
        ),
        (
            "summarize-empty",
            "empty",
            _fixture("summarize_empty.txt"),
            _summarize_ctx(),
        ),
        (
            "title-too_many_words",
            "too_many_words",
            "один два три четыре пять шесть",
            _title_ctx(),
        ),
        (
            "title-format",
            "format",
            _fixture("title_junk_markdown.txt"),
            _title_ctx(),
        ),
        ("title-empty", "empty", "", _title_ctx()),
        (
            "judge-bad_marker",
            "bad_marker",
            "DUPLICATE DUPLICATE",
            _marker_ctx("judge"),
        ),
        (
            "judge-format",
            "format",
            "DUPLICATE because the details match",
            _marker_ctx("judge"),
        ),
        ("judge-empty", "empty", "", _marker_ctx("judge")),
        (
            "structure_judge-bad_marker",
            "bad_marker",
            _fixture("structure_judge_bad_marker.txt"),
            _marker_ctx("structure_judge"),
        ),
        (
            "structure_judge-missing_path",
            "missing_path",
            "MERGE",
            _marker_ctx("structure_judge"),
        ),
        (
            "structure_judge-format",
            "format",
            "CREATE MERGE x",
            _marker_ctx("structure_judge"),
        ),
        (
            "structure_judge-empty",
            "empty",
            "",
            _marker_ctx("structure_judge"),
        ),
        (
            "classify-bad_schema",
            "bad_schema",
            _fixture("classify_no_confidence.json"),
            _classify_ctx(),
        ),
        (
            "classify-bad_confidence",
            "bad_confidence",
            '{"hint_path": null, "confidence": 1.5}',
            _classify_ctx(),
        ),
        (
            "classify-bad_path",
            "bad_path",
            '{"hint_path": "unknown/path", "confidence": 0.5}',
            _classify_ctx(),
        ),
        (
            "classify-not_json",
            "not_json",
            "definitely not a json answer",
            _classify_ctx(),
        ),
        ("classify-empty", "empty", "**", _classify_ctx()),
        (
            "describe-too_many_sentences",
            "too_many_sentences",
            "Первое предложение. Второе предложение. Третье предложение.",
            _describe_ctx(),
        ),
        (
            "describe-format",
            "format",
            "- первый пункт\n- второй пункт",
            _describe_ctx(),
        ),
        ("describe-empty", "empty", "", _describe_ctx()),
        (
            "merge-no_parts",
            "no_parts",
            _fixture("parts_broken.txt"),
            _parts_ctx("merge", ("текст",)),
        ),
        (
            "merge-part_too_long",
            "part_too_long",
            _fixture("parts_part_over_limit.txt"),
            _parts_ctx("merge", ("исходник один", "исходник два")),
        ),
        (
            "merge-low_coverage",
            "low_coverage",
            merge_low_part,
            _parts_ctx("merge", (merge_low_source,)),
        ),
        (
            "split-no_parts",
            "no_parts",
            _fixture("parts_broken.txt"),
            _parts_ctx("split", ("текст",)),
        ),
        (
            "split-too_many_parts",
            "too_many_parts",
            ("\n" + _DELIM + "\n").join([too_many_part] * 6),
            _parts_ctx("split", (too_many_source,), max_note_chars=1000),
        ),
        (
            "split-short_part",
            "short_part",
            short_long_part.rstrip() + "\n" + _DELIM + "\n" + "мусор",
            _parts_ctx("split", (short_source,)),
        ),
        (
            "split-low_coverage",
            "low_coverage",
            low_facts_answer,
            _parts_ctx("split", (low_facts_source,)),
        ),
    ]


_SWEEP_IDS = [case[0] for case in _sweep_cases()]


@pytest.mark.parametrize(("case", "kind", "answer", "ctx"), _sweep_cases(), ids=_SWEEP_IDS)
def test_violation_kind_matrix(case, kind, answer, ctx):
    violations = validate(answer, ctx)
    assert violations, case
    assert violations[0].kind == kind, case
    for violation in violations:
        if violation.kind in _MEASURABLE_KINDS:
            assert isinstance(violation.need, (int, float)), case
            assert isinstance(violation.got, (int, float)), case
        else:
            assert 0 < len(violation.detail) <= 160, case
