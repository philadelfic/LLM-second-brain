"""The length limit of a summary — 150 characters (the gate decision 3.1.0, 2026-09-19).

One limit `settings.max_summary_chars` holds three sides:

* the **prompt** of the model (the EN canon) — it asks for «no more than 150 characters in total»
  and does not carry a second, conflicting restriction («30 words» is lifted);
* the **model summary** — `summary.cap_summary` truncates the answer of the model by
  the word boundary with an ellipsis at the save point (the worker); the truncation is by
  CHARACTERS: the Cyrillic is measured honestly, the result is always ≤ the limit;
* the **fallback output** (`emit.summary_of`, while `summary_status != 'ok'`) —
  the first N characters of the note text, also ≤ the limit.

A host run without a network: the external summary slot is not needed here — the checked ones are
the pure functions, the contract of the prompt and the slicing of the output.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.emit import summary_of
from app.services.prompts import SUMMARY_SYSTEM_PROMPT, PromptRegistry
from app.services.summary import cap_summary

LIMIT = 150

CYRILLIC_TEXT = (
    "Интеграция офиса: ретроспектива продукта назначена на 12 сентября 2026 "
    "года на 14:00 в переговорной Браво. Участники: продуктовая команда из "
    "четырёх человек, фасилитатор — Олег. Повестка: итоги релиза 1.4, решения "
    "по переезду на кластер pg15-prod, план найма на осень."
)

ASCII_TEXT = (
    "Release notes: the billing deploy finished on 2026-08-29, the vector "
    "indexes were rebuilt on 2026-09-01 and the lsb-test stand was refreshed "
    "on 2026-09-05 without a rollback; the queue is empty now."
)

MULTILINE_TEXT = "\n".join(
    [
        "первая строка заметки про релиз и деплой billing",
        "вторая строка: окно 14:20-14:26, ошибок нет, откат не потребовался",
        "третья строка: стенд lsb-test зелёный, очередь векторов разобрана",
        "четвёртая строка: дальше — правки канона и вливание в Outline",
    ]
)


def assert_capped(text: str, result: str, limit: int) -> None:
    """The common invariants of the truncation: ≤ the limit, the ellipsis, the word boundary."""
    assert len(result) <= limit, f"{len(result)} > {limit}"
    assert result.endswith("…")  # the truncation is marked
    body = result[:-1]
    assert text.startswith(body)  # we do not make up the text — the prefix of the original
    # The word boundary: the next character of the original text is a separator, that is
    # the piece of a cut word did not get into the result.
    assert text[len(body)].isspace()


class TestCapSummary:
    """`cap_summary`: the hard limit of the model summary by the word boundary."""

    @pytest.mark.parametrize(
        "text", [CYRILLIC_TEXT, ASCII_TEXT, MULTILINE_TEXT], ids=["ru", "en", "multiline"]
    )
    def test_long_text_capped_at_word_boundary(self, text: str) -> None:
        limit = get_settings().max_summary_chars
        assert len(text) > limit  # the test is meaningful only on a long text
        assert_capped(text, cap_summary(text, limit), limit)

    @pytest.mark.parametrize("limit", [1, 2, 40, 150])
    def test_result_never_exceeds_limit(self, limit: int) -> None:
        """The limit holds at any of its values (including a degenerate one)."""
        for text in (CYRILLIC_TEXT, ASCII_TEXT, MULTILINE_TEXT):
            assert len(cap_summary(text, limit)) <= limit

    def test_short_text_untouched(self) -> None:
        """A short summary is returned as is — without an ellipsis."""
        text = "Короткое саммари заметки."
        assert cap_summary(text, LIMIT) == text
        assert "…" not in cap_summary(text, LIMIT)

    def test_text_exactly_at_limit_untouched(self) -> None:
        """Exactly at the limit — no truncation (there is nothing to cut)."""
        text = "я" * LIMIT
        assert cap_summary(text, LIMIT) == text

    def test_single_word_longer_than_limit_cut_by_chars(self) -> None:
        """A word longer than the budget: there is no word boundary — we cut by the character."""
        text = "я" * 400
        assert cap_summary(text, LIMIT) == text[:LIMIT]
        assert len(cap_summary(text, LIMIT)) == LIMIT

    def test_cap_is_by_chars_not_bytes(self) -> None:
        """We measure the CHARACTERS (not the bytes): the Cyrillic of length 150 is already within the limit."""
        text = "я" * LIMIT
        assert len(text.encode("utf-8")) == 2 * LIMIT  # twice as many bytes
        assert cap_summary(text, LIMIT) == text  # but there is no truncation

    def test_zero_limit_is_an_error(self) -> None:
        """A degenerate limit — an error of the caller, not a silent emptiness."""
        with pytest.raises(ValueError):
            cap_summary(CYRILLIC_TEXT, 0)


class TestSummaryPromptCanon:
        """The prompt of the canon: one limit (150 characters), the other requirements are in place."""

    def test_prompt_declares_char_limit(self) -> None:
        assert "no more than 150 characters in total" in SUMMARY_SYSTEM_PROMPT

    def test_prompt_has_no_conflicting_word_limit(self) -> None:
        """The previous limit «30 words» is lifted — there are no two restrictions in the prompt."""
        assert "30 words" not in SUMMARY_SYSTEM_PROMPT
        assert "words" not in SUMMARY_SYSTEM_PROMPT

    def test_prompt_keeps_other_requirements(self) -> None:
        """The style and the requirements are preserved: 1–2 dense sentences, the language of the note,
        without the introductions and the explanations."""
        for fragment in (
            "1–2 short, dense sentences",
            "makes the text perfectly clear",
            "No intros, quotes, or",
            "in the language of the note",
        ):
            assert fragment in SUMMARY_SYSTEM_PROMPT

    def test_registry_serves_the_same_canon(self) -> None:
        """The registry (the built-in one and the one without prompts_dir) returns the same text."""
        assert PromptRegistry().summary_system == SUMMARY_SYSTEM_PROMPT


class TestFallbackSummary:
        """The fallback output (`summary_status != 'ok'`) is also ≤ the limit."""

    @pytest.mark.parametrize(
        "text", [CYRILLIC_TEXT, ASCII_TEXT, MULTILINE_TEXT], ids=["ru", "en", "multiline"]
    )
    def test_fallback_within_limit(self, text: str) -> None:
        settings = get_settings()
        row = {"summary": "", "summary_status": "pending", "text": text}
        fallback = summary_of(row, settings)
        assert fallback
        assert len(fallback) <= settings.max_summary_chars
        # The fallback — a rough slice of the note text (not the model answer): no ellipsis
        # by the contract §5.5, the value equals the first N characters.
        assert fallback == text[: settings.max_summary_chars]

    def test_fallback_used_when_ready_summary_is_empty(self) -> None:
        """`summary_status='ok'`, but an empty summary → a fallback as well (not an emptiness)."""
        settings = get_settings()
        row = {"summary": "", "summary_status": "ok", "text": CYRILLIC_TEXT}
        assert len(summary_of(row, settings)) <= settings.max_summary_chars

    def test_ready_summary_returned_as_is(self) -> None:
        """A ready summary is returned as is (the limit is held by the save point)."""
        settings = get_settings()
        row = {
            "summary": "Короткое саммари",
            "summary_status": "ok",
            "text": CYRILLIC_TEXT,
        }
        assert summary_of(row, settings) == "Короткое саммари"
