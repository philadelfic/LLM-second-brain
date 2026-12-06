"""The checks of the merge/split answers (the facts coverage, the prompts).

Release 3.10.0 (LSBN-S-21): the JSON contract of the parts is gone with the mode
that selected it - the merge/split answers are the free text with the delimiter
line (`parts-by-delimiter`), so the tolerant JSON extraction of the parts is
gone with it. The live checks of this file stay: the coverage of the hard
facts, the prompts of the operations and the verdict of the judge.
"""

from __future__ import annotations

import pytest

from app.services.summary import SummaryService


class _Settings:
    max_note_chars = 5000


def test_size_hint_counts_parts():
    service = SummaryService.__new__(SummaryService)
    service._settings = _Settings()
    hint = service._size_hint(19_329)
    assert "19329" in hint
    assert "at least 4 part" in hint  # ceil(19329 / 5000) = 4
    assert "5000" in hint


# --- LSBN-D-13, the author's decision 11.11.2026: one note = one fact --------

def _facts(text, parts):
    from app.services.parts_contract import facts_coverage

    return facts_coverage(text, parts)


def test_facts_coverage_keeps_numbers_and_paths():
    source = "Слот на 192.168.3.112, лимит 5000, таймаут 3600 с, версия 3.5.1"
    parts = ["Слот на 192.168.3.112", "Лимит 5000 символов", "Таймаут 3600 с, версия 3.5.1"]
    assert _facts(source, parts) == 1.0


def test_facts_coverage_allows_rephrasing_words():
    source = "Заметку нарезает модель, лимит 5000 символов"
    parts = ["Нарезка выполняется моделью. Предел — 5000 символов"]
    assert _facts(source, parts) == 1.0


def test_facts_coverage_catches_lost_number():
    source = "Лимит 5000 символов, таймаут 3600 с"
    parts = ["Лимит 5000 символов"]
    assert _facts(source, parts) < 1.0


def test_split_uses_fact_check_not_word_check():
    from app.services.prompts import summary_split_system_prompt

    prompt = summary_split_system_prompt(5000)
    assert "ATOMIC FACTS" in prompt
    assert "one fact per" in prompt
    assert "5000" in prompt


# --- the judge's verdict on the split (the author's decision 11.11.2026) -------------------

def _judge_with(answer):
    import httpx

    from app.services.judge import JudgeService
    from tests.test_summary_service import make_settings

    class _MP:  # a minimal monkeypatch replacement: the default settings
        def setenv(self, *_a, **_k):
            pass

    settings = make_settings(_MP())
    body = {"message": {"content": answer, "role": "assistant"}, "done": True}

    def handler(request):
        return httpx.Response(200, json=body)

    return JudgeService(settings, transport=httpx.MockTransport(handler))


def test_verify_split_accepts_complete():
    judge = _judge_with("COMPLETE")
    assert judge.verify_split("исходник", ["факт 1", "факт 2"]) is None


def test_verify_split_reports_missing():
    judge = _judge_with("MISSING: потерян таймаут 3600")
    verdict = judge.verify_split("исходник", ["факт 1"])
    assert verdict is not None and "MISSING" in verdict


def test_verify_split_rejects_garbage():
    from app.services.judge import JudgeError

    judge = _judge_with("ну не знаю")
    with pytest.raises(JudgeError):
        judge.verify_split("исходник", ["факт"])


def test_facts_coverage_folds_number_separators():
    """«5 000» and «5000» are the same fact (a live coverage case 0.72)."""
    source = "Лимит 5000 символов, таймаут 3600 с"
    parts = ["Лимит 5 000 символов", "таймаут 3 600 с"]
    assert _facts(source, parts) == 1.0


def test_split_prompt_forbids_fragments():
    from app.services.prompts import summary_split_system_prompt

    prompt = summary_split_system_prompt(5000)
    assert "never a bare heading" in prompt
    assert "shorter than 100 characters is a fragment" in prompt


def test_split_verdict_prompt_judges_facts_only():
    """The judge judges only the loss of facts, not the form of the split (live measurement 12.11).

    A verbatim split (the same text, nothing lost) got FRAGMENTS —
    nitpicking the form blocked any split of a long note.
    """
    from app.services.judge import SPLIT_VERDICT_SYSTEM

    assert "COMPLETE" in SPLIT_VERDICT_SYSTEM
    assert "MISSING" in SPLIT_VERDICT_SYSTEM
    assert "FRAGMENTS" not in SPLIT_VERDICT_SYSTEM
    assert "NOT losses" in SPLIT_VERDICT_SYSTEM
