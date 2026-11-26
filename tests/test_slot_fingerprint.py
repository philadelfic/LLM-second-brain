"""Отпечаток конфигурации слота (lsbdef0008-02/-03, релиз 3.2.0; arch §5, §8, §13.8).

Чистая функция: состав конфигурации, от которого зависит качество ответа
слота, — провайдер, модель, тип модели, «думать / не думать» (THINK), бюджет
вывода, заявленный контекст, клиентский таймаут и защитный потолок, а также
параметры decision-слота. Смена любого слагаемого — «причина ушла»: старт
воркера сравнивает отпечаток с записанным в `meta` и снимает `attention_at`
(механизм блока 2; здесь — только состав). THINK и таймаут входят потому, что
смена «думать / не думать» и смена таймаута меняют исход вызова (`timeout`
вместо ответа), то есть это тоже причина, а не деталь оформления: боевой
случай 30.09–01.10.2026 — слоты держали на `JUDGE_THINK=false` + малый бюджет,
и правка размышления не размораживала пары. Секреты (`*_API_KEY`) в отпечаток
не входят: он живёт в `meta` и попадает в события журнала.

Релиз 3.10.0 (LSBN-S-21): режима слота нет — он один (`operation`), и в нём
слой групп вне цепочки: в отпечаток входит только то, что ДЕЙСТВУЕТ. Поэтому
состав — `FINGERPRINT_FIELDS` (без групповых `summary_*`), а недействующее
групповое значение отпечатка НЕ меняет. Состава ровно один — функции выбора
состава в коде нет.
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

# Перечень и порядок слагаемых отпечатка — часть контракта (lsbdef0008-03):
# THINK стоит сразу за типом модели, таймаут — сразу за заявленным контекстом.
EXPECTED_FINGERPRINT_FIELDS: tuple[str, ...] = (
    "slot_max_output_tokens",
    "slot_prompt_reserve_tokens",
    # LSBN-T-33: бюджет рассуждения (глобальный слот-уровень).
    "slot_reasoning_num_predict",
    "judge_model",
    "judge_provider",
    "judge_model_type",
    "judge_think",
    "judge_num_predict",
    "judge_context_tokens",
    "judge_timeout_sec",
    "judge_reasoning_num_predict",
    # LSBN-F-34: плоские поля операций (7 на генеративную операцию,
    # 3 у embed) — правка env операции тоже «причина ушла».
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
    # Релиз 3.10.0 (LSBN-E-2, P-22): бюджетные ручки восьми генеративных
    # операций — раунды ремонта и режим бюджета.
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
    """Носитель полей отпечатка (decision-параметры — до блока F-12).

    Поля `DECISION_*` приезжают своим блоком (LSBN-F-12), поэтому отпечаток
    читает их через `getattr` с дефолтами arch §8, а тест подаёт те же значения
    носителем — менять decision-параметры без самого слота.
    """
    values = {
        name: getattr(settings, name, FINGERPRINT_DEFAULTS.get(name, ""))
        for name in FINGERPRINT_FIELDS
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _parts(fingerprint: str) -> dict[str, str]:
    """Отпечаток → слагаемые по именам полей (порядок задаёт состав отпечатка)."""
    return dict(zip(FINGERPRINT_FIELDS, fingerprint.split("|"), strict=True))


def test_fingerprint_stable(tmp_path, monkeypatch) -> None:
    """Одни и те же настройки → одна и та же строка (детерминизм)."""
    settings = _settings(tmp_path, monkeypatch)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(settings)
    same = _settings(tmp_path, monkeypatch)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(same)
    assert slot_config_fingerprint(settings) == slot_config_fingerprint(
        _carrier(settings)
    )


def test_fingerprint_composition(tmp_path, monkeypatch) -> None:
    """Состав и порядок слагаемых отпечатка (lsbdef0008-03; arch §5/§13.8).

    Релиз 3.10.0 (LSBN-S-21): состава ОДИН — действующие поля операций
    (групповые `summary_*` вне цепочки и вне отпечатка). Порядок полей —
    часть контракта и НЕ меняется.
    """
    assert FINGERPRINT_FIELDS == EXPECTED_FINGERPRINT_FIELDS
    settings = _settings(tmp_path, monkeypatch)
    assert list(_parts(slot_config_fingerprint(settings))) == list(
        FINGERPRINT_FIELDS
    )
    # LSBN-S-21 (3.10.0): групповые поля ушли из состава вместе со слоем
    # слотов — состав один, и он совпадает с полным списком.
    assert not [name for name in FINGERPRINT_FIELDS if name.startswith("summary_")]


def test_fingerprint_changes_with_budget_and_context(tmp_path, monkeypatch) -> None:
    """Бюджет вывода, контекст, запас и защитный потолок входят в отпечаток."""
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
    # LSBN-T-33: бюджет рассуждения (глобальный и операционный) — тоже слагаемое:
    # правка не снимала бы «требует вмешательства» у заданий.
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
    """Тип модели каждого генеративного слота меняет отпечаток."""
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    summary = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_MODEL_TYPE="reasoning")
    )
    judge = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, JUDGE_MODEL_TYPE="reasoning")
    )
    assert len({base, summary, judge}) == 3


def test_fingerprint_changes_with_think(tmp_path, monkeypatch) -> None:
    """Смена «думать / не думать» меняет отпечаток (дефект 12.10.2026, FR-2.3).

    Без THINK в отпечатке правка размышления не снимала внимание: пары,
    замороженные на временном обходе `JUDGE_THINK=false` + малый бюджет,
    оставались «требует вмешательства» без ручных действий.
    """
    base = slot_config_fingerprint(_settings(tmp_path, monkeypatch))
    summary_off = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, SUMMARIZE_THINK="false")
    )
    judge_on = slot_config_fingerprint(
        _settings(tmp_path, monkeypatch, JUDGE_THINK="true", JUDGE_NUM_PREDICT="4096")
    )
    assert len({base, summary_off, judge_on}) == 3
    # bool приводится к True/False (не 1/0) — отпечаток читает человек в журнале
    assert _parts(base)["summarize_think"] == "None"
    assert _parts(summary_off)["summarize_think"] == "False"
    assert _parts(judge_on)["judge_think"] == "True"


def test_fingerprint_changes_with_timeout(tmp_path, monkeypatch) -> None:
    """Смена клиентского таймаута меняет отпечаток (дефект 12.10.2026).

    Таймаут — часть «причины»: вызов, упавший в `timeout` вместо ответа,
    лечится не правкой пары, а сменой конфигурации слота (arch §13.4).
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
    """Плоское env операции меняет отпечаток (LSBN-F-34, решение №7 брифа).

    Правка MERGE_MODEL/TITLE_TIMEOUT_SEC — тоже «причина ушла»: без
    операционных слагаемых смена конфигурации одного процесса не снимала бы
    «требует вмешательства» у заданий (lsbdef0008-02).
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
    """Ключи и адреса операций в отпечатке отсутствуют (LSBN-F-34)."""
    assert not [name for name in FINGERPRINT_FIELDS if name.endswith("api_key")]
    assert not [name for name in FINGERPRINT_FIELDS if name.endswith("base_url")]


def test_fingerprint_changes_with_decision_params(tmp_path, monkeypatch) -> None:
    """Включение decision и его пороги меняют отпечаток.

    «Включённый decision сам возвращает безнадёжные задания в работу»
    (lsbdef-0008 FR-2.3) достижимо только если его параметры — часть отпечатка.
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
    """Ключи доступа в отпечаток не входят (он пишется в `meta` и в журнал)."""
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
    """В отпечатке только то, что реально действует.

    Смена НЕДЕЙСТВУЮЩЕГО `SUMMARY_MODEL` (слой слотов вне цепочки) не должна
    сбрасывать внимание заданий — «причиной ушла» считается смена того, что
    действует.
    """
    operation = _settings(tmp_path, monkeypatch)
    # Состав один (режим один — 3.10.0): функции выбора состава нет.
    assert not [name for name in FINGERPRINT_FIELDS if name.startswith("summary_")]
    # Недействующие групповые поля вне состава; действующие — внутри.
    assert "summary_model" not in FINGERPRINT_FIELDS
    assert "judge_model" in FINGERPRINT_FIELDS  # JUDGE_* — это операция
    assert "summarize_model" in FINGERPRINT_FIELDS
    assert "slot_max_output_tokens" in FINGERPRINT_FIELDS
    # Смена недействующего значения отпечатка НЕ меняет.
    inert = _settings(tmp_path, monkeypatch, SUMMARY_MODEL="other-model")
    assert slot_config_fingerprint(inert) == slot_config_fingerprint(operation)
    # Смена действующего (операции) — меняет.
    active = _settings(tmp_path, monkeypatch, MERGE_MODEL="merge-x")
    assert slot_config_fingerprint(active) != slot_config_fingerprint(operation)
    judge = _settings(tmp_path, monkeypatch, JUDGE_MODEL="judge-x")
    assert slot_config_fingerprint(judge) != slot_config_fingerprint(operation)


def test_the_composition_is_one_and_the_mode_is_gone() -> None:
    """Состава ровно один — в коде нет ни выбора состава, ни режима.

    LSBN-S-21 (3.10.0): режима слота нет, поэтому и состав отпечатка один.
    Сторож: ни функции выбора состава (`fingerprint_fields`), ни второго
    состава (`OPERATION_FINGERPRINT_FIELDS`), ни групповых полей в нём.
    """
    import app.services.slot_budget as budget

    assert not hasattr(budget, "fingerprint_fields")
    assert not hasattr(budget, "OPERATION_FINGERPRINT_FIELDS")
    assert not hasattr(budget, "LEGACY_ONLY_FINGERPRINT_FIELDS")
    # `slot_model()`/`operation_mode()` — константы режима в `operations.py`
    # (П1): режим один, значения не выбираются.
    from app.services.operations import operation_mode, slot_model
    from app.config import Settings

    assert slot_model(Settings()) == "operation"
    assert operation_mode(Settings()) is True
