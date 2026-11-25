"""Реестр операций и переопределение слота на операцию (LSBN-F-34, релиз 3.4.0).

Цепочка разрешения по каждому полю: env операции → env слота → дефолт;
`None` = «не задано» (наследуется слот), частичное переопределение — норма.
Резервный слот (decision, механика F-12) главнее: переопределение операции
не применяется к резерву. WARN о неизвестном имени операции не фатален.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, get_settings
from app.services.llm_client import LLMClient, SlotSpec
from app.services.operations import (
    OPERATION_FIELDS,
    OPERATION_NAMES,
    settings_env_names,
    unknown_operation_warnings,
)


REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "slot-judge-model",
    "MCP_AUTH_TOKEN": "test-secret-token",
}


def operation_env_names() -> set[str]:
    """Все имена env операций (`<OP>_<FIELD>`) — их чистит `load`.

    Общее тестовое окружение (tests/conftest) ставит имена операций — здесь
    нужен ЧИСТЫЙ стол: тест сам решает, что задано (LSBN-S-21: цепочка
    «операция -> умолчание», значение операции не достаётся у слота).
    """
    names: set[str] = set()
    for operation in OPERATION_NAMES:
        names.add(f"{operation.upper()}_PAUSE_AFTER")
        names.add(f"{operation.upper()}_PAUSE_SEC")
        names.add(f"{operation.upper()}_ENABLED")
        for field in OPERATION_FIELDS:
            names.add(f"{operation.upper()}_{field.upper()}")
    return names


def load(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    """Собрать Settings из обязательного окружения + переопределений."""
    for name in (
        *operation_env_names(),
        "MERG_MODEL",
        "DECISION_ENABLED",
        "DECISION_BASE_URL",
        "DECISION_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    get_settings.cache_clear()
    try:
        return get_settings()
    finally:
        get_settings.cache_clear()


# --- реестр -----------------------------------------------------------------


def test_the_registry_lists_the_operations_of_the_pipeline() -> None:
    """Реестр: список операций контура (без `decision` — у резервного слота
    свой клиент и своя запись в /health)."""
    assert OPERATION_NAMES == (
        "summarize",
        "title",
        "merge",
        "split",
        "classify",
        "describe",
        "judge",
        "structure_judge",
        "embed",
    )


def test_operation_fields_cover_the_brief_list() -> None:
    """Поля переопределения — список брифа (9 полей, плоские имена);
    LSBN-T-33 добавляет десятый — бюджет рассуждения `reasoning_num_predict`;
    LSBN-E-2 (P-01) добавляет три бюджетные ручки операции."""
    assert OPERATION_FIELDS == (
        "model",
        "provider",
        "base_url",
        "api_key",
        "think",
        "num_predict",
        "reasoning_num_predict",
        "timeout_sec",
        "context_tokens",
        "model_type",
        "budget_mode",
        "max_rounds",
        "watchdog_sec",
    )


def test_unknown_operation_name_is_rejected(monkeypatch) -> None:
    """for_operation по имени вне реестра — ошибка (вызовы валидируют имя)."""
    with pytest.raises(ValueError, match="неизвестная операция"):
        SlotSpec.for_operation("summary", load(monkeypatch))


# --- наследование по каждому полю -------------------------------------------


def test_the_unset_operation_takes_the_default(monkeypatch) -> None:
    """Операция без своего env — слой слотов вне цепочки (LSBN-S-21).

    В единственном режиме цепочка «операция -> умолчание»: значение слота
    (например, `SUMMARY_MODEL`) операции не достаётся.
    """
    settings = load(monkeypatch)
    spec, sources = SlotSpec.for_operation("title", settings)
    assert spec.name == "title"
    assert spec.model == ""
    assert spec.base_url == ""
    assert spec.model_source == "default"
    assert set(sources) == set(OPERATION_FIELDS)
    assert sources["model"] == "default"
    assert sources["provider"] == "default"


def test_partial_override_takes_the_defaults_elsewhere(monkeypatch) -> None:
    """Частичное переопределение (только MERGE_MODEL): остальные поля —
    умолчания операции (слой слотов вне цепочки, LSBN-S-21)."""
    settings = load(
        monkeypatch, MERGE_MODEL="merge-only-model", SUMMARY_TIMEOUT_SEC="850"
    )  # SUMMARY_* — остаток группы, не читается
    spec, sources = SlotSpec.for_operation("merge", settings)
    assert spec.model == "merge-only-model"
    assert sources["model"] == "op"
    assert spec.base_url == ""  # не слот, не операция — умолчание
    assert sources["base_url"] == "default"
    assert spec.read_timeout == 900.0
    assert sources["timeout_sec"] == "default"


def test_every_field_is_resolved_from_operation_env(monkeypatch) -> None:
    """Заданные поля операции переопределяют слот: модель/адрес/таймаут/
    think/бюджет/контекст/тип/провайдер/ключ — цепочка по каждому полю."""
    settings = load(
        monkeypatch,
        MERGE_MODEL="merge-model",
        MERGE_BASE_URL="http://merge.test:11434",
        MERGE_TIMEOUT_SEC="120",
        MERGE_THINK="false",
        MERGE_NUM_PREDICT="777",
        MERGE_REASONING_NUM_PREDICT="4000",
        MERGE_CONTEXT_TOKENS="8192",
        MERGE_MODEL_TYPE="reasoning",
        MERGE_PROVIDER="openai",
        MERGE_API_KEY="sk-merge-test",
        MERGE_BUDGET_MODE="capped",
        MERGE_MAX_ROUNDS="5",
        MERGE_WATCHDOG_SEC="30",
    )
    spec, sources = SlotSpec.for_operation("merge", settings)
    assert spec.model == "merge-model"
    assert spec.base_url == "http://merge.test:11434"
    assert spec.read_timeout == 120.0
    assert spec.think is False
    assert spec.num_predict == 777
    assert spec.reasoning_num_predict == 4000
    assert spec.context_tokens == 8192
    assert spec.model_type == "reasoning"
    assert spec.provider == "openai"
    assert spec.api_key == "sk-merge-test"
    # LSBN-E-2 (P-01): бюджетные ручки операции — из своего env.
    assert spec.budget_mode == "capped"
    assert spec.max_rounds == 5
    assert spec.watchdog_sec == 30
    assert all(sources[field] == "op" for field in OPERATION_FIELDS)
    assert spec.model_source == "op"


def test_the_slot_env_is_not_in_the_chain(monkeypatch) -> None:
    """Поле, не заданное операцией, НЕ берётся у слота (LSBN-S-21)."""
    settings = load(monkeypatch, SUMMARY_TIMEOUT_SEC="777")
    _spec, sources = SlotSpec.for_operation("title", settings)
    assert sources["model"] == "default"
    assert sources["timeout_sec"] == "default"
    assert SlotSpec.for_operation("title", settings)[0].read_timeout == 900.0


def test_operations_are_independent(monkeypatch) -> None:
    """MERGE_MODEL не меняет summarize/title (независимость операций)."""
    settings = load(monkeypatch, MERGE_MODEL="merge-only-model")
    assert SlotSpec.for_operation("summarize", settings)[0].model == ""
    assert SlotSpec.for_operation("title", settings)[0].model == ""
    assert SlotSpec.for_operation("merge", settings)[0].model == "merge-only-model"


def test_embed_operation_overrides_timeout(monkeypatch) -> None:
    """EMBED_* переопределяет кодирование: у слота embedding своего
    таймаута нет — дефолт 720 с, операция задаёт свой."""
    settings = load(monkeypatch, EMBED_MODEL="embed-x", EMBED_TIMEOUT_SEC="600")
    spec, sources = SlotSpec.for_operation("embed", settings)
    assert spec.model == "embed-x"
    assert spec.read_timeout == 600.0
    assert sources["model"] == "op"
    assert sources["timeout_sec"] == "op"


def test_describe_code_defaults_apply(monkeypatch) -> None:
    """Дефолты кода операции describe (бюджет 512, think=false) — низший
    слой цепочки; DESCRIBE_NUM_PREDICT переопределяет их."""
    spec, _sources = SlotSpec.for_operation("describe", load(monkeypatch))
    assert spec.num_predict == 512
    assert spec.think is False
    over, _sources = SlotSpec.for_operation(
        "describe", load(monkeypatch, DESCRIBE_NUM_PREDICT="64")
    )
    assert over.num_predict == 64


def test_the_judge_operation_reads_its_own_env(monkeypatch) -> None:
    """Операция `judge`: `JUDGE_*` — её собственное env (источник `op`)."""
    settings = load(monkeypatch)
    spec, sources = SlotSpec.for_operation("judge", settings)
    assert spec.model == "slot-judge-model"
    # `JUDGE_*` — env САМОЙ операции `judge`, поэтому источник `op`.
    assert sources["model"] == "op"
    assert sources["provider"] == "op"


def test_structure_judge_operation_overrides(monkeypatch) -> None:
    """STRUCTURE_JUDGE_* переопределяет модель судьи структуры поверх judge."""
    settings = load(monkeypatch, STRUCTURE_JUDGE_MODEL="structure-x")
    spec, sources = SlotSpec.for_operation("structure_judge", settings)
    assert spec.model == "structure-x"
    assert sources["model"] == "op"
    assert SlotSpec.for_operation("judge", settings)[0].model == "slot-judge-model"


# --- резервный слот (F-12) главнее ------------------------------------------


def test_decision_reserve_keeps_its_own_config(monkeypatch) -> None:
    """Резервный decision-слот (F-12) главнее: переопределение операций
    (и судьи, и слияния) не протекает в DECISION_* — резерв несёт свою
    модель/адрес, основной (генеративный) путь — свою."""
    settings = load(
        monkeypatch,
        MERGE_MODEL="merge-only-model",
        STRUCTURE_JUDGE_MODEL="structure-x",
        DECISION_ENABLED="true",
        DECISION_BASE_URL="http://decision.test:11434",
        DECISION_MODEL="decision-model",
    )
    # Основной путь: переопределения действуют.
    assert SlotSpec.for_operation("merge", settings)[0].model == "merge-only-model"
    assert SlotSpec.for_operation("structure_judge", settings)[0].model == (
        "structure-x"
    )
    # Резерв: настройка ТОЛЬКО резервного слота (DECISION_*), операции мимо.
    decision = SlotSpec.for_decision(settings)
    assert decision.model == "decision-model"
    assert decision.base_url == "http://decision.test:11434"
    assert SlotSpec.for_operation("merge", settings)[0].base_url != decision.base_url


# --- WARN о неизвестном имени операции --------------------------------------


def test_unknown_operation_env_warns_not_fatal(monkeypatch) -> None:
    """MERG_MODEL (опечатка) → WARN unknown_operation; сервис не падает."""
    load(monkeypatch, MERG_MODEL="typo")
    warnings = unknown_operation_warnings()
    typo = [text for code, text in warnings if "MERG_MODEL" in text]
    assert typo, warnings
    assert all(code == "unknown_operation" for code, text in warnings if "MERG_MODEL" in text)  # noqa: E501
    # Валидные имена операций/слот-групп не предупреждаются.
    monkeypatch.delenv("MERG_MODEL", raising=False)
    assert not any("MERG_MODEL" in text for _code, text in unknown_operation_warnings())


def test_unknown_operation_env_is_ignored_by_settings(monkeypatch) -> None:
    """Неизвестное имя не ломает парсинг Settings (extra=ignore).

    LSBN-S-21: имя группы (`SUMMARY_MODEL`) в конфигурации больше нет —
    оно не читается, как и любое неизвестное имя.
    """
    settings = load(monkeypatch, MERG_MODEL="typo")
    assert "summary_model" not in type(settings).model_fields
    assert SlotSpec.for_operation("summarize", settings)[0].model == ""


def test_settings_timeouts_are_settings_not_operations(monkeypatch) -> None:
    """3.8.1: глобальные `*_TIMEOUT_SEC` — поля Settings, а не операции.

    Ложные WARN на проде 3.8.0: маска `<PREFIX>_<FIELD>` разбирала
    `BACKUP_SHIP_TIMEOUT_SEC` как `BACKUP_SHIP` + `TIMEOUT_SEC` и ругалась
    «unknown operation». Настройки при этом читаются штатно.
    """
    settings = load(
        monkeypatch,
        BACKUP_SHIP_TIMEOUT_SEC="300",
        SHUTDOWN_TIMEOUT_SEC="30",
        SLOT_MIN_TIMEOUT_SEC="300",
    )
    names = (
        "BACKUP_SHIP_TIMEOUT_SEC",
        "SHUTDOWN_TIMEOUT_SEC",
        "SLOT_MIN_TIMEOUT_SEC",
    )
    warnings = [text for _code, text in unknown_operation_warnings(settings)]
    assert not [text for text in warnings if any(name in text for name in names)], warnings
    # Настройки действительно применены, а не выброшены как «операция».
    assert settings.backup_ship_timeout_sec == 300
    assert settings.shutdown_timeout_sec == 30
    assert settings.slot_min_timeout_sec == 300


def test_invented_operation_name_still_warns(monkeypatch) -> None:
    """Выдуманное имя нет ни в Settings, ни в реестре — WARN остаётся."""
    settings = load(monkeypatch, FROBNICATE_MODEL="typo")
    warnings = [text for _code, text in unknown_operation_warnings(settings)]
    assert [text for text in warnings if "FROBNICATE_MODEL" in text], warnings


def test_known_env_names_come_from_settings_fields() -> None:
    """Список известных env имён строится по полям Settings (3.8.1)."""
    known = settings_env_names()
    assert {
        "BACKUP_SHIP_TIMEOUT_SEC",
        "SHUTDOWN_TIMEOUT_SEC",
        "SLOT_MIN_TIMEOUT_SEC",
    } <= known
    assert "MERG_MODEL" not in known


# --- валидация конфигурации операций ----------------------------------------


def test_operation_timeout_validation(monkeypatch) -> None:
    """Нулевой таймаут операции — та же фатальная валидация, что у слотов."""
    with pytest.raises(ConfigError, match="merge_timeout_sec"):
        load(monkeypatch, MERGE_TIMEOUT_SEC="0")


def test_operation_provider_validation(monkeypatch) -> None:
    """Чужой провайдер операции — фатальная валидация (ollama|openai)."""
    with pytest.raises(ConfigError, match="провайдер операции"):
        load(monkeypatch, TITLE_PROVIDER="anthropic")


def test_operation_warnings_use_slot_rules(monkeypatch) -> None:
    """Переопределённая операция прогоняет правила `slot_config_warnings`:
    reasoning-модель с коротким таймаутом → timeout_short."""
    settings = load(
        monkeypatch,
        MERGE_MODEL_TYPE="reasoning",
        MERGE_TIMEOUT_SEC="60",
    )
    spec, _sources = SlotSpec.for_operation("merge", settings)
    codes = [code for code, _text in LLMClient.slot_config_warnings(spec)]
    assert "timeout_short" in codes


# --- /health.operations ------------------------------------------------------


def test_operations_health_block_hides_addresses(monkeypatch) -> None:
    """Снимок /health.operations: модель/провайдер/источник, БЕЗ адресов."""
    from app.services.operations import operations_health

    settings = load(monkeypatch, MERGE_MODEL="merge-only-model")
    block = operations_health(settings)
    assert set(block) == set(OPERATION_NAMES)
    assert block["merge"]["model"] == "merge-only-model"
    assert block["merge"]["provider"] == "ollama"
    assert block["merge"]["source"] == "op"
    # LSBN-T-33: рядом с моделью — раздельные бюджеты операции; контекст
    # неизвестен → деградация к прежнему потолку слияния (35000), reasoning=0.
    assert block["merge"]["answer_budget"] == 35000
    assert block["merge"]["reasoning_budget"] == 0
    assert block["merge"]["sent_budget"] == 35000
    assert block["title"]["source"] == "default"  # слой слотов вне цепочки
    assert block["embed"]["source"] == "default"  # EMBED_MODEL не задан
    for snapshot in block.values():
        assert set(snapshot) == {
            "model",
            "provider",
            "source",
            "answer_budget",
            "reasoning_budget",
            "sent_budget",
            "answer_source",
            "reasoning_source",
        }
        assert "base_url" not in snapshot
        assert "http" not in str(snapshot)


# --- журнал: ChatMeta несёт адрес и источник --------------------------------


def test_slot_call_log_fields_carry_base_url_and_source() -> None:
    """`slot_call`/событие отказа несут base_url и config_source из ChatMeta
    (решение №4 брифа: адрес — в журнал, не в /health)."""
    from app.services.llm_client import ChatMeta
    from app.services.worker import _call_log_fields

    meta = ChatMeta(
        slot="summary",
        provider="ollama",
        model="merge-only-model",
        operation="merge",
        model_type="generation",
        budget=1,
        budget_source="explicit",
        prompt_tokens=None,
        completion_tokens=None,
        reasoning_tokens=None,
        had_thinking=False,
        thinking_chars=0,
        finish_reason="stop",
        truncated=False,
        duration_ms=1,
        base_url="http://merge.test:11434",
        config_source="op",
    )
    fields = _call_log_fields(meta)
    assert fields["base_url"] == "http://merge.test:11434"
    assert fields["config_source"] == "op"
