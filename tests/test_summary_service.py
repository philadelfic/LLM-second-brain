"""SummaryService (Фаза 4, шаг 1; Фаза 11 — транспорт через LLMClient).

Контракт chat слота summary: ollama — POST /api/chat (пейлоад прежний
МИНУС keep_alive — байт-в-байт), openai — /v1/chat/completions; режим «Б».
Юнит-тесты через httpx.MockTransport — без сети; живой слот summary —
интеграционные (маркер `integration`). Контракты: ARCH §4.7
(промпт/параметры), REQUIREMENTS §5.5 (thinking не ограничивается; пустой
content = отказ), промпты — из реестра (решение №7).
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services.llm_client import CONNECT_TIMEOUT_SEC_OLLAMA
from app.services.parts_contract import MERGE_COVERAGE_MIN, merge_coverage
from app.services.prompts import SPLIT_PARTS_DELIMITER, PromptRegistry
from app.services.slot_outcome import SlotOutcome
from app.services.summary import (
    MergeIncompleteError,
    SummaryError,
    SummaryService,
)


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings с переопределёнными env (по умолчанию — тестовое окружение)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def ok_body(content: str = "Краткое содержание одним предложением.") -> dict:
    """Штатный ответ /api/chat (поле thinking присутствует — отбрасывается)."""
    return {
        "model": "lfm2.5:latest",
        "created_at": "2026-08-29T12:00:00Z",
        "message": {
            "role": "assistant",
            "content": content,
            "thinking": "рассуждаем о тексте заметки очень долго",
        },
        "done": True,
    }


class Recorder:
    """Транспорт-лог: считает запросы, раздаёт scripted-ответы по очереди."""

    def __init__(self, actions: list) -> None:
        self.actions = actions  # httpx.Response | Exception, по одной на вызов
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        action = self.actions.pop(0) if len(self.actions) > 1 else self.actions[0]
        if isinstance(action, Exception):
            raise action
        return action

    @property
    def calls(self) -> int:
        return len(self.requests)


def make_service(settings, actions: list, registry=None) -> tuple[SummaryService, Recorder]:
    recorder = Recorder(actions)
    service = SummaryService(
        settings,
        transport=httpx.MockTransport(recorder.handler),
        registry=registry,
    )
    return service, recorder


def last_payload(recorder: Recorder) -> dict:
    return json.loads(recorder.requests[0].read().decode())


NOTE = (
    "Интеграция офиса: ретроспектива продукта назначена на 12 сентября 2026, "
    "14:00, переговорная Браво; в фолоумапе — обновление роадстрана до осени."
)


# --- успешный путь ----------------------------------------------------------


def test_summarize_returns_content(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    result = service.summarize(NOTE)
    assert result.text == "Краткое содержание одним предложением."
    assert service.last_attempt_ok is True
    service.close()


def test_last_attempt_ok_none_before_attempts(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service.last_attempt_ok is None  # health не врёт до первых данных
    service.close()


def test_thinking_field_is_discarded(monkeypatch) -> None:
    """Режим «Б»: reasoning в БД не попадает — возвращается только content."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    summary = service.summarize(NOTE)
    assert "рассуждаем" not in summary.text
    assert summary.text == ok_body()["message"]["content"]


def test_content_stripped(monkeypatch) -> None:
    """Пробелы/переводы строк вокруг content аккуратно срезаются."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("  предложение. \n"))]
    )
    assert service.summarize(NOTE).text == "предложение."


# --- контраст запроса (ARCH §4.7) --------------------------------------------


def test_request_url_path_and_model(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    request = recorder.requests[0]
    assert request.url.path == "/api/chat"
    # LSBN-S-21: адрес и модель операции summarize (env SUMMARIZE_*).
    assert str(request.url).startswith(settings.summarize_base_url)
    payload = last_payload(recorder)
    assert payload["model"] == settings.summarize_model


def test_messages_system_prompt_has_new_wording(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    payload = last_payload(recorder)
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert "1–2 short, dense sentences" in messages[0]["content"]
    assert "no more than 150 characters in total" in messages[0]["content"]
    assert "in the language of the note" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": NOTE}


def test_stream_disabled_and_generation_params(monkeypatch) -> None:
    # LSBN-E-2 (P-03): контракт тела запроса — в режиме `capped`.
    settings = make_settings(monkeypatch, SUMMARIZE_BUDGET_MODE="capped")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    payload = last_payload(recorder)
    assert payload["stream"] is False
    # №49: дефолт кода — авто (0); при неизвестном контексте действует прежний
    # потолок v3.1.0 (legacy 35000) — поведение не изменилось.
    assert settings.summarize_num_predict is None
    assert payload["options"]["num_predict"] == 35000
    assert payload["options"]["temperature"] == 0.1
    assert "keep_alive" not in payload  # решение №6: моделью управляет сервер


def test_ollama_payload_bytes_minus_keep_alive(monkeypatch) -> None:
    """Ollama-пейлоад прежний МИНУС keep_alive — байт-в-байт (решение №6).

    Ключи и их порядок ровно как в v2.0 (model, messages, stream,
    num_predict, temperature), поле keep_alive снято; think при незаданном
    флаге операции не отправляется.
    """
    settings = make_settings(monkeypatch, SUMMARIZE_BUDGET_MODE="capped")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    expected = {
        "model": settings.summarize_model,
        "messages": [
            {"role": "system", "content": PromptRegistry().summary_system},
            {"role": "user", "content": NOTE},
        ],
        "stream": False,
        "options": {
            "num_predict": 35000,
            "temperature": 0.1,
            # LSBN-E-2 (P-04): окно объявлено всегда — умолчание кода.
            "num_ctx": 32768,
        },
    }
    assert recorder.requests[0].read() == json.dumps(
        expected, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_think_false_payload_bytes_minus_keep_alive(monkeypatch) -> None:
    """SUMMARY_THINK=false: прежний пейлоад с "think": false в конце
    (минус keep_alive) — байт-в-байт (решение №6)."""
    # LSBN-S-21: флаг think операции `summarize` — env `SUMMARIZE_THINK`.
    # LSBN-E-2 (P-03): контракт тела запроса — в режиме `capped`.
    settings = make_settings(
        monkeypatch, SUMMARIZE_THINK="false", SUMMARIZE_BUDGET_MODE="capped"
    )
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert settings.summarize_think is False
    service.summarize(NOTE)
    expected = {
        "model": settings.summarize_model,
        "messages": [
            {"role": "system", "content": PromptRegistry().summary_system},
            {"role": "user", "content": NOTE},
        ],
        "stream": False,
        "options": {
            "num_predict": 35000,
            "temperature": 0.1,
            # LSBN-E-2 (P-04): окно объявлено всегда — умолчание кода.
            "num_ctx": 32768,
        },
        "think": False,
    }
    assert recorder.requests[0].read() == json.dumps(
        expected, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_system_prompt_taken_from_registry(tmp_path, monkeypatch) -> None:
    """Промпт — из реестра (решение №7): непустой файл побеждает встроенный
    и уходит в запрос (user-шаблоны — зашитые константы реестра)."""
    custom = "Кастомный промпт пересказа: одна ёмкая фраза."
    (tmp_path / "summary_system.txt").write_text(custom, encoding="utf-8")
    settings = make_settings(monkeypatch)
    service, recorder = make_service(
        settings,
        [httpx.Response(200, json=ok_body())],
        registry=PromptRegistry(tmp_path),
    )
    service.summarize(NOTE)
    assert last_payload(recorder)["messages"][0]["content"] == custom
    service.close()


def test_think_absent_by_default(monkeypatch) -> None:
    """Флаг think не задан (дефолт операции): поля think в запросе нет (§5.5)."""
    settings = make_settings(monkeypatch)
    assert settings.summarize_think is None
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    assert "think" not in last_payload(recorder)


def test_think_false_explicit_when_disabled(monkeypatch) -> None:
    """SUMMARIZE_THINK=false: в вызов идёт явное "think": false (ARCH §4.7)."""
    settings = make_settings(monkeypatch, SUMMARIZE_THINK="false")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert settings.summarize_think is False
    service.summarize(NOTE)
    assert last_payload(recorder)["think"] is False


def test_read_timeout_from_env(monkeypatch) -> None:
    """SUMMARIZE_TIMEOUT_SEC задаёт клиентский read-таймаут операции (§8)."""
    settings = make_settings(monkeypatch, SUMMARIZE_TIMEOUT_SEC="7")
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service._llm.spec.read_timeout == 7.0
    assert service._llm._client.timeout.connect == CONNECT_TIMEOUT_SEC_OLLAMA == 2.0
    service.close()


# --- транспарентность: сервис = транспорт, лимит — в точке сохранения -------


def test_service_returns_content_as_is(monkeypatch) -> None:
    """Сам сервис content не режет: валидный ответ (≤ MAX_SUMMARY_CHARS —
    валидатор 3.10.0) возвращается дословно, без двойной обрезки; жёсткий
    лимит саммари стоит в точке сохранения — воркер зовёт summary.cap_summary
    (worker.process_summary_pending; предохранитель P-15b — отдельная
    поверхность). Ответ длиннее лимита — нарушение цикла ремонта, не обрезка
    (tests/test_summary_repair.py)."""
    settings = make_settings(monkeypatch)
    near_limit_content = "д" * (settings.max_summary_chars - 1)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body(near_limit_content))]
    )
    assert service.summarize(NOTE).text == near_limit_content
    service.close()


# --- отказы: HTTP, формат, пустой content -------------------------------------


def test_http_error_raises_without_retry(monkeypatch) -> None:
    """HTTP-ошибка — отказ; ретраев нет (повод — back-off воркера)."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(500, text="boom")])
    with pytest.raises(SummaryError, match="HTTP 500"):
        service.summarize(NOTE)
    assert recorder.calls == 1
    assert service.last_attempt_ok is False


def test_non_json_response_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, text="<html/>")])
    with pytest.raises(SummaryError, match="не-JSON"):
        service.summarize(NOTE)


def test_raw_quotes_survive_the_delimiter_contract(monkeypatch) -> None:
    """Контракт ответа операции merge — свободный текст (LSBN-S-11).

    «Сырые» кавычки в тексте — обычный текст: ни JSON, ни репар; части
    разбираются по строке-разделителю, текст не портится.
    """
    flint_shaped = (
        'Купил "молоко" и "хлеб" по дороге домой\n'
        f"{SPLIT_PARTS_DELIMITER}\n"
        'По пути домой зашёл в магазин — взял "молоко" и "хлеб"'
    )
    service, _ = make_service(
        make_settings(monkeypatch),
        [httpx.Response(200, json={"message": {"content": flint_shaped}, "done": True})],
    )
    result = service.merge(TEXT_A, TEXT_B)
    assert [part.text for part in result.parts] == [
        'Купил "молоко" и "хлеб" по дороге домой',
        'По пути домой зашёл в магазин — взял "молоко" и "хлеб"',
    ]


def test_an_answer_without_parts_is_repaired_then_refused(monkeypatch) -> None:
    """Ответ без частей (только строка-разделитель) — нарушение `no_parts`
    цикла ремонта (3.10.0: пустой/неразобранный ответ ремонтируется в треде,
    oq-resolutions; LSBN-S-21: структурный отказ — это ответ без единой
    части). Без прогресса за `max_rounds` — MergeIncompleteError."""
    service, _ = make_service(
        make_settings(monkeypatch),
        [
            httpx.Response(
                200, json={"message": {"content": SPLIT_PARTS_DELIMITER}, "done": True}
            )
        ],
    )
    with pytest.raises(MergeIncompleteError, match="merge incomplete"):
        service.merge(TEXT_A, TEXT_B)


def test_non_object_json_raises(monkeypatch) -> None:
    """Малформация ответа (не объект) — отказ клиента слота (§5.5):
    content из такого ответа не извлечь — отказ, не суммари."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=[1, 2])])
    with pytest.raises(SummaryError, match="nothing saved"):
        service.summarize(NOTE)


def test_missing_message_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json={"done": True})])
    with pytest.raises(SummaryError, match="nothing saved"):
        service.summarize(NOTE)


def _empty_body(content: str) -> dict:
    """Ответ без поля thinking: честный «пустой ответ» (LSBN-T-33 —
    пустой content при НЕПУСТОМ thinking классифицируется иначе)."""
    body = ok_body(content)
    body["message"] = {"role": "assistant", "content": content}
    return body


def test_empty_content_is_treated_as_failure(monkeypatch) -> None:
    """Страховка §5.5: пустой content = отказ, не суммари."""
    for content in ("", "   \n\t"):
        settings = make_settings(monkeypatch)
        service, _ = make_service(
            settings, [httpx.Response(200, json=_empty_body(content))]
        )
        with pytest.raises(SummaryError, match="nothing saved"):
            service.summarize(NOTE)
        assert service.last_attempt_ok is False


def test_empty_content_with_thinking_is_empty(monkeypatch) -> None:
    """Release 3.10.0 (P-13, spec 6.7): content пуст при `stop` и thinking —
    это `empty` (нарушение `empty_with_thinking`, ремонт в треде волны 3),
    а не «съеденный бюджет»: ремонт в треде, без прогресса — карантин
    цикла (no_progress); исход — по `outcome_for`."""
    from app.services.slot_outcome import SlotOutcome

    settings = make_settings(monkeypatch, SUMMARIZE_BUDGET_MODE="capped")
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body(""))]
    )
    with pytest.raises(SummaryError, match="nothing saved") as exc_info:
        service.summarize(NOTE)
    assert exc_info.value.outcome is SlotOutcome.OFF_CONTRACT
    assert exc_info.value.stop_reason == "no_progress"
    assert exc_info.value.violation is not None
    assert exc_info.value.violation.kind == "empty_with_thinking"
    assert service.last_attempt_ok is False


def test_non_string_content_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json={"message": {"content": 42}})]
    )
    with pytest.raises(SummaryError, match="nothing saved"):
        service.summarize(NOTE)


# --- транспортные отказы ------------------------------------------------------


def test_connection_refused_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.ConnectError("refused")])
    with pytest.raises(SummaryError, match="недоступен"):
        service.summarize(NOTE)
    assert recorder.calls == 1


def test_read_timeout_raises(monkeypatch) -> None:
    """Таймаут > SUMMARIZE_TIMEOUT_SEC — отказ (бюджет времени не бесконечен)."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.ReadTimeout("медленно", request=None)])
    with pytest.raises(SummaryError, match="(timeout)"):
        service.summarize(NOTE)


# --- вход --------------------------------------------------------------------


def test_empty_note_text_value_error(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    for text in ("", "   "):
        with pytest.raises(ValueError, match="пустой"):
            service.summarize(text)
    assert recorder.calls == 0  # в сеть ни разу не пошли

# --- merge: слияние дубликатов списком частей (Фаза 8, 2.2; LSBN-F-23) -------


TEXT_A = "Купил молоко и хлеб по дороге домой."
TEXT_B = "По пути домой зашёл в магазин — взял молоко и хлеб."
# Накрывающий исходники текст (проверка полноты F-23 по значимым токенам).
MERGED = (
    "Купил молоко и хлеб по дороге домой; по пути домой зашёл в магазин — "
    "взял молоко и хлеб."
)


def parts_body(*parts: tuple[str, str]) -> dict:
    """Штатный ответ слияния: свободный текст, части разделены строкой
    `=== PART ===` (контракт `parts-by-delimiter`, 3.9.0 LSBN-S-12).

    Названий в ответе нет: их ставит код (первая часть сохраняет название
    ранней заметки, остальные ждут очередь `title`).
    """
    return ok_body(
        f"\n{SPLIT_PARTS_DELIMITER}\n".join(text for _title, text in parts)
    )


COVERING = [("Молоко и хлеб", MERGED)]


def test_merge_returns_parts(monkeypatch) -> None:
    """Успешное слияние (F-23 п. 1): ответ — список частей со своими title."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=parts_body(*COVERING))])
    merged = service.merge(TEXT_A, TEXT_B, title="Молоко и хлеб")
    assert [(p.title, p.text) for p in merged.parts] == COVERING
    assert merged.rounds == 1  # дозапрос не понадобился
    assert merged.meta.operation == "merge"
    assert len(merged.metas) == 1
    assert service.last_attempt_ok is True
    service.close()


def test_merge_system_prompt_and_marked_texts(monkeypatch) -> None:
    """Merge-промпт (F-23): контракт списка частей с лимитом; оба текста в
    одном user-сообщении, помечены и в порядке «ранняя → поздняя»."""
    settings = make_settings(monkeypatch, MERGE_BUDGET_MODE="capped")
    service, recorder = make_service(
        settings, [httpx.Response(200, json=parts_body(*COVERING))]
    )
    service.merge(TEXT_A, TEXT_B)
    payload = last_payload(recorder)
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert "two versions of the same note" in messages[0]["content"]
    assert "state each fact once" in messages[0]["content"]
    assert "do not add anything of your own" in messages[0]["content"]
    # контракт F-23: части по строке-разделителю, лимит части = мягкий
    # лимит заметки (из настроек сборки — LSBN-T-26)
    assert SPLIT_PARTS_DELIMITER in messages[0]["content"]
    assert f"{get_settings().max_note_chars}-character note limit" in messages[0]["content"]
    # числового бюджета вывода в промпте нет: потолок держит код, не модель
    assert "35000" not in messages[0]["content"]
    # оба текста в ОДНОМ user-сообщении: ранний — TEXT 1, поздний — TEXT 2;
    # в конце — подсказка о размере и минимальном числе частей (LSBN-D-13)
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith(
        "TEXT 1:\n" + TEXT_A + "\n\nTEXT 2:\n" + TEXT_B
    )
    expected_parts = -(-(len(TEXT_A) + len(TEXT_B)) // settings.max_note_chars)
    assert "SIZE:" in messages[1]["content"]
    assert f"at least {expected_parts} part" in messages[1]["content"]
    # rest — как у summarize (та же модель и параметры, ARCH §4.7)
    assert payload["model"] == settings.merge_model
    assert payload["stream"] is False
    assert settings.merge_num_predict == 0  # №49: дефолт кода — авто
    assert payload["options"]["num_predict"] == 35000  # legacy-потолок слияния
    service.close()


def test_merge_long_part_triggers_followup(monkeypatch) -> None:
    """Часть длиннее лимита (F-23 п. 2): ОДИН дозапрос в ТОМ ЖЕ ТРЕДЕ
    (3.10.0, FR-40.1 — ровно четыре сообщения), претензия называет номер
    части и лимит; максимум 2 раунда."""
    settings = make_settings(monkeypatch)
    long_text = "ф" * (get_settings().max_note_chars + 70)
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=parts_body(("Длинная часть", long_text))),
            httpx.Response(200, json=parts_body(*COVERING)),
        ],
    )
    merged = service.merge(TEXT_A, TEXT_B, title="Молоко и хлеб")
    assert recorder.calls == 2  # раунд 1 + дозапрос, третьего нет
    assert merged.rounds == 2
    assert [(p.title, p.text) for p in merged.parts] == COVERING
    assert len(merged.metas) == 2
    # дозапрос: system, user с исходниками, assistant с ответом раунда 1,
    # user с претензией валидатора
    second = json.loads(recorder.requests[1].read().decode())
    messages = second["messages"]
    assert len(messages) == 4
    assert messages[1]["content"].startswith("TEXT 1:\n" + TEXT_A)
    assert messages[2]["role"] == "assistant"
    assert long_text in messages[2]["content"]
    assert messages[3]["role"] == "user"
    assert (
        f"лимит {get_settings().max_note_chars}, раздели" in messages[3]["content"]
    )
    assert service.last_attempt_ok is True
    service.close()


def test_merge_incomplete_after_two_rounds_deferred(monkeypatch) -> None:
    """Полнота (F-23 п. 4): части теряют содержание исходников — дозапрос;
    два раунда не помогли — MergeIncompleteError (пара откладывается,
    молчаливое обрезание запрещено)."""
    settings = make_settings(monkeypatch)
    lossy = [("Молоко", "Купил молоко.")]  # хлеб/магазин/даты потеряны
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=parts_body(*lossy)),
            httpx.Response(200, json=parts_body(*lossy)),
        ],
    )
    with pytest.raises(MergeIncompleteError, match="merge incomplete"):
        service.merge(TEXT_A, TEXT_B)
    assert recorder.calls == 2  # ровно два раунда
    assert service.last_attempt_ok is False
    service.close()


def test_merge_parts_within_limit_passed_through(monkeypatch) -> None:
    """Части в лимите отдаются как есть, без следов усечения (части
    накрывают исходники — проверка полноты п. 4 проходит с первого раунда)."""
    settings = make_settings(monkeypatch)
    covering = (
        ("Молоко", "Купил молоко и хлеб по дороге домой."),
        ("Магазин", "По пути домой зашёл в магазин — взял молоко и хлеб."),
    )
    service, _ = make_service(
        settings,
        [httpx.Response(200, json=parts_body(*covering))],
    )
    merged = service.merge(TEXT_A, TEXT_B)
    assert [p.text for p in merged.parts] == [c[1] for c in covering]
    assert all("truncated" not in p.text for p in merged.parts)
    service.close()


def test_merge_off_contract_structure_is_summary_error(monkeypatch) -> None:
    """HTTP-отказ, пустой content и не-JSON тело — SummaryError: повтор по
    back-off, не дозапрос. Ответ без единой части (только строка-разделитель)
    — нарушение `no_parts` цикла ремонта (3.10.0: пустой/неразобранный ответ
    ремонтируется в треде, oq-resolutions); без прогресса —
    MergeIncompleteError, пара откладывается."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(500, text="boom")])
    with pytest.raises(SummaryError, match="HTTP 500"):
        service.merge(TEXT_A, TEXT_B)
    assert recorder.calls == 1
    assert service.last_attempt_ok is False

    service, _ = make_service(
        make_settings(monkeypatch), [httpx.Response(200, json=_empty_body(""))]
    )
    with pytest.raises(MergeIncompleteError, match="merge incomplete after"):
        service.merge(TEXT_A, TEXT_B)

    service, _ = make_service(
        make_settings(monkeypatch), [httpx.Response(200, text="<html/>")]
    )
    with pytest.raises(SummaryError, match="не-JSON"):
        service.merge(TEXT_A, TEXT_B)

    service, _ = make_service(
        make_settings(monkeypatch),
        [httpx.Response(200, json=ok_body(SPLIT_PARTS_DELIMITER))],
    )
    with pytest.raises(MergeIncompleteError, match="merge incomplete"):
        service.merge(TEXT_A, TEXT_B)


def test_merge_empty_argument_value_error(monkeypatch) -> None:
    """Пустой текст одной из заметок — ValueError до вызова Ollama."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(
        settings, [httpx.Response(200, json=parts_body(*COVERING))]
    )
    for pair in (("", TEXT_B), ("   ", TEXT_B), (TEXT_A, ""), (TEXT_A, "  ")):
        with pytest.raises(ValueError, match="пустая"):
            service.merge(*pair)
    assert recorder.calls == 0  # в сеть ни разу не пошли
    service.close()


def test_merge_title_capped_to_five_words(monkeypatch) -> None:
    """Название первой части — название ранней заметки, срезанное до 5 слов.

    В контракте `parts-by-delimiter` названий в ответе нет: их ставит код
    (прецедент title-догена: обрезка — код, валидация — точка записи).
    """
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings,
        [httpx.Response(200, json=parts_body(("одно два три четыре пять шесть", MERGED)))],
    )
    merged = service.merge(TEXT_A, TEXT_B, title="одно два три четыре пять шесть")
    assert merged.parts[0].title == "одно два три четыре пять"
    service.close()


def test_merge_coverage_fraction() -> None:
    """merge_coverage: нормализованное покрытие исходников частями — 1.0 на
    копии, ниже MERGE_COVERAGE_MIN на потере содержания."""
    assert merge_coverage(TEXT_A + "\n" + TEXT_B, [MERGED]) == 1.0
    assert merge_coverage(TEXT_A + "\n" + TEXT_B, ["Купил молоко."]) < MERGE_COVERAGE_MIN
    assert merge_coverage("ок да", ["что-то совсем другое"]) == 1.0  # нет значимых токенов


# --- C-1: the empty runaway stays a refusal (invariant I-13) -------------------


@pytest.mark.parametrize("thinking", [None, "долго рассуждал о заметке"])
def test_empty_runaway_is_a_summary_error(monkeypatch, thinking) -> None:
    """C-1: `length` + empty content in `unlimited` is a SummaryError.

    Without the fix the service returned `text=''` with `stop_reason='runaway'`
    and the worker saved an empty summary with the status `ok` (the review's
    reproduction). The exception keeps the base contract for the not-yet
    migrated callers: the note stays `pending`, no `UPDATE notes` is issued.
    """
    settings = make_settings(monkeypatch, SUMMARIZE_BUDGET_MODE="unlimited")
    body = {
        "model": "lfm2.5:latest",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "length",
    }
    if thinking is not None:
        body["message"]["thinking"] = thinking
    service, _ = make_service(settings, [httpx.Response(200, json=body)])
    with pytest.raises(SummaryError) as excinfo:
        service.summarize(NOTE)
    assert excinfo.value.outcome == SlotOutcome.TIMEOUT  # outcome_for("runaway")
    assert excinfo.value.meta is not None
    assert excinfo.value.meta.stop_reason == "runaway"
    assert service.last_attempt_ok is False
    service.close()
