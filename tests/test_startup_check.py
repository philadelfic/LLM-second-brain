"""Стартовая проверка LLM-слотов (Фаза 11, решение №5) — main.py lifespan.

Сценарии решения №5: ok → INFO + `last_attempt_ok=True` (/health честен до
первого реального вызова); auth_failed (401/403) → фатально (SystemExit(2),
hint про {SLOT}_API_KEY); unreachable/model_missing (сеть/таймаут/5xx/404/
модель не в списке) → WARN, старт продолжается (NFR-3). Лог-события
provider_check_started / provider_check_result (слот, провайдер, исход).

Два слоя проверки:
- **хелпер** (`_provider_startup_check`) с MockTransport-клиентами слотов —
  детерминированные исходы без сети (401/ok/model_missing);
- **настоящий lifespan** (create_app → init_db → проверка → воркер):
  loopback:1 — сеть недоступна → WARN и рабочий старт; 401-исход (клиент
  `check` подменён на auth_failed — маппинг 401→auth_failed уже покрыт
  тестами LLMClient, пул 2) — SystemExit(2).

Релиз 3.10.0 (LSBN-S-21): режима слота нет — он один (`operation`), и
проверка старта идёт по ОПЕРАЦИЯМ (их клиенты и их адреса), как в режиме
`operation` 3.9.0. Операция без адреса не входит в контур и не проверяется.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging

import httpx
import pytest

from app.config import get_settings
from app.main import _provider_startup_check, create_app
from app.services import Services, build_services
from app.services.llm_client import (
    CHECK_AUTH_FAILED,
    CHECK_OK,
    LLMClient,
    SlotSpec,
)
from app.services.operations import OPERATION_FIELDS, OPERATION_NAMES

# The env of the OPERATIONS: the mode of the slot layer is one (3.10.0), so
# the operations own their addresses. An operation without an address is not a
# part of the contour and is not checked at the startup.
OPERATION_ENV: dict[str, str] = {
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "SUMMARIZE_MODEL": "test-summarize-model",
    "EMBED_BASE_URL": "http://127.0.0.1:1",
    "EMBED_MODEL": "test-embed-model",
}


def operation_env_names() -> set[str]:
    """Имена env операций, кроме `JUDGE_*` (они — имя операции `judge`).

    Общее тестовое окружение ставит адреса ВСЕХ операций — здесь нужен
    контур из трёх (summarize/embed/judge): операция без адреса не входит
    в контур и не проверяется на старте.
    """
    names: set[str] = set()
    for operation in OPERATION_NAMES:
        for field in OPERATION_FIELDS:
            names.add(f"{operation.upper()}_{field.upper()}")
    return {name for name in names if not name.startswith("JUDGE_")}


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings с переопределёнными env (по умолчанию — тестовое окружение)."""
    for name in operation_env_names():
        monkeypatch.delenv(name, raising=False)
    for name, value in {**OPERATION_ENV, **env}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def _ok_handler(model: str):
    """200 с моделью слота в /api/tags → исход ok."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": model}]})

    return handler


def _status_handler(status: int):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text=f"HTTP {status}")

    return handler


def _model_of(settings, operation: str) -> str:
    """The effective model of the operation (the one the check compares)."""
    spec, _sources = SlotSpec.for_operation(operation, settings)
    return spec.model


def _with_mock_operations(settings, **handlers) -> Services:
    """build_services с MockTransport-клиентами ОПЕРАЦИЙ (проверка без сети)."""
    services = build_services(settings)
    clients = dict(services.operation_clients)
    for operation, handler in handlers.items():
        spec, _sources = SlotSpec.for_operation(operation, settings)
        clients[operation] = LLMClient(spec, transport=handler)
    return dataclasses.replace(services, operation_clients=clients)


async def _run_lifespan(app) -> None:
    """Войти и выйти из настоящего lifespan (init_db → проверка → воркер)."""
    context = app.router.lifespan_context(app)
    await context.__aenter__()
    await context.__aexit__(None, None, None)


def _check_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "provider_check_result"
    ]


def _started_records(caplog) -> list:
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "provider_check_started"
    ]


# --- снятый флаг режима: громкий отказ старта (LSBN-S-21) --------------------


def test_the_removed_mode_flag_refuses_the_start(monkeypatch, capsys) -> None:
    """`SLOT_MODEL=legacy` — отказ старта с объяснением (LSBN-S-21).

    Режима слота больше нет: контур со старым флагом не должен молча
    стартовать в другом режиме — он должен сказать, почему не стартует.
    """
    monkeypatch.setenv("SLOT_MODEL", "legacy")
    with pytest.raises(SystemExit) as excinfo:
        create_app()
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "SLOT_MODEL=legacy" in stderr
    assert "3.10.0" in stderr
    assert "legacy" in stderr


@pytest.mark.parametrize("value", ["legacy", "LEGACY", "operation-mode", "1"])
def test_any_other_value_of_the_flag_refuses_the_start(
    monkeypatch, capsys, value: str
) -> None:
    """Любое значение флага, кроме `operation`, — отказ старта."""
    monkeypatch.setenv("SLOT_MODEL", value)
    with pytest.raises(SystemExit) as excinfo:
        create_app()
    assert excinfo.value.code == 2
    assert "not supported" in capsys.readouterr().err


@pytest.mark.parametrize("value", [None, "", "operation"])
def test_the_accepted_values_of_the_flag_do_not_refuse(
    monkeypatch, value: str | None
) -> None:
    """Пустое значение и `operation` — старт проходит (старый compose не падает)."""
    if value is None:
        monkeypatch.delenv("SLOT_MODEL", raising=False)
    else:
        monkeypatch.setenv("SLOT_MODEL", value)
    app = create_app(make_settings(monkeypatch))
    assert app is not None


# --- хелпер проверки: исходы решения №5 --------------------------------------


def test_ok_sets_last_attempt_true_and_logs_info(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler(_model_of(settings, "embed")),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    # ok → INFO + last_attempt_ok=True: /health честен до первого вызова.
    assert services.embedding.last_attempt_ok is True
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True
    assert len(_started_records(caplog)) == 3
    results = _check_records(caplog)
    assert len(results) == 3
    assert all(record.outcome == "ok" for record in results)  # type: ignore[attr-defined]
    # The names of the check are the names of the OPERATIONS (3.10.0).
    assert {record.slot for record in results} == {"embed", "summarize", "judge"}  # type: ignore[attr-defined]
    assert {record.provider for record in results} == {"ollama"}  # type: ignore[attr-defined]
    # INFO-лог с деталями слота (слот, провайдер, модель, ключ задан/нет).
    embed = next(r for r in results if r.slot == "embed")  # type: ignore[attr-defined]
    assert embed.model == _model_of(settings, "embed")  # type: ignore[attr-defined]
    assert embed.api_key is False  # type: ignore[attr-defined]
    assert embed.levelno == logging.INFO  # type: ignore[attr-defined]


def test_the_check_walks_only_the_operations_in_use(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Приёмочный критерий П6: проверка обходит ТОЛЬКО операции в работе.

                Операция в работе — включена и имеет адрес. Операция без
                адреса (у выключенной — тоже) не входит в контур: её не
                проверяют (иначе — шумный WARN об операции, которую контур не
                зовёт). Второй критерий: никаких групповых клиентов — имена
                проверки есть только имена ОПЕРАЦИЙ.
    """
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler(_model_of(settings, "embed")),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    checked = {record.slot for record in _check_records(caplog)}  # type: ignore[attr-defined]
    # Проверены ровно те операции, у которых есть адрес (в контуре).
    in_use = {
        operation
        for operation in OPERATION_NAMES
        if SlotSpec.for_operation(operation, settings)[0].base_url.strip()
    }
    assert checked == in_use
    assert checked  # контур не пуст — проверка состоялась
    # Имён операций без адреса в проверке нет.
    for operation in OPERATION_NAMES:
        if operation not in in_use:
            assert operation not in checked
    # Имён слотов-ГРУПП в проверке нет (группы ушли с их слоем).
    for group in ("embedding", "summary", "decision"):
        assert group not in checked


def test_auth_failed_is_fatal_with_slot_hint(
    monkeypatch, caplog: pytest.LogCaptureFixture, capsys
) -> None:
    """401/403 → фатальный отказ старта: SystemExit(2) + hint про {SLOT}_API_KEY."""
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_status_handler(401),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        with pytest.raises(SystemExit) as excinfo:
            asyncio.run(_provider_startup_check(services))
    assert excinfo.value.code == 2
    stderr = capsys.readouterr().err
    assert "EMBED_API_KEY" in stderr
    # Исход зафиксирован в логе (аудит) до фатального отказа.
    results = _check_records(caplog)
    assert results and any(
        getattr(record, "outcome", None) == "auth_failed"
        and getattr(record, "slot", None) == "embed"
        for record in results
    )


def test_unreachable_warns_and_continues(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Сеть/таймаут → WARN, старт продолжается (NFR-3): исключения нет.

    Настоящие клиенты на loopback:1 (guaranteed refused) — исход
    unreachable для всех трёх проверяемых операций; приёмка пула 4 (уточнение
    брифа §1.5): last_attempt_ok не трогается — семантика NFR-4 «исход
    последней РЕАЛЬНОЙ попытки», стартовый GET живости не считается;
    деградация видна в WARN-логах старта, первый реальный вызов поставит
    False/True сам.
    """
    settings = make_settings(monkeypatch)  # TEST_ENV: все адреса на 127.0.0.1:1
    services = build_services(settings)
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))  # не бросает
    results = _check_records(caplog)
    assert len(results) == 3
    assert {record.outcome for record in results} == {"unreachable"}  # type: ignore[attr-defined]
    assert all(
        record.levelno == logging.WARNING for record in results
    )  # type: ignore[attr-defined]
    assert services.embedding.last_attempt_ok is None
    assert services.summary.last_attempt_ok is None
    assert services.judge.last_attempt_ok is None


def test_model_missing_warns_and_continues(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Модели слота нет в /api/tags → WARN (ловим опечатку), не фатально."""
    settings = make_settings(monkeypatch)
    services = _with_mock_operations(
        settings,
        embed=_ok_handler("совсем-другая-модель"),
        summarize=_ok_handler(_model_of(settings, "summarize")),
        judge=_ok_handler(_model_of(settings, "judge")),
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    embed = [
        record
        for record in _check_records(caplog)
        if getattr(record, "slot", None) == "embed"
    ]
    assert embed and embed[0].outcome == "model_missing"
    assert services.embedding.last_attempt_ok is None
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True


def test_di_assembly_without_slot_clients_is_noop(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """DI-сборка без клиентов слотов (фейковые сервисы):
    проверка — заглушка ok, ни сети, ни событий (бриф §3)."""
    settings = make_settings(monkeypatch)
    services = dataclasses.replace(
        build_services(settings),
        operation_clients={},
    )
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_provider_startup_check(services))
    assert _check_records(caplog) == []
    assert _started_records(caplog) == []


# --- настоящий lifespan: порядок init_db → проверка → воркер -------------------


def test_lifespan_unreachable_warns_and_starts(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Сеть недоступна (loopback:1): WARN по операциям, сервис стартует."""
    app = create_app(make_settings(monkeypatch))
    with caplog.at_level(logging.INFO, logger="app"):
        asyncio.run(_run_lifespan(app))
    events = {getattr(record, "event", None) for record in caplog.records}
    assert "provider_check_started" in events
    assert "provider_check_result" in events
    assert "startup" in events  # «service started» — старт продолжился
    assert {record.outcome for record in _check_records(caplog)} == {  # type: ignore[attr-defined]
        "unreachable"
    }


def test_lifespan_auth_failed_is_fatal(monkeypatch, capsys) -> None:
    """lifespan: auth_failed операции → SystemExit(2) с hint.

    Маппинг 401/403 → auth_failed покрыт тестами клиента (пул 2);
    здесь проверяется проводка lifespan: фатальный исход роняет старт.
    """
    monkeypatch.setattr(LLMClient, "check", lambda self: CHECK_AUTH_FAILED)
    app = create_app(make_settings(monkeypatch))
    with pytest.raises(SystemExit) as excinfo:
        asyncio.run(_run_lifespan(app))
    assert excinfo.value.code == 2
    assert "_API_KEY" in capsys.readouterr().err


def test_lifespan_ok_initializes_health(monkeypatch) -> None:
    """ok по операциям → last_attempt_ok=True у сервисов сразу при старте.

    check подменён на постоянный ok (детальные исходы покрыты тестами
    клиента, пул 2) — здесь проводка lifespan: /health-носители
    инициализируются до первого реального вызова.
    """
    monkeypatch.setattr(LLMClient, "check", lambda self: CHECK_OK)
    app = create_app(make_settings(monkeypatch))
    asyncio.run(_run_lifespan(app))
    services = app.state.services
    assert services.embedding.last_attempt_ok is True
    assert services.summary.last_attempt_ok is True
    assert services.judge.last_attempt_ok is True
