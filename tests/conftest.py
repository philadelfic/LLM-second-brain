"""Общее тестовое окружение.

Верхнеуровневый setdefault выполняется при импорте conftest — строго ДО
импорта `app.main` (модуль создаёт приложение на уровне модуля для uvicorn
и требует обязательных env-переменных).
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

# Валидное окружение по умолчанию для всех тестов.
# Loopback:1 — гарантированно закрытый порт: соединение с «Ollama» падает
# мгновенно (ConnectError), без DNS-таймаутов. Юнит/e2e по умолчанию живут
# в режиме «внешние LLM недоступны» (NFR-3) — это штатная деградация;
# живая Ollama — integration-тесты с отдельным маркером (шаг 3.6),
# успешный же путь тестируется через детерминированный HashEmbedder.
TEST_ENV: dict[str, str] = {
    "EMBEDDING_BASE_URL": "http://127.0.0.1:1",
    "SUMMARY_BASE_URL": "http://127.0.0.1:1",
    "SUMMARY_MODEL": "test-summary-model",
    # LLM-судья дедупа (Фаза 8, Этап 3.1; Фаза 11 — блок judge_*):
    # обязательные как у суммаризатора.
    "JUDGE_BASE_URL": "http://127.0.0.1:1",
    "JUDGE_MODEL": "test-judge-model",
    "MCP_AUTH_TOKEN": "test-secret-token",
    # The env of the OPERATIONS (release 3.10.0, LSBN-S-21): the mode of the
    # slot layer is ONE (`operation`) — the operations own their env and their
    # addresses, the group does not act. The values repeat the group ones (the
    # group env stays in the environment as a leftover — the startup warns
    # about it).
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "SUMMARIZE_MODEL": "test-summary-model",
    "TITLE_BASE_URL": "http://127.0.0.1:1",
    "TITLE_MODEL": "test-summary-model",
    "MERGE_BASE_URL": "http://127.0.0.1:1",
    "MERGE_MODEL": "test-summary-model",
    "SPLIT_BASE_URL": "http://127.0.0.1:1",
    "SPLIT_MODEL": "test-summary-model",
    "CLASSIFY_BASE_URL": "http://127.0.0.1:1",
    "CLASSIFY_MODEL": "test-summary-model",
    "DESCRIBE_BASE_URL": "http://127.0.0.1:1",
    "DESCRIBE_MODEL": "test-summary-model",
    "STRUCTURE_JUDGE_BASE_URL": "http://127.0.0.1:1",
    "STRUCTURE_JUDGE_MODEL": "test-judge-model",
    "EMBED_BASE_URL": "http://127.0.0.1:1",
    "EMBED_MODEL": "qwen3-embedding:8b",
}

for _name, _value in TEST_ENV.items():
    os.environ.setdefault(_name, _value)

# Импорт после выставления окружения: app.main на уровне модуля вызывает
# create_app(), который без обязательных переменных фатален.
from app.config import get_settings
from app.main import create_app
from app.storage.db import init_db
from fakes import clear_seeded_skills


@pytest.fixture(autouse=True)
def test_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, str]]:
    """Чистый кэш настроек, валидное окружение и БД во временной папке."""
    db_path = tmp_path / "notes.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    # BACKUP_DIR — во временную папку: дефолт /data/backups тестовому процессу
    # недоступен (root-owned /data) — backup-петля ловит PermissionError на
    # каждый старт приложения (шум backup_failed + редкий флейк наблюдений;
    # фаза 2, аппрув пула 7). Тесты test_backup.py переопределяют своим
    # monkeypatch.setenv — их значение применяется позже и побеждает.
    backup_dir = tmp_path / "backups"
    monkeypatch.setenv("BACKUP_DIR", str(backup_dir))
    env = {**TEST_ENV, "DB_PATH": str(db_path), "BACKUP_DIR": str(backup_dir)}
    get_settings.cache_clear()
    # LSBN-F-22 (M3): сбросить процессный union-контекст — holder переживает
    # тесты (lifespan миграционных тестов его ставит на свою tmp-базу), а
    # соседним тестам он чужой: search/notes/dedup ходили бы в ту базу.
    # Импорт локально: шапка conftest выше setdefault env (E402 — канон).
    from app.services.migration import refresh_migration_context

    refresh_migration_context(get_settings())
    yield env
    get_settings.cache_clear()


@pytest.fixture
def client(test_env: dict[str, str]) -> Iterator[TestClient]:
    """Клиент к приложению, собранному из тестового окружения.

    Notifier'ы (суммаризации и векторизации) отключены: REST-тесты проверяют
    контракты CRUD и pending-счётчики детерминированно (воркер спит на
    back-off, а не будится сразу при save — иначе после save была бы видна
    первая реальная попытка кодирования и `/health.embedding_ok` флейкал бы;
    то же у `/health.summarizer_ok`).

    Перед стартом приложения снимаем сид skill-создателя (lsb-0007-04):
    свежая БД несёт pending-навык «Create skills», и петля areas воркера
    сразу делает попытку кодирования — в тестах внешние LLM недоступны, и
    `/health.embedding_ok` стал бы False недетерминированно (гонка с первой
    итерацией петли). Маркер сида в `skills_meta` остаётся, поэтому lifespan
    сид не воссоздаёт; тесты заметок/узлов работают с пустым реестром
    навыков, а сам сид проверяет tests/test_skills_announce.py.
    """
    settings = get_settings()
    init_db(settings)  # схема + сид + маркер — до старта приложения
    clear_seeded_skills(settings)  # пустой реестр, маркер на месте
    with TestClient(create_app()) as test_client:
        test_client.app.state.services.notes.set_summary_notifier(None)
        # Вектор-нотификатор — тем же способом: воркер не будится мгновенно
        # при save и pending-состояния читаются детерминированно.
        test_client.app.state.services.notes.set_vector_notifier(None)
        yield test_client


@pytest.fixture
def token(test_env: dict[str, str]) -> str:
    """Тестовый Bearer-токен."""
    return test_env["MCP_AUTH_TOKEN"]