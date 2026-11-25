"""Фоновый дедуп в воркере (Фаза 8, Этап 2.1; Фаза 11, решение №10).

С Фазы 11 (решение №10) воркер — три петли по слотам: embedding-петля
векторизует заметки и создаёт judge-работы (дедуп) в очередь слота judge;
judge-петля (process_judge_pending) ищет косинус-кандидатов и принимает
приговор (LLM-судья или косинус-фоллбек), при признанном дубле создаёт
merge-работу в очередь слота summary; summary-петля (process_merge_pending)
выполняет слияние (merge суммаризатором, ранний обновляется, поздний — trash).

Здесь проверяем: факт вызова поиска кандидатов для каждой довекторизованной
заметки (RecordingDedup), фильтр «только id < note_id» (пара обрабатывается
единожды — защита от зацикливания), пропуск дедупа при отказе векторизации и
связку с реальным DeduplicationService (критерий приёмки Этапа 2.1: после
довекторизации перефраз дал кандидата).

Этап 2.2 (фоллбек без судьи): приговор «дубль» по косинусу DEDUP_SIMILARITY —
merge-промпт суммаризатором (FixedSummarizer/MergeFailingSummarizer), ранний
дубликат обновляется объединённым текстом (ре-векторизация/ре-суммаризация
штатно), поздний — soft delete; отказ слияния оставляет обе заметки, merge-
работа остаётся pending (NFR-3).

Этап 3.2 (судья): косинус — лишь предфильтр, финальный вердикт — за
JudgeService (ScriptedJudge): каждого живого кандидата спрашивают про пару
текстов (text_new = свежая, text_candidate = ранняя), сводится первый
признанный «ДУБЛЬ»; «НЕ ДУБЛЬ» всем — обе живы; отказ судьи (JudgeError) —
judge-работа остаётся pending, повтор по back-off (NFR-3).
"""

from __future__ import annotations

import json
import logging

import pytest
from fakes import (
    FailingEmbedder,
    FixedSummarizer,
    MergeFailingSummarizer,
    HashEmbedder,
    RecordingDedup,
    ScriptedJudge,
    cosine,
)

from app.config import get_settings
from app.services.dedup import DeduplicationService
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.warnings import WarningsService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    # LSBN-T-37 (3.6.3): этот набор проверяет модельный путь выжимки — правило
    # короткого текста здесь выключено; его собственный набор —
    # tests/test_summary_short.py.
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _dedup_records(caplog) -> list:
    """Лог-записи с event=dedup_candidates (поиск кандидатов в judge-петле)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_candidates"
    ]


def test_process_pending_searches_candidates_for_each_note(dim8) -> None:
    """Каждая довекторизованная заметка ищет кандидатов с exclude_id = её id."""
    notes = NoteService(dim8, FailingEmbedder())  # save → pending, без векторов
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    for text in texts:
        notes.save(text)
    dedup = RecordingDedup()  # кандидатов не даёт — проверяем только вызовы
    worker = BackgroundWorker(dim8, HashEmbedder(8), dedup=dedup)
    assert worker.process_pending() == 2  # embedding-петля: вектора + judge-работы
    assert worker.process_judge_pending() == 2  # judge-петля: поиск кандидатов
    assert [call[0] for call in dedup.calls] == [1, 2]
    for exclude_id, vector, _namespace in dedup.calls:
        expected = HashEmbedder(8).embed(texts[exclude_id - 1])
        assert vector == pytest.approx(expected, abs=1e-6)


def test_process_pending_keeps_only_older_candidates(dim8, caplog) -> None:
    """Пара «поздняя ↔ ранняя» обрабатывается единожды: id ≥ note_id отрезаны.

    Фейк возвращает обе заметки-«кандидата» для каждого вызова: при обработке
    id=1 остаётся пусто (оба не раньше), при id=2 — только ранняя (id=1).
    Найденный кандидат логируется (event dedup_candidates) — наблюдаемость
    предфильтра и точка подключения сведения (Этап 2.2).
    """
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    dedup = RecordingDedup(candidates=[(1, 0.95), (2, 0.95)])
    worker = BackgroundWorker(dim8, HashEmbedder(8), dedup=dedup)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    records = _dedup_records(caplog)
    assert len(records) == 1
    assert records[0].note_id == 2
    assert records[0].candidates == [(1, 0.95)]


def test_embedding_failure_skips_dedup(dim8) -> None:
    """Отказ кодирования — 0 векторов, judge-работ нет, до дедупа не доходим."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("заметка без векторизатора")
    dedup = RecordingDedup(candidates=[(0, 0.95)])
    worker = BackgroundWorker(dim8, FailingEmbedder(), dedup=dedup)
    assert worker.process_pending() == 0
    assert worker.process_judge_pending() == 0
    assert dedup.calls == []


def test_worker_builds_dedup_by_default(dim8) -> None:
    """Без DI воркер сам строит реальный DeduplicationService (связка жива)."""
    worker = BackgroundWorker(dim8, HashEmbedder(8))
    assert isinstance(worker._dedup, DeduplicationService)


def test_vectorized_paraphrase_yields_candidates(dim8, caplog) -> None:
    """Критерий приёмки 2.1: после довекторизации перефраз дал кандидата.

    Обе заметки pending → воркер довекторизует партией → у поздней кандидатом
    числится ранняя (cos ≈ 0.94 > DEDUP_CANDIDATE_SIMILARITY 0.80; что обе
    сохранились, а не отсечены, — следствие того, что косинус-дедуп в save
    исчез: решает фоновый конвейер).
    """
    embedder = HashEmbedder(8)
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # save мгновенный
    first = notes.save(texts[0])
    second = notes.save(texts[1])
    assert "duplicated" not in first and "duplicated" not in second
    # Предпосылка: перефраз выше кандидата-порога.
    pair_cos = cosine(embedder.embed(texts[0]), embedder.embed(texts[1]))
    assert pair_cos >= dim8.dedup_candidate_similarity
    worker = BackgroundWorker(dim8, embedder)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
    records = _dedup_records(caplog)
    assert len(records) == 1
    assert records[0].note_id == second["id"]
    assert records[0].candidates == [
        (first["id"], pytest.approx(pair_cos, abs=1e-4))
    ]


# --- сведение дублей (Этап 2.2): merge-промпт, ранний обновлён, поздний в trash


def test_merge_updates_earlier_and_soft_deletes_later(dim8, caplog) -> None:
    """Критерий приёмки 2.2: пара-перефраз (косинус реального дедупа
    0.94 > DEDUP_SIMILARITY 0.92) сводится: merge(sum(ранняя, поздняя))
    уходит в раннюю (pending на ре-векторизацию/ре-суммаризацию),
    поздняя — в trash; повторный прогон не сливает пару второй раз."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # save мгновенный
    notes.save(texts[0])
    notes.save(texts[1])
    merged_text = "Объединённая встреча: 12 сентября, 14:00, Браво."
    summarizer = FixedSummarizer("Фикс-суммари.", merged=merged_text)
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2  # embedding: вектора + judge-работы
        assert worker.process_judge_pending() == 2  # judge: вердикт → merge-работа
        assert worker.process_merge_pending() == 1  # summary: слияние
    # merge вызван ровно один раз, порядок аргументов: (ранняя, поздняя)
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    merged_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merged"
    ]
    assert len(merged_log) == 1
    assert merged_log[0].older_id == 1 and merged_log[0].note_id == 2
    # F-23 п. 7: журнал несёт раунды, модель, число частей.
    assert merged_log[0].rounds == 1
    assert merged_log[0].model == "fake-model"
    assert merged_log[0].parts == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, summary_status, deleted_at "
            "FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # две исходные + часть
    assert rows[0]["text"] == texts[0]  # исходники не переписываются
    assert rows[0]["deleted_at"] is not None  # ранняя — в корзине (F-23 п. 5)
    assert rows[1]["deleted_at"] is not None  # поздняя — тоже
    part = rows[2]
    assert part["text"] == merged_text  # текст живёт в части
    assert part["vector_status"] == "pending"  # векторизация части — фон
    assert part["summary_status"] == "pending"  # суммаризация части — фон
    assert part["deleted_at"] is None
    # воркер догоняет часть, второй пары нет (нет зацикливания)
    assert worker.process_pending() == 1
    assert worker.process_judge_pending() == 1  # дедуп-работа части: кандидатов нет
    assert worker.process_summary_pending() == 1
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT text, vector_status, summary, summary_status, deleted_at "
            "FROM notes WHERE id = 3"
        ).fetchone()
    assert row["text"] == merged_text
    assert row["vector_status"] == "ok" and row["summary_status"] == "ok"
    assert row["summary"] == "Фикс-суммари." and row["deleted_at"] is None
    assert len(summarizer.merge_calls) == 1  # сведение не повторилось


def test_merge_failure_keeps_both_and_retries(dim8, caplog) -> None:
    """Отказ слияния (NFR-3): обе заметки живы, merge-работа остаётся pending
    (back-off очереди держится); после восстановления суммаризатора повтор
    завершает сведение."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = MergeFailingSummarizer()  # merge отказывает, пока fail
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # вердикт → merge-работа
        assert worker.process_merge_pending() == 0  # слияние отказало
    assert len(summarizer.merge_calls) == 1  # попытка слияния была
    warnings = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merge_failed"
    ]
    assert len(warnings) == 1 and warnings[0].older_id == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["vector_status"] == "ok"  # ранняя не тронута
    assert rows[1]["vector_status"] == "ok"  # свежая тоже (merge-работа pending)
    assert all(row["deleted_at"] is None for row in rows)  # обе живы (NFR-3)
    # «чиним» суммаризатор — повтор из очереди доводит сведение до конца
    summarizer.fail = False
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # две исходные + часть
    assert rows[0]["text"] == texts[0]  # исходная ранняя не переписывается
    assert rows[0]["deleted_at"] is not None  # обе исходные — в корзине (F-23)
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == summarizer.merge_result  # текст живёт в части
    assert rows[2]["vector_status"] == "pending"  # и в очереди на догонку
    assert rows[2]["deleted_at"] is None
    assert len(summarizer.merge_calls) == 2  # отказ + успешный повтор


def test_candidate_below_fallback_threshold_keeps_pair(dim8) -> None:
    """Фоллбек без судьи (DI None — тестовый режим): кандидат в зоне
    [DEDUP_CANDIDATE_SIMILARITY, DEDUP_SIMILARITY) — не приговор: слияния
    нет, обе заметки остаются со статусом ok (с судьёй этот кандидат
    разбирается по вердикту — тесты Этапа 3.2 ниже)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.85)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert summarizer.merge_calls == []  # 0.80 ≤ 0.85 < 0.92 — не дубль
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]  # без requeue: векторизованный статус устоял


def test_merge_verdict_uses_dedup_similarity_env(tmp_path, monkeypatch) -> None:
    """Порог вердикта — DEDUP_SIMILARITY (env): 0.99 прижимает кандидата
    0.95 в зону ожидания судьи — слияния нет."""
    for name, value in {
        "DB_PATH": str(tmp_path / "notes.db"),
        "EMBEDDING_DIM": "8",
        "PENDING_RETRY_SEC": "0",
        # LSBN-T-37: модельный путь выжимки, правило короткого текста выключено.
        "SUMMARY_SHORT_TEXT_CHARS": "0",
        "DEDUP_SIMILARITY": "0.99",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    notes = NoteService(settings, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        settings, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert summarizer.merge_calls == []  # 0.92 < 0.95 < 0.99 — зона суда
    get_settings.cache_clear()


def test_merge_skips_when_candidate_vanishes(dim8) -> None:
    """Кандидат ушёл в trash до слияния — пара протухла, сведение отменяется
    без потери данных (свежая остаётся обработанной)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("ранняя заметка про бэкапы")
    notes.save("поздняя заметка про деплои")
    notes.delete(1)  # ранняя стала trash — до векторизации партии
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), summarizer, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 1  # trash не векторизуется
    assert worker.process_judge_pending() == 1  # кандидат протух — сведение нет
    assert summarizer.merge_calls == []  # сведение отменено
    with session(dim8) as conn:
        row = conn.execute(
            "SELECT vector_status, deleted_at FROM notes WHERE id = 2"
        ).fetchone()
    assert row["vector_status"] == "ok" and row["deleted_at"] is None


def test_candidates_without_summarizer_stay_unmerged(dim8) -> None:
    """Без суммаризатора (тестовый режим Фазы 3) сведение невозможно:
    merge-работа остаётся pending, обе заметки живы со статусом ok."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    worker = BackgroundWorker(
        dim8, HashEmbedder(8), None, RecordingDedup(candidates=[(1, 0.95)])
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2  # вердикт → merge-работа
    assert worker.process_merge_pending() == 0  # без суммаризатора слияния нет
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]


# --- судья дедупа (Этап 3.2): вердикт LLM поверх косинус-предфильтра --------


def test_judge_merges_paraphrase_below_cosine_threshold(dim8, caplog) -> None:
    """Критерий приёмки 3.2: перефраз, которого порог «дубля» 0.92 не ловит
    (кандидат с cosine 0.85 в зоне [0.80, 0.92)), судья признаёт дублем —
    сведение: merge в раннюю (ре-векторизация/ре-суммаризация штатно),
    поздняя — trash; логи вердикта и сведения содержат cosine кандидата."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())  # save мгновенный
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([True])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.85)]),
        judge=judge,
    )
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2
        assert worker.process_merge_pending() == 1
    # Судья опрошен парой текстов: text_new = свежая, text_candidate = ранняя.
    assert judge.judge_calls == [(texts[1], texts[0])]
    verdict_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge"
    ]
    assert len(verdict_log) == 1
    assert verdict_log[0].candidate_id == 1
    assert verdict_log[0].cosine == pytest.approx(0.85)
    assert verdict_log[0].verdict is True
    # merge вызвался с (ранняя, поздняя), сведение в логе с cosine 0.85.
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    merged_log = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merged"
    ]
    assert len(merged_log) == 1
    assert merged_log[0].older_id == 1 and merged_log[0].note_id == 2
    assert merged_log[0].cosine == pytest.approx(0.85)
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # две исходные + часть
    assert rows[0]["text"] == texts[0]  # исходники не переписываются
    assert rows[0]["deleted_at"] is not None  # ранняя — в корзине (F-23 п. 5)
    assert rows[1]["deleted_at"] is not None  # поздняя — тоже
    assert rows[2]["text"] == "слитый текст"  # текст живёт в части
    assert rows[2]["vector_status"] == "pending"  # векторизация части — фон
    assert rows[2]["deleted_at"] is None


def test_judge_verdict_keeps_distinct_notes(dim8) -> None:
    """Критерий приёмки 3.2: разные заметки судьёй не сводятся — «НЕ ДУБЛЬ»:
    merge не зовётся, обе живы с 'ok'. Случай проверяет «финальное решение —
    судья, а не косинус»: 0.94 ≥ DEDUP_SIMILARITY — косинус-фоллбек слил бы,
    судья удержал."""
    texts = ["ранняя заметка про бэкапы", "поздняя заметка про деплои"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([False])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    assert worker.process_pending() == 2
    assert worker.process_judge_pending() == 2
    assert judge.judge_calls == [(texts[1], texts[0])]
    assert summarizer.merge_calls == []  # вердикт «НЕ ДУБЛЬ» — сведение нет
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [(row["vector_status"], row["deleted_at"]) for row in rows] == [
        ("ok", None),
        ("ok", None),
    ]  # статусы устояли — без requeue (текст не менялся)


def test_judge_failure_keeps_both_and_retries(dim8, caplog) -> None:
    """Отказ судьи (JudgeError, NFR-3): обе заметки живы, judge-работа
    остаётся pending (back-off очереди держится); после восстановления судьи
    повтор из очереди завершает сведение."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    judge = ScriptedJudge([True], fail=True)
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=judge,
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 1  # id=2 работа остаётся pending
    assert len(judge.judge_calls) == 1  # вопрос был задан до отказа
    warnings = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge_failed"
    ]
    assert len(warnings) == 1 and warnings[0].candidates == [1]
    assert summarizer.merge_calls == []  # до слияния судья не довёл
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["vector_status"] == "ok"  # ранняя не тронута
    assert rows[1]["vector_status"] == "ok"  # свежая тоже (работа pending)
    assert all(row["deleted_at"] is None for row in rows)  # обе живы (NFR-3)
    # «Чиним» судью — повтор из очереди доводит дедуп до сведения.
    judge.fail = False
    assert worker.process_judge_pending() == 1  # повтор pending-работы
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # две исходные + часть
    assert rows[0]["text"] == texts[0]  # исходная ранняя не переписывается
    assert rows[0]["deleted_at"] is not None  # обе исходные — в корзине (F-23)
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == summarizer.merge_result  # текст живёт в части
    assert rows[2]["vector_status"] == "pending"  # и в очереди на догонку
    assert rows[2]["deleted_at"] is None
    assert len(judge.judge_calls) == 2  # отказ + вердикт на повторе


def test_judge_picks_second_candidate_after_first_rejects(dim8) -> None:
    """Кандидаты опрашиваются по убыванию косинуса; «НЕ ДУБЛЬ» первому не
    останавливает опрос — сводится первый признанный (тут — второй)."""
    texts = [
        "ранняя заметка про бэкапы",
        "близкая заметка про бэкапы",
        "свежая заметка про бэкапы снова",
    ]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    # Вызовы идут в порядке обработки: id=2 (против 1), затем id=3
    # (против 1, потом против 2) — очередь точно им соответствует.
    judge = ScriptedJudge([False, False, True])
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        RecordingDedup(candidates=[(1, 0.87), (2, 0.81)]),
        judge=judge,
    )
    assert worker.process_pending() == 3
    assert worker.process_judge_pending() == 3
    assert worker.process_merge_pending() == 1
    assert judge.judge_calls == [
        (texts[1], texts[0]),  # id=2 против id=1: «НЕ ДУБЛЬ»
        (texts[2], texts[0]),  # id=3 против id=1: «НЕ ДУБЛЬ»
        (texts[2], texts[1]),  # id=3 против id=2: «ДУБЛЬ»
    ]
    # Сведение с первым признанным (id=2): merge(ранняя, поздняя).
    assert summarizer.merge_calls == [(texts[1], texts[2])]
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, vector_status, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert rows[0]["text"] == texts[0] and rows[0]["deleted_at"] is None
    assert rows[1]["deleted_at"] is not None  # ранняя пары (id=2) — в корзине
    assert rows[2]["deleted_at"] is not None  # свежая пары (id=3) — тоже
    assert rows[3]["text"] == "слитый текст"  # текст живёт в части (id=4)
    assert rows[3]["vector_status"] == "pending"  # векторизация части — фон
    assert rows[3]["deleted_at"] is None


def test_dedup_judge_failed_event_carries_job_judge(dim8, caplog) -> None:
    """События judge-джобы несут обязательное поле job (FR-1.4)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка judge-джобы")
    notes.save("вторая заметка judge-джобы")
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        FixedSummarizer("С."),
        RecordingDedup(candidates=[(1, 0.94)]),
        judge=ScriptedJudge([True], fail=True),
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 1  # судья отказал — pending
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_judge_failed"
    ]
    assert [record.job for record in events] == ["judge"]


def test_merge_incomplete_defers_pair_with_warning(dim8, caplog) -> None:
    """F-23 п. 6: слияние не набрало полное покрытие за 2 раунда
    (MergeIncompleteError) — пара ОТКЛАДЫВАЕТСЯ: merge-работа снимается
    (зацикливания нет), ОБЕ заметки живы, событие dedup_merge_deferred
    в журнале джоб и открытая запись merge_deferred в warnings."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    notes.save(texts[0])
    notes.save(texts[1])
    summarizer = MergeFailingSummarizer(merged="частичный текст без полноты")
    summarizer.fail = False
    summarizer.incomplete = True
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_pending() == 2
        assert worker.process_judge_pending() == 2  # вердикт → merge-работа
        assert worker.process_merge_pending() == 1  # отложена и снята
    assert len(summarizer.merge_calls) == 1  # ровно один заход (2 раунда внутри)
    deferred = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_merge_deferred"
    ]
    assert len(deferred) == 1 and deferred[0].older_id == 1
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
        warning = conn.execute(
            "SELECT kind, subject_type, subject_id, status, payload "
            "FROM warnings WHERE status = 'open'"
        ).fetchone()
    assert len(rows) == 2  # частей нет — слияние не записано
    assert all(row["deleted_at"] is None for row in rows)  # обе живы (п. 6)
    assert warning is not None
    assert warning["kind"] == "merge_deferred"
    assert warning["subject_type"] == "note" and warning["subject_id"] == 1
    assert '"newer_id": 2' in warning["payload"]
    # Повторный прогон не находит работы: пара отложена, не зацикливается.
    assert worker.process_merge_pending() == 0


def _timeout_merge_summarizer():
    """Фейк: merge падает карантином цикла (таймаут — один раунд, FR-40.14)."""
    from app.services.slot_outcome import SlotOutcome
    from app.services.summary import SummaryError

    class _TimeoutMerge:
        last_attempt_ok: bool | None = None

        def __init__(self) -> None:
            self.merge_calls: list = []

        def merge(self, text_a, text_b, *, title=None):
            self.merge_calls.append((text_a, text_b))
            raise SummaryError(
                "merge: жёсткий таймаут слота",
                outcome=SlotOutcome.TIMEOUT,
                rounds=1,
                stop_reason="timeout",
            )

        def summarize(self, text):
            raise AssertionError("не используется")

        def title(self, text):
            raise AssertionError("не используется")

        def close(self):
            return None

    return _TimeoutMerge()


def test_merge_cycle_quarantine_defers_pair(dim8, caplog) -> None:
    """I-1 (FR-40.14): карантин цикла merge (таймаут — один вызов) — это
    носитель `deferred` (OQ-4): пара ОТКЛАДЫВАЕТСЯ с числами, а не уходит
    в dedup_merge_failed (повтор)."""
    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка таймаута")
    notes.save("вторая заметка таймаута")
    summarizer = _timeout_merge_summarizer()
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        summarizer,
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    _merge_job(worker, dim8, 2, 1)
    with caplog.at_level(logging.WARNING, logger="app"):
        assert worker.process_merge_pending() == 1  # отложена и снята

    deferred = [
        r
        for r in caplog.records
        if getattr(r, "event", None) == "dedup_merge_deferred"
    ]
    assert len(deferred) == 1 and deferred[0].older_id == 1
    assert len(summarizer.merge_calls) == 1  # один раунд — штурма повторов нет
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT deleted_at FROM notes ORDER BY id"
        ).fetchall()
        warning = conn.execute(
            "SELECT payload FROM warnings WHERE status = 'open' "
            "AND kind = 'merge_deferred'"
        ).fetchone()
    assert len(rows) == 2 and all(r["deleted_at"] is None for r in rows)
    payload = json.loads(warning["payload"])
    assert payload["stop_reason"] == "timeout"
    # Повторный прогон не находит работы: пара отложена, не зацикливается.
    assert worker.process_merge_pending() == 0


def test_merge_deferred_warning_carries_loop_numbers(dim8) -> None:
    """M-1 (ревью): payload отложения несёт числа цикла — rounds,
    stop_reason, violation_kind, need, got; удаление любого поля падает."""
    from app.services.summary import MergeIncompleteError
    from app.services.validators import Violation

    notes = NoteService(dim8, FailingEmbedder())
    notes.save("первая заметка чисел")
    notes.save("вторая заметка чисел")

    class _IncompleteMerge:
        last_attempt_ok: bool | None = None

        def merge(self, text_a, text_b, *, title=None):
            raise MergeIncompleteError(
                "merge incomplete after 2 round(s) (rounds_exhausted)",
                rounds=2,
                stop_reason="rounds_exhausted",
                violation=Violation("low_coverage", need=1.0, got=0.62),
            )

        def summarize(self, text):
            raise AssertionError("не используется")

        def title(self, text):
            raise AssertionError("не используется")

        def close(self):
            return None

    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        _IncompleteMerge(),
        warnings=WarningsService(
            dim8, classifier=None, namespaces=NamespaceService(dim8)
        ),
    )
    _merge_job(worker, dim8, 2, 1)
    assert worker.process_merge_pending() == 1
    with session(dim8) as conn:
        warning = conn.execute(
            "SELECT payload FROM warnings WHERE status = 'open' "
            "AND kind = 'merge_deferred'"
        ).fetchone()
    payload = json.loads(warning["payload"])
    assert payload["rounds"] == 2
    assert payload["stop_reason"] == "rounds_exhausted"
    assert payload["violation_kind"] == "low_coverage"
    assert payload["need"] == 1.0
    assert payload["got"] == 0.62


# --- пара одного исходника: барьер merge-пути (LSBN-D-14, 3.6.2) --------------


def _origin_parts(notes: NoteService, count: int) -> list[int]:
    """Части одной нарезки: у всех origin_note_id — id исходника (999)."""
    saved = notes.save_migration_parts(
        999,
        "default",
        [
            (f"часть {index}", f"текст части {index} про бэкапы кластера")
            for index in range(count)
        ],
    )
    return [int(part["id"]) for part in saved["parts"]]


def _merge_job(
    worker: BackgroundWorker, settings, note_id: int, older_id: int
) -> int:
    """Merge-работа в очереди summary — как её ставит judge-петля."""
    worker._create_job(
        "summary", "merge", note_id, payload=json.dumps({"older_id": older_id})
    )
    with session(settings) as conn:
        row = conn.execute(
            # LSBN-S-21: строка задания слияния несёт имя операции (`merge`).
            "SELECT id FROM worker_jobs WHERE slot IN ('summary', 'merge') "
            "AND kind = 'merge' "
            "AND note_id = ? ORDER BY id DESC",
            (note_id,),
        ).fetchone()
    assert row is not None
    return int(row["id"])


def _freeze_job(settings, job_id: int, attempts: int = 5) -> None:
    """Вморозить работу: attention_at IS NOT NULL (исчерпан счётчик попыток)."""
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "UPDATE worker_jobs SET attempts = ?, "
            "attention_at = '2026-01-01T00:00:00Z' WHERE id = ?",
            (attempts, job_id),
        )


def _job_state(settings, job_id: int) -> dict:
    with session(settings) as conn:
        row = conn.execute(
            "SELECT status, attention_at, attempts FROM worker_jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    return dict(row) if row is not None else {}


def _skipped_records(caplog) -> list:
    """Лог-записи event=dedup_skipped (наблюдаемость барьеров слияния)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "dedup_skipped"
    ]


def test_merge_job_of_one_source_is_skipped(dim8, caplog) -> None:
    """Барьер merge-пути (3.6.2): пара одного исходника не сливается.

    Обе заметки — части одной нарезки (общий non-NULL origin_note_id): работа
    снимается без вызова модели (`merge_calls == []`), задача — `done`, в журнале
    `dedup_skipped` с reason="same origin"; обе части живы.
    """
    notes = NoteService(dim8, FailingEmbedder())
    older_id, note_id = _origin_parts(notes, 2)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, note_id, older_id)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == []  # модель не позвана
    assert _job_state(dim8, job_id)["status"] == "done"
    events = _skipped_records(caplog)
    assert len(events) == 1
    assert events[0].reason == "same origin"
    # LSBN-S-21: джоба операции слияния — `merge` (режим слота один).
    assert events[0].job == "merge"
    assert events[0].older_id == older_id and events[0].note_id == note_id
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [row["id"] for row in rows] == [older_id, note_id]  # часть не родилась
    assert all(row["deleted_at"] is None for row in rows)  # обе части живы


def test_merge_job_without_origin_merges_as_before(dim8, caplog) -> None:
    """Обратная совместимость: origin_note_id IS NULL — прежнее поведение."""
    texts = ["первая отложенная заметка", "вторая отложенная заметка"]
    notes = NoteService(dim8, FailingEmbedder())
    for text in texts:
        notes.save(text)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, 2, 1)
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == [(texts[0], texts[1])]
    assert _skipped_records(caplog) == []  # барьер не срабатывает
    assert _job_state(dim8, job_id)["status"] == "done"
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, text, origin_note_id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert len(rows) == 3  # две исходные + часть слияния
    assert rows[0]["origin_note_id"] is None  # обычные заметки без группы
    assert rows[1]["origin_note_id"] is None
    assert rows[0]["deleted_at"] is not None
    assert rows[1]["deleted_at"] is not None
    assert rows[2]["text"] == "слитый текст"
    assert rows[2]["deleted_at"] is None


@pytest.mark.parametrize("part_first", [True, False])
def test_merge_job_mixed_origins_not_blocked(dim8, part_first: bool) -> None:
    """Правило про РАВНЫЕ группы: один NULL, другой non-NULL — не блокируем."""
    notes = NoteService(dim8, FailingEmbedder())
    texts: dict[int, str] = {}
    if part_first:
        part_id = _origin_parts(notes, 1)[0]
        texts[part_id] = "текст части 0 про бэкапы кластера"
        ordinary_id = int(notes.save("обычная заметка про бэкапы")["id"])
        texts[ordinary_id] = "обычная заметка про бэкапы"
    else:
        ordinary_id = int(notes.save("обычная заметка про бэкапы")["id"])
        texts[ordinary_id] = "обычная заметка про бэкапы"
        part_id = _origin_parts(notes, 1)[0]
        texts[part_id] = "текст части 0 про бэкапы кластера"
    older_id, note_id = sorted((part_id, ordinary_id))
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    _merge_job(worker, dim8, note_id, older_id)
    assert worker.process_merge_pending() == 1
    assert summarizer.merge_calls == [(texts[older_id], texts[note_id])]


def test_frozen_merge_job_of_one_source_is_closed(dim8, caplog) -> None:
    """Вмороженная пара одного исходника закрывается при перепроверке.

    `_review_attention_jobs` (без моделей) снимает merge-работу с общим
    non-NULL origin: status='done', attention_at очищен — счётчик attention
    слота summary (`/health.queues`) не считает её вечно, пара не
    «освобождается» и не замерзает снова; обе части живы.
    """
    notes = NoteService(dim8, FailingEmbedder())
    older_id, note_id = _origin_parts(notes, 2)
    summarizer = FixedSummarizer("Фикс-суммари.", merged="слитый текст")
    worker = BackgroundWorker(dim8, HashEmbedder(8), summarizer)
    job_id = _merge_job(worker, dim8, note_id, older_id)
    _freeze_job(dim8, job_id)
    assert worker.attention_count() == 1
    # LSBN-S-21: внимание операции слияния — у операции (`merge`).
    assert worker.slots_health()["merge"]["attention"] == 1
    with caplog.at_level(logging.INFO, logger="app"):
        assert worker.process_merge_pending() == 0  # закрыта перепроверкой
    state = _job_state(dim8, job_id)
    assert state["status"] == "done"
    assert state["attention_at"] is None  # /health и GET /jobs/attention чисты
    assert worker.attention_count() == 0
    assert worker.slots_health()["merge"]["attention"] == 0
    assert summarizer.merge_calls == []  # модель не позвана
    events = _skipped_records(caplog)
    assert len(events) == 1 and events[0].reason == "same origin"
    with session(dim8) as conn:
        rows = conn.execute(
            "SELECT id, deleted_at FROM notes ORDER BY id"
        ).fetchall()
    assert [row["id"] for row in rows] == [older_id, note_id]
    assert all(row["deleted_at"] is None for row in rows)
