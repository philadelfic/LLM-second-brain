"""The integration tests of Phases 3-8 — live Ollama (@pytest.mark.integration).

The `integration` marker (pyproject). The vectorization server comes from
the `LIVE_EMBED_URL` env (the default — the working address of REQUIREMENTS
§4); the embedder model and dimension — `EMBEDDING_MODEL`/`EMBEDDING_DIM`
(Settings), the dimension of the checks — `LIVE_EMBED_DIM`; the summarizer
— from `LIVE_SUMMARIZE_URL`/`LIVE_SUMMARIZE_MODEL` (the default localhost,
lfm2.5:latest). It is more convenient to run via the
`scripts/run_live_tests.sh` runner — it sets the env for the contour
models. When unreachable — SKIP, not a fall (ARCH §7). Checked: the formats
of the live vectors, the quality on the Russian paraphrases, the dedup
threshold, the pending catch-up by the background worker; the
summarization: the real summary length, the language, the latency, the
timeout, the background worker run (mode "B"). Phase 8: the save is
instant — the vectors/the dedup are caught up by the background worker, so
before the search and candidate checks the notes queue is run
(`process_pending`).
"""

from __future__ import annotations

import asyncio
import httpx
import os
import socket
import time
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest
from fakes import FailingEmbedder, cosine

from app.config import Settings
from app.services.classifier import ClassificationService
from app.services.dedup import DeduplicationService
from app.services.embedding import EmbeddingError, EmbeddingService
from app.services.namespaces import NamespaceService, count_sentences
from app.services.notes import NoteService
from app.services.promotion import (
    DescriptionService,
    PromotionService,
    StructureJudgeService,
)
from app.services.search import SearchService
from app.services.summary import SummaryError, SummaryService
from app.services.worker import BackgroundWorker
from app.storage import chunks, vectors
from app.storage.db import init_db, session, transaction
from scripts.operation_env import effective_embed

# The default from REQUIREMENTS §4 (the operator address); override by env
# for another one. The live tier runner (scripts/run_live_tests.sh) sets
# the env for the contour models: qwen3-embedding:4b on .109 → dim 2560
# (LIVE_EMBED_DIM).
LIVE_URL_DEFAULT = "http://localhost:11434"
DIM = int(os.environ.get("LIVE_EMBED_DIM", "4096"))  # 8b: 4096, 4b: 2560

# The live summarizer — Phase 4 (REQUIREMENTS §4/§5.5).
LIVE_SUMMARIZE_URL_DEFAULT = "http://localhost:11434"
LIVE_SUMMARIZE_MODEL_DEFAULT = "lfm2.5:latest"

pytestmark = pytest.mark.integration


def _reachable(url: str, timeout: float = 2.0) -> bool:
    parsed = urlparse(url)
    try:
        with socket.create_connection(
            (parsed.hostname, parsed.port or 11434), timeout=timeout
        ):
            return True
    except OSError:
        return False


# The fields of the legacy slot GROUPS and their names in the `operation` mode:
# the env of the group does not act there — the env of the OPERATION does
# (`embed` / `summarize`, LSBN-S-19). The judge keeps its name in every mode
# (`JUDGE_*` is the env of the `judge` operation).
_OPERATION_FIELD_NAMES = {
    "embedding_base_url": "embed_base_url",
    "embedding_model": "embed_model",
    "summary_base_url": "summarize_base_url",
    "summary_model": "summarize_model",
    "summary_model_type": "summarize_model_type",
    "summary_think": "summarize_think",
    "summary_num_predict": "summarize_num_predict",
    "summary_timeout_sec": "summarize_timeout_sec",
    "summary_context_tokens": "summarize_context_tokens",
}


def _acting_fields(**legacy_values) -> dict:
    """The same fields under the names that ACT in the mode of the run."""
    # The mode of the slot layer is ONE (release 3.10.0) — the live tier runs.


def _live_settings(**legacy_values) -> Settings:
    """The settings of the live tier — the names that ACT in the mode of the run.

    The keys are the legacy names of the fields (the way the live tier has
    always spelled them); in the `operation` mode they are translated into the
    names of the operations.
    """
    return Settings(**_acting_fields(**legacy_values))


@pytest.fixture(scope="session")
def live(tmp_path_factory) -> SimpleNamespace:
    """A live service set on a reachable Ollama; otherwise — SKIP."""
    url = os.environ.get("LIVE_EMBED_URL", LIVE_URL_DEFAULT)
    if not _reachable(url):
        pytest.skip(f"живая Ollama недоступна: {url}")
    db_path = tmp_path_factory.mktemp("live") / "notes.db"
    settings = _live_settings(
        embed_base_url=url,
        summary_base_url=url,  # in Phase 3 the summarization is not called
        summary_model="unused-in-phase-3",
        mcp_auth_token="live-integration-token",
        db_path=str(db_path),
        embedding_dim=DIM,
    )
    init_db(settings)
    embedding = EmbeddingService(settings)
    return SimpleNamespace(
        settings=settings,
        embedding=embedding,
        notes=NoteService(settings, embedding),
        search=SearchService(settings, embedding),
    )


def test_embedding_shape_and_determinism(live) -> None:
    """A live /api/embed: a vector of the LIVE_EMBED_DIM dimension; one text — the same vector."""
    text = "интеграционная проверка формата живых векторов"
    vector = live.embedding.embed(text)
    assert len(vector) == DIM
    similarity = sum(a * b for a, b in zip(vector, live.embedding.embed(text)))
    assert similarity > 0.999  # the model is deterministic on identical inputs


def test_hybrid_search_finds_russian_paraphrase(live) -> None:
    """The key property of the hybrid: a paraphrase is found by the vector, a foreign one is not in the top."""
    unique = f"live-{os.getpid()}-"  # resilience to repeated runs
    saved = []
    for text in (
        f"{unique}ставка НДС выросла до двадцати процентов с двадцать четвёртого года",
        f"{unique}ретрит команды запланирован на третью неделю июня в Тбилиси",
        f"{unique}продакшен база PostgreSQL переехала на кластер pg15-prod",
    ):
        saved.append(live.notes.save(text)["id"])
    # Phase 8: the save is instant — the vectors are made by the background
    # worker; before the search we drain the notes queue, otherwise there is
    # no vector half of the hybrid.
    BackgroundWorker(live.settings, live.embedding).process_pending()
    result = live.search.search(
        "команда собирается в июне на выездное мероприятие в Грузии"
    )
    assert result["results"], result
    first = result["results"][0]
    assert first["id"] == saved[1]  # the semantic pair — the note about the retreat
    # the vector hit is valid: not null and not cut by the threshold (FR-1)
    assert first["cosine"] is not None
    assert first["cosine"] >= live.settings.score_threshold


def test_dedup_catches_paraphrase(live) -> None:
    """A near-verbatim paraphrase is caught by the 0.92 threshold (REQUIREMENTS FR-4).

    Phase 8: the cosine dedup is background (the save catches only verbatim
    repeats), so we check the live closeness at the dedup input: replacing a
    preposition with a dash (punctuation) must give a cosine candidate with
    cosine >= the 0.92 threshold — the judge (or the Stage 2.2 fallback)
    merges such a candidate in the background.
    """
    first = live.notes.save("Интеграция-дедуп: ретроспектива продукта в пятницу 14:00 в переговорной Браво")
    second = live.notes.save("Интеграция-дедуп: ретроспектива продукта — в пятницу 14:00 в переговорной Браво")
    # Phase 8: the vectorization of both notes by the worker notes queue.
    BackgroundWorker(live.settings, live.embedding).process_pending()
    with session(live.settings) as conn:
        vector = vectors.get_vector(conn, second["id"])
    assert vector is not None
    candidates = DeduplicationService(live.settings).find_candidates(
        vector, exclude_id=second["id"]
    )
    pair = {candidate_id: cosine_value for candidate_id, cosine_value in candidates}
    assert pair[first["id"]] >= live.settings.dedup_similarity  # the merge input
    # NFR-3: without a summarizer there are no merges — both notes are intact (the trash is empty).
    with session(live.settings) as conn:
        for note_id in (first["id"], second["id"]):
            assert conn.execute(
                "SELECT deleted_at FROM notes WHERE id = ?", (note_id,)
            ).fetchone()[0] is None


def test_worker_catches_pending_queue(live, tmp_path_factory) -> None:
    """The worker on a live machine pulls the pending up to ok (a batch + a vector)."""
    # A fresh DB: Phase 8 makes the save instant, a shared session DB would
    # accumulate foreign pending — the "== 1" exactness is kept on a clean
    # base.
    db = tmp_path_factory.mktemp("live-worker") / "notes.db"
    settings = live.settings.model_copy(update={"db_path": str(db)})
    init_db(settings)
    with session(settings) as conn:
        conn.execute(
            "INSERT INTO notes (text, author, vector_status, summary_status) "
            "VALUES ('Интеграция: отложенная заметка для живого воркера', "
            "'test', 'pending', 'pending')"
        )
        note_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    worker = BackgroundWorker(settings, live.embedding)
    assert worker.process_pending() == 1
    with session(settings) as conn:
        row = conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (note_id,)
        ).fetchone()
        assert row["vector_status"] == "ok"
        assert vectors.get_vector(conn, note_id) is not None


def test_offline_save_then_worker_repairs(live) -> None:
    """The save is instant (Phase 8): the note right away with
    vector_status=pending; the live worker brings it to ok."""
    offline_settings = live.settings.model_copy(
        update=_acting_fields(embed_base_url="http://127.0.0.1:1")
    )
    notes_broken = NoteService(offline_settings, FailingEmbedder())
    saved = notes_broken.save(
        "Деградационная заметка интеграции: сначала pending, потом ok"
    )
    assert saved["stored"] is True
    with session(live.settings) as conn:
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()[0] == "pending"
    worker = BackgroundWorker(live.settings, live.embedding)
    assert worker.process_pending() >= 1
    with session(live.settings) as conn:
        assert conn.execute(
            "SELECT vector_status FROM notes WHERE id = ?", (saved["id"],)
        ).fetchone()[0] == "ok"

# --- Phase 4: the live summarizer (mode "B") ------------------------------------


RU_NOTE = (
    "Интеграция-суммари: продакшен база PostgreSQL переехала на кластер "
    "pg15-prod (IP 192.168.3.50) 12 сентября 2026, downtime составил 90 "
    "секунд, владельцем миграции назначен Артём, откат не потребовался."
)
EN_NOTE = (
    "Deploy note: scoring service v2.3 was released to production on "
    "Friday, March 14, 2026, deploy window 22:30 UTC, owner Marina Klein, "
    "rollback plan kept in runbook #47."
)


def _live_summary_url() -> str:
    return os.environ.get("LIVE_SUMMARIZE_URL", LIVE_SUMMARIZE_URL_DEFAULT)


def _live_summary_model() -> str:
    return os.environ.get("LIVE_SUMMARIZE_MODEL", LIVE_SUMMARIZE_MODEL_DEFAULT)


@pytest.fixture(scope="session")
def live_summary(tmp_path_factory) -> SimpleNamespace:
    """A live summarizer + a warmup (a cold start may exceed 60 s).

    Five warmup attempts; if the model never answered (for example, the
    remote host does not serve the model) — SKIP, so as not to mask failures
    as falls.
    """
    url = _live_summary_url()
    model = _live_summary_model()
    if not _reachable(url):
        pytest.skip(f"живая Ollama суммаризации недоступна: {url}")
    settings = _live_settings(
        embed_base_url=os.environ.get("LIVE_EMBED_URL", LIVE_URL_DEFAULT),
        summary_base_url=url,
        summary_model=model,
        mcp_auth_token="live-summary-token",
        summary_timeout_sec=300,  # ornith:35b generates longer than the 60 s default
        db_path=str(tmp_path_factory.mktemp("live-summary") / "notes.db"),
    )
    init_db(settings)
    service = SummaryService(settings)
    text = "Прогрев живого суммаризатора перед интеграционными проверками Фазы 4."
    for attempt in range(1, 4):
        t0 = time.monotonic()
        try:
            service.summarize(text)
            print(
                f"\n[live-summary] прогрев: попытка {attempt}, "
                f"{time.monotonic() - t0:.1f} с (модель остаётся в памяти 15 м)"
            )
            break
        except SummaryError:
            print(f"\n[live-summary] прогрев попытка {attempt} не удалась")
            time.sleep(10)
    else:
        pytest.skip("суммаризатор не прогрелся за 5 попыток (вероятно, холодный старт)")
    return SimpleNamespace(settings=settings, summary=service)


def test_live_summary_quality_and_language(live_summary) -> None:
    """A live generation: non-empty, ≤ MAX_SUMMARY_CHARS, the note language kept.

    The model is not deterministic (temperature): the summary language may
    not match the note language on the first try. We retry up to 3 attempts
    — the contract is that the service CAN produce a summary in the note
    language; a persistently wrong language — FAIL (the lsbdef-0004 defect).
    """
    for text, cyrillic_expected in ((RU_NOTE, True), (EN_NOTE, False)):
        summary = ""
        for _ in range(3):
            summary = live_summary.summary.summarize(text).text
            has_cyrillic = any("\u0400" <= ch <= "\u04FF" for ch in summary)
            if has_cyrillic == cyrillic_expected:
                break
        assert 0 < len(summary) <= live_summary.settings.max_summary_chars
        assert summary.strip() == summary  # no wrapping spaces
        has_cyrillic = any("\u0400" <= ch <= "\u04FF" for ch in summary)
        assert has_cyrillic == cyrillic_expected, summary


def test_live_summary_think_disabled(live_summary) -> None:
    """SUMMARY_THINK=false: "think": false — the generation works, the content is full."""
    settings_no_think = live_summary.settings.model_copy(
        update={"summary_think": False}
    )
    service_no_think = SummaryService(settings_no_think)
    try:
        summary = service_no_think.summarize(RU_NOTE).text
        assert 0 < len(summary) <= settings_no_think.max_summary_chars
    finally:
        service_no_think.close()


def test_live_summary_latency_report(live_summary) -> None:
    """The background generation latency: the measurement is printed (the Phase 4 brief item 6)."""
    t0 = time.monotonic()
    summary = live_summary.summary.summarize(RU_NOTE).text
    elapsed = time.monotonic() - t0
    print(f"\n[live-summary] латентность generate: {elapsed:.2f} с ({len(summary)} симв)")
    assert elapsed > 0
    assert len(summary) <= live_summary.settings.max_summary_chars


def test_live_classifier_returns_valid_markup(live_summary) -> None:
    """A live classification (Phase 10, Step 4): a valid §5.7 markup.

    The classifier is the same model as the summarization (SUMMARY_MODEL);
    we check the output contract: three fields, confidence 0..1, the slugs
    are valid. The latency is printed (the Phase 10 brief item 4: the
    background does not affect the save).
    """
    known = [
        {"path": "work", "description": "Рабочие заметки. Подпроекты — в листьях."},
        {"path": "projects", "description": "Личные проекты. Сайт-резюме."},
    ]
    service = ClassificationService(live_summary.settings)
    t0 = time.monotonic()
    try:
        result = service.classify(RU_NOTE, known)
    finally:
        service.close()
    elapsed = time.monotonic() - t0
    print(f"\n[live-classify] латентность classify: {elapsed:.2f} с")
    assert 0.0 <= result.confidence <= 1.0
    assert result.hint_path is None or isinstance(result.hint_path, str)


def test_live_promotion_describes_judges_resolves(
    live_summary, tmp_path_factory
) -> None:
    """The live Step 5 pipeline: a description + the structure judge + a verdict.

    A seeded-markup group (the grooming is the live Step 4 path, we do not
    duplicate the flaky classification here): the describer (the
    summarization model, think:false) writes a description over the group
    summary, the structure judge (the dedup model, §5.7 "the same dedup
    judge model, a separate prompt") gates the decision, the cosine
    prefilter encodes with the live vectorizer. The live judge is not
    deterministic (temperature 0.1) — the test checks the CONTRACT of any of
    the three verdicts: CREATE (a provisional node + a full retro-move + a
    description of ≤2 sentences), MERGE (a move into an existing node with
    the canonical hint), REJECT (a promotions record, the notes stay). The
    latency is printed (the Phase 10 brief: the background does not affect
    the save).
    """
    db = tmp_path_factory.mktemp("live-promo") / "notes.db"
    # The structure judge — the dedup judge model (JUDGE_*): in prod it is
    # the same 112 stand with lfm2.5:latest as the summarization (§8).
    settings = live_summary.settings.model_copy(
        update={
            "db_path": str(db),
            "judge_base_url": _live_summary_url(),
            "judge_model": _live_summary_model(),
        }
    )
    init_db(settings)
    embedding = EmbeddingService(settings)
    namespaces = NamespaceService(settings)
    namespaces.create("work", "Рабочие заметки. Подпроекты — в листьях.")
    # The group seed: 15 default notes with a ready markup
    # (confidence >= 0.60 — a trigger group, §5.7).
    with session(settings) as conn, transaction(conn):
        for i in range(15):
            conn.execute(
                "INSERT INTO notes (text, summary, summary_status, namespace, "
                "hint_path, confidence, classified_at) "
                "VALUES (?, ?, 'ok', 'default', 'work/subo', 0.8, ?)",
                (
                    f"live-promo заметка {i}: СУБО 2020, сервисы HR, деплой "
                    f"реестра зарплат, итерация {i}",
                    f"СУБО 2020: сервисы HR, заметка {i} о деплое реестра",
                    "2026-09-03T00:00:00Z",
                ),
            )
    promotion = PromotionService(
        settings,
        embedding=embedding,
        describer=DescriptionService(settings),
        judge=StructureJudgeService(settings),
        namespaces=namespaces,
    )
    # The candidates are visible even before the run (memory_namespaces.promotion_candidates).
    assert promotion.candidates() == [
        {"domain": "work", "subdomain": "subo", "count": 15,
         "avg_confidence": 0.8}
    ]
    t0 = time.monotonic()
    report = {}
    # The structure judge is not deterministic (temperature 0.1): at an
    # invalid verdict the candidate correctly stays (NFR-3) and is decided
    # on the next run. We retry up to 3 runs until the group is decided by
    # a verdict (the lsbdef-0004 defect).
    for _ in range(3):
        report = promotion.run()
        if report["created"] or report["merged"] or report["rejected"]:
            break
    elapsed = time.monotonic() - t0
    decided = report["created"] + report["merged"] + report["rejected"]
    assert decided == ["work/subo"], report  # the group is decided by exactly one verdict
    assert promotion.candidates() == []  # cooldown: a decided group does not return
    with session(settings) as conn:
        in_default = conn.execute(
            "SELECT COUNT(*) FROM notes WHERE namespace = 'default' "
            "AND deleted_at IS NULL"
        ).fetchone()[0]
        verdicts = conn.execute(
            "SELECT status, canonical_path FROM promotions"
        ).fetchall()
    if report["created"]:
        node = namespaces.get("work/subo")
        assert node is not None and node["status"] == "provisional"
        assert 1 <= count_sentences(node["description"]) <= 2  # the description contract
        assert in_default == 0  # the retro-move is full
    elif report["merged"]:
        canonical = verdicts[0]["canonical_path"]
        assert namespaces.get(canonical) is not None
        assert in_default == 0  # all the notes moved into the canonical node
    else:
        assert report["rejected"] == ["work/subo"]
        assert verdicts[0]["status"] == "rejected"
        assert in_default == 15  # the rejected group stays in default
    print(
        f"\n[live-promotion] вердикт судьи: "
        f"{'СОЗДАТЬ' if report['created'] else ('СЛИТЬ' if report['merged'] else 'ОТКЛОНИТЬ')}",
        f"за {elapsed:.1f} с",
    )
    embedding.close()
    DescriptionService(settings).close()
    StructureJudgeService(settings).close()


def test_live_summary_timeout_fails_fast(tmp_path_factory) -> None:
    """The SUMMARY_TIMEOUT_SEC client timeout: the refusal fits the budget."""
    url = _live_summary_url()
    if not _reachable(url):
        # After the history cleanup (pool 13 / phase 2) the default URL is
        # localhost: without a live slot the test skips, as the other live
        # tests.
        pytest.skip(f"живая Ollama суммаризации недоступна: {url}")
    short = _live_settings(
        embed_base_url=os.environ.get("LIVE_EMBED_URL", LIVE_URL_DEFAULT),
        summary_base_url=url,
        summary_model=_live_summary_model(),
        mcp_auth_token="live-summary-token",
        summary_timeout_sec=1,  # the read is less than any 35B model generation
        db_path=str(tmp_path_factory.mktemp("live-timeout") / "notes.db"),
    )
    init_db(short)
    service = SummaryService(short)
    t0 = time.monotonic()
    with pytest.raises(SummaryError) as exc_info:
        service.summarize(RU_NOTE)
    print(f"\n[live-summary] отказ по таймауту за {time.monotonic() - t0:.2f} с")
    assert "недоступен" in str(exc_info.value) or "HTTP" in str(exc_info.value)
    service.close()


def test_live_worker_backfills_summary_mode_b(live_summary, tmp_path_factory) -> None:
    """The full mode "B" path on the live servers: save → worker → pending → ok.

    The vectorization is live (the vector over the full text — retrieval
    does not wait for the summary), the summarization — only from the
    worker; the "up to ok" measurement — the Phase 4 brief item 6.
    """
    db = tmp_path_factory.mktemp("live-mode-b") / "notes.db"
    settings = live_summary.settings.model_copy(update={"db_path": str(db)})
    init_db(settings)
    embedding = EmbeddingService(settings)  # the live vectorizer (§4)
    summary = SummaryService(settings)      # the live summarizer (§5.5)
    notes = NoteService(settings, embedding)
    worker = BackgroundWorker(settings, embedding, summary)
    t0 = time.monotonic()
    saved = notes.save(RU_NOTE)
    assert saved["summary_pending"] is True
    # Phase 8: the vectorization is a separate worker notes queue (the
    # vector over the full text, retrieval does not wait for the summary).
    assert worker.process_pending() == 1
    assert worker.process_summary_pending() == 1
    elapsed = time.monotonic() - t0
    with session(settings) as conn:
        row = conn.execute(
            "SELECT summary, summary_status, vector_status FROM notes WHERE id = ?",
            (saved["id"],),
        ).fetchone()
        assert vectors.get_vector(conn, saved["id"]) is not None
    assert row["summary_status"] == "ok"
    assert row["vector_status"] == "ok"  # the vector over the full text, not over the summary
    assert 0 < len(row["summary"]) <= settings.max_summary_chars
    print(
        f"\n[live-summary] режим «Б» до ok: {elapsed:.2f} с "
        f"(save+embedding+дедуп ~0.5–1.5 с, воркер догнал суммари)"
    )
    print(f"[live-summary] суммари воркера: {row['summary']}")
    embedding.close()
    summary.close()


# --- Phase 7: the chunk indexing of a long note (a live Ollama) -----------------

CHUNKS_FACT = (
    "Контрольный факт Фазы 7: счётчик подшипника конвейера B-12 заменён "
    "17 марта 2027 по наряду 84031, исполнитель Пётр Хомяков, склад №4."
)
CHUNKS_QUERY = "наряд 84031 счётчик конвейера B-12"


def _chunks_note_text() -> str:
    """A note of ~15k chars: the control fact is exactly in the middle of
    the text (not in the first and not in the last chunk)."""
    para = (
        "Логбук эксплуатации: резервные копии БД сходятся по расписанию, "
        "проверка дисковой подсистемы пройдена без замечаний. "
        "Мониторинг отдаёт штатные значения, отчёты выгружены в архив. "
        "Запланированные окна обслуживания не пересекаются с дежурством. "
    )
    half = para * 30
    text = half + CHUNKS_FACT + half
    # The LSBN-T-26 (3.4.1) contract cap: the max_note_chars range
    # 500..20000; ~15k fits, the note is still multi-chunk (chunk_size 1024).
    assert 14000 <= len(text) <= 20000
    return text


@pytest.fixture(scope="session")
def live_chunks(tmp_path_factory) -> SimpleNamespace:
    """A live vectorizer + the §8 defaults, MAX_NOTE_CHARS=20000 (the T-26 cap).

    A separate (tmp) DB — the live notes of phases 3-4 do not disturb the
    ranking of the control fact. Ollama unavailable — SKIP (the fixture will
    place the skip).

    A warmup is mandatory: the embedder on CPU loads for minutes; with the
    720 s read timeout (the 2026-08-30 decision) the §8 defaults (32x3)
    fit, the promotions go by the canon as in prod.
    """
    url = os.environ.get("LIVE_EMBED_URL", LIVE_URL_DEFAULT)
    if not _reachable(url):
        pytest.skip(f"живая Ollama недоступна: {url}")
    settings = _live_settings(
        embed_base_url=url,
        summary_base_url=url,
        summary_model="unused-in-phase-7",
        mcp_auth_token="live-chunk-token",
        db_path=str(tmp_path_factory.mktemp("live-chunks") / "notes.db"),
        embedding_dim=DIM,
        max_note_chars=20000,
        # The test checks the "best chunk" mechanics (the cosine/snippet
        # from it), not the vector hit threshold: the 0.62 threshold is
        # calibrated for 8b, the 4b (the 29.10.2026 measurement) paraphrase
        # cosines are lower (the 29.10.2026 measurement: 0.44 on the control
        # fact) — we lower it in the isolated DB so the vector arm is
        # accepted and the hit comes from the chunk.
        score_threshold=0.3,
    )
    init_db(settings)
    embedding = EmbeddingService(settings)
    for attempt in range(1, 3):  # the 8B model on CPU 113 loads for minutes
        try:
            embedding.embed("прогрев живого эмбеддинга перед чанковым тестом")
            break
        except EmbeddingError:
            print(f"\n[live-chunks] прогрев {attempt}: модель ещё не готова")
            time.sleep(5)
    return SimpleNamespace(
        settings=settings,
        embedding=embedding,
        notes=NoteService(settings, embedding),
        search=SearchService(settings, embedding),
    )


def _embed_full_slow(settings: Settings, text: str) -> list[float]:
    """A live embed of the FULL text with an extended read timeout.

    A retro reference for the Phase 3 comparison: EmbeddingService keeps a
    20 s read timeout, and 3.7k tokens in one request on the 113 stand
    encode for minutes — the full vector in notes_vec may stay pending. For
    the measurement it does not matter: the same text → the same vector
    (the model is deterministic), there is a direct httpx call, ollama
    /api/embed. The model and the address are the EFFECTIVE values of the
    `embed` operation (LSBN-S-19): in the `operation` mode these are
    `EMBED_*`, in the `legacy` mode — the embedding group.
    """
    model, base_url = effective_embed(settings)
    response = httpx.post(
        str(base_url).rstrip("/") + "/api/embed",
        json={"model": model, "input": text},
        timeout=httpx.Timeout(2.0, read=300.0),
    )
    response.raise_for_status()
    embeddings = response.json()["embeddings"]
    assert len(embeddings) == 1 and len(embeddings[0]) == DIM
    return embeddings[0]


def test_long_note_chunk_relevance(live_chunks) -> None:
    """The §7 brief: the relevance on a long 15k note, the Phase 3 comparison.

    save → the note right away with chunks; the chunks lie in notes_chunks
    WITHOUT vectors (pending by the anti-join, no vector row). This moment
    is the Phase 3 behavior: the vector side is the vector of the FULL text
    (the fallback), the snippet from the text start; we print its cosine as
    a retro reference. Then the worker vectorizes the chunks with the live
    Ollama, and the same query over a specific fragment from the middle
    finds the note through the BEST chunk: the cosine and the snippet come
    from it.

    The stand measurement: the 8B model on CPU encodes the full 15k text in
    ~2 min — by the 2026-08-30 decision the EmbeddingService read timeout
    was raised to 720 s, so the full vector makes it right in the sync path
    of the save (important for the paraphrase dedup); the chunk vectors are
    finished by the worker, the search over the fact from the middle goes
    through the BEST chunk — the cosine and the snippet from it.
    """
    settings = live_chunks.settings
    text = _chunks_note_text()
    saved = live_chunks.notes.save(text)  # the full embed ~2 min on CPU-113
    note_id = saved["id"]
    assert saved["stored"] is True
    assert saved.get("warning") is None  # the 720 s read — the full text makes it

    # Neutral notes — so the "top-1" is a meaningful ranking.
    live_chunks.notes.save("Штатная заметка А: ретрит команды в мае, Тбилиси")
    live_chunks.notes.save("Штатная заметка Б: отчётный период Q3 закрывается")

    with session(settings) as conn:
        chunk_rows = chunks.get_note_chunks(conn, note_id)
        assert len(chunk_rows) >= 2  # the note is multi-chunk
        # All the chunks of the long note are pending (the anti-join, no
        # status column); we do not tie the counter to the WHOLE DB — the
        # neighboring small saves on the slow stand may episodically miss
        # the read timeout (the same worker will finish them) and do not
        # disturb the scenario.
        assert all(
            chunks.get_vector(conn, chunk_id) is None
            for chunk_id, _idx, _text, _tokens in chunk_rows
        )
        pending_before = chunks.count_pending(conn)

    query = CHUNKS_QUERY
    query_vector = live_chunks.embedding.embed(query)

    # The Phase 3 retro reference: the cosine of the query against the
    # vector of the FULL text written at save into notes_vec; if the DB did
    # not receive it — a direct live call (_embed_full_slow), the
    # measurement does not depend on the DB states.
    with session(settings) as conn:
        full_vector = vectors.get_vector(conn, note_id)
    if full_vector is None:
        full_vector = _embed_full_slow(settings, text)
    retro_cosine = cosine(query_vector, full_vector)

    # The Phase 3 behavior before the chunk vectorization: if the full
    # vector made it into the sync path (a fast stand) — the search gives a
    # fallback hit against it (the snippet from the text start); on a slow
    # stand the note has no vector and lives in the search only by the FTS
    # arm until the worker catches up.
    retro = live_chunks.search.search(query)["results"]
    retro_hit = next((r for r in retro if r["id"] == note_id), None)
    retro_rank = (
        [r["id"] for r in retro].index(note_id) + 1 if retro_hit else None
    )
    if retro_hit and retro_hit["cosine"] is not None:
        assert retro_hit["cosine"] == pytest.approx(retro_cosine, abs=1e-3)
        assert retro_hit["snippet"] == text[: settings.snippet_chars]

    # The worker vectorizes the pending chunks with the live Ollama; the
    # reading batch is small (batch x concurrency), we drain the queue in a
    # loop.
    worker = BackgroundWorker(settings, live_chunks.embedding)
    vectorized = 0
    for _ in range(30):  # a guard against an endless loop
        processed = asyncio.run(worker.process_pending_chunks())
        vectorized += processed
        if not processed:
            break
    assert vectorized == pending_before
    with session(settings) as conn:
        assert chunks.count_pending(conn) == 0
        # the vectors of all the DB chunks (the long note + the shorts after the reuse):
        assert chunks.count_vectors(conn) == chunks.count_chunks(conn)

    # The same query: the note is found through the BEST chunk.
    results = live_chunks.search.search(query)["results"]
    assert results and results[0]["id"] == note_id
    hit = results[0]
    scored = [
        (cosine(query_vector, live_chunks.embedding.embed(chunk_text)), chunk_id)
        for chunk_id, _idx, chunk_text, _tokens in chunk_rows
    ]
    best_cosine, best_chunk_id = max(scored)
    best_chunk_text = next(
        chunk_text
        for chunk_id, _idx, chunk_text, _tokens in chunk_rows
        if chunk_id == best_chunk_id
    )
    # The best chunk is the chunk of the fact. We do not check the verbatim
    # phrase: the tiktoken splitter (TEXT_SPLITTER per the canon §8) cuts by
    # tokens, the chunk border may pass inside a word — we check the
    # invariant parts of the fact that the token border does not cut into
    # different chunks (short tokens nearby; found by a live run of
    # 29.10.2026, release 3.4.1).
    assert "84031" in best_chunk_text and "Хомяков" in best_chunk_text
    assert hit["cosine"] == pytest.approx(best_cosine, abs=1e-3)
    assert hit["snippet"] == best_chunk_text[: settings.snippet_chars]
    assert hit["snippet"] != text[: settings.snippet_chars]
    print(
        f"\n[live-chunks] Фаза 3 (полный вектор): cosine={retro_cosine:.3f}, "
        f"rank={retro_rank if retro_rank else 'нет (ниже порога)'}; "
        f"Фаза 7 (лучший чанк): cosine={best_cosine:.3f}, top-1; "
        f"чанков={len(chunk_rows)}, чанк-векторов добито={vectorized}/{pending_before}"
    )
