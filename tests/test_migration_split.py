"""Self-migration, phase 4 — the split job (LSBN-F-22, M2).

Fakes (FixedSummarizer.split), no network. Coverage 1.0 and the follow-up — on the live
SummaryService over httpx.MockTransport (the test_summary_service pattern);
statuses/quarantine/TTL/restart — on MigrationService over the poured base
(M1: create_new_base+swap). SPLIT_* in /health.operations — F-34.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services.judge import JudgeError
from app.services.migration import MIGRATION_JOB, MigrationService
from app.services.notes import NoteService
from app.services.prompts import SPLIT_PARTS_DELIMITER
from app.services.slot_outcome import SlotOutcome
from app.services.summary import SummaryService
from app.storage.db import init_db, session, transaction
from app.storage.migration import (
    MIGRATION_NOTES_TABLE,
    run_startup_migration,
    startup_plan,
)
from fakes import FixedSummarizer

_LONG = "длинная заметка про миграцию хранилища " * 150  # ~5100 знаков


class _SplitJudge:
    """A split judge fake (12.11.2026): verify_split by scenario.

    `fail_times` — that many first calls fail transiently (UNAVAILABLE);
    then the verdicts are drained from `verdicts` (a str — MISSING with a reason,
    None — COMPLETE), an empty queue = `default`.
    """

    def __init__(
        self,
        verdicts: list[str | None] | None = None,
        default: str | None = None,
        fail_times: int = 0,
    ) -> None:
        self.verdicts = list(verdicts or [])
        self.default = default
        self.fail_times = fail_times
        self.calls: list[str] = []

    def verify_split(self, source: str, parts: list[str]) -> str | None:
        self.calls.append(source)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise JudgeError("судья недоступен", outcome=SlotOutcome.UNAVAILABLE)
        return self.verdicts.pop(0) if self.verdicts else self.default


def _env(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setenv("MAX_NOTE_CHARS", str(limit))
    get_settings.cache_clear()


def _seed_legacy(settings) -> None:
    """The former base (CHECK 20000): 1 short + 2/3/4 long (3 — TTL expired,
    4 — TTL in the future); after the pour 2/3/4 -> "waiting"."""
    init_db(settings, note_chars=20000)
    with session(settings) as conn, transaction(conn):
        conn.execute("INSERT INTO notes(id, text) VALUES (1, 'короткая заметка')")
        conn.execute("INSERT INTO notes(id, text) VALUES (2, ?)", (_LONG,))
        conn.execute(
            "INSERT INTO notes(id, text, expires_at) VALUES (3, ?, '2020-01-01T00:00:00Z')",
            (_LONG,),
        )
        conn.execute(
            "INSERT INTO notes(id, text, expires_at) VALUES (4, ?, '2099-01-01T00:00:00Z')",
            (_LONG,),
        )


def _migrate_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """The full descent 20000 -> 1500 (storage M1): the active base + the "waiting" ones."""
    settings = get_settings()
    _seed_legacy(settings)
    _env(monkeypatch, 1500)
    run_startup_migration(get_settings(), startup_plan(get_settings()))


def _service(
    summarizer, warnings=None, judge=None
) -> MigrationService:
    """MigrationService on the current settings (notes — the real one, no model)."""
    settings = get_settings()
    return MigrationService(
        settings,
        summarizer=summarizer,
        notes=NoteService(settings),
        warnings=warnings,
        judge=judge,
    )


def _statuses() -> dict[int, tuple[str, str | None, str | None]]:
    with session(get_settings()) as conn:
        return {
            int(r["old_id"]): (r["status"], r["new_ids"], r["reason"])
            for r in conn.execute(
                f"SELECT old_id, status, new_ids, reason FROM {MIGRATION_NOTES_TABLE}"
            )
        }


# --- the split job: the happy path, statuses ---------------------------------


class TestSplitJob:
    def test_split_creates_parts_with_own_titles(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Split: the parts are new notes with their own title/namespace of the source,
        history source='migration_split', status "split"+new_ids."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        with caplog.at_level(logging.INFO, logger="app"):
            processed = _service(summarizer).process_batch()
        assert processed == 3  # 2 — split, 3 — expired, 4 — split
        statuses = _statuses()
        assert statuses[3][0] == "expired"  # TTL expired — without a model
        assert statuses[2][0] == "нарезана"
        assert statuses[4][0] == "нарезана"
        # new_ids — a JSON array of part ids.
        new_ids_2 = json.loads(statuses[2][1])
        assert isinstance(new_ids_2, list) and len(new_ids_2) == 2
        with session(get_settings()) as conn:
            parts = {
                int(r["id"]): (r["title"], r["namespace"], r["vector_status"])
                for r in conn.execute(
                    "SELECT id, title, namespace, vector_status FROM notes "
                    f"WHERE id IN ({', '.join('?' * len(new_ids_2))})",
                    new_ids_2,
                )
            }
            assert len(parts) == 2
            for title, ns, status in parts.values():
                assert title and status == "pending"
                assert ns == "default"  # the namespace of the source from the former base
            # 3.6.2: EVERY split part carries origin_note_id — the id of its own source
            for old_id, entry in statuses.items():
                if entry[0] != 'нарезана':
                    continue
                part_ids = json.loads(entry[1])
                markers = ', '.join('?' * len(part_ids))
                rows = conn.execute(
                    'SELECT origin_note_id FROM notes WHERE id IN (' + markers + ')',
                    part_ids,
                ).fetchall()
                assert [row[0] for row in rows] == [old_id] * len(part_ids)
            # The model was called TWICE (3 is expired, it never reached the model).
            assert summarizer.split_calls == [_LONG, _LONG]
        # The log: a split event with the model, the rounds and the number of parts.
        events = [r for r in caplog.records if r.event == "migration_split"]
        assert len(events) == 2
        assert events[0].old_id == 2
        assert events[0].parts == 2
        assert events[0].rounds == 1
        assert events[0].model

    def test_ttl_expired_skips_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """TTL expired -> "expired" WITHOUT a model call (design §4)."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        _service(summarizer).process_batch()
        assert len(summarizer.split_calls) == 2  # 2 and 4; 3 — expired silently
        assert _statuses()[3][0] == "expired"

    def test_incomplete_attention_immediately(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """MergeIncompleteError (3.10.0, OQ-5): attention RIGHT AWAY — "quarantine"
        + warnings; the frozen note is NOT taken again (a human decides),
        no matter how many times the loop tries."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        summarizer.split_mode = "incomplete"
        warnings = _warnings_service()
        with caplog.at_level(logging.INFO, logger="app"):
            assert _service(summarizer, warnings).process_batch() == 3
        statuses = _statuses()
        assert statuses[2][0] == "карантин"
        assert statuses[4][0] == "карантин"
        assert statuses[2][2]  # the reason is recorded
        events = [
            r for r in caplog.records if r.event == "migration_split_attention"
        ]
        assert len(events) == 2  # attention on the very first pass (FR-40.15)
        with session(get_settings()) as conn:
            flags = {
                int(r["old_id"]): int(r["attention"])
                for r in conn.execute(
                    f"SELECT old_id, attention FROM {MIGRATION_NOTES_TABLE}"
                )
            }
        assert flags[2] == 1 and flags[4] == 1
        quarantined = {2, 4}
        for old_id in quarantined:
            rows = warnings.list(subject_type="note", subject_id=old_id)["warnings"]
            assert any(row["kind"] == "split_deferred" for row in rows)
        # A repeat: frozen notes are not taken (attention = 0 in the selection) —
        # re-splitting only by an operator decision.
        assert _service(summarizer, warnings).process_batch() == 0
        assert len(summarizer.split_calls) == 2  # there was no new splitting
        assert _statuses()[2][0] == "карантин"
        assert _statuses()[4][0] == "карантин"

    def test_transient_keeps_pending_without_eating_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A transient (#39, 12.11.2026): the status stays "waiting", the attempt is NOT spent
        (waiting is normal, the job back-off sets the rhythm), the batch is dropped."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        summarizer.split_mode = "transient"
        assert _service(summarizer).process_batch() == 0
        statuses = _statuses()
        assert statuses[2][0] == "ожидает"  # the lowest id dropped the batch
        assert statuses[3][0] == "ожидает"
        with session(get_settings()) as conn:
            attempts = {
                int(r["old_id"]): int(r["attempts"])
                for r in conn.execute(
                    f"SELECT old_id, attempts FROM {MIGRATION_NOTES_TABLE}"
                )
            }
        assert attempts[2] == 0  # a transient does not eat the attempt budget

    def test_off_contract_quarantines_and_counts_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-transient (off_contract): quarantine + the attempt is eaten (#39);
        at the SLOT_MAX_ATTEMPTS ceiling — attention, the job does not take the note."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        summarizer.split_mode = "off_contract"
        # 2/4 — quarantine (the model is silent), 3 — expired (TTL, no model).
        assert _service(summarizer).process_batch() == 3
        statuses = _statuses()
        assert statuses[2][0] == "карантин"
        assert statuses[3][0] == "expired"  # the TTL expired — design §4, no model
        with session(get_settings()) as conn:
            attempts = {
                int(r["old_id"]): int(r["attempts"])
                for r in conn.execute(
                    f"SELECT old_id, attempts FROM {MIGRATION_NOTES_TABLE}"
                )
            }
        assert attempts[2] == 1  # off_contract eats the attempt budget
        # Seven repeats: the quarantine is taken by back-off, +1 attempt each time.
        for _ in range(7):
            assert _service(summarizer).process_batch() == 2
        with session(get_settings()) as conn:
            row = conn.execute(
                f"SELECT attention, attempts FROM {MIGRATION_NOTES_TABLE} "
                f"WHERE old_id = 2"
            ).fetchone()
        assert row["attention"] == 1  # the ceiling: frozen
        assert row["attempts"] == 8
        # Attention is not taken: the run is empty, there are no model calls.
        calls_before = len(summarizer.split_calls)
        assert _service(summarizer).process_batch() == 0
        assert len(summarizer.split_calls) == calls_before
        # Attention is visible in the queue and does NOT let it be considered empty (the phase stays open).
        # 2 and 4 went symmetrically: both are at the ceiling, both are visible to the operator.
        stat = _service(summarizer).queue_stat()
        assert stat["pending"] == 0
        assert stat["attention"] == 2
        assert _service(summarizer).queue_empty() is False

    def test_nested_title_quarantine_attends_immediately(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """I-2 (3.10.0 review; OQ-5, FR-40.15): the quarantine of a NESTED title
        (a SummaryError from split with a stop_reason from QUARANTINE_STOPS) is a failure
        of the whole splitting: attention RIGHT AWAY, on the first pass, not a ladder of
        8 attempts; the record carries the numbers of the violation and the ACTUAL attempt count
        (M-3). The real SummaryService: the parts are valid from the first round,
        the part title is invalid twice (TITLE_MAX_ROUNDS=2)."""
        _split_settings(monkeypatch, TITLE_MAX_ROUNDS="2")
        # An own source: the parts must COVER the source (the facts threshold), otherwise
        # splitting goes into quarantine by low_coverage, never reaching the titles.
        settings = get_settings()
        sentence = (
            "Заметка про миграцию: бэкап кластера завершён в 03:00, "
            "хост db.internal:5432, релиз 3.6.3 проверен. "
        )
        source = sentence * 20  # ~2000 chars > 1500 — a split candidate
        init_db(settings, note_chars=20000)
        with session(settings) as conn, transaction(conn):
            conn.execute("INSERT INTO notes(id, text) VALUES (2, ?)", (source,))
        _env(monkeypatch, 1500)
        run_startup_migration(get_settings(), startup_plan(get_settings()))
        half = sentence * 10  # ~1000 chars — both parts fit the limit, coverage 1.0
        bad_title = _title_body("Слишком длинный заголовок части из шести слов")
        recorder = _Recorder(
            [
                _parts_body([{"text": half}, {"text": half}]),
                bad_title,
                bad_title,
            ]
        )
        service = SummaryService(
            get_settings(), transport=httpx.MockTransport(recorder.handler)
        )
        with caplog.at_level(logging.INFO, logger="app"):
            assert _service(service).process_batch() == 1  # only note 2

        assert recorder.calls == 3  # splitting + 2 rounds of the part title
        assert _statuses()[2][0] == "карантин"
        events = [
            r
            for r in caplog.records
            if getattr(r, "event", None) == "migration_split_attention"
        ]
        assert len(events) == 1  # attention on the FIRST pass (FR-40.15)
        assert getattr(events[0], "attempts") == 1  # the actual number (M-3)
        assert getattr(events[0], "violation_kind") == "too_many_words"
        assert getattr(events[0], "need") is not None
        assert getattr(events[0], "got") is not None
        with session(get_settings()) as conn:
            row = conn.execute(
                f"SELECT attention FROM {MIGRATION_NOTES_TABLE} WHERE old_id = 2"
            ).fetchone()
        assert int(row["attention"]) == 1
        # A repeated pass takes nothing and does NOT call the model.
        assert _service(service).process_batch() == 0
        assert recorder.calls == 3

    def test_judge_transient_reuses_cached_parts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A judge transient: the parts_json cache — the repeat verifies the same parts,
        the split model is not called a second time."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        judge = _SplitJudge(fail_times=1)
        # The first run: splitting of id 2 is ok, the judge refused (a transient) — the batch
        # is dropped before touching id 3/4, the note stays "waiting", the parts cache is kept.
        assert _service(summarizer, judge=judge).process_batch() == 0
        assert _statuses()[2][0] == "ожидает"
        # The second run: NO splitting (the cache), the judge confirmed — saved.
        assert _service(summarizer, judge=judge).process_batch() == 3
        assert len(summarizer.split_calls) == 2  # id 2 and id 4 once each
        assert len(judge.calls) == 3  # id 2 (a refusal) + id 2 and id 4 (a confirmation)
        assert _statuses()[2][0] == "нарезана"
        assert _statuses()[4][0] == "нарезана"

    def test_judge_refusal_quarantines_and_resplits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A MISSING verdict — quarantine, the cache is dropped: a repeat splits again."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        judge = _SplitJudge(verdicts=["MISSING: потерян таймаут 3600"])
        assert _service(summarizer, judge=judge).process_batch() == 3
        assert _statuses()[2][0] == "карантин"
        assert "судья" in (_statuses()[2][2] or "")
        # A repeat: the quarantine is taken by back-off, there is no cache — splitting again,
        # the judge confirms (default None).
        assert _service(summarizer, judge=judge).process_batch() == 1
        assert _statuses()[2][0] == "нарезана"
        assert len(summarizer.split_calls) == 3  # id 2 twice + id 4

    def test_garbage_floor_quarantines_without_judge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Facts coverage < SPLIT_FACTS_FLOOR — quarantine WITHOUT a judge call."""
        settings = get_settings()
        facts = "таймаут 3600 секунд, релиз 3.6.3, хост db.internal:5432; "
        long_facts = facts * 60  # > 1500 знаков
        init_db(settings, note_chars=20000)
        with session(settings) as conn, transaction(conn):
            conn.execute("INSERT INTO notes(id, text) VALUES (2, ?)", (long_facts,))
        _env(monkeypatch, 1500)
        run_startup_migration(get_settings(), startup_plan(get_settings()))
        summarizer = FixedSummarizer()  # parts without a single fact of the source
        judge = _SplitJudge()
        assert _service(summarizer, judge=judge).process_batch() == 1
        assert judge.calls == []  # the judge was not wasted: the garbage is cut by arithmetic
        status = _statuses()[2]
        assert status[0] == "карантин"
        assert "покрытие фактов" in (status[2] or "")

    def test_restart_continues_from_migration_notes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A restart continues from migration_notes, not from scratch (spec item 6)."""
        _migrate_down(monkeypatch)
        summarizer = FixedSummarizer()
        assert _service(summarizer).process_batch(limit=1) == 1  # only id 2
        assert _statuses()[3][0] == "ожидает"
        assert len(summarizer.split_calls) == 1
        # A "new process": a fresh service/fake — the rest of the queue is split.
        summarizer2 = FixedSummarizer()
        assert _service(summarizer2).process_batch() == 2  # 3 expired + 4 split
        assert summarizer2.split_calls == [_LONG]
        final = {old_id: status for old_id, (status, _, _) in _statuses().items()}
        assert final == {2: "нарезана", 3: "expired", 4: "нарезана"}
        # A repeated run is empty — the queue is drained (a restart after the drain).
        assert _service(summarizer2).process_batch() == 0

    def test_no_migration_state_is_noop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No migration (a fresh base) — the job is cheap and silent."""
        _env(monkeypatch, 1500)
        init_db(get_settings())
        summarizer = FixedSummarizer()
        assert _service(summarizer).process_batch() == 0
        assert summarizer.split_calls == []
        assert _service(summarizer).queue_empty() is True

    def test_worker_registers_migration_job(self) -> None:
        """The worker assembly with a summarizer contains the migration job."""
        from app.services.worker import BackgroundWorker, build_job_specs

        settings = get_settings()
        worker = BackgroundWorker(settings, embedding=None, summarizer=FixedSummarizer())
        names = [spec.name for spec in build_job_specs(worker, settings)]
        assert MIGRATION_JOB in names
        # Without a summarizer (the DI assembly) the job is not applicable.
        worker2 = BackgroundWorker(settings, embedding=None, summarizer=None)
        assert MIGRATION_JOB not in [
            spec.name for spec in build_job_specs(worker2, settings)
        ]


def _warnings_service():
    from app.services.namespaces import NamespaceService
    from app.services.warnings import WarningsService

    return WarningsService(get_settings(), classifier=None, namespaces=NamespaceService(get_settings()))


def _active_note_ids() -> set[int]:
    with session(get_settings()) as conn:
        return {
            int(r[0])
            for r in conn.execute("SELECT id FROM notes WHERE deleted_at IS NULL")
        }


# --- SummaryService.split: the parts contract (the test_summary_service pattern) ----


# The env of the OPERATIONS (the mode of the slot layer is one — 3.10.0): the
# operations own their env and their addresses.
OPERATION_ENV: dict[str, str] = {
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "SUMMARIZE_MODEL": "test-summarize-model",
    "TITLE_BASE_URL": "http://127.0.0.1:1",
    "TITLE_MODEL": "test-title-model",
    "MERGE_BASE_URL": "http://127.0.0.1:1",
    "MERGE_MODEL": "test-merge-model",
    "SPLIT_BASE_URL": "http://127.0.0.1:1",
    "SPLIT_MODEL": "test-split-model",
}


def _split_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    for name, value in {**OPERATION_ENV, **env}.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


class _Recorder:
    def __init__(self, actions: list) -> None:
        self.actions = actions
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        action = self.actions.pop(0) if len(self.actions) > 1 else self.actions[0]
        return action

    @property
    def calls(self) -> int:
        return len(self.requests)


def _split_service(settings, actions: list) -> tuple[SummaryService, _Recorder]:
    recorder = _Recorder(actions)
    service = SummaryService(
        settings, transport=httpx.MockTransport(recorder.handler)
    )
    return service, recorder


def _title_body(content: str = "Сводка") -> httpx.Response:
    """A valid answer of the nested `title` operation (release 3.10.0, P-18:
    the part title goes through the same repair cycle and must be valid —
    ≤ 5 words, no markdown/quotes)."""
    return httpx.Response(
        200,
        json={
            "model": "m",
            "created_at": "2026-10-26T12:00:00Z",
            "message": {"role": "assistant", "content": content},
            "done": True,
        },
    )


def _parts_body(parts: list[dict]) -> httpx.Response:
    """The answer of the model: the free text with the delimiter.

    LSBN-S-21 (3.10.0): the contract of the `split` operation — the delimiter (free
    text); the part titles come in a separate call of the `title` operation.
    """
    content = f"\n{SPLIT_PARTS_DELIMITER}\n".join(
        part["text"] for part in parts
    )
    return httpx.Response(
        200,
        json={
            "model": "m",
            "created_at": "2026-10-26T12:00:00Z",
            "message": {"role": "assistant", "content": content},
            "done": True,
        },
    )


SOURCE = (
    "Интеграция офиса: ретроспектива назначена на 12 сентября 2026, 14:00, "
    "переговорная Браво; в фолоумапе обновление роадстрана до осени 2026."
)


class TestSummarySplit:
    def test_split_full_coverage_single_round(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Coverage 1.0 from the first response — rounds=1, no follow-up."""
        settings = _split_settings(monkeypatch)
        service, recorder = _split_service(
            settings,
            # splitting + a valid part title (through the same cycle, P-18)
            [_parts_body([{"text": SOURCE}]), _title_body()],
        )
        result = service.split(SOURCE)
        assert result.rounds == 1
        assert [part.text for part in result.parts] == [SOURCE]
        # The calls: splitting + the part title (the `title` operation).
        assert recorder.calls == 2
        # The prompt is the split registry: system split, user with the source.
        payload = json.loads(recorder.requests[0].read().decode())
        assert SOURCE in str(payload["messages"][-1]["content"])
        service.close()

    def test_split_long_part_triggers_followup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A follow-up for a long part: 2 rounds, the second response is accepted."""
        settings = _split_settings(monkeypatch)
        long_part = SOURCE + "x" * (settings.max_note_chars + 1)  # > the soft limit
        service, recorder = _split_service(
            settings,
            [
                _parts_body([{"text": long_part}]),
                _parts_body([{"text": SOURCE}]),
                _title_body(),
            ],
        )
        result = service.split(SOURCE)
        assert result.rounds == 2
        # The calls: splitting, the follow-up and the part title.
        assert recorder.calls == 3
        # The follow-up is the same thread (FR-40.1): 4 messages, the validator claim
        # names the part and its limit.
        followup = json.loads(recorder.requests[1].read().decode())
        assert len(followup["messages"]) == 4
        claim = str(followup["messages"][-1]["content"])
        assert f"лимит {settings.max_note_chars}, раздели" in claim
        service.close()

    def test_split_fragment_ceiling_triggers_followup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fragmentation above minimum+SPLIT_PARTS_SLACK — a follow-up, then a refusal.

        The live case of 11.11.2026: the "one part per fact" hint split the note
        into 75 crumbs; the ceiling requires compacting the parts.
        """
        settings = _split_settings(monkeypatch)
        fragments = [{"text": "крошка"} for _i in range(1, 5)]
        service, recorder = _split_service(
            settings,
            [_parts_body(fragments), _parts_body(fragments)],
        )
        from app.services.summary import MergeIncompleteError

        with pytest.raises(MergeIncompleteError):
            service.split(SOURCE)
        assert recorder.calls == 2
        # The second call is a follow-up (in the operations mode its text may be truncated
        # by the `max_note_chars` ceiling — what matters is that the call happened).
        followup = json.loads(recorder.requests[1].read().decode())
        assert followup["messages"], followup
        service.close()

    def test_split_coverage_does_not_block_the_judge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Low facts coverage — a follow-up, not a silent answer (3.10.0).

        In the single mode the contract keeps the completeness in the code (the
        `SPLIT_FACTS_FLOOR` threshold): a splitting that lost facts gets a second round;
        the facts decision is made by the judge (3.5.8, O. decision 11.11.2026).
        """
        settings = _split_settings(monkeypatch)
        service, recorder = _split_service(
            settings,
            [
                _parts_body([{"text": "совсем другой текст без фактов"}]),
                _parts_body([{"text": SOURCE}]),
                _title_body(),
            ],
        )
        result = service.split(SOURCE)
        assert result.rounds == 2
        assert [part.text for part in result.parts] == [SOURCE]
        assert recorder.calls == 3  # splitting, follow-up, part title
        service.close()

    def test_split_long_part_still_triggers_followup_and_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The part length limit is still hard: two long parts -> a refusal."""
        settings = _split_settings(monkeypatch)
        long_text = "x" * (settings.max_note_chars + 10)
        service, _ = _split_service(
            settings,
            [
                _parts_body([{"text": long_text}]),
                _parts_body([{"text": long_text}]),
            ],
        )
        from app.services.summary import MergeIncompleteError

        with pytest.raises(MergeIncompleteError):
            service.split(SOURCE)
        service.close()

    def test_split_empty_content_is_off_contract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty content is a refusal (lsbdef-0008), not a silent empty list."""
        settings = _split_settings(monkeypatch)
        service, _ = _split_service(
            settings,
            [
                httpx.Response(
                    200,
                    json={
                        "model": "m",
                        "created_at": "2026-10-26T12:00:00Z",
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                    },
                )
            ],
        )
        from app.services.summary import SummaryError

        with pytest.raises(SummaryError):
            service.split(SOURCE)
        service.close()

    def test_split_rejects_empty_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = _split_settings(monkeypatch)
        service, _ = _split_service(settings, [])
        with pytest.raises(ValueError):
            service.split("   ")
        service.close()


# --- F-34: the split slot is visible in /health.operations -------------------


class TestSplitOperationHealth:
    def test_split_model_visible_in_health_operations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SPLIT_MODEL overrides the slot: /health.operations shows it."""
        _env(monkeypatch, 1500)
        monkeypatch.setenv("SPLIT_MODEL", "splitter-7b")
        get_settings.cache_clear()
        init_db(get_settings())
        with TestClient(create_app()) as client:
            body = client.get("/health").json()
        operations = body["operations"]
        assert "split" in operations
        assert operations["split"]["model"] == "splitter-7b"
        assert operations["split"]["source"] == "op"  # overridden by the operation

    def test_split_takes_its_own_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without SPLIT_* the splitting takes the operation default (there is one mode, 3.10.0).

        The slot layer is out of the chain: the value of the `summary` group does not
        reach the `split` operation — the source is `default`.
        """
        _env(monkeypatch, 1500)
        # The general test environment sets the operation names — here `SPLIT_*`
        # are not set (the slot layer is out of the chain, LSBN-S-21).
        monkeypatch.delenv("SPLIT_MODEL", raising=False)
        monkeypatch.delenv("SPLIT_BASE_URL", raising=False)
        get_settings.cache_clear()
        init_db(get_settings())
        with TestClient(create_app()) as client:
            body = client.get("/health").json()
        split = body["operations"]["split"]
        assert split["model"] == ""
        assert split["source"] == "default"


# --- save_migration_parts: the limit guard -------------------------------------


class TestSaveMigrationPartsGuard:
    def test_oversized_part_rolls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A part longer than 1500 — a validation refusal, the transaction rolls back whole."""
        _migrate_down(monkeypatch)
        from app.services.notes import NoteValidationError

        service = NoteService(get_settings())
        with pytest.raises(NoteValidationError):
            service.save_migration_parts(
                2, "default", [("Часть", _LONG)]  # longer than the target limit
            )
        assert _statuses()[2][0] == "ожидает"  # the status is untouched
        with session(get_settings()) as conn:
            assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 1
