"""The `merge` operation (release 3.9.0, LSBN-S-12) — the answer contract
`parts-by-delimiter` and the defect LSBN-D-13 (the merge parser demanded JSON
— on the live data the answer was `off_contract`).

The merge of a duplicate pair is the operation with the answer contract: the
model answers with free text, the parts are separated by a delimiter line (a
code constant, the same one the split uses), and the code makes the structure
— no JSON, no titles in the answer (the code names the parts: the first one
keeps the title of the earlier note, the others wait for the `title` queue —
the owner's decision Q1 of 15.11.2026).

Release 3.10.0 (LSBN-S-21): the mode of the slot layer is gone — the contract
comes from the registry of the operations only, and the JSON contract (with its
parser and its repairs) is gone with the mode that selected it.

The criteria of the step:
  1. the free text with the delimiter is accepted;
  2. the JSON contract is not in the code any more (a guard);
  3. the completeness stays a CODE check: a lost fact leads to the follow-up,
     not to a silent write; the threshold of the coverage is not lowered;
  4. the title of the first part is the title of the earlier note — no model
     call is made;
  5. the other parts get their titles from the `title` queue;
  6. D-13 is closed: the live answer (free text) is parsed without
     `off_contract`.

A unit without a network: the models are fakes, the merge service is checked
on the real `SummaryService` over `httpx.MockTransport`.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services.notes import NoteService
from app.services.operations import OPERATION_REGISTRY
from app.services.parts_contract import MERGE_COVERAGE_MIN, merge_coverage
from app.services.prompts import SPLIT_PARTS_DELIMITER, PromptRegistry
from app.services.summary import (
    CONTRACT_DELIMITER,
    MergeIncompleteError,
    SummaryService,
    operation_contract,
)
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session
from fakes import HashEmbedder, MergeFailingSummarizer

#: The note limit of the test build (the parts must fit it).
LIMIT = 600

#: The pair of the merge: two versions of the same note.
TEXT_A = (
    "Ретроспектива продукта назначена на 12 сентября 2026, обсуждали 3 релиза "
    "и бюджет на 4 квартала. В фолоумапе обновление роадстрана до осени: версия "
    "2.1 выходит 15 октября 2026, миграция базы занимает 40 минут."
)
TEXT_B = (
    "Решили собрать 5 интервью и перенести демо на 20 ноября 2026, "
    "ответственные — Мария и Павел, сроки согласовать до 3 октября 2026. Ещё "
    "риски: лимит 10 пользователей на демо и 2 недели на миграцию данных."
)

#: The two parts of the happy path: every significant token of the sources is
#: kept (the coverage check of the merge must pass).
PART_ONE = (
    TEXT_A
    + " Ретроспектива продукта и релиз 2.1 закрыты 15 октября 2026, миграция "
    "базы занимает 40 минут и идёт по шагам."
)
PART_TWO = (
    TEXT_B
    + " Демо перенесли на 20 ноября 2026, бюджет 500 тысяч рублей, риски "
    "зафиксированы."
)

#: The answer of the new contract: the parts separated by the delimiter line.
FREE_TEXT_ANSWER = f"{PART_ONE}\n{SPLIT_PARTS_DELIMITER}\n{PART_TWO}"

#: The answer of the legacy contract: the JSON object with the parts.
JSON_ANSWER = json.dumps(
    {
        "parts": [
            {"title": "Ретроспектива и релиз", "text": PART_ONE},
            {"title": "Интервью и риски", "text": PART_TWO},
        ]
    },
    ensure_ascii=False,
)

#: The live pair of the prod merge (LSBN-D-13): two versions of one note.
LIVE_A = "Ежедневный бэкап кластера: проверяем снимок и журнал репликации утром."
LIVE_B = "Ежедневный бэкап кластера: проверяем снимок и журнал репликации вечером."

#: The live answer of the prod merge (LSBN-D-13): the prose of the model, not
#: a JSON object — the old parser refused it (`off_contract`).
LIVE_ANSWER = (
    "Ежедневный бэкап кластера: проверяем снимок и журнал репликации утром, "
    "а вечером — только журнал репликации."
)

def _settings(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    limit: int = LIMIT,
):
    """The test settings: own database, the operation env, the note limit."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("MAX_NOTE_CHARS", str(limit))
    # The pause opens at the first failure (the breaker of the operation).
    monkeypatch.setenv("SLOT_PAUSE_AFTER", "1")
    # LSBN-S-21 (3.10.0): the flag `SLOT_MODEL` is gone — the operations have
    # their own env, and the contour must not carry the flag.
    monkeypatch.delenv("SLOT_MODEL", raising=False)
    monkeypatch.setenv("MERGE_MODEL", "test-merge-model")
    monkeypatch.setenv("MERGE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("TITLE_MODEL", "test-title-model")
    monkeypatch.setenv("TITLE_BASE_URL", "http://127.0.0.1:1")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _ok_body(content: str) -> dict:
    """The answer of the model (`/api/chat`)."""
    return {
        "model": "test-summary-model",
        "created_at": "2026-11-15T12:00:00Z",
        "message": {"role": "assistant", "content": content},
        "done": True,
    }


class _Script:
    """The scripted answers of the transport: one per call (the last repeats)."""

    def __init__(self, answers: list) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = (
            self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        )
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json=_ok_body(answer))

    @property
    def calls(self) -> int:
        return len(self.requests)


def _service(settings, answers: list, registry=None) -> tuple[SummaryService, _Script]:
    """The merge service over a scripted transport."""
    script = _Script(answers)
    service = SummaryService(
        settings, transport=httpx.MockTransport(script.handler), registry=registry
    )
    return service, script


def _payload(request: httpx.Request) -> dict:
    """The body of the request."""
    return json.loads(request.read().decode())


def _system(request: httpx.Request) -> str:
    """The system prompt of the request."""
    for message in _payload(request)["messages"]:
        if message["role"] == "system":
            return str(message["content"])
    return ""


def _user(request: httpx.Request) -> str:
    """The user message of the request."""
    for message in _payload(request)["messages"]:
        if message["role"] == "user":
            return str(message["content"])
    return ""


# --- criterion 1: the free text with the delimiter ---------------------------


def test_the_operation_mode_merge_accepts_the_free_text(tmp_path, monkeypatch):
    """The answer of the new contract: the free text split by the delimiter."""
    settings = _settings(tmp_path, monkeypatch)
    service, script = _service(settings, [FREE_TEXT_ANSWER])
    result = service.merge(TEXT_A, TEXT_B, title="Ранняя заметка")
    assert [part.text for part in result.parts] == [PART_ONE, PART_TWO]
    assert script.calls == 1  # the merge call only — no title call
    assert [part.title for part in result.parts] == ["Ранняя заметка", ""]


def test_the_prompt_of_the_new_contract_names_the_delimiter(tmp_path, monkeypatch):
    """The prompt of the new contract: the delimiter verbatim, no JSON."""
    settings = _settings(tmp_path, monkeypatch)
    service, script = _service(settings, [FREE_TEXT_ANSWER])
    service.merge(TEXT_A, TEXT_B)
    system = _system(script.requests[0])
    assert SPLIT_PARTS_DELIMITER in system
    assert "JSON" not in system
    assert '"parts"' not in system
    # The requirements of self-sufficiency and completeness stay.
    assert "SELF-CONTAINED" in system
    assert "do not drop anything" in system


def test_the_json_answer_is_not_required_in_the_operation_mode(tmp_path, monkeypatch):
    """The factual behaviour of the parser: the JSON answer is plain text."""
    # The note limit is bigger here: the JSON answer is one part of free text.
    settings = _settings(tmp_path, monkeypatch, limit=2000)
    service, _script = _service(settings, [JSON_ANSWER])
    result = service.merge(TEXT_A, TEXT_B)
    # The JSON is not parsed as JSON any more: it is one part of free text.
    assert len(result.parts) == 1
    assert result.parts[0].text == JSON_ANSWER


def test_the_contract_of_the_merge_comes_from_the_registry(tmp_path, monkeypatch):
    """The contract of the operation — the registry's one (the one mode)."""
    settings = _settings(tmp_path, monkeypatch)
    assert OPERATION_REGISTRY["merge"].contract == CONTRACT_DELIMITER
    assert operation_contract(settings, "merge") == CONTRACT_DELIMITER


def test_the_operator_file_wins_over_the_builtin_prompt(tmp_path, monkeypatch):
    """The file of the new key has priority over the built-in text."""
    settings = _settings(tmp_path, monkeypatch)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    custom = "Сведи заметки в части и раздели их строкой === PART ===."
    (prompts / "summary_merge_system_delimiter.txt").write_text(
        custom, encoding="utf-8"
    )
    registry = PromptRegistry(prompts_dir=prompts, max_note_chars=LIMIT)
    service, script = _service(settings, [FREE_TEXT_ANSWER], registry=registry)
    service.merge(TEXT_A, TEXT_B)
    assert _system(script.requests[0]) == custom




def test_the_json_contract_is_gone(tmp_path, monkeypatch):
    """A guard: there is no JSON contract in the code (LSBN-S-21, 3.10.0).

    The parts contract is a single one (`parts-by-delimiter`, from the operation
    registry), therefore the JSON parts parser and its fixes were removed together
    with the mode that selected them.
    """
    import app.services.summary as summary_module

    assert not hasattr(summary_module, "CONTRACT_JSON")
    assert not hasattr(summary_module, "SPLIT_CONTRACT_JSON")
    assert not hasattr(summary_module, "_parse_merge_parts")
    assert not hasattr(summary_module, "_escape_raw_quotes")
    assert not hasattr(summary_module.SummaryService, "_extract_json")




def test_the_lost_fact_leads_to_the_followup(tmp_path, monkeypatch):
    """The loss of a fact — the follow-up call, not a silent write."""
    settings = _settings(tmp_path, monkeypatch)
    thin = (
        "Ретроспектива продукта назначена на 12 сентября 2026, обсуждали релизы "
        "и бюджет на кварталы, риски обсудили отдельно в следующей части заметки."
    )
    assert merge_coverage(f"{TEXT_A}\n{TEXT_B}", [thin]) < MERGE_COVERAGE_MIN
    service, script = _service(settings, [thin, thin])
    with pytest.raises(MergeIncompleteError):
        service.merge(TEXT_A, TEXT_B)
    assert script.calls == 2  # the coverage check — the follow-up


def test_the_followup_asks_for_the_same_format(tmp_path, monkeypatch):
    """The follow-up round keeps the SAME format instruction (3.10.0,
    FR-40.1: the loop appends no format instruction of its own — the claim
    goes as a user message of the SAME thread, whose system prompt names
    the delimiter)."""
    settings = _settings(tmp_path, monkeypatch)
    thin = (
        "Ретроспектива продукта назначена на 12 сентября 2026, обсуждали релизы "
        "и бюджет на кварталы, риски обсудили отдельно в следующей части заметки."
    )
    service, script = _service(settings, [thin, thin])
    with pytest.raises(MergeIncompleteError):
        service.merge(TEXT_A, TEXT_B)
    # The follow-up is the same thread: the system prompt names the delimiter
    # again; the claim names the lost coverage, not a new format.
    assert _system(script.requests[1]) == _system(script.requests[0])
    assert SPLIT_PARTS_DELIMITER in _system(script.requests[1])
    messages = _payload(script.requests[1])["messages"]
    assert len(messages) == 4
    claim = str(messages[-1]["content"])
    assert "Покрытие" in claim
    assert "one JSON object" not in claim


def test_the_coverage_threshold_is_not_lowered():
    """The threshold of the completeness check is the strict one."""
    assert MERGE_COVERAGE_MIN == 1.0


# --- criterion 4: the title of the first part is the earlier note's ----------


def test_the_first_part_keeps_the_title_of_the_earlier_note(tmp_path, monkeypatch):
    """The first part — the title of the earlier note, without a model call."""
    settings = _settings(tmp_path, monkeypatch)
    service, script = _service(settings, [FREE_TEXT_ANSWER])
    result = service.merge(TEXT_A, TEXT_B, title="Ранняя заметка")
    assert result.parts[0].title == "Ранняя заметка"
    assert result.parts[1].title == ""  # no title — the `title` queue
    assert script.calls == 1  # no title call in the merge path


def test_the_title_of_the_earlier_note_is_trimmed_to_the_limit(tmp_path, monkeypatch):
    """A long title of the earlier note — trimmed to TITLE_MAX_WORDS."""
    settings = _settings(tmp_path, monkeypatch)
    service, _script = _service(settings, [FREE_TEXT_ANSWER])
    result = service.merge(
        TEXT_A, TEXT_B, title="Ретроспектива продукта назначена на сентябрь"
    )
    assert len(result.parts[0].title.split()) == 5


def test_the_earlier_note_without_a_title_leaves_the_first_part_titleless(
    tmp_path, monkeypatch
):
    """The earlier note has no title — the first part waits for the queue too."""
    settings = _settings(tmp_path, monkeypatch)
    service, _script = _service(settings, [FREE_TEXT_ANSWER])
    result = service.merge(TEXT_A, TEXT_B, title=None)
    assert [part.title for part in result.parts] == ["", ""]


# --- criterion 5: the other parts get the title from the `title` queue -------


def _merge_job(worker: BackgroundWorker, settings, note_id: int, older_id: int):
    """A merge job in the queue — as the judge loop places it."""
    worker._create_job(
        "summary", "merge", note_id, payload=json.dumps({"older_id": older_id})
    )


def _worker(settings, summarizer) -> BackgroundWorker:
    """A worker with the given summarizer."""
    return BackgroundWorker(settings, HashEmbedder(8), summarizer)


def _merge_pair(settings) -> tuple[int, int]:
    """The pair of the merge: an earlier note with a title and a later one."""
    notes = NoteService(settings)
    older_id = notes.save(TEXT_A, title="Ранняя заметка")["id"]
    newer_id = notes.save(TEXT_B, title="Поздняя заметка")["id"]
    return older_id, newer_id


def _titles(settings) -> list[tuple[int, str | None]]:
    """The alive notes: their ids and titles."""
    with session(settings) as conn:
        rows = conn.execute(
            "SELECT id, title FROM notes WHERE deleted_at IS NULL ORDER BY id"
        ).fetchall()
    return [(int(row["id"]), row["title"]) for row in rows]


def test_the_part_without_a_title_is_written_with_null(tmp_path, monkeypatch):
    """The merge path: the first part keeps the title, the other one is NULL."""
    settings = _settings(tmp_path, monkeypatch)
    service, _script = _service(settings, [FREE_TEXT_ANSWER])
    worker = _worker(settings, service)
    older_id, newer_id = _merge_pair(settings)
    _merge_job(worker, settings, newer_id, older_id)
    assert worker.process_merge_pending() == 1
    # The sources are in the trash, the parts are the alive notes.
    with session(settings) as conn:
        alive = conn.execute(
            "SELECT COUNT(*) c FROM notes WHERE deleted_at IS NULL"
        ).fetchone()["c"]
        trashed = conn.execute(
            "SELECT COUNT(*) c FROM notes WHERE deleted_at IS NOT NULL"
        ).fetchone()["c"]
    assert alive == 2 and trashed == 2
    titles = [title for _note_id, title in _titles(settings)]
    assert sorted(title for title in titles if title) == ["Ранняя заметка"]
    assert titles.count(None) == 1  # the second part — NULL (the title queue)


def test_the_title_job_names_the_part_later(tmp_path, monkeypatch):
    """The part without a title is picked up by the `title` job."""
    settings = _settings(tmp_path, monkeypatch)
    service, script = _service(settings, [FREE_TEXT_ANSWER, "Заголовок части"])
    worker = _worker(settings, service)
    older_id, newer_id = _merge_pair(settings)
    _merge_job(worker, settings, newer_id, older_id)
    worker.process_merge_pending()
    # The queue of the title job: the note with a NULL title.
    with session(settings) as conn:
        queued = conn.execute(
            "SELECT COUNT(*) c FROM notes WHERE title IS NULL AND deleted_at IS NULL"
        ).fetchone()["c"]
    assert queued == 1
    assert worker.process_title_pending() == 1
    titles = [title for _note_id, title in _titles(settings)]
    assert "Заголовок части" in titles
    assert None not in titles  # the titleless part is named


# --- criterion 6: the legacy contract did not change --------------------------




def test_the_live_answer_is_parsed_without_off_contract(tmp_path, monkeypatch):
    """The live answer (free text, as on the prod) — no `off_contract`."""
    settings = _settings(tmp_path, monkeypatch)
    service, _script = _service(settings, [LIVE_ANSWER])
    result = service.merge(LIVE_A, LIVE_B)
    assert len(result.parts) == 1
    assert result.parts[0].text == LIVE_ANSWER




def test_the_refusal_of_the_merge_goes_to_the_merge_breaker(tmp_path, monkeypatch):
    """The `operation` mode: the refusal of the merge — the `merge` breaker."""
    settings = _settings(tmp_path, monkeypatch)
    worker = _worker(settings, MergeFailingSummarizer())
    older_id, newer_id = _merge_pair(settings)
    _merge_job(worker, settings, newer_id, older_id)
    worker.process_merge_pending()
    breaker = worker._breakers["merge"]
    assert breaker.snapshot()["last_outcome"] == "off_contract"
    # The neighbouring operations are not touched.
    for name in ("summarize", "title", "split", "classify"):
        assert worker._breakers[name].snapshot()["last_outcome"] is None


