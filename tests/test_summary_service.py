"""SummaryService (Phase 4, step 1; Phase 11 — transport via LLMClient).

The chat contract of the summary slot: ollama — POST /api/chat (the payload is
the former one MINUS keep_alive — byte-for-byte), openai — /v1/chat/completions; mode "B".
Unit tests run over httpx.MockTransport — no network; the live summary slot is
covered by the integration tests (marker `integration`). Contracts: ARCH §4.7
(prompt/parameters), REQUIREMENTS §5.5 (thinking is not limited; empty
content = refusal), prompts — from the registry (decision №7).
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
    """Settings with the env overridden (the test environment by default)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def ok_body(content: str = "Краткое содержание одним предложением.") -> dict:
    """The normal /api/chat response (the thinking field is present — it is dropped)."""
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
    """Transport log: counts the requests and hands out scripted responses in order."""

    def __init__(self, actions: list) -> None:
        self.actions = actions  # httpx.Response | Exception, one per call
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


# --- the success path --------------------------------------------------------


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
    assert service.last_attempt_ok is None  # health does not lie before the first data
    service.close()


def test_thinking_field_is_discarded(monkeypatch) -> None:
    """Mode "B": reasoning never reaches the DB — only content is returned."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    summary = service.summarize(NOTE)
    assert "рассуждаем" not in summary.text
    assert summary.text == ok_body()["message"]["content"]


def test_content_stripped(monkeypatch) -> None:
    """Spaces/newlines around content are trimmed carefully."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("  предложение. \n"))]
    )
    assert service.summarize(NOTE).text == "предложение."


# --- the request contract (ARCH §4.7) ----------------------------------------


def test_request_url_path_and_model(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    request = recorder.requests[0]
    assert request.url.path == "/api/chat"
    # LSBN-S-21: the address and the model of the summarize operation (env SUMMARIZE_*).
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
    # LSBN-E-2 (P-03): the request body contract — in the `capped` mode.
    settings = make_settings(monkeypatch, SUMMARIZE_BUDGET_MODE="capped")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    payload = last_payload(recorder)
    assert payload["stream"] is False
    # №49: the code default is auto (0); with an unknown context the former
    # v3.1.0 ceiling applies (legacy 35000) — the behaviour has not changed.
    assert settings.summarize_num_predict is None
    assert payload["options"]["num_predict"] == 35000
    assert payload["options"]["temperature"] == 0.1
    assert "keep_alive" not in payload  # decision №6: the model is managed by the server


def test_ollama_payload_bytes_minus_keep_alive(monkeypatch) -> None:
    """The ollama payload is the former one MINUS keep_alive — byte-for-byte (decision №6).

    The keys and their order are exactly as in v2.0 (model, messages, stream,
    num_predict, temperature), the keep_alive field is removed; think is not sent
    while the operation flag is unset.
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
            # LSBN-E-2 (P-04): the window is always declared — the code default.
            "num_ctx": 32768,
        },
    }
    assert recorder.requests[0].read() == json.dumps(
        expected, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_think_false_payload_bytes_minus_keep_alive(monkeypatch) -> None:
    """SUMMARY_THINK=false: the former payload with "think": false at the end
    (minus keep_alive) — byte-for-byte (decision №6)."""
    # LSBN-S-21: the think flag of the `summarize` operation — env `SUMMARIZE_THINK`.
    # LSBN-E-2 (P-03): the request body contract — in the `capped` mode.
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
            # LSBN-E-2 (P-04): the window is always declared — the code default.
            "num_ctx": 32768,
        },
        "think": False,
    }
    assert recorder.requests[0].read() == json.dumps(
        expected, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_system_prompt_taken_from_registry(tmp_path, monkeypatch) -> None:
    """The prompt comes from the registry (decision №7): a non-empty file wins over
    the built-in one and goes into the request (user templates — the registry constants)."""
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
    """The think flag is unset (the operation default): no think field in the request (§5.5)."""
    settings = make_settings(monkeypatch)
    assert settings.summarize_think is None
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.summarize(NOTE)
    assert "think" not in last_payload(recorder)


def test_think_false_explicit_when_disabled(monkeypatch) -> None:
    """SUMMARIZE_THINK=false: an explicit "think": false goes into the call (ARCH §4.7)."""
    settings = make_settings(monkeypatch, SUMMARIZE_THINK="false")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert settings.summarize_think is False
    service.summarize(NOTE)
    assert last_payload(recorder)["think"] is False


def test_read_timeout_from_env(monkeypatch) -> None:
    """SUMMARIZE_TIMEOUT_SEC sets the client read timeout of the operation (§8)."""
    settings = make_settings(monkeypatch, SUMMARIZE_TIMEOUT_SEC="7")
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service._llm.spec.read_timeout == 7.0
    assert service._llm._client.timeout.connect == CONNECT_TIMEOUT_SEC_OLLAMA == 2.0
    service.close()


# --- transparency: the service = transport, the limit lives at the save point ----


def test_service_returns_content_as_is(monkeypatch) -> None:
    """The service itself does not cut content: a valid response (≤ MAX_SUMMARY_CHARS —
    the 3.10.0 validator) is returned verbatim, without double trimming; the hard
    summary limit lives at the save point — the worker calls summary.cap_summary
    (worker.process_summary_pending; the P-15b guard is a separate
    surface). A response longer than the limit is a repair-cycle violation, not trimming
    (tests/test_summary_repair.py)."""
    settings = make_settings(monkeypatch)
    near_limit_content = "д" * (settings.max_summary_chars - 1)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body(near_limit_content))]
    )
    assert service.summarize(NOTE).text == near_limit_content
    service.close()


# --- refusals: HTTP, format, empty content -------------------------------------


def test_http_error_raises_without_retry(monkeypatch) -> None:
    """An HTTP error is a refusal; there are no retries (the worker back-off is responsible)."""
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
    """The response contract of the merge operation — free text (LSBN-S-11).

    "Raw" quotes in the text are ordinary text: neither JSON nor repair; the parts
    are split by the delimiter line, the text is not damaged.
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
    """A response without parts (only the delimiter line) — the `no_parts` violation
    of the repair cycle (3.10.0: an empty/unparsed response is repaired in the thread,
    oq-resolutions; LSBN-S-21: a structural refusal is a response without a single
    part). Without progress within `max_rounds` — MergeIncompleteError."""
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
    """A malformed response (not an object) — the refusal of the slot client (§5.5):
    content cannot be extracted from such a response — a refusal, not a summary."""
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
    """A response without the thinking field: an honest "empty response" (LSBN-T-33 —
    an empty content with a NON-EMPTY thinking is classified differently)."""
    body = ok_body(content)
    body["message"] = {"role": "assistant", "content": content}
    return body


def test_empty_content_is_treated_as_failure(monkeypatch) -> None:
    """The §5.5 safeguard: an empty content is a refusal, not a summary."""
    for content in ("", "   \n\t"):
        settings = make_settings(monkeypatch)
        service, _ = make_service(
            settings, [httpx.Response(200, json=_empty_body(content))]
        )
        with pytest.raises(SummaryError, match="nothing saved"):
            service.summarize(NOTE)
        assert service.last_attempt_ok is False


def test_empty_content_with_thinking_is_empty(monkeypatch) -> None:
    """Release 3.10.0 (P-13, spec 6.7): an empty content with `stop` and thinking is
    `empty` (the `empty_with_thinking` violation, repaired in the wave 3 thread),
    not a "consumed budget": repaired in the thread, and without progress — the cycle
    quarantine (no_progress); the outcome comes from `outcome_for`."""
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


# --- transport refusals -------------------------------------------------------


def test_connection_refused_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.ConnectError("refused")])
    with pytest.raises(SummaryError, match="недоступен"):
        service.summarize(NOTE)
    assert recorder.calls == 1


def test_read_timeout_raises(monkeypatch) -> None:
    """A timeout > SUMMARIZE_TIMEOUT_SEC is a refusal (the time budget is not infinite)."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.ReadTimeout("медленно", request=None)])
    with pytest.raises(SummaryError, match="(timeout)"):
        service.summarize(NOTE)


# --- input --------------------------------------------------------------------


def test_empty_note_text_value_error(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    for text in ("", "   "):
        with pytest.raises(ValueError, match="пустой"):
            service.summarize(text)
    assert recorder.calls == 0  # never went to the network

# --- merge: merging duplicates as a list of parts (Phase 8, 2.2; LSBN-F-23) -------


TEXT_A = "Купил молоко и хлеб по дороге домой."
TEXT_B = "По пути домой зашёл в магазин — взял молоко и хлеб."
# A text covering the sources (the F-23 completeness check by significant tokens).
MERGED = (
    "Купил молоко и хлеб по дороге домой; по пути домой зашёл в магазин — "
    "взял молоко и хлеб."
)


def parts_body(*parts: tuple[str, str]) -> dict:
    """The normal merge response: free text, the parts separated by the
    `=== PART ===` line (`parts-by-delimiter` contract, 3.9.0 LSBN-S-12).

    There are no titles in the response: the code sets them (the first part keeps the
    title of the earlier note, the rest wait in the `title` queue).
    """
    return ok_body(
        f"\n{SPLIT_PARTS_DELIMITER}\n".join(text for _title, text in parts)
    )


COVERING = [("Молоко и хлеб", MERGED)]


def test_merge_returns_parts(monkeypatch) -> None:
    """A successful merge (F-23 item 1): the response is a list of parts with their titles."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=parts_body(*COVERING))])
    merged = service.merge(TEXT_A, TEXT_B, title="Молоко и хлеб")
    assert [(p.title, p.text) for p in merged.parts] == COVERING
    assert merged.rounds == 1  # no follow-up was needed
    assert merged.meta.operation == "merge"
    assert len(merged.metas) == 1
    assert service.last_attempt_ok is True
    service.close()


def test_merge_system_prompt_and_marked_texts(monkeypatch) -> None:
    """The merge prompt (F-23): the parts-list contract with a limit; both texts in
    one user message, marked and in the "earlier -> later" order."""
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
    # F-23 contract: parts by the delimiter line, the part limit = the soft
    # note limit (from the build settings — LSBN-T-26)
    assert SPLIT_PARTS_DELIMITER in messages[0]["content"]
    assert f"{get_settings().max_note_chars}-character note limit" in messages[0]["content"]
    # there is no numeric output budget in the prompt: the code holds the ceiling, not the model
    assert "35000" not in messages[0]["content"]
    # both texts in ONE user message: the earlier one is TEXT 1, the later one is TEXT 2;
    # at the end — a hint about the size and the minimum number of parts (LSBN-D-13)
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith(
        "TEXT 1:\n" + TEXT_A + "\n\nTEXT 2:\n" + TEXT_B
    )
    expected_parts = -(-(len(TEXT_A) + len(TEXT_B)) // settings.max_note_chars)
    assert "SIZE:" in messages[1]["content"]
    assert f"at least {expected_parts} part" in messages[1]["content"]
    # the rest is as in summarize (the same model and parameters, ARCH §4.7)
    assert payload["model"] == settings.merge_model
    assert payload["stream"] is False
    assert settings.merge_num_predict == 0  # №49: the code default is auto
    assert payload["options"]["num_predict"] == 35000  # the legacy merge ceiling
    service.close()


def test_merge_long_part_triggers_followup(monkeypatch) -> None:
    """A part longer than the limit (F-23 item 2): ONE follow-up in the SAME THREAD
    (3.10.0, FR-40.1 — exactly four messages), the claim names the part number
    and the limit; at most 2 rounds."""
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
    assert recorder.calls == 2  # round 1 + follow-up, there is no third
    assert merged.rounds == 2
    assert [(p.title, p.text) for p in merged.parts] == COVERING
    assert len(merged.metas) == 2
    # the follow-up: system, user with the sources, assistant with the round 1 response,
    # user with the validator claim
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
    """Completeness (F-23 item 4): the parts lose the content of the sources — a follow-up;
    two rounds did not help — MergeIncompleteError (the pair is deferred,
    silent truncation is forbidden)."""
    settings = make_settings(monkeypatch)
    lossy = [("Молоко", "Купил молоко.")]  # bread/shop/dates are lost
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=parts_body(*lossy)),
            httpx.Response(200, json=parts_body(*lossy)),
        ],
    )
    with pytest.raises(MergeIncompleteError, match="merge incomplete"):
        service.merge(TEXT_A, TEXT_B)
    assert recorder.calls == 2  # exactly two rounds
    assert service.last_attempt_ok is False
    service.close()


def test_merge_parts_within_limit_passed_through(monkeypatch) -> None:
    """Parts within the limit are returned as is, without traces of truncation (the parts
    cover the sources — the completeness check of item 4 passes from the first round)."""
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
    """An HTTP refusal, an empty content and a non-JSON body — SummaryError: a retry
    by back-off, not a follow-up. A response without a single part (only the delimiter line)
    is the `no_parts` violation of the repair cycle (3.10.0: an empty/unparsed response
    is repaired in the thread, oq-resolutions); without progress —
    MergeIncompleteError, the pair is deferred."""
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
    """An empty text of one of the notes — a ValueError before the Ollama call."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(
        settings, [httpx.Response(200, json=parts_body(*COVERING))]
    )
    for pair in (("", TEXT_B), ("   ", TEXT_B), (TEXT_A, ""), (TEXT_A, "  ")):
        with pytest.raises(ValueError, match="пустая"):
            service.merge(*pair)
    assert recorder.calls == 0  # never went to the network
    service.close()


def test_merge_title_capped_to_five_words(monkeypatch) -> None:
    """The title of the first part is the title of the earlier note, cut to 5 words.

    In the `parts-by-delimiter` contract there are no titles in the response: the code
    sets them (the title-dogfood precedent: cutting is code, validation is the write point).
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
    """merge_coverage: the normalised coverage of the sources by the parts — 1.0 for
    a copy, below MERGE_COVERAGE_MIN when content is lost."""
    assert merge_coverage(TEXT_A + "\n" + TEXT_B, [MERGED]) == 1.0
    assert merge_coverage(TEXT_A + "\n" + TEXT_B, ["Купил молоко."]) < MERGE_COVERAGE_MIN
    assert merge_coverage("ок да", ["что-то совсем другое"]) == 1.0  # no significant tokens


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
