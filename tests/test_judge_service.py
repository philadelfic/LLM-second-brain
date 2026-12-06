"""JudgeService (Phase 8, Stage 3.1; Phase 11 — the transport through LLMClient).

The chat contract of the judge slot: ollama — POST /api/chat (the previous payload
WITHOUT keep_alive — byte for byte), openai — /v1/chat/completions. The unit tests use
httpx.MockTransport — no network; a live judge slot — the integration ones.
The contracts of the brief: the verdict `**DUPLICATE**` / `**NOT DUPLICATE**` in message.content
(the markdown bold is stripped), `think: false` in the request (the default
JUDGE_THINK=false), the `thinking` field is ignored, an empty
content/an unrecognized verdict/a non-200/a non-JSON — a refusal (JudgeError); the prompts
come from the registry (decision №7).
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.config import get_settings
from app.services import build_services
from app.services.judge import JudgeError, JudgeService
from app.services.llm_client import CONNECT_TIMEOUT_SEC_OLLAMA
from app.services.prompts import PromptRegistry


def make_settings(monkeypatch: pytest.MonkeyPatch, **env: str):
    """Settings with the overridden env (the test environment by default)."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    settings = get_settings()
    get_settings.cache_clear()
    return settings


def ok_body(content: str = "**DUPLICATE**") -> dict:
    """A regular judge answer for /api/chat (the thinking field is present — empty or
    not, we do not read it; with think:false Ollama does not return it at all).

    Release 3.10.0 (P-19): the answer is exactly one marker - the judge validator
    rejects any text outside the marker (`validate_judge`, spec 6.2).
    """
    return {
        "model": "lfm2.5:latest",
        "created_at": "2026-08-30T12:00:00Z",
        "message": {
            "role": "assistant",
            "content": content,
            "thinking": "рассуждения, если think не отключён",
        },
        "done": True,
    }


class Recorder:
    """Transport log: it counts the requests and hands out the scripted answers in order."""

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


def make_service(settings, actions: list) -> tuple[JudgeService, Recorder]:
    recorder = Recorder(actions)
    service = JudgeService(settings, transport=httpx.MockTransport(recorder.handler))
    return service, recorder


def last_payload(recorder: Recorder) -> dict:
    return json.loads(recorder.requests[0].read().decode())


TEXT_NEW = "По дороге домой зашёл в магазин: взял молоко и хлеб."
TEXT_CANDIDATE = "Купил молоко и хлеб по дороге домой."


# --- the success path: verdicts --------------------------------------------------


def test_judge_true_on_duplicate(monkeypatch) -> None:
    """`**DUPLICATE**` in content (markdown bold) → True; the thinking is dropped."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
    assert service.last_attempt_ok is True
    service.close()


def test_judge_false_on_not_duplicate(monkeypatch) -> None:
    """`**NOT DUPLICATE**` → False; the substring "DUPLICATE" inside "NOT DUPLICATE" does not confuse it."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings,
        [httpx.Response(200, json=ok_body("**NOT DUPLICATE**"))],
    )
    assert service.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is False
    assert service.last_attempt_ok is True
    service.close()


def test_verdict_without_markdown_bold(monkeypatch) -> None:
    """An answer without the markdown bold is parsed too.

    The strict contract of release 3.10.0 (P-19): only the marker, no explanatory
    tail — a tail is a `format` violation (`test_judge_repair.py`).
    """
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("DUPLICATE"))]
    )
    assert service.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is True
    service.close()


def test_verdict_is_case_insensitive(monkeypatch) -> None:
    """The case does not matter: the model may answer not strictly."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("not duplicate"))]
    )
    assert service.judge(TEXT_NEW, TEXT_CANDIDATE).verdict is False
    service.close()


def test_last_attempt_ok_none_before_attempts(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service.last_attempt_ok is None  # health does not lie before the first data
    service.close()


# --- the request contract ---------------------------------------------------------


def test_request_url_path_and_model(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    request = recorder.requests[0]
    assert request.url.path == "/api/chat"
    assert str(request.url).startswith(settings.judge_base_url)
    payload = last_payload(recorder)
    assert payload["model"] == settings.judge_model


def test_messages_system_prompt_and_marked_texts(monkeypatch) -> None:
    """The judge prompt: the duplicate criterion; user — both texts, the new one first."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    payload = last_payload(recorder)
    messages = payload["messages"]
    assert messages[0]["role"] == "system"
    assert "duplicates" in messages[0]["content"]
    assert "DUPLICATE or NOT DUPLICATE" in messages[0]["content"]
    assert messages[1] == {
        "role": "user",
        "content": "TEXT 1:\n" + TEXT_NEW + "\n\nTEXT 2:\n" + TEXT_CANDIDATE,
    }


def test_think_false_in_request_body_by_default(monkeypatch) -> None:
    """JUDGE_THINK=false (the default): the request body carries \"think\": false."""
    settings = make_settings(monkeypatch)
    assert settings.judge_think is False
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert last_payload(recorder)["think"] is False


def test_think_field_absent_when_enabled(monkeypatch) -> None:
    """JUDGE_THINK=true: there is no think field (we do not limit the thinking)."""
    settings = make_settings(monkeypatch, JUDGE_THINK="true", JUDGE_NUM_PREDICT="4096")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert settings.judge_think is True
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert "think" not in last_payload(recorder)


def test_stream_disabled_and_generation_params(monkeypatch) -> None:
    # Release 3.10.0 (LSBN-E-2, P-03): the contract of the request body — in the
    # `capped` mode (the default budget mode is `unlimited`).
    settings = make_settings(monkeypatch, JUDGE_BUDGET_MODE="capped")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    payload = last_payload(recorder)
    assert payload["stream"] is False
    assert payload["options"]["num_predict"] == 256  # №49: the legacy ceiling (the context is unknown)
    assert payload["options"]["temperature"] == 0.1
    assert "keep_alive" not in payload  # decision №6: the model is managed by the server


def test_ollama_payload_bytes_minus_keep_alive(monkeypatch) -> None:
    """The Ollama payload is the previous one MINUS keep_alive (decision №6): the keys and their
    order as in v2.0 (model, messages, stream, num_predict, temperature)
    plus "think": false at the end (the default JUDGE_THINK=false).

    Release 3.10.0 (LSBN-E-2, P-03): the contract of the request body — in the
    `capped` mode (the default budget mode is `unlimited`).
    """
    settings = make_settings(monkeypatch, JUDGE_BUDGET_MODE="capped")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    expected = {
        "model": settings.judge_model,
        "messages": [
            {"role": "system", "content": PromptRegistry().judge_system},
            {
                "role": "user",
                "content": PromptRegistry().judge_user.format(
                    text_new=TEXT_NEW, text_candidate=TEXT_CANDIDATE
                ),
            },
        ],
        "stream": False,
        "options": {
            "num_predict": 256,
            "temperature": 0.1,
            # LSBN-E-2 (P-04): the window is always declared — the code default.
            "num_ctx": 32768,
        },
        "think": False,
    }
    assert recorder.requests[0].read() == json.dumps(
        expected, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_num_predict_from_env(monkeypatch) -> None:
    settings = make_settings(monkeypatch, JUDGE_NUM_PREDICT="16")
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert last_payload(recorder)["options"]["num_predict"] == 16


def test_read_timeout_from_env(monkeypatch) -> None:
    """JUDGE_TIMEOUT_SEC sets the client read timeout of the slot (§8)."""
    settings = make_settings(monkeypatch, JUDGE_TIMEOUT_SEC="7")
    service, _ = make_service(settings, [httpx.Response(200, json=ok_body())])
    assert service._llm.spec.read_timeout == 7.0
    assert service._llm._client.timeout.connect == CONNECT_TIMEOUT_SEC_OLLAMA == 2.0
    service.close()


# --- refusals: HTTP, format, empty content, an unrecognized verdict ---------------


def test_http_error_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(500, text="boom")])
    with pytest.raises(JudgeError, match="HTTP 500"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert recorder.calls == 1
    assert service.last_attempt_ok is False


def test_non_json_response_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, text="<html/>")])
    with pytest.raises(JudgeError, match="не-JSON"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert service.last_attempt_ok is False


def test_non_object_json_raises(monkeypatch) -> None:
    """A malformed answer (not an object) — a refusal of the client: the content cannot
    be extracted — a refusal, not a verdict."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json=[1, 2])])
    with pytest.raises(JudgeError, match="stop_reason=no_progress"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)


def test_missing_message_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.Response(200, json={"done": True})])
    with pytest.raises(JudgeError, match="stop_reason=no_progress"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)


def _empty_body(content: str) -> dict:
    """An answer without the thinking field: an honest "empty answer" (LSBN-T-33 —
    an empty content with a NON-EMPTY thinking is classified differently)."""
    body = ok_body(content)
    body["message"] = {"role": "assistant", "content": content}
    return body


def test_empty_content_is_treated_as_failure(monkeypatch) -> None:
    """An empty content — a refusal (following the summarizer, §5.5)."""
    for content in ("", "   \n\t"):
        settings = make_settings(monkeypatch)
        service, _ = make_service(
            settings, [httpx.Response(200, json=_empty_body(content))]
        )
        with pytest.raises(JudgeError, match="stop_reason=no_progress"):
            service.judge(TEXT_NEW, TEXT_CANDIDATE)
        assert service.last_attempt_ok is False


def test_non_string_content_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings, [httpx.Response(200, json={"message": {"content": None}})]
    )
    with pytest.raises(JudgeError, match="stop_reason=no_progress"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)


def test_verdict_less_content_raises(monkeypatch) -> None:
    """An answer without a verdict — JudgeError: "I don't know" is not turned into "not a duplicate"."""
    settings = make_settings(monkeypatch)
    service, _ = make_service(
        settings,
        [httpx.Response(200, json=ok_body("Не могу определить, разные ли тексты."))],
    )
    with pytest.raises(JudgeError, match="stop_reason=no_progress"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert service.last_attempt_ok is False


# --- the transport refusals ------------------------------------------------------


def test_connection_refused_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.ConnectError("refused")])
    with pytest.raises(JudgeError, match="недоступен"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)
    assert recorder.calls == 1
    assert service.last_attempt_ok is False


def test_read_timeout_raises(monkeypatch) -> None:
    settings = make_settings(monkeypatch)
    service, _ = make_service(settings, [httpx.ReadTimeout("медленно", request=None)])
    # Release 3.10.0 (P-19): a timeout is classified by the cycle (spec 6.7).
    with pytest.raises(JudgeError, match="stop_reason=timeout"):
        service.judge(TEXT_NEW, TEXT_CANDIDATE)


# --- the input ---------------------------------------------------------------------


def test_empty_texts_value_error(monkeypatch) -> None:
    """An empty argument text — ValueError before the call to Ollama."""
    settings = make_settings(monkeypatch)
    service, recorder = make_service(settings, [httpx.Response(200, json=ok_body())])
    for pair in ((TEXT_NEW, ""), ("", TEXT_CANDIDATE), ("   ", TEXT_CANDIDATE)):
        with pytest.raises(ValueError, match="пустая"):
            service.judge(*pair)
    assert recorder.calls == 0  # not a single request went to the network
    service.close()


# --- the DI wiring ---------------------------------------------------------------


def test_build_services_wires_judge(monkeypatch) -> None:
    """`build_services` assembles JudgeService from JUDGE_* (the DI as with summary)."""
    settings = make_settings(monkeypatch)
    services = build_services(settings)
    assert services.judge is not None
    assert type(services.judge).__name__ == "JudgeService"
    services.judge.close()

# --- the verification of the slicing: the batches per segment (12.11.2026) -------------------

def test_plan_verification_single_batch_short_source() -> None:
    from app.services.judge import plan_split_verification

    batches = plan_split_verification(
        "исходник", ["часть 1", "часть 2"], segment_chars=6000, overlap_chars=2000
    )
    assert len(batches) == 1
    assert batches[0][0] == "исходник"
    assert batches[0][1] == ["часть 1", "часть 2"]


def test_plan_verification_long_source_segments_and_assignment() -> None:
    from app.services.judge import plan_split_verification

    source = "x" * 15000
    parts = ["первый блок текста", "середина заметки", "последний кусок"]
    batches = plan_split_verification(
        source, parts, segment_chars=6000, overlap_chars=2000
    )
    # 15000 characters / 6000 → 3 segments; the overlap ≤ 1/4 of a segment (1500).
    assert len(batches) == 3
    assert batches[0][0] == source[:6000]
    assert batches[1][0] == source[4500:10500]
    assert batches[2][0] == source[9000:15000]
    # The parts are distributed across the segments proportionally to the position — one each.
    assert [len(batch[1]) for batch in batches] == [1, 1, 1]


def test_plan_verification_empty_parts_segment_keeps_batch() -> None:
    from app.services.judge import plan_split_verification

    source = "a" * 15000
    batches = plan_split_verification(
        source, ["только начало"], segment_chars=6000, overlap_chars=2000
    )
    # The segments without parts do NOT disappear: the judge will see the emptiness and say MISSING.
    assert len(batches) == 3
    assert batches[2][1] == []


def test_plan_verification_overlap_capped_for_progress() -> None:
    from app.services.judge import plan_split_verification

    # overlap_chars is larger than the segment — the overlap spills a quarter of the segment,
    # the windows crawl (and do not loop on overlap → segment-1).
    batches = plan_split_verification(
        "z" * 5000, ["один"], segment_chars=2000, overlap_chars=2000
    )
    assert len(batches) == 3  # [0:2000], [1500:3500], [3000:5000]


def test_verify_split_long_source_asks_each_batch(monkeypatch) -> None:
    """A source longer than the segment — the verification of each segment; all COMPLETE."""
    settings = make_settings(monkeypatch, SPLIT_VERIFY_SEGMENT_CHARS="2000")
    source = "s" * 5000
    service, recorder = make_service(
        settings,
        [httpx.Response(200, json=ok_body("COMPLETE")) for _ in range(3)],
    )
    assert service.verify_split(source, ["p1", "p2", "p3"]) is None
    assert recorder.calls == 3  # 5000 / 2000 (with an overlap of 500) → 3 segments
    service.close()


def test_verify_split_first_missing_wins(monkeypatch) -> None:
    """The first MISSING — the final verdict; the later batches are not asked."""
    settings = make_settings(monkeypatch, SPLIT_VERIFY_SEGMENT_CHARS="2000")
    source = "s" * 5000
    service, recorder = make_service(
        settings,
        [
            httpx.Response(200, json=ok_body("COMPLETE")),
            httpx.Response(200, json=ok_body("MISSING: число 42")),
        ],
    )
    verdict = service.verify_split(source, ["p1", "p2", "p3"])
    assert verdict is not None and "42" in verdict
    assert recorder.calls == 2  # the third segment was not called
    service.close()


def test_verify_split_batch_garbage_raises(monkeypatch) -> None:
    """An unrecognized batch verdict — JudgeError (as before)."""
    settings = make_settings(monkeypatch, SPLIT_VERIFY_SEGMENT_CHARS="2000")
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("не знаю"))]
    )
    with pytest.raises(JudgeError):
        service.verify_split("s" * 5000, ["p1"])
    service.close()


# --- V-5 (release 3.10.0, P-23): the stop reason gates the split verdict -------


def _runaway_body(content: str) -> dict:
    """A runaway answer: done_reason="length" without a sent limit - the client
    classifies it as stop_reason="runaway"; the text is cut anywhere."""
    body = ok_body(content)
    body["done_reason"] = "length"
    return body


def test_verify_split_runaway_is_not_parsed(monkeypatch) -> None:
    """V-5: a truncated runaway answer is NOT parsed into verdict markers.

    A runaway cuts the answer anywhere: the truncated text beginning with
    COMPLETE must not pass as "nothing is lost" (a silent data loss). The
    quarantine goes by the stop reason - the same route as `_judge_generative`
    (`repair.QUARANTINE_STOPS`).
    """
    from app.services.slot_outcome import SlotOutcome

    settings = make_settings(monkeypatch, SPLIT_VERIFY_SEGMENT_CHARS="2000")
    service, _ = make_service(
        settings, [httpx.Response(200, json=_runaway_body("COMPLETE"))]
    )
    with pytest.raises(JudgeError) as caught:
        service.verify_split("s" * 5000, ["p1"])
    error = caught.value
    assert error.stop_reason == "runaway"
    assert error.outcome == SlotOutcome.TIMEOUT
    assert error.meta is not None and error.meta.stop_reason == "runaway"
    assert service.last_attempt_ok is False
    service.close()


def test_verify_split_complete_stop_answer_is_none(monkeypatch) -> None:
    """V-5 regression: a normal COMPLETE (done_reason="stop") - as before."""
    settings = make_settings(monkeypatch, SPLIT_VERIFY_SEGMENT_CHARS="2000")
    service, _ = make_service(
        settings, [httpx.Response(200, json=ok_body("COMPLETE"))]
    )
    assert service.verify_split("s" * 5000, ["p1"]) is None
    assert service.last_attempt_ok is True
    service.close()


# --- LSBN-F-31 (P-3): the multilabel judge -------------------------------------

from app.services.decision import (  # noqa: E402 - the multilabel section
    DecisionAnswer,
    DecisionQuestion,
    DecisionResult,
    DecisionService,
)
from app.services.dedup_actions import QUESTION_NAMES  # noqa: E402
from app.services.llm_client import LLMClient, SlotSpec  # noqa: E402


class StubDecision:
    """A decider stand-in: the `judge_actions` group + scripted P(true) sets.

    The label follows the transport's cut (`noul >= 0.5` → "true",
    llm_client) - the same contract the live DecisionService client honors.
    """

    def __init__(
        self,
        groups: dict[str, tuple[DecisionQuestion, ...]],
        answers: list[dict[str, float]],
    ) -> None:
        self._groups = groups
        self._answers = list(answers)
        self.calls: list[tuple[str, list[str]]] = []

    def questions_for(self, group: str) -> tuple[DecisionQuestion, ...]:
        return self._groups.get(group, ())

    def decide(self, state, questions, operation):
        self.calls.append((state, [question.name for question in questions]))
        probs = self._answers.pop(0) if self._answers else {}
        answers = {}
        for question in questions:
            if question.name not in probs:
                # The server omitted the answer: the real DecisionService
                # refuses such a reply with `unsupported`; the stub skips it
                # so the judge's own completeness check is exercised.
                continue
            probability = probs[question.name]
            answers[question.name] = DecisionAnswer(
                question=question.name,
                kind=question.kind,
                label="true" if probability >= 0.5 else "false",
                probability=probability,
                confidence=None,
                probabilities={},
                score=None,
                raw={},
            )
        from fakes import fake_meta

        return DecisionResult(answers=answers, meta=fake_meta("decision", "judge"))


def _questions(names) -> tuple:
    return tuple(
        DecisionQuestion(name=name, text=f"{name}?", kind="noul") for name in names
    )


def _multilabel_judge(monkeypatch, probs: list[dict[str, float]]):
    """A JudgeService in the multilabel mode on a stub decider (no network)."""
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    settings = make_settings(monkeypatch)
    registry = PromptRegistry(None)
    group = registry.decision_questions["judge_actions"]
    decider = StubDecision(
        {"judge_actions": group},
        probs,
    )
    # The generative path is never reached in these tests (the stub answers).
    service = JudgeService(
        settings,
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="x")),
        registry=registry,
        decider=decider,
    )
    return service, decider


PROBS_MERGE = {
    "same_entity": 0.9,
    "facts_match": 0.9,
    "contradicts": 0.1,
    "complements": 0.2,
}
PROBS_CONFLICT = {
    "same_entity": 0.9,
    "facts_match": 0.9,
    "contradicts": 0.9,
    "complements": 0.1,
}
PROBS_RELATED = {
    "same_entity": 0.9,
    "facts_match": 0.2,
    "contradicts": 0.1,
    "complements": 0.9,
}
PROBS_UNCERTAIN = {
    "same_entity": 0.2,
    "facts_match": 0.9,
    "contradicts": 0.1,
    "complements": 0.1,
}


def test_multilabel_four_answers_become_the_action(monkeypatch) -> None:
    """One decide() call with the four questions; the action per the table."""
    cases = [
        (PROBS_MERGE, "merge", None),
        (PROBS_CONFLICT, "link", "conflict"),
        (PROBS_RELATED, "link", "related"),
    ]
    for probs, action, link_kind in cases:
        service, decider = _multilabel_judge(monkeypatch, [probs])
        result = service.judge("text one", "text two")
        assert result.action == action
        assert result.link_kind == link_kind
        assert result.verdict == (action == "merge")
        assert not result.uncertain
        assert result.fallback is False
        # One call - all four questions of the group in one state.
        assert len(decider.calls) == 1
        assert decider.calls[0][1] == list(QUESTION_NAMES)
        # The answers travel as {label, probability} - journal-only data.
        assert set(result.answers) == set(QUESTION_NAMES)
        for name, probability in probs.items():
            assert result.answers[name]["probability"] == pytest.approx(probability)
            assert result.answers[name]["label"] == (
                "true" if probability >= 0.5 else "false"
            )
        service.close()


def test_multilabel_conflict_is_never_a_merge(monkeypatch) -> None:
    """(T,T,T,*) - the conflict priority: verdict=False, no merge flag."""
    for complements in (0.1, 0.9):
        probs = {**PROBS_CONFLICT, "complements": complements}
        service, _ = _multilabel_judge(monkeypatch, [probs])
        result = service.judge("text one", "text two")
        assert result.action == "link"
        assert result.link_kind == "conflict"
        assert result.verdict is False
        service.close()


def test_multilabel_uncertain_set(monkeypatch) -> None:
    """a=F with b=T: nothing + uncertain, rank 0."""
    service, _ = _multilabel_judge(monkeypatch, [PROBS_UNCERTAIN])
    result = service.judge("text one", "text two")
    assert result.action == "nothing"
    assert result.uncertain is True
    assert result.rank == 0.0
    assert result.verdict is False
    service.close()


def test_multilabel_missing_group_is_unsupported(monkeypatch) -> None:
    """No `judge_actions` group in the registry - `unsupported` (the binary
    precedent); the generative fallback takes over (`judge()` catches)."""
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    monkeypatch.setenv("DECISION_FALLBACK", "false")
    settings = make_settings(monkeypatch)
    registry = PromptRegistry(None)
    decider = StubDecision({}, [])  # no groups at all
    service = JudgeService(
        settings,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=ok_body("**NOT DUPLICATE**"))
        ),
        registry=registry,
        decider=decider,
    )
    # DecisionUnavailable(unsupported) -> DECISION_FALLBACK=false -> JudgeError.
    with pytest.raises(JudgeError):
        service.judge("text one", "text two")
    assert service.last_attempt_ok is False
    service.close()


def test_multilabel_incomplete_answers_value_error(monkeypatch) -> None:
    """An answer missing from the (stubbed) result - a loud error."""
    probs = {**PROBS_MERGE, "complements": 0.1}
    service, _ = _multilabel_judge(monkeypatch, [probs])
    # The stub drops the `complements` answer: labels_of must refuse.
    service._decider._answers.clear()
    service._decider._answers.append(
        {name: probability for name, probability in probs.items() if name != "complements"}
    )
    with pytest.raises(ValueError, match="complements"):
        service.judge("text one", "text two")
    service.close()


def test_binary_mode_keeps_verdict_only_result(monkeypatch) -> None:
    """The binary mode: the defaults stay - no action fields set."""
    monkeypatch.setenv("DEDUP_ACTION_MODE", "binary")
    monkeypatch.setenv("DECISION_ENABLED", "true")
    monkeypatch.setenv("DECISION_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("DECISION_MODEL", "decision-test")
    settings = make_settings(monkeypatch)
    registry = PromptRegistry(None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"answers": {"is_text_duplicate": {"noul": 0.9}}}
        )

    decider = DecisionService(
        settings, llm=LLMClient(SlotSpec.for_decision(settings), transport=handler),
        registry=registry,
    )
    service = JudgeService(
        settings,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=ok_body("**NOT DUPLICATE**"))
        ),
        registry=registry,
        decider=decider,
    )
    result = service.judge("text one", "text two")
    # noul 0.9 -> the DUPLICATE verdict; the multilabel fields stay defaults.
    assert result.verdict is True
    assert result.action == "nothing"
    assert result.answers == {}
    assert result.link_kind is None
    assert result.fallback is False
    service.close()
