"""The journal of the rounds (release 3.10.0, P-24, LSBN-F-42).

The channel `app.rounds` (spec 6.10): the records of the repair loop — the
start of the job, one record per round, the result of the job. The channel is
SEPARATE: its records do not go into the main stream of the application.

Checked here:

  1. a job of two rounds gives 1 `repair_job`, 2 `repair_round`, 1 `repair_result`;
  2. the key of an operation inside the text of the answer is masked (`abcd***`);
  3. in the main stream there are no records of the channel;
  4. with `LOG_FILE` the channel writes into a rotating file next to it;
  5. the mask of the worker cuts the fragment to 160 characters (the mask of the
     journal does not cut).
"""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.observability import (
    OPERATION_API_KEY_FIELDS,
    ROUNDS_LOGGER,
    mask_secrets,
    secret_values,
    setup_logging,
)
from app.services.round_journal import RoundJournal
from app.services.worker import BackgroundWorker

#: The secret of the operation — the key of the merge.
API_KEY = "abcdef1234567890"


class Capture(logging.Handler):
    """The collector of the records of the channel."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def rounds_channel():
    """The channel `app.rounds` — clean: the handlers of the logger are
    restored after the test (the logger of the process is global)."""
    logger = logging.getLogger(ROUNDS_LOGGER)
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    saved_guard = getattr(logger, "_second_brain_rounds_handler", False)
    logger.handlers.clear()
    if hasattr(logger, "_second_brain_rounds_handler"):
        del logger._second_brain_rounds_handler
    capture = Capture()
    logger.addHandler(capture)
    yield capture
    logger.handlers.clear()
    for handler in saved_handlers:
        logger.addHandler(handler)
    logger.setLevel(saved_level)
    logger.propagate = saved_propagate
    logger._second_brain_rounds_handler = saved_guard  # type: ignore[attr-defined]


def _events(capture: Capture) -> list[str]:
    return [getattr(record, "event", None) for record in capture.records]


def test_two_rounds_give_one_job_two_rounds_one_result(rounds_channel) -> None:
    """The job of two rounds: 1 `repair_job`, 2 `repair_round`, 1 `repair_result`."""
    setup_logging("INFO")
    journal = RoundJournal(secrets=(API_KEY,))
    journal.job(
        job="summarize:1",
        slot="summarize",
        model="model-a",
        provider="ollama",
        model_type="generative",
        budget_mode="unlimited",
        budget_mode_reason="the operation is unlimited",
        max_rounds=3,
        sources=("первый исходник", "второй исходник"),
        note_id=7,
    )
    journal.round(
        job="summarize:1",
        slot="summarize",
        number=1,
        request={"prompt_tokens": 120, "sent_budget": 1000, "num_predict_sent": 512},
        answer={"done_reason": "stop", "answer_text": "черновик"},
        verdict="ok",
    )
    journal.round(
        job="summarize:1",
        slot="summarize",
        number=2,
        request={"prompt_tokens": 180, "sent_budget": 1000},
        answer={"done_reason": "stop", "answer_text": "черновик подлиннее"},
        verdict=[{"kind": "too_long", "need": 150, "got": 213, "detail": "длиннее"}],
        claim="сократи текст",
        part_numbers=(1,),
        progress={"progress": True},
    )
    journal.result(
        job="summarize:1",
        slot="summarize",
        rounds=2,
        outcome="quarantine",
        stop_reason="no_progress",
        violation={"kind": "too_long", "need": 150, "got": 213},
        watchdog="soft_wall",
        saved=False,
        carrier="worker_jobs",
    )

    assert _events(rounds_channel) == [
        "repair_job",
        "repair_round",
        "repair_round",
        "repair_result",
    ]
    job_record = rounds_channel.records[0]
    assert job_record.job == "summarize:1"
    assert job_record.slot == "summarize"
    assert job_record.note_id == 7
    # The sources: the number of the characters, the digest and the text.
    assert [source["chars"] for source in job_record.sources] == [15, 15]
    assert all(len(source["sha256"]) == 64 for source in job_record.sources)
    assert job_record.sources[0]["text"] == "первый исходник"
    # The rounds: the answer, the verdict, the claim, the numbers, the progress.
    first_round = rounds_channel.records[1]
    assert first_round.answer["answer_text"] == "черновик"
    assert first_round.verdict == "ok"
    assert first_round.request["prompt_tokens"] == 120
    second_round = rounds_channel.records[2]
    assert second_round.answer["answer_text"] == "черновик подлиннее"
    assert second_round.claim == "сократи текст"
    assert second_round.verdict[0]["kind"] == "too_long"
    assert second_round.verdict[0]["got"] == 213
    assert second_round.part_numbers == [1]
    assert second_round.progress == {"progress": True}
    # The result: the numbers of the rounds, the reason of the stop, the carrier.
    result_record = rounds_channel.records[-1]
    assert result_record.rounds == 2
    assert result_record.outcome == "quarantine"
    assert result_record.stop_reason == "no_progress"
    assert result_record.violation["kind"] == "too_long"
    assert result_record.violation["need"] == 150
    assert result_record.violation["got"] == 213
    assert result_record.carrier == "worker_jobs"
    assert result_record.saved is False


def test_the_operation_key_in_the_answer_is_masked(rounds_channel) -> None:
    """The key of an operation inside the text of the answer: `abcd***`."""
    setup_logging("INFO")
    journal = RoundJournal(secrets=(API_KEY,))
    journal.round(
        job="merge:2",
        slot="merge",
        number=1,
        answer={"answer_text": f"the answer with the key {API_KEY} inside"},
    )
    record = rounds_channel.records[0]
    assert API_KEY not in record.answer["answer_text"]
    assert record.answer["answer_text"] == "the answer with the key abcd*** inside"


def test_the_source_text_is_masked(rounds_channel) -> None:
    """The key inside `sources[*].text` is masked as well (AC-42.4)."""
    journal = RoundJournal(secrets=(API_KEY,))
    journal.job(
        job="summarize:1",
        slot="summarize",
        sources=(f"the source with the key {API_KEY} inside",),
    )
    record = rounds_channel.records[0]
    assert record.sources[0]["text"] == "the source with the key abcd*** inside"
    assert API_KEY not in json.dumps(record.sources)


def test_the_journal_requires_secrets(rounds_channel, monkeypatch) -> None:
    """No secrets — no journal: the standard assembly masks the key (M-1)."""
    with pytest.raises(TypeError):
        RoundJournal()  # type: ignore[call-arg]
    monkeypatch.setenv("MERGE_API_KEY", API_KEY)
    get_settings.cache_clear()
    journal = RoundJournal(secrets=secret_values(get_settings()))
    journal.round(
        job="merge:1",
        slot="merge",
        number=1,
        answer={"answer_text": f"the key {API_KEY}"},
    )
    assert rounds_channel.records[0].answer["answer_text"] == "the key abcd***"


def test_the_journal_does_not_feed_the_root_without_setup(rounds_channel) -> None:
    """Built without `setup_logging`, the journal still does not reach the root."""
    root_capture = Capture()
    root = logging.getLogger()
    root.addHandler(root_capture)
    try:
        journal = RoundJournal(secrets=(API_KEY,))
        journal.job(job="summarize:1", slot="summarize", sources=("исходник",))
    finally:
        root.removeHandler(root_capture)
    assert _events(rounds_channel) == ["repair_job"]
    assert root_capture.records == []


def test_an_unserializable_field_is_rejected(rounds_channel) -> None:
    """A field JSON cannot carry is rejected, not silently lost (M-2)."""
    journal = RoundJournal(secrets=(API_KEY,))
    with pytest.raises(TypeError, match="not JSON-serializable"):
        journal.round(job="merge:2", slot="merge", number=1, progress=object())
    assert rounds_channel.records == []


def test_a_reserved_id_name_is_rejected(rounds_channel) -> None:
    """An id that clashes with a LogRecord name is rejected (M-3)."""
    journal = RoundJournal(secrets=(API_KEY,))
    with pytest.raises(ValueError, match="reserved"):
        journal.job(job="summarize:1", slot="summarize", message="clash")
    with pytest.raises(ValueError, match="reserved"):
        journal.job(job="summarize:1", slot="summarize", level="clash")
    assert rounds_channel.records == []


def test_a_round_without_a_verdict_is_not_ok(rounds_channel) -> None:
    """A forgotten verdict must not read as `ok` (M-3)."""
    journal = RoundJournal(secrets=(API_KEY,))
    journal.round(job="summarize:1", slot="summarize", number=1)
    assert rounds_channel.records[0].verdict is None


def test_the_channel_does_not_feed_the_main_stream(rounds_channel) -> None:
    """In the main stream (the root logger) there are no records of the channel."""
    setup_logging("INFO")
    root_capture = Capture()
    root = logging.getLogger()
    root.addHandler(root_capture)
    try:
        journal = RoundJournal(secrets=(API_KEY,))
        journal.job(job="summarize:1", slot="summarize", sources=("исходник",))
    finally:
        root.removeHandler(root_capture)
    assert _events(rounds_channel) == ["repair_job"]
    # The root handler of the application sees nothing of the channel.
    assert root_capture.records == []
    assert logging.getLogger(ROUNDS_LOGGER).propagate is False


def test_with_a_log_file_the_channel_writes_next_to_it(rounds_channel, tmp_path) -> None:
    """With `LOG_FILE` the channel writes into a rotating file next to it.

    The handlers of the root and the "already configured" flags are restored:
    the logger of the process is global, and a handler left behind would rob
    the later tests of their own `setup_logging(log_file=...)` (M-5).
    """
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_flags = {
        flag: getattr(root, flag, None)
        for flag in ("_second_brain_json_handler", "_second_brain_file_handler")
    }
    try:
        # A known start: no handler of an earlier test, no "already configured".
        root.handlers.clear()
        for flag in saved_flags:
            if hasattr(root, flag):
                delattr(root, flag)
        log_file = tmp_path / "app.log"
        setup_logging("INFO", log_file=str(log_file), max_bytes=1024, backups=2)
        rounds_file = tmp_path / "app.rounds.log"
        assert rounds_file.parent == log_file.parent
        # The rotation parameters of the channel are the ones passed in (N-3).
        rounds_logger = logging.getLogger(ROUNDS_LOGGER)
        rotation = next(
            handler
            for handler in rounds_logger.handlers
            if isinstance(handler, RotatingFileHandler)
        )
        assert rotation.maxBytes == 1024
        assert rotation.backupCount == 2

        journal = RoundJournal(secrets=(API_KEY,))
        journal.job(job="summarize:1", slot="summarize", sources=("исходник",))

        lines = rounds_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["event"] == "repair_job"
        assert record["logger"] == ROUNDS_LOGGER
        # The main file does not carry the records of the channel.
        assert "repair_job" not in log_file.read_text(encoding="utf-8")
    finally:
        for handler in list(root.handlers):
            if handler not in saved_handlers:
                root.removeHandler(handler)
                handler.close()
        for handler in saved_handlers:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(saved_level)
        for flag, value in saved_flags.items():
            if value is None:
                if hasattr(root, flag):
                    delattr(root, flag)
            else:
                setattr(root, flag, value)


def test_the_mask_of_the_worker_cuts_the_fragment(monkeypatch) -> None:
    """The mask of the worker: the secret is masked and the fragment is cut."""
    monkeypatch.setenv("MERGE_API_KEY", API_KEY)
    get_settings.cache_clear()
    settings = get_settings()
    worker = BackgroundWorker(settings, HashEmbedder(8))
    detail = f"the failure with the key {API_KEY} inside " + "хвост" * 100
    masked = worker._mask_detail(detail)
    assert masked is not None
    assert API_KEY not in masked
    assert "abcd***" in masked
    assert len(masked) <= 160
    # The mask of the journal does not cut: the whole text is there.
    assert len(mask_secrets(detail, secret_values(settings))) > 160


def test_the_mask_of_the_worker_precedes_the_cut(monkeypatch) -> None:
    """The key is masked BEFORE the cut: a key crossing position 160 (M-7)."""
    monkeypatch.setenv("MERGE_API_KEY", API_KEY)
    get_settings.cache_clear()
    settings = get_settings()
    worker = BackgroundWorker(settings, HashEmbedder(8))
    detail = "x" * 150 + API_KEY + "tail"
    masked = worker._mask_detail(detail)
    assert masked is not None
    assert API_KEY not in masked
    assert "abcd***" in masked
    assert len(masked) <= 160


def test_the_mask_covers_the_keys_of_every_operation(monkeypatch) -> None:
    """The list of the fields is built from the registry: every operation."""
    assert "merge_api_key" in OPERATION_API_KEY_FIELDS
    assert "summarize_api_key" in OPERATION_API_KEY_FIELDS
    monkeypatch.setenv("MERGE_API_KEY", API_KEY)
    get_settings.cache_clear()
    secrets = secret_values(get_settings())
    assert API_KEY in secrets
    assert mask_secrets("the key " + API_KEY, secrets) == "the key abcd***"
