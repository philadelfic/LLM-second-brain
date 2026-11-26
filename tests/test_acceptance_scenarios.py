"""Acceptance scenarios of the slot layer under the operation names (LSBN-S-17).

Why this file. Two acceptance scenarios of the slot layer were red (LSBN-D-19):
"the age of the oldest task" and "the recovery after the break". Both read the
QUEUE of the work — and the queue of an OPERATION is the queue of that
operation (the groups are gone since 3.10.0). The contour hooks
(`scripts/slot_gate.sh`, `scripts/slot_fake.sh`, `scripts/fake_slot.py`) take
the names of the OPERATIONS.

What is checked here (the acceptance criteria of the step):

  1. the age of the oldest task is visible and correct;
  2. after a broken connection the worker returns to work and works off the
     accumulated backlog;
  3. the hooks take the operation names and work;
  4. the scenarios do not hardcode a mode — there is one mode (release 3.10.0);
  5. nothing is switched on the contour: the hooks change nothing without an
     explicit action.

The acceptance runner itself (`scripts/e2e_release32.py`) needs a live contour:
it is NOT run here. What is checked here is the naming layer it reads and the
hooks it calls — the parts that made the two scenarios red.
"""

from __future__ import annotations

import ast
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import pytest
from fakes import FixedSummarizer, HashEmbedder

from app.config import get_settings
from app.services.notes import NoteService
from app.services.slot_outcome import SlotOutcome
from app.services.summary import SummaryError
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session, transaction

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

# The queue of the summary work — the queue of the `summarize` operation (the
# groups are gone, release 3.10.0).
SUMMARY_QUEUE = "summarize"


# --- helpers ------------------------------------------------------------------


def _settings(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """The settings of a contour of the one mode."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    # LSBN-T-37: the short-note rule off — a note is summarized by the model
    # (the rule summarizes a short note by its own text, without a model call —
    # the probe notes of the acceptance must not leave the queue on their own).
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _backdate(settings, table: str, row_id: int, seconds_ago: int) -> None:
    """Age a row: the age of the oldest task is checked explicitly."""
    moment = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    with session(settings) as conn, transaction(conn):
        conn.execute(
            f"UPDATE {table} SET updated_at = ?, created_at = ? WHERE id = ?",
            (stamp, stamp, row_id),
        )


class BrokenSummarizer:
    """The summarizer of a broken connection: every call fails as unavailable."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def summarize(self, text: str, *, note_id=None):
        self.calls.append(text)
        raise SummaryError("the connection is broken", outcome=SlotOutcome.UNAVAILABLE)

    def title(self, text: str, *, note_id=None):
        self.calls.append(text)
        raise SummaryError("the connection is broken", outcome=SlotOutcome.UNAVAILABLE)

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ):
        self.calls.append(text_a)
        raise SummaryError("the connection is broken", outcome=SlotOutcome.UNAVAILABLE)

    def close(self) -> None:
        return None


def _run(script: str, *args: str, env: dict[str, str] | None = None,
         timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    """Run one of the contour hooks and return its result."""
    return subprocess.run(
        ["bash", str(SCRIPTS / script), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **(env or {})},
    )


def _stub_startup(*args: str, wait: float = 2.0) -> tuple[str, str]:
    """Start the fake provider briefly and return its (stdout, stderr)."""
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPTS / "fake_slot.py"), *args, "--port", "0"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(wait)
    proc.terminate()
    out, err = proc.communicate(timeout=30)
    return out, err


# --- 1. the age of the oldest task --------------------------------------------


def test_oldest_task_age_is_visible_and_correct(tmp_path, monkeypatch) -> None:
    """The queue of the summary work shows the age of the oldest task.

    The queue is the queue of the `summarize` operation. The age is the age
    of the OLDEST task, and it grows while the task waits.
    """
    settings = _settings(tmp_path, monkeypatch)
    notes = NoteService(settings, HashEmbedder(8))
    notes.save("первая заметка: возраст старейшей задачи",
               title="Первая заметка про возраст")
    notes.save("вторая заметка: возраст старейшей задачи",
               title="Вторая заметка про возраст")
    _backdate(settings, "notes", 1, 120)

    worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("Фикс-выжимка."))
    queues = worker.queues_health()
    stat = queues[SUMMARY_QUEUE]

    assert stat["pending"] == 2
    assert stat["oldest_pending_sec"] >= 119
    # The age of the oldest task GROWS while the task waits (the old task is
    # still the oldest one).
    _backdate(settings, "notes", 1, 300)
    assert worker.queues_health()[SUMMARY_QUEUE]["oldest_pending_sec"] >= 299


def test_the_deprecated_queue_key_stays_readable(tmp_path, monkeypatch) -> None:
    """The deprecated aggregates of `/health.queues` stay (the old consumers).

    The scenario reads the queue of the OPERATION — but the old consumers of
    the old form must not break (LSBN-S-15), so the old key is still there.
    """
    settings = _settings(tmp_path, monkeypatch)
    notes = NoteService(settings, HashEmbedder(8))
    notes.save("заметка для очереди сводки", title="Заметка про очередь сводки")
    worker = BackgroundWorker(settings, HashEmbedder(8), FixedSummarizer("Фикс-выжимка."))
    queues = worker.queues_health()

    assert "summary" in queues
    assert queues["summary"]["pending"] == 1


# --- 2. the recovery after a break --------------------------------------------


def test_worker_returns_to_work_after_a_broken_connection(
    tmp_path, monkeypatch
) -> None:
    """After a break of the connection the worker comes back and works off
    the accumulated backlog.

    The broken connection: the batch is released, the tasks stay pending (the
    queue shows the work and its age). The connection is back: the worker
    takes the accumulated tasks and finishes them.
    """
    settings = _settings(tmp_path, monkeypatch)
    notes = NoteService(settings, HashEmbedder(8))
    for index in range(3):
        notes.save(f"заметка {index}: восстановление после обрыва",
                   title=f"Заметка {index} про восстановление")

    broken = BrokenSummarizer()
    worker = BackgroundWorker(settings, HashEmbedder(8), broken)

    # The break: nothing is done, the tasks wait (the queue is not empty).
    assert worker.process_summary_pending() == 0
    assert len(broken.calls) == 1
    stat = worker.queues_health()[SUMMARY_QUEUE]
    assert stat["pending"] == 3
    assert stat["oldest_pending_sec"] is not None

    # The connection is back: the accumulated backlog is worked off.
    worker._summarizer = FixedSummarizer("Восстановленная выжимка.")
    assert worker.process_summary_pending() == 3
    after = worker.queues_health()[SUMMARY_QUEUE]
    assert after["pending"] == 0
    assert after["oldest_pending_sec"] in (0, None)


# --- 3. the hooks under the operation names -----------------------------------


def test_slot_gate_accepts_the_operation_names() -> None:
    """`scripts/slot_gate.sh` takes the operation names (and works with them).

    Every operation has its OWN proxy container of the contour (release
    3.10.0): muting one operation never touches the channel of a neighbour.
    """
    for operation, container in (
        ("summarize", "lsb-test-model-proxy-summarize"),
        ("title", "lsb-test-model-proxy-title"),
        ("merge", "lsb-test-model-proxy-merge"),
        ("classify", "lsb-test-model-proxy-classify"),
        ("judge", "lsb-test-model-proxy-judge"),
        ("embed", "lsb-test-model-proxy-embed"),
        ("decision", "lsb-test-model-proxy-dec"),
    ):
        proc = _run("slot_gate.sh", "--dry-run", "off", operation)
        assert proc.returncode == 0, proc.stderr
        assert f"docker stop {container}" in proc.stdout


def test_slot_gate_refuses_the_name_of_a_group() -> None:
    """The names of the old slot groups are not targets any more."""
    for group in ("summary", "embedding"):
        proc = _run("slot_gate.sh", "--dry-run", "off", group)
        assert proc.returncode == 2, proc.stdout
        assert group in proc.stderr


def test_slot_gate_without_an_action_shows_the_state_only() -> None:
    """No action — the state is shown, nothing is changed (read-only).

    This is the run of the acceptance criteria: `scripts/slot_gate.sh summarize`
    must work with an operation name and must not touch the contour.
    """
    proc = _run("slot_gate.sh", "summarize")
    assert proc.returncode == 0, proc.stderr
    assert "lsb-test-model-proxy-summarize" in proc.stdout
    assert "docker stop" not in proc.stdout
    assert "docker start" not in proc.stdout


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not available")
def test_slot_fake_accepts_the_operation_names() -> None:
    """`scripts/slot_fake.sh` takes the operation names.

    The env of the branch is the env of THAT operation (`<OP>_BASE_URL`) — the
    slot groups are gone (release 3.10.0), so nothing else is touched.
    """
    env = {
        "SLOT_FAKE_PROJECT_DIR": str(REPO_ROOT),
        "SLOT_FAKE_COMPOSE": "docker-compose.yml",
        # A container that is not up: the hook must not depend on a live contour.
        "SLOT_FAKE_APP_CONTAINER": "lsb-not-a-container-for-the-test",
    }
    proc = _run("slot_fake.sh", "--dry-run", "on", "auth", "summarize", env=env)
    assert proc.returncode == 0, proc.stderr
    assert "SUMMARIZE_BASE_URL" in proc.stdout
    assert "SUMMARY_BASE_URL" not in proc.stdout
    assert "would run: docker compose" in proc.stdout


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not available")
def test_slot_fake_refuses_the_name_of_a_group() -> None:
    """The names of the old slot groups are not operations any more."""
    env = {
        "SLOT_FAKE_PROJECT_DIR": str(REPO_ROOT),
        "SLOT_FAKE_COMPOSE": "docker-compose.yml",
        "SLOT_FAKE_APP_CONTAINER": "lsb-not-a-container-for-the-test",
    }
    for group in ("summary", "embedding"):
        proc = _run("slot_fake.sh", "--dry-run", "on", "auth", group, env=env)
        assert proc.returncode == 2, proc.stdout
        assert group in proc.stderr


def test_fake_slot_accepts_the_operation_names() -> None:
    """`scripts/fake_slot.py` takes the operation names and plays the role."""
    out, err = _stub_startup("--mode", "ok", "--operation", "judge")
    assert "operation=judge" in out, err

    # An unknown name — a usage error (the stub does not start).
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "fake_slot.py"), "--operation", "nosuch"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 2
    assert "invalid choice" in proc.stderr


def test_fake_slot_refuses_the_name_of_a_group() -> None:
    """The names of the old slot groups are not operations any more.

    The stub plays the role of an OPERATION (release 3.10.0): a group name is
    a usage error (the code is 2), not a quiet alias of an operation.
    """
    for group in ("summary", "embedding"):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "fake_slot.py"), "--operation", group],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 2, group
        assert "is not an operation" in proc.stderr, proc.stderr


def test_fake_slot_answers_in_the_role_of_the_operation() -> None:
    """The operation picks the role of the answer: the judge — the verdict."""
    from scripts.fake_slot import FakeSlotServer, _chat_answer

    server = FakeSlotServer(("127.0.0.1", 0), "ok", ("m",), False, operation="judge")
    try:
        assert server.role == "verdict"
        content, _finish = _chat_answer("ok", "любой промпт", server.role)
        assert "DUPLICATE" in content
    finally:
        server.server_close()

    server = FakeSlotServer(("127.0.0.1", 0), "ok", ("m",), False, operation="summarize")
    try:
        assert server.role == "text"
        content, _finish = _chat_answer("ok", "любой промпт", server.role)
        assert "DUPLICATE" not in content
    finally:
        server.server_close()

    # Without an operation the role is read from the prompt (as before).
    server = FakeSlotServer(("127.0.0.1", 0), "ok", ("m",), False)
    try:
        assert server.role is None
    finally:
        server.server_close()


# --- 4. the one mode ------------------------------------------------------------


def _runner_hook_instructions() -> list[list[str]]:
    """The commands of the hook that the runner tells the operator to set.

    They are read from the source of the runner (the strings are joined by the
    parser — the instructions are written across several lines): the runner is
    the single source of truth, the test follows it.
    """
    tree = ast.parse((SCRIPTS / "e2e_release32.py").read_text(encoding="utf-8"))
    commands: list[list[str]] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        for match in re.finditer(r"scripts/slot_fake\.sh ([a-z0-9][a-z0-9 \-]*)",
                                 node.value):
            tokens = match.group(1).split()
            if not tokens:
                continue
            if tokens[0] in {"on", "off", "status"}:
                if (len(tokens) == 2 and not tokens[1].startswith("decision-")):
                    # A template: the runner appends the operation of the branch.
                    tokens.append("judge")
            else:
                # A bare mode template: the runner appends the operation too.
                tokens = ["on", tokens[0], "judge"]
            commands.append(tokens)
    return commands


def test_the_instructions_of_the_runner_are_accepted_by_the_hook() -> None:
    """The instructions the runner prints are the ones the hook accepts.

    The hook of the contour takes the OPERATIONS (release 3.10.0): an
    instruction that names a slot GROUP is refused by the hook (the code is 2)
    — the runner must not print such an instruction.
    """
    commands = _runner_hook_instructions()
    assert commands, "the runner prints no instruction of the hook"

    for tokens in commands:
        for token in tokens:
            assert token not in {"summary", "embedding"}, tokens

    env = {
        "SLOT_FAKE_PROJECT_DIR": str(REPO_ROOT),
        "SLOT_FAKE_COMPOSE": "docker-compose.yml",
        "SLOT_FAKE_APP_CONTAINER": "lsb-not-a-container-for-the-test",
    }
    for tokens in commands:
        proc = _run("slot_fake.sh", "--dry-run", *tokens, env=env)
        assert proc.returncode == 0, (tokens, proc.stderr)


def test_the_scenarios_read_the_names_of_the_operations() -> None:
    """The acceptance runner reads the queue/health/hook names of the operation.

    Release 3.10.0: the slot groups are gone — there is one form, and it is
    the operation's own.
    """
    from scripts import e2e_release32 as acceptance

    assert acceptance.slot_names("summary") == {
        "health": "summarize", "queue": "summarize", "target": "summarize",
    }
    assert acceptance.slot_names("embedding")["health"] == "embed"
    assert acceptance.slot_names("embedding")["queue"] == "embed"
    assert acceptance.slot_names("judge")["health"] == "judge"
    assert acceptance.slot_names("decision")["target"] == "decision"


def test_the_probe_note_of_the_scenarios_escapes_the_short_note_rule() -> None:
    """The probe note of the slot scenarios is longer than the short-note rule.

    A short probe note is summarized by its own text (LSBN-T-37) — without a
    model call — and leaves the queue on its own: the scenarios would read an
    empty queue instead of the deferred work (the false red of 13.11.2026).
    """
    from scripts import e2e_release32 as acceptance

    text = acceptance.probe_text("e2e32-2601151200", "summary outage")
    assert len(text) > 400
    assert "e2e32-2601151200" in text


# --- 5. the contour is not switched on -----------------------------------------


def test_the_mode_flag_is_not_a_setting_anymore() -> None:
    """The mode of the slot layer is a constant — there is no `slot_model` setting.

    The flag is not a setting of the contour any more (LSBN-S-21), and the
    reference compose does not carry it either: the contour stands on the
    operation names.
    """
    from app.config import Settings
    from app.services.operations import slot_model

    assert "slot_model" not in Settings.model_fields
    assert slot_model(Settings()) == "operation"

    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "SLOT_MODEL" not in compose


def test_the_hooks_change_nothing_without_an_explicit_action() -> None:
    """Without `off`/`on` the hooks are read-only.

    The gate without an action shows the state (`status`); the fake hook
    without an action is a usage error. Neither changes the contour.
    """
    proc = _run("slot_gate.sh", "summarize")
    assert proc.returncode == 0, proc.stderr
    for verb in ("docker stop", "docker start", "docker pause", "iptables"):
        assert verb not in proc.stdout


def test_the_outage_branches_find_their_probe_notes() -> None:
    """Scenario 2 looks its probe notes up BY THE OPERATION (LSBN-D-30).

    The registry of the runner names the notes of the outage branches by the
    operation (`note_outage_summarize`, `note_outage_embed`,
    `note_outage_judge`): the branch used to look up `note_outage_<group>`
    (`note_outage_summarize` was built from the group `summary`) and the
    runner died with a KeyError on scenario 2 — the scenarios 2..9 never ran.
    """
    from scripts import e2e_release32 as acceptance

    acceptance.CFG.setdefault("prefix", "e2e32")
    acceptance.configure_probe_data("2601151200", 1)
    for group in acceptance.SLOT_OUTAGE_ORDER:
        operation = acceptance.slot_names(group)["health"]
        assert acceptance.RUN[f"note_outage_{operation}"]

    # The names of the GROUPS are not registered any more.
    for group in ("embedding", "summary"):
        assert f"note_outage_{group}" not in acceptance.RUN
