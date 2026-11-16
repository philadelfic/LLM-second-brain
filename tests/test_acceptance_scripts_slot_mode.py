"""The scripts of the acceptance contour work in BOTH modes of the slot layer
(LSBN-S-19, release 3.10.0).

Why this file. The release 3.9.0 brought the mode `SLOT_MODEL=operation`: the
layer of the slot groups leaves the chain, and every operation takes its own
env (`SUMMARIZE_*`, `EMBED_*`, ...). The scripts of the acceptance contour
were written for the `legacy` mode — they read the group env and the group
names. Without a fix they would read the wrong thing in the `operation` mode:
the gate would cut the address of a group that does not act, the fake hook
would point the contour at a group env instead of the operation's one, the
acceptance report would name a queue that does not exist there.

What is checked here (the acceptance criteria of the step):

  1. the MODE is read once, through the app's own `slot_model(settings)`;
  2. the env name that acts for an operation follows the mode (`SUMMARIZE_MODEL`
     in the `operation` mode, `SUMMARY_MODEL` in the `legacy` one);
  3. the effective values of the `embed` operation follow the mode (the live
     tier and the ranking measurement print them);
  4. `scripts/slot_gate.sh` addresses the OPERATION in the `operation` mode
     (the group env does not act there) and the group in the `legacy` mode;
  5. `scripts/slot_fake.sh` sets the env of the OPERATION in the `operation`
     mode and keeps the group env in the `legacy` one;
  6. the acceptance block names the queue of the mode.

The hooks are driven in the `--dry-run` mode with a STUB of `docker` in PATH:
the real docker, the test contour and the live contour are not touched.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import pytest

from app.config import Settings
from scripts.slot_mode import (
    current_slot_model,
    effective_embed,
    env_name,
    env_prefix,
    slot_model_of,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

# The two modes of the slot layer (release 3.9.0).
MODES = ("legacy", "operation")


# --- helpers -------------------------------------------------------------------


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


def _docker_stub(tmp_path: pathlib.Path, mode: str) -> pathlib.Path:
    """A stub of `docker` in PATH: the contour is there, but it is not running.

    The stub answers the two read-only calls the hooks make: the flag
    `SLOT_MODEL` of the container and the state of the container. Nothing of
    the real docker (and of the live contour) is touched.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
        f"  exec) printf '%s\\n' '{mode}' ;;\n"
        "  inspect)\n"
        "    if [[ \"$*\" == *State.Running* ]]; then printf 'false\\n';"
        " else printf 'exited\\n'; fi ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return bin_dir


def _env_file(tmp_path: pathlib.Path, body: str) -> str:
    """The env file of the contour (the addresses of the slots)."""
    path = tmp_path / ".env.test"
    path.write_text(body, encoding="utf-8")
    return str(path)


# The addresses of the slots: the ambient environment wins over the env file
# (the rule of the gate), so the checks must silence them.
_SLOT_ADDRESS_ENV = (
    "EMBEDDING_BASE_URL", "SUMMARY_BASE_URL", "JUDGE_BASE_URL", "DECISION_BASE_URL",
    "EMBED_BASE_URL", "SUMMARIZE_BASE_URL", "TITLE_BASE_URL", "MERGE_BASE_URL",
    "SPLIT_BASE_URL", "CLASSIFY_BASE_URL", "DESCRIBE_BASE_URL",
    "STRUCTURE_JUDGE_BASE_URL",
)


def _gate_env(tmp_path: pathlib.Path, mode: str, env_file: str) -> dict[str, str]:
    """The environment of a gate run: the stub docker, the env file, the mode.

    The mode is NOT set in the environment — the gate reads it from the
    container (the stub answers with it).
    """
    env = {name: "" for name in _SLOT_ADDRESS_ENV}
    env.update({
        "PATH": f"{_docker_stub(tmp_path, mode)}:{os.environ['PATH']}",
        "SLOT_GATE_MODE": "iptables",
        "SLOT_GATE_ENV": env_file,
        "SLOT_GATE_CONTAINER": "lsb-test-not-a-container",
        "SLOT_MODEL": "",
    })
    return env


# --- 1/2/3. the names and the values that follow the mode ----------------------


def test_the_acceptance_scripts_read_the_mode_through_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mode of the scripts is the app's own `slot_model(settings)`."""
    from app.services.operations import slot_model

    for mode in MODES:
        monkeypatch.setenv("SLOT_MODEL", mode)
        assert current_slot_model() == mode
        assert slot_model_of(Settings(slot_model=mode)) == mode
        assert slot_model(Settings(slot_model=mode)) == mode

    # The flag of the app and the flag of the scripts are the SAME variable.
    monkeypatch.setenv("SLOT_MODEL", "operation")
    assert current_slot_model() == Settings(slot_model="operation").slot_model


@pytest.mark.parametrize("mode", MODES)
def test_the_acceptance_scripts_take_the_env_name_of_the_mode(mode: str) -> None:
    """The env that acts for an operation is the operation's own or the group's."""
    settings = Settings(slot_model=mode)
    if mode == "operation":
        assert env_prefix("summarize", settings) == "SUMMARIZE"
        assert env_prefix("title", settings) == "TITLE"
        assert env_prefix("embed", settings) == "EMBED"
        assert env_prefix("structure_judge", settings) == "STRUCTURE_JUDGE"
        assert env_name("summarize", "model", settings) == "SUMMARIZE_MODEL"
        assert env_name("embed", "base_url", settings) == "EMBED_BASE_URL"
    else:
        assert env_prefix("summarize", settings) == "SUMMARY"
        assert env_prefix("title", settings) == "SUMMARY"
        assert env_prefix("embed", settings) == "EMBEDDING"
        assert env_prefix("structure_judge", settings) == "JUDGE"
        assert env_name("summarize", "model", settings) == "SUMMARY_MODEL"
        assert env_name("embed", "base_url", settings) == "EMBEDDING_BASE_URL"
    # The decision channel keeps its name in every mode (`DECISION_*` is the
    # env of the `decision` operation).
    assert env_prefix("decision", settings) == "DECISION"


@pytest.mark.parametrize("mode", MODES)
def test_the_live_tier_takes_the_effective_values_of_the_embed_operation(mode: str) -> None:
    """The model and the address of the `embed` operation are the effective ones.

    The `legacy` mode — the embedding group; the `operation` mode — the
    `EMBED_*` env (the group value does not act there).
    """
    if mode == "operation":
        settings = Settings(
            slot_model="operation",
            embedding_model="group-model",
            embedding_base_url="http://group.invalid:1",
            embed_model="operation-model",
            embed_base_url="http://operation.invalid:2",
        )
        assert effective_embed(settings) == ("operation-model",
                                             "http://operation.invalid:2")
    else:
        settings = Settings(
            slot_model="legacy",
            embedding_model="group-model",
            embedding_base_url="http://group.invalid:1",
            embed_model="operation-model",
            embed_base_url="http://operation.invalid:2",
        )
        # The chain of the `legacy` mode: the env of the operation wins, the
        # group is the fallback.
        assert effective_embed(settings) == ("operation-model",
                                             "http://operation.invalid:2")
        settings = Settings(
            slot_model="legacy",
            embedding_model="group-model",
            embedding_base_url="http://group.invalid:1",
        )
        assert effective_embed(settings) == ("group-model",
                                             "http://group.invalid:1")


# --- 4. the gate addresses the operation in the `operation` mode -----------------


def test_slot_gate_addresses_the_operation_in_the_operation_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The gate cuts the address of the OPERATION — the group env does not act.

    The group env is set (a leftover of the `legacy` contour): in the
    `operation` mode it must NOT send the gate to the group address.
    """
    env_file = _env_file(tmp_path, "\n".join((
        "SUMMARIZE_BASE_URL=http://10.0.0.5:11434",
        "SUMMARY_BASE_URL=http://10.0.0.9:11434",
        "",
    )))
    proc = _run(
        "slot_gate.sh", "--dry-run", "off", "summarize",
        env=_gate_env(tmp_path, "operation", env_file),
    )
    assert proc.returncode == 0, proc.stderr
    # The channel of the group is cut at the address of the OPERATION.
    assert "slot summary: 10.0.0.5:11434" in proc.stdout
    assert "10.0.0.9" not in proc.stdout


def test_slot_gate_reports_the_operation_env_when_it_is_not_set(
    tmp_path: pathlib.Path,
) -> None:
    """Only the group env is set — in the `operation` mode there is no address.

    The gate must say which env it waits for (the env of the operation), not
    fall back to the group value that does not act.
    """
    env_file = _env_file(tmp_path, "SUMMARY_BASE_URL=http://10.0.0.9:11434\n")
    proc = _run(
        "slot_gate.sh", "--dry-run", "off", "summarize",
        env=_gate_env(tmp_path, "operation", env_file),
    )
    assert proc.returncode == 3, proc.stderr
    assert "the summary slot address is not found" in proc.stderr
    assert "SUMMARIZE_BASE_URL" in proc.stderr
    assert "SUMMARY_BASE_URL" not in proc.stderr


def test_slot_gate_keeps_the_group_env_in_the_legacy_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The `legacy` mode: the group env acts — the gate falls back to it."""
    env_file = _env_file(tmp_path, "SUMMARY_BASE_URL=http://10.0.0.9:11434\n")
    proc = _run(
        "slot_gate.sh", "--dry-run", "off", "summarize",
        env=_gate_env(tmp_path, "legacy", env_file),
    )
    assert proc.returncode == 0, proc.stderr
    assert "slot summary: 10.0.0.9:11434" in proc.stdout


def test_slot_gate_prefers_the_operation_env_in_the_legacy_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The `legacy` mode: the env of the operation wins (the chain of that mode)."""
    env_file = _env_file(tmp_path, "\n".join((
        "SUMMARIZE_BASE_URL=http://10.0.0.5:11434",
        "SUMMARY_BASE_URL=http://10.0.0.9:11434",
        "",
    )))
    proc = _run(
        "slot_gate.sh", "--dry-run", "off", "summarize",
        env=_gate_env(tmp_path, "legacy", env_file),
    )
    assert proc.returncode == 0, proc.stderr
    assert "slot summary: 10.0.0.5:11434" in proc.stdout
    assert "10.0.0.9" not in proc.stdout


# --- 5. the fake hook sets the env of the operation -----------------------------


def test_slot_fake_sets_the_env_of_the_operation_in_the_operation_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The branch env of the `operation` mode — the env of the operation only."""
    proc = _run(
        "slot_fake.sh", "--dry-run", "on", "auth", "summarize",
        env={
            "PATH": f"{_docker_stub(tmp_path, 'operation')}:{os.environ['PATH']}",
            "SLOT_FAKE_PROJECT_DIR": str(REPO_ROOT),
            "SLOT_FAKE_COMPOSE": "docker-compose.yml",
            "SLOT_FAKE_APP_CONTAINER": "lsb-test-not-a-container",
            "SLOT_MODEL": "",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "SUMMARIZE_BASE_URL" in proc.stdout
    assert "SUMMARY_BASE_URL" not in proc.stdout


def test_slot_fake_keeps_the_group_env_in_the_legacy_mode(
    tmp_path: pathlib.Path,
) -> None:
    """The branch env of the `legacy` mode — the group env as well (as before)."""
    proc = _run(
        "slot_fake.sh", "--dry-run", "on", "auth", "summarize",
        env={
            "PATH": f"{_docker_stub(tmp_path, 'legacy')}:{os.environ['PATH']}",
            "SLOT_FAKE_PROJECT_DIR": str(REPO_ROOT),
            "SLOT_FAKE_COMPOSE": "docker-compose.yml",
            "SLOT_FAKE_APP_CONTAINER": "lsb-test-not-a-container",
            "SLOT_MODEL": "",
        },
    )
    assert proc.returncode == 0, proc.stderr
    assert "SUMMARIZE_BASE_URL" in proc.stdout
    assert "SUMMARY_BASE_URL" in proc.stdout


# --- 6. the acceptance block names the queue of the mode ------------------------


@pytest.mark.parametrize("mode", MODES)
def test_the_acceptance_block_names_the_queue_of_the_mode(mode: str) -> None:
    """The lsbdef-0008 block reads the queue of the MODE of the contour.

    The `legacy` mode — the queue `summary`; the `operation` mode — the queue
    `summarize` (the queue of the operation).
    """
    from scripts import e2e_release32 as acceptance

    acceptance.CFG["base_url"] = "http://contour.invalid"
    acceptance.RUN["tag"] = "test-tag"
    queue = {"legacy": "summary", "operation": "summarize"}[mode]
    numbers = {"pending": 1, "waiting": 2, "attention": 0}
    before = {"queues": {queue: numbers, "judge": numbers},
              "slots_attention": {"summary": 0}, "own_pending_summaries": 1}
    after = {"queues": {queue: numbers, "judge": numbers},
             "slots_attention": {"summary": 0}, "own_pending_summaries": 0}
    lines = acceptance._acceptance_lines(before, after, 0, 0, queue)
    block = "\n".join(lines)
    assert f"Очередь `{queue}`" in block
    assert "1 / 2 / 0" in block


def test_the_acceptance_runner_takes_the_mode_names_from_the_app() -> None:
    """The runner does not spell the modes on its own."""
    from app.services import operations
    from scripts import e2e_release32 as acceptance

    assert acceptance.SLOT_MODEL_LEGACY == operations.SLOT_MODEL_LEGACY
    assert acceptance.SLOT_MODEL_OPERATION == operations.SLOT_MODEL_OPERATION


def test_the_ranking_measurement_reads_the_effective_embed() -> None:
    """`scripts/eval_ranking.py` prints the effective values of the `embed` op."""
    source = (SCRIPTS / "eval_ranking.py").read_text(encoding="utf-8")
    assert "effective_embed(settings)" in source
    assert "settings.embedding_model" not in source
    assert "settings.embedding_base_url" not in source


if __name__ == "__main__":  # pragma: no cover — a direct run of the checks
    raise SystemExit(pytest.main([__file__, "-q"]))
