"""The gate of the contour addresses the OPERATION (release 3.10.0, LSBN-S-21).

Why this file. The docker backend of `scripts/slot_gate.sh` used to work with
the CHANNEL of a slot GROUP: the six operations of the summary group shared one
proxy container, so muting one operation muted all six. The acceptance
criterion of the release is the opposite: muting ONE operation must not put the
neighbouring operations on pause.

Release 3.10.0 gives every operation its own proxy container of the contour
(`lsb-test-model-proxy-<operation>`), and the gate addresses the operation.

The hooks are driven with a STUB of `docker` in PATH: the real docker, the
contour and the live contour are not touched.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

# The addresses of the operations — the ambient environment must not win over
# the env file of the test (the rule of the gate).
_OPERATION_ADDRESS_ENV = (
    "SUMMARIZE_BASE_URL", "TITLE_BASE_URL", "MERGE_BASE_URL", "SPLIT_BASE_URL",
    "CLASSIFY_BASE_URL", "DESCRIBE_BASE_URL", "JUDGE_BASE_URL",
    "STRUCTURE_JUDGE_BASE_URL", "EMBED_BASE_URL", "DECISION_BASE_URL",
)


def _docker_stub(tmp_path: pathlib.Path) -> pathlib.Path:
    """A stub of `docker` in PATH: every call is written to the log file."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$DOCKER_STUB_LOG\"\n"
        "case \"$1\" in\n"
        "  info)    printf '27.0.0\\n' ;;\n"
        "  inspect) printf 'running\\n' ;;\n"
        "  *)       exit 0 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return bin_dir


def _run(tmp_path: pathlib.Path, *args: str, env: dict[str, str] | None = None,
         ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the gate with the stub docker; return the result and the docker calls."""
    log = tmp_path / "docker.log"
    environment = {name: "" for name in _OPERATION_ADDRESS_ENV}
    environment.update({
        "PATH": f"{_docker_stub(tmp_path)}:{os.environ['PATH']}",
        "DOCKER_STUB_LOG": str(log),
        "SLOT_GATE_MODE": "docker",
        "SLOT_GATE_CONTAINER": "lsb-test-not-a-container",
        **(env or {}),
    })
    proc = subprocess.run(
        ["bash", str(SCRIPTS / "slot_gate.sh"), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **environment},
    )
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return proc, calls


def test_the_gate_mutes_one_operation_and_not_the_neighbour(tmp_path: pathlib.Path) -> None:
    """The criterion of the release: muting `summarize` does not touch `title`.

    The two operations sit behind DIFFERENT proxies of the contour, so the
    channel of the neighbour stays open.
    """
    proc, calls = _run(tmp_path, "off", "summarize")
    assert proc.returncode == 0, proc.stderr
    stopped = [call for call in calls if call.startswith("stop ")]
    assert stopped == ["stop lsb-test-model-proxy-summarize"]
    # The neighbour's proxy is not touched at all.
    assert not [call for call in calls if "title" in call]


def test_the_gate_mutes_the_neighbour_on_its_own(tmp_path: pathlib.Path) -> None:
    """The neighbour is muted by its own name — and only it."""
    proc, calls = _run(tmp_path, "off", "title")
    assert proc.returncode == 0, proc.stderr
    stopped = [call for call in calls if call.startswith("stop ")]
    assert stopped == ["stop lsb-test-model-proxy-title"]
    assert not [call for call in calls if "summarize" in call]


def test_every_operation_has_its_own_proxy(tmp_path: pathlib.Path) -> None:
    """`all` mutes EVERY operation — each through its own proxy."""
    proc, calls = _run(tmp_path, "off", "all")
    assert proc.returncode == 0, proc.stderr
    stopped = sorted(call for call in calls if call.startswith("stop "))
    assert "stop lsb-test-model-proxy-summarize" in stopped
    assert "stop lsb-test-model-proxy-title" in stopped
    assert "stop lsb-test-model-proxy-judge" in stopped
    assert "stop lsb-test-model-proxy-embed" in stopped
    # The reserve channel of the decisions is not a model operation.
    assert not [call for call in stopped if "decision" in call]


def test_the_proxy_of_an_operation_can_be_overridden(tmp_path: pathlib.Path) -> None:
    """The name of the proxy of an operation is configurable."""
    proc, calls = _run(
        tmp_path, "off", "summarize",
        env={"SLOT_GATE_PROXY_SUMMARIZE_CONTAINER": "lsb-proxy-of-summarize"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "stop lsb-proxy-of-summarize" in calls


def test_the_gate_names_the_operation_and_not_a_group(tmp_path: pathlib.Path) -> None:
    """The output of the gate names the OPERATION — there is no group name."""
    proc, _calls = _run(tmp_path, "--dry-run", "off", "summarize")
    assert proc.returncode == 0, proc.stderr
    assert "lsb-test-model-proxy-summarize" in proc.stdout
    assert "proxy-summary" not in proc.stdout
    assert "proxy-embed" not in proc.stdout


def test_the_gate_refuses_the_name_of_a_group(tmp_path: pathlib.Path) -> None:
    """The names of the old slot groups are not targets any more."""
    proc, _calls = _run(tmp_path, "--dry-run", "off", "summary")
    assert proc.returncode == 2, proc.stdout
    assert "summary" in proc.stderr


def test_the_iptables_backend_reads_the_env_of_the_operation(
    tmp_path: pathlib.Path,
) -> None:
    """The iptables backend cuts the address of THAT operation only."""
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "SUMMARIZE_BASE_URL=http://10.0.0.5:11434\n"
        "TITLE_BASE_URL=http://10.0.0.6:11434\n",
        encoding="utf-8",
    )
    proc, _calls = _run(
        tmp_path, "--dry-run", "off", "summarize",
        env={"SLOT_GATE_MODE": "iptables", "SLOT_GATE_ENV": str(env_file)},
    )
    assert proc.returncode == 0, proc.stderr
    assert "10.0.0.5:11434" in proc.stdout
    assert "10.0.0.6" not in proc.stdout


def test_the_iptables_backend_cuts_the_port_of_a_shared_host(
    tmp_path: pathlib.Path,
) -> None:
    """One host, two ports: the rule cuts the port of THAT operation.

    The operations of a contour may share the model host and differ only in
    the port — the rule addresses the port, so the neighbour's port stays open.
    """
    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "SUMMARIZE_BASE_URL=http://10.0.0.5:11434\n"
        "TITLE_BASE_URL=http://10.0.0.5:11435\n",
        encoding="utf-8",
    )
    proc, _calls = _run(
        tmp_path, "--dry-run", "off", "summarize",
        env={"SLOT_GATE_MODE": "iptables", "SLOT_GATE_ENV": str(env_file)},
    )
    assert proc.returncode == 0, proc.stderr
    assert "10.0.0.5:11434" in proc.stdout
    assert "11435" not in proc.stdout


def test_the_decision_channel_has_its_own_proxy_container(
    tmp_path: pathlib.Path,
) -> None:
    """The decision channel is not an operation of the registry.

    It has its OWN knob (`SLOT_GATE_PROXY_DEC_CONTAINER`) and its own default
    name in the contour (`lsb-test-model-proxy-dec`) — the general
    `<OPERATION>` knob names the operations of the registry only.
    """
    proc, _calls = _run(tmp_path, "--dry-run", "off", "decision")
    assert proc.returncode == 0, proc.stderr
    assert "would run: docker stop lsb-test-model-proxy-dec" in proc.stdout


def test_the_decision_proxy_container_is_configurable(
    tmp_path: pathlib.Path,
) -> None:
    """The knob of the decision channel is read (and the default is used)."""
    proc, _calls = _run(
        tmp_path, "--dry-run", "off", "decision",
        env={"SLOT_GATE_PROXY_DEC_CONTAINER": "lsb-proxy-of-decision"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "would run: docker stop lsb-proxy-of-decision" in proc.stdout


def test_the_container_of_an_operation_is_named_with_a_dash(
    tmp_path: pathlib.Path,
) -> None:
    """The name of the container of the contour has a DASH, not an underscore.

    The contour calls the operation `structure_judge` through the proxy
    `lsb-test-model-proxy-structure-judge` (the naming of S-19c): the gate
    built `lsb-test-model-proxy-structure_judge`, names no container and the
    hygiene of the operation failed (LSBN-D-31).
    """
    proc, calls = _run(tmp_path, "off", "structure_judge")
    assert proc.returncode == 0, proc.stderr
    assert "stop lsb-test-model-proxy-structure-judge" in calls
    assert not [call for call in calls if "structure_judge" in call]


def test_every_operation_of_the_registry_has_a_dashed_container(
    tmp_path: pathlib.Path,
) -> None:
    """Every operation of the registry is muted through its own container."""
    proc, calls = _run(tmp_path, "off", "all")
    assert proc.returncode == 0, proc.stderr
    stopped = sorted(call for call in calls if call.startswith("stop "))
    for operation in (
        "summarize", "title", "merge", "split", "classify", "describe",
        "judge", "structure-judge", "embed",
    ):
        assert f"stop lsb-test-model-proxy-{operation}" in stopped
    # The reserve channel of the decisions is not a model operation.
    assert not [call for call in stopped if call.endswith("-dec")]


def test_the_knob_of_an_operation_with_an_underscore_still_works(
    tmp_path: pathlib.Path,
) -> None:
    """`SLOT_GATE_PROXY_STRUCTURE_JUDGE_CONTAINER` is read as it is."""
    proc, calls = _run(
        tmp_path, "off", "structure_judge",
        env={"SLOT_GATE_PROXY_STRUCTURE_JUDGE_CONTAINER": "lsb-proxy-of-sj"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "stop lsb-proxy-of-sj" in calls
