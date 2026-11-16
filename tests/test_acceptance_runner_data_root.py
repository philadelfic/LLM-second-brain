"""Contract of scripts/acceptance_run.sh: the runner reads the contour DB (LSBN-D-22).

Defect D-1 of the 3.9.0 acceptance: the runner took DATA_ROOT=${HOST_ROOT}/test/data-test
(a stale copy of the DB inside the repo tree — 6 live notes on this host) while the contour
container `lsb-test` is mounted from an absolute host path (186 live notes). The run silently
read a foreign DB and reported a false red.

Now the data root comes from the actual container mount, an explicit LSB_DATA_ROOT still wins,
and a mismatch between /health notes_count and the connected DB stops the run loudly.

The bash helpers are exercised in library mode (LSB_ACCEPTANCE_LIB_ONLY=1): no container,
no contour, no live run — only the pure functions and a stubbed `docker`.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "acceptance_run.sh"

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required to run the runner helpers")


def _run_bash(body: str, *, extra_env: dict[str, str] | None = None, path: str | None = None) -> str:
    """Source the runner in library mode and run a snippet of bash inside it."""
    environment = dict(os.environ)
    environment["LSB_ACCEPTANCE_LIB_ONLY"] = "1"
    if path:
        environment["PATH"] = f"{path}:{environment.get('PATH', '')}"
    if extra_env:
        environment.update(extra_env)
    result = subprocess.run(
        [BASH, "-c", f'source "{SCRIPT}"\n{body}\n'],
        capture_output=True,
        text=True,
        env=environment,
        cwd=str(ROOT),
        timeout=60,
    )
    assert result.returncode == 0, f"bash failed: {result.stderr}"
    return result.stdout.strip()


def _fake_docker(tmp_path: Path, *, inspect_out: str = "", exec_out: str = "") -> tuple[str, dict[str, str]]:
    """A PATH stub that answers `docker inspect` / `docker exec` without a container."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == \"inspect\" ]]; then printf '%s' \"$DOCKER_STUB_INSPECT\"; exit 0; fi\n"
        "if [[ \"$1\" == \"exec\" ]]; then printf '%s' \"$DOCKER_STUB_EXEC\"; exit 0; fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return str(bin_dir), {"DOCKER_STUB_INSPECT": inspect_out, "DOCKER_STUB_EXEC": exec_out}


def test_explicit_data_root_wins_over_the_contour_mount() -> None:
    """An operator-set LSB_DATA_ROOT is deliberate — it beats the contour mount."""
    out = _run_bash('select_data_root "/explicit/data" "/contour/data" "/default/data"')
    assert out == "/explicit/data"


def test_contour_root_is_used_when_no_explicit_root() -> None:
    out = _run_bash('select_data_root "" "/contour/data" "/default/data"')
    assert out == "/contour/data"


def test_default_root_is_used_when_docker_is_silent() -> None:
    """No mount found and no DB_PATH — the old default stays as the last resort."""
    out = _run_bash('select_data_root "" "" "/default/data"')
    assert out == "/default/data"


def test_contour_root_is_resolved_from_the_container_mount(tmp_path: Path) -> None:
    path, env = _fake_docker(tmp_path, inspect_out="/host/test/data-test")
    out = _run_bash("resolve_contour_data_root", extra_env=env, path=path)
    assert out == "/host/test/data-test"


def test_contour_root_falls_back_to_db_path(tmp_path: Path) -> None:
    """No /data mount — the directory of DB_PATH from the container env is used."""
    path, env = _fake_docker(tmp_path, inspect_out="", exec_out="/data/notes.db")
    out = _run_bash("resolve_contour_data_root", extra_env=env, path=path)
    assert out == "/data"


def test_contour_root_is_empty_when_docker_says_nothing(tmp_path: Path) -> None:
    path, env = _fake_docker(tmp_path)
    out = _run_bash("resolve_contour_data_root", extra_env=env, path=path)
    assert out == ""


def test_root_selection_end_to_end_with_a_stubbed_mount(tmp_path: Path) -> None:
    """The whole selection chain with a stubbed container: the mount wins over the default."""
    path, env = _fake_docker(tmp_path, inspect_out="/host/test/data-test")
    out = _run_bash(
        'select_data_root "" "$(resolve_contour_data_root)" "${HOST_ROOT}/test/data-test"',
        extra_env=env,
        path=path,
    )
    assert out == "/host/test/data-test"


def test_notes_count_mismatch_stops_the_run() -> None:
    assert _run_bash('notes_count_verdict 186 6') == "stop"


def test_notes_count_match_lets_the_run_go() -> None:
    assert _run_bash('notes_count_verdict 186 186') == "ok"


def test_unknown_notes_count_only_warns() -> None:
    """An unreachable /health must not block the run — it only warns."""
    assert _run_bash('notes_count_verdict "" ""') == "warn"
    assert _run_bash('notes_count_verdict 186 ""') == "warn"
    assert _run_bash('notes_count_verdict "" 186') == "warn"


def test_health_notes_count_is_parsed() -> None:
    payload = '{"status":"ok","notes_count":186,"queues":{}}'
    out = _run_bash(f'health_notes_count \'{payload}\'')
    assert out == "186"


def test_health_notes_count_is_empty_when_the_field_is_absent() -> None:
    out = _run_bash("health_notes_count '{\"status\":\"ok\"}'")
    assert out == ""


def test_db_live_notes_count_counts_only_live_notes(tmp_path: Path) -> None:
    """The DB side of the check: the same query /health runs (deleted_at IS NULL)."""
    db_file = tmp_path / "notes.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, deleted_at TEXT)")
    conn.executemany(
        "INSERT INTO notes (id, deleted_at) VALUES (?, ?)",
        [(1, None), (2, None), (3, "2026-11-15 10:00:00")],
    )
    conn.commit()
    conn.close()
    out = _run_bash(f'db_live_notes_count "{db_file}"')
    assert out == "2"
