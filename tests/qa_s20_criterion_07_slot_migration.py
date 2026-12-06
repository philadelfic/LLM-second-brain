"""Live acceptance of the criterion 7 on the contour `lsb-test`: the migration
of `worker_jobs.slot` to the names of the operations.

The criterion of the step S-20:

  * criterion 7 — the values of the queues have moved to the names of the
    operations, no job is lost.

What is checked:

  * `/health.queues` — the keys of the operations are there (`summarize`, `title`,
    `merge`, `embed`, `classify`);
  * `/health.migration` — the migration is finished (`phase == "done"`), its
    invariant holds (`invariant_ok`) and the counters show that nothing was lost
    (`poured == old_total`);
  * `/health.slot_migration_pending` — zero;
  * the table `worker_jobs` of the contour DB — the `slot` of every job is the
    name of an OPERATION; the names of the slot groups (`embedding`, `summary`)
    are not there any more.

The DB is read READ ONLY inside the container of the contour (`/data/notes.db`),
so the contour is not touched.

Run:  LSB_CONTOUR_URL=http://127.0.0.1:8081 pytest tests/qa_s20_criterion_07_slot_migration.py -q
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request

import pytest

CONTOUR_URL = os.environ.get("LSB_CONTOUR_URL", "http://127.0.0.1:8081").rstrip("/")
CONTAINER = os.environ.get("LSB_CONTOUR_CONTAINER", "lsb-test")
DB_PATH = os.environ.get("LSB_CONTOUR_DB_PATH", "/data/notes.db")

OPERATIONS = (
    "summarize", "title", "merge", "split", "classify", "describe",
    "judge", "structure_judge", "embed", "decision",
)
# The slot GROUPS of the releases before 3.10.0 — they must not be in the table.
LEGACY_GROUP_NAMES = {"embedding", "summary"}


def _health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{CONTOUR_URL}/health", timeout=10) as response:
            if response.status != 200:
                return None
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None


def _worker_job_slots() -> list[str]:
    """The distinct values of `worker_jobs.slot` — read only, inside the container."""
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    code = (
        "import json,sqlite3;"
        f"c=sqlite3.connect('file:{DB_PATH}?mode=ro',uri=True);"
        "print(json.dumps([r[0] for r in c.execute('select distinct slot from worker_jobs')]))"
    )
    out = subprocess.run(["docker", "exec", CONTAINER, "python3", "-c", code],
                         capture_output=True, text=True, timeout=60, check=False)
    if out.returncode != 0:
        pytest.skip(f"the DB of the contour is not readable: {out.stderr.strip()[:300]}")
    return json.loads(out.stdout.strip())


@pytest.fixture(scope="module")
def health() -> dict:
    snapshot = _health()
    if snapshot is None:
        pytest.skip(f"the contour {CONTOUR_URL} does not answer /health")
    return snapshot


def test_criterion_07_the_queues_of_the_operations_are_there(health: dict) -> None:
    """criterion 7: /health.queues — the queues of the operations."""
    queues = health.get("queues") or {}
    for operation in ("summarize", "title", "merge", "embed", "classify"):
        assert operation in queues, f"the queue of the operation {operation} is absent"


def test_criterion_07_the_migration_is_finished_and_nothing_is_lost(health: dict) -> None:
    """criterion 7: the migration is done, the invariant holds, no job is lost."""
    migration = health.get("migration") or {}
    assert migration.get("phase") == "done", migration
    assert migration.get("invariant_ok") is True, migration
    counters = migration.get("counters") or {}
    assert counters.get("poured") == counters.get("old_total"), (
        f"the migration lost jobs: {counters}"
    )
    assert health.get("slot_migration_pending") == 0, health.get("slot_migration_pending")


def test_criterion_07_worker_jobs_carry_the_names_of_the_operations() -> None:
    """criterion 7: `worker_jobs.slot` holds the names of the OPERATIONS."""
    slots = _worker_job_slots()
    legacy = sorted(set(slots) & LEGACY_GROUP_NAMES)
    assert not legacy, f"the names of the slot groups are still in worker_jobs: {legacy}"
    unknown = sorted({slot for slot in slots if slot not in OPERATIONS})
    assert not unknown, f"unknown values of worker_jobs.slot: {unknown}"
