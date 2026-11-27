"""Live acceptance of the criterion 3 on the contour `lsb-test`: the full cycle
of a note.

The criterion of the step S-20:

  * criterion 3 — a note put through MCP/REST is parsed: the note gets a summary
    and a title, the vector is computed, and the queues `title`/`summarize`/
    `embed` are drained.

The probe saves a note through the REST surface of the contour (the token is
read from the container and NEVER printed), waits for the work to be done
(the summary of the note and its vector, read from the DB of the contour in the
read-only mode) and checks that the queues of the operations are drained.

The probe DELETES its note at the end (the soft delete of FR-6) — the contour
is left as it was found.

Run:  LSB_CONTOUR_URL=http://127.0.0.1:8081 pytest tests/qa_s20_criterion_03_note_cycle.py -q
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid

import pytest

CONTOUR_URL = os.environ.get("LSB_CONTOUR_URL", "http://127.0.0.1:8081").rstrip("/")
CONTAINER = os.environ.get("LSB_CONTOUR_CONTAINER", "lsb-test")
DB_PATH = os.environ.get("LSB_CONTOUR_DB_PATH", "/data/notes.db")

CYCLE_GUARD_SEC = 360
POLL_SEC = 5

PROBE_TEXT = (
    "The acceptance probe of the criterion 3 of the release 3.10.0. "
    "The contour parses every note: it makes a summary of the text, keeps the "
    "title the client named, counts the vector of the note and empties the "
    "queues of the operations. This text is unique: the marker of the probe is "
    "{marker}. The probe checks that the work of the contour is finished, not "
    "that the answer is beautiful: the summary must be written, the vector must "
    "be counted and the queues of summarize, embed and title must be empty "
    "when the probe is over. Nothing of this note is expected to stay in the "
    "contour: the probe deletes it at the end."
)


def _docker(*args: str) -> subprocess.CompletedProcess:
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=60, check=False)


def _token() -> str:
    """The token of the contour — read from the container, never printed."""
    out = _docker("exec", CONTAINER, "printenv", "MCP_AUTH_TOKEN")
    if out.returncode != 0 or not out.stdout.strip():
        pytest.skip(f"the token of the contour is not readable: {out.stderr.strip()[:200]}")
    return out.stdout.strip()


def _request(method: str, path: str, token: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"{CONTOUR_URL}{path}", data=data, method=method,
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode("utf-8")
            return response.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8")
        try:
            return error.code, json.loads(raw)
        except ValueError:
            return error.code, {"detail": raw[:300]}


def _health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{CONTOUR_URL}/health", timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None


def _note_state(note_id: int) -> list | None:
    """The state of the note in the DB of the contour — read only.

    A broken query must NOT read as "the note is absent": the error of the
    container is shown instead.
    """
    code = (
        "import json,sqlite3;"
        f"c=sqlite3.connect('file:{DB_PATH}?mode=ro',uri=True);"
        "r=c.execute('select id,title,summary_status,vector_status,"
        "length(summary) from notes where id=?',"
        f"({note_id},)).fetchone();"
        "print(json.dumps(list(r) if r else None))"
    )
    out = _docker("exec", CONTAINER, "python3", "-c", code)
    if out.returncode != 0 or not out.stdout.strip():
        pytest.fail(f"the state of the note {note_id} is not readable: "
                    f"{out.stderr.strip()[:400] or out.stdout.strip()[:400]}")
    return json.loads(out.stdout.strip())


@pytest.fixture(scope="module")
def token() -> str:
    return _token()


def test_criterion_03_a_note_goes_through_the_whole_cycle(token: str) -> None:
    """criterion 3: the summary, the title, the vector and the drained queues."""
    marker = uuid.uuid4().hex[:10]
    title = f"Acceptance probe {marker}"
    status, body = _request("POST", "/notes", token, {
        "text": PROBE_TEXT.format(marker=marker),
        "title": title,
    })
    assert status == 201, f"the note was not created: {status} {body}"
    note_id = body.get("id")
    assert note_id, body

    try:
        deadline = time.monotonic() + CYCLE_GUARD_SEC
        state = None
        while time.monotonic() < deadline:
            state = _note_state(note_id)
            if state and state[2] == "ok" and state[3] == "ok" and (state[4] or 0) > 0:
                break
            time.sleep(POLL_SEC)
        assert state, f"the note {note_id} is not in the DB of the contour"
        assert state[2] == "ok", f"the summary of the note is not ready: {state}"
        assert state[3] == "ok", f"the vector of the note is not counted: {state}"
        assert (state[4] or 0) > 0, f"the summary of the note is empty: {state}"
        assert state[1] == title, f"the title of the note was not kept: {state}"

        snapshot = _health()
        assert snapshot is not None
        for operation in ("summarize", "embed", "title"):
            pending = (snapshot.get("queues") or {}).get(operation, {}).get("pending")
            assert pending == 0, f"the queue of the operation {operation} is not drained: {pending}"
    finally:
        deleted, _ = _request("DELETE", f"/notes/{note_id}", token)
        assert deleted == 200, f"the probe note {note_id} was not deleted: {deleted}"
