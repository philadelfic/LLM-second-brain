"""Live acceptance of the criterion 4 on the contour `lsb-test`: the isolation
of the breakers of the operations.

The criterion of the step S-20:

  * criterion 4 — the failure/muting of ONE operation does NOT put the others on
    pause; every operation has its own `paused_until`.

The check is a live probe of the contour:

  1. the channel of the operation `summarize` is closed by the hook of the
     contour (`scripts/slot_gate.sh off summarize`);
  2. a note is saved — there must be WORK in the queue of the operation, else
     the breaker is never asked and `ok` stays True (the flag reads the state
     of the operation, not the state of the proxy);
  3. the state of `/health.slots` is read: the `ok` of `summarize` is False and
     the `ok` of its neighbours on the SHARED summarizer service
     (`title`/`merge`/`split` — the quartet starts True) is still True: the
     breaker of one operation does not close the others;
  4. `paused_until` stays empty for every operation: the pause of a slot is not
     the pause of the operations;
  5. the probe DWELLS with the channel closed for DWELL_SEC (>= 10 min by
     default, the D-35 regime: the retry ladder of the contour at its
     ceiling, work in the queue);
  6. the channel is opened back (`scripts/slot_gate.sh on summarize`), a
     FRESH note is saved, and within RECOVER_GUARD_SEC the note is done and
     the `ok` of `summarize` is True again — the save signal wakes the grown
     wait of the loop (D-35, the ruling of 2026-11-27), the attempt goes
     within one PENDING_RETRY_SEC.

The probe RESTORES the contour in every case (the `finally` block opens the
channel back) and deletes its note. It must not run in parallel with the
acceptance runner — the runner drives the same hooks of the contour.

Run:  LSB_CONTOUR_URL=http://127.0.0.1:8081 pytest tests/qa_s20_criterion_04_breaker_isolation.py -q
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
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts" / "slot_gate.sh"
CONTOUR_URL = os.environ.get("LSB_CONTOUR_URL", "http://127.0.0.1:8081").rstrip("/")
CONTAINER = os.environ.get("LSB_CONTOUR_CONTAINER", "lsb-test")

# The quartet of the shared summarizer service (D-32): the neighbours of
# `summarize` that must stay available when the channel of `summarize` is closed.
QUARTET = ("title", "merge", "split")
# The other operations of the registry — their state must not change either.
OTHERS = ("classify", "describe", "structure_judge", "judge", "embed", "decision")

# The guards of the probe (seconds). The guard of the BREAK is narrow — the
# breaker (the `ok` flag) opens at the first failed attempt of the operation.
# D-35 (the ruling of 2026-11-27): the recovery is measured over the GROWN
# ladder — the probe dwells with the channel closed for DWELL_SEC (>= 10 min,
# the regime of the live finding: the back-off at its ceiling and the queue
# holding work), and after `on` a fresh note must be DONE — and the `ok`
# flags True — within RECOVER_GUARD_SEC: the save signal wakes the grown
# wait, the attempt goes within one PENDING_RETRY_SEC (the no39-05
# threshold), the rest is the model's time on the contour.
BREAK_GUARD_SEC = 300
DWELL_SEC = int(os.environ.get("LSB_QA_DWELL_SEC", "600"))
RECOVER_GUARD_SEC = int(os.environ.get("LSB_QA_RECOVER_GUARD_SEC", "120"))
POLL_SEC = 5

PROBE_TEXT = (
    "The acceptance probe of the criterion 4 of the release 3.10.0: the channel "
    "of the operation summarize is closed, the work of the operation must stay "
    "visible and the neighbours of the operation must not lose their channel. "
    "The marker of the probe is {marker}. The note is deleted by the probe at "
    "the end of the check, the work of the contour is not lost in any case. "
    "The text of this note is deliberately long: a short note is summarized "
    "without a model call (the short circuit of the summary service, the "
    "threshold of 400 characters), and then the operation summarize is never "
    "asked anything at all — the flag of the operation would stay True and the "
    "probe would measure nothing. This note is longer than that threshold on "
    "purpose, so the operation really calls the model of the channel that is "
    "closed, the breaker of the operation opens, and the neighbours of the "
    "operation on the shared summarizer service stay available. The marker of "
    "this probe is {marker} and it makes every run of the probe different, so "
    "the dedup path of the contour does not swallow the probe note as a "
    "duplicate of an earlier probe."
)


RECOVERY_TEXT = (
    "The acceptance probe of the recovery of the criterion 4 of the release "
    "3.10.0: the channel of the operation summarize is closed and opened "
    "back, and the operation must answer again. The marker of the probe is "
    "{marker}. The probe checks that the work of the contour is finished, not "
    "that the answer is beautiful: the summary must be written, the vector "
    "must be counted and the queues of summarize, embed and title must be "
    "empty when the probe is over. Nothing of this note is expected to stay "
    "in the contour: the probe deletes it at the end. The text of this note "
    "is deliberately longer than the threshold of the short circuit of the "
    "summary service, so the operation really calls the model of its channel "
    "and the answer of the operation is a real answer of the real model."
)

def _docker(*args: str) -> subprocess.CompletedProcess:
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    return subprocess.run(["docker", *args], capture_output=True, text=True,
                          timeout=60, check=False)


def _health() -> dict | None:
    try:
        with urllib.request.urlopen(f"{CONTOUR_URL}/health", timeout=10) as response:
            if response.status != 200:
                return None
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None


def _token() -> str:
    out = _docker("exec", CONTAINER, "printenv", "MCP_AUTH_TOKEN")
    if out.returncode != 0 or not out.stdout.strip():
        pytest.skip(f"the token of the contour is not readable: {out.stderr.strip()[:200]}")
    return out.stdout.strip()


def _request(method: str, path: str, token: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"{CONTOUR_URL}{path}", data=data, method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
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


def _gate(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(GATE), *args], capture_output=True, text=True,
                          timeout=120, check=False, cwd=str(ROOT))


def _proxy_state(name: str) -> str:
    out = _docker("inspect", "--format", "{{.State.Status}}", name)
    if out.returncode != 0:
        return "missing"
    return out.stdout.strip()


def _note_state(note_id: int) -> list | None:
    """The state of the note in the DB of the contour — read only."""
    code = (
        "import json,sqlite3;"
        "c=sqlite3.connect('file:/data/notes.db?mode=ro',uri=True);"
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


def _wait_for(predicate, guard_sec: int, what: str) -> dict:
    deadline = time.monotonic() + guard_sec
    snapshot = None
    while time.monotonic() < deadline:
        snapshot = _health()
        if snapshot is not None and predicate(snapshot):
            return snapshot
        time.sleep(POLL_SEC)
    pytest.fail(f"the contour did not reach the expected state in {guard_sec} s: {what}\n"
                f"last /health: {json.dumps(snapshot, ensure_ascii=False)[:1500]}")


@pytest.fixture(scope="module")
def contour() -> str:
    if _health() is None:
        pytest.skip(f"the contour {CONTOUR_URL} does not answer /health")
    return CONTOUR_URL


def test_criterion_04_the_muting_of_one_operation_keeps_the_others_available(contour: str) -> None:
    """criterion 4 (live): only the operation `summarize` loses its channel."""
    token = _token()
    before = _health()
    assert before is not None
    slots_before = before.get("slots") or {}

    for neighbour in QUARTET:
        assert slots_before.get(neighbour, {}).get("ok") is True, (
            f"the neighbour {neighbour} is not available BEFORE the probe: "
            f"{slots_before.get(neighbour)}"
        )

    marker = uuid.uuid4().hex[:10]
    note_id = None
    off = _gate("off", "summarize")
    assert off.returncode == 0, f"the gate failed: {off.stderr}"
    assert "lsb-test-model-proxy-summarize" in off.stdout, off.stdout
    try:
        assert _proxy_state("lsb-test-model-proxy-summarize") in ("exited", "created"), (
            "the proxy of the operation summarize was not stopped: "
            f"{_proxy_state('lsb-test-model-proxy-summarize')}"
        )

        # WORK for the operation: without it the breaker is never asked and the
        # flag `ok` of the operation stays True.
        status, body = _request("POST", "/notes", token, {
            "text": PROBE_TEXT.format(marker=marker),
            "title": f"Acceptance probe {marker}",
        })
        assert status == 201, f"the probe note was not created: {status} {body}"
        note_id = body.get("id")

        snapshot = _wait_for(
            lambda s: (s.get("slots") or {}).get("summarize", {}).get("ok") is False,
            BREAK_GUARD_SEC,
            "the operation summarize must lose its channel",
        )
        slots = snapshot.get("slots") or {}

        # the neighbours on the shared service stay available
        for neighbour in QUARTET:
            assert slots.get(neighbour, {}).get("ok") is True, (
                f"the neighbour {neighbour} lost its channel with the neighbour "
                f"summarize: {slots.get(neighbour)}"
            )
        # the pause of the failing operation is ITS OWN: the neighbours are not
        # paused (the criterion: the failure of one operation does not put the
        # others on pause)
        for name, stat in slots.items():
            if name == "summarize":
                continue
            assert stat.get("paused_until") in (None, ""), (
                f"the operation {name} is paused: {stat.get('paused_until')}"
            )
        # the rest of the operations keeps its own state
        for name in OTHERS:
            assert slots.get(name, {}).get("ok") == slots_before.get(name, {}).get("ok"), (
                f"the state of the operation {name} changed: "
                f"{slots_before.get(name)} -> {slots.get(name)}"
            )
        # the work of the operation is not lost — it waits
        queue = (snapshot.get("queues") or {}).get("summarize") or {}
        assert queue.get("pending", 0) + queue.get("waiting", 0) > 0, (
            f"the work of the operation summarize is not visible: {queue}"
        )

        # D-35: the EXPLICIT dwell — the channel stays closed for DWELL_SEC,
        # so the probe measures the regime of the live finding: the loop's
        # retry ladder at its ceiling with work in the queue. Mid-dwell the
        # mute state must hold (the outage signal stays honest): ok=false at
        # summarize, the neighbours alive, no pause anywhere.
        time.sleep(DWELL_SEC)
        mid = _health()
        assert mid is not None, "the contour stopped answering during the dwell"
        slots_mid = mid.get("slots") or {}
        assert slots_mid.get("summarize", {}).get("ok") is False, (
            f"the mute of summarize did not hold through the dwell: "
            f"{slots_mid.get('summarize')}"
        )
        for neighbour in QUARTET:
            assert slots_mid.get(neighbour, {}).get("ok") is True, (
                f"the neighbour {neighbour} lost its channel during the dwell: "
                f"{slots_mid.get(neighbour)}"
            )
    finally:
        on = _gate("on", "summarize")
        assert on.returncode == 0, f"the gate did not restore the channel: {on.stderr}"

    try:
        assert _proxy_state("lsb-test-model-proxy-summarize") == "running"
        # The recovery is measured by a SUCCESSFUL call of the operation: the
        # flag `ok` follows the last attempt of the operation, and the answer
        # of the probe note itself may legitimately be rejected by the
        # contract of the summary (too long -> the repair is exhausted -> the
        # note is frozen for attention). So a FRESH note is saved: it must get
        # its summary from the channel that was opened back. D-35: the save
        # signal wakes the grown wait — after the dwell the note is DONE (and
        # the flags are True) within RECOVER_GUARD_SEC, not the 600+ s of the
        # bare-sleep era.
        marker = uuid.uuid4().hex[:10]
        status, body = _request("POST", "/notes", token, {
            "text": RECOVERY_TEXT.format(marker=marker),
            "title": f"Acceptance probe {marker}",
        })
        assert status == 201, f"the probe note of the recovery was not created: {status} {body}"
        recovery_note = body.get("id")
        assert recovery_note, body

        deadline = time.monotonic() + RECOVER_GUARD_SEC
        state = None
        while time.monotonic() < deadline:
            state = _note_state(recovery_note)
            if state and state[2] == "ok" and (state[4] or 0) > 0:
                break
            time.sleep(POLL_SEC)
        assert state and state[2] == "ok", (
            f"the operation summarize did not answer again within "
            f"{RECOVER_GUARD_SEC} s of the fresh note: the note "
            f"{recovery_note} has no summary: {state}"
        )

        snapshot = _wait_for(
            lambda s: (s.get("slots") or {}).get("summarize", {}).get("ok") is True,
            RECOVER_GUARD_SEC,
            "the operation summarize must answer again",
        )
        slots = snapshot.get("slots") or {}
        for neighbour in QUARTET:
            assert slots.get(neighbour, {}).get("ok") is True, slots.get(neighbour)
        _request("DELETE", f"/notes/{recovery_note}", token)
    finally:
        if note_id is not None:
            _request("DELETE", f"/notes/{note_id}", token)
