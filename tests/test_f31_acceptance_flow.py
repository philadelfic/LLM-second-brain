"""LSBN-F-31 P-8: the acceptance scenario of the multilabel mode on a flow.

A "flow" of 14 notes with KNOWN pairs (no models - the fakes): 3 merge
pairs, 2 conflict pairs, 1 related pair and a control pair. The acceptance
expectations: the action shares match the known pairs (3 merge jobs, 2
conflict links, 1 related link), the control pair produces ZERO changes (no
false merges), every judged pair has exactly ONE journal record (a
`dedup_action`; a conflict pair's single record is `dedup_conflict`,
LSBN-F-28 OQ-6) and `/health.operations.decision.actions` mirrors the
journal.

The LIVE acceptance run on the test contour (the real slot, the env flip by
the owner's word) follows this exact scenario - this test pins its logic.
"""

from __future__ import annotations

import itertools

import pytest
from fakes import FailingEmbedder, FixedSummarizer, HashEmbedder, fake_meta
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services import dedup_stats
from app.services.dedup_actions import (
    MERGE,
    QUESTION_NAMES,
    derive,
    labels_of,
    rank,
)
from app.services.judge import JudgeResult
from app.services.notes import NoteService
from app.services.worker import BackgroundWorker
from app.storage.db import init_db, session
from test_dedup_flow_actions import PerNoteDedup

_SERIAL = itertools.count(1)

PROBS = {
    "merge": {
        "same_entity": 0.95,
        "facts_match": 0.9,
        "contradicts": 0.1,
        "complements": 0.2,
    },
    "conflict": {
        "same_entity": 0.9,
        "facts_match": 0.9,
        "contradicts": 0.9,
        "complements": 0.1,
    },
    "related": {
        "same_entity": 0.9,
        "facts_match": 0.3,
        "contradicts": 0.1,
        "complements": 0.9,
    },
    "nothing": {
        "same_entity": 0.2,
        "facts_match": 0.2,
        "contradicts": 0.1,
        "complements": 0.1,
    },
}


class AcceptanceJudge:
    """A multilabel judge fake keyed by the case markers in BOTH texts; an
    unmixed pair (a control against anything) - `nothing`."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.last_attempt_ok: bool | None = None

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        self.calls.append((text_new, text_candidate))
        probs = PROBS["nothing"]
        for name, case_probs in PROBS.items():
            if name != "nothing" and name.upper() in text_new.upper():
                probs = case_probs
                break
        self.last_attempt_ok = True
        labels = labels_of(
            {
                name: type("A", (), {"label": "true" if p >= 0.5 else "false"})()
                for name, p in probs.items()
            }
        )
        action = derive(labels, probs)
        return JudgeResult(
            verdict=(action.kind == MERGE),
            meta=fake_meta("judge", "judge"),
            action=action.kind,
            link_kind=action.link_kind,
            answers={
                name: {
                    "label": "true" if labels[name] else "false",
                    "probability": probs[name],
                }
                for name in QUESTION_NAMES
            },
            uncertain=action.uncertain,
            rank=rank(action, probs),
        )

    def close(self) -> None:
        return None


@pytest.fixture
def dim8(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    monkeypatch.setenv("PENDING_RETRY_SEC", "0")
    monkeypatch.setenv("SUMMARY_SHORT_TEXT_CHARS", "0")
    monkeypatch.setenv("DEDUP_ACTION_MODE", "multilabel")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    dedup_stats.reset()
    return settings


def test_acceptance_flow_known_pairs(dim8):
    """14 notes, known pairs: the shares, the zero false merges, the health."""
    notes = NoteService(dim8, FailingEmbedder())
    serial = next(_SERIAL)

    def save(marker: str, kind: str) -> int:
        return int(
            notes.save(
                f"{marker} сценарий приёмки {serial} ({kind}): "
                "встреча проекта 12 сентября в 14:00, бюджет 42, ответственный Олег."
            )["id"]
        )

    by_note: dict[int, list[tuple[int, float]]] = {}
    pairs: dict[str, tuple[int, int]] = {}
    # 3 merge pairs, 2 conflict pairs, 1 related pair: the LATER note judges
    # against the EARLIER one (the candidates by note id).
    for name, count in (("MERGE", 3), ("CONFLICT", 2), ("RELATED", 1)):
        for index in range(1, count + 1):
            earlier = save(f"{name}-{index}", "ранняя")
            later = save(f"{name}-{index}", "поздняя")
            pairs[f"{name}-{index}"] = (earlier, later)
            by_note[later] = [(earlier, 0.85)]
    # The control pair: both notes alive, the judge answers `nothing`.
    control_a = save("CONTROL-A", "первая")
    control_b = save("CONTROL-B", "вторая")
    by_note[control_b] = [(control_a, 0.85)]
    assert len(pairs) == 6
    total_notes = sum(len(items) for items in pairs.values()) + 2
    assert total_notes == 14

    judge = AcceptanceJudge()
    worker = BackgroundWorker(
        dim8,
        HashEmbedder(8),
        FixedSummarizer("Фикс-суммари.", merged="слитый текст"),
        PerNoteDedup(by_note=by_note),
        judge=judge,
    )
    # The batches: drain both loops until they run dry (the default batch
    # is smaller than the flow).
    for _ in range(4):
        if worker.process_pending() == 0:
            break
    for _ in range(4):
        if worker.process_judge_pending() == 0:
            break

    # --- the action shares -----------------------------------------------------
    with session(dim8) as conn:
        merge_jobs = conn.execute(
            "SELECT COUNT(*) AS n FROM worker_jobs WHERE kind = 'merge'"
        ).fetchone()["n"]
        links = conn.execute(
            "SELECT note_a, note_b, kind FROM links ORDER BY note_a, note_b"
        ).fetchall()
    assert merge_jobs == 3  # the share of `merge`
    kinds = sorted(row["kind"] for row in links)
    assert kinds == ["conflict", "conflict", "related"]  # the share of `link`
    # Zero false merges on the control: neither note merged, no link row.
    for note_id in (control_a, control_b):
        with session(dim8) as conn:
            row = conn.execute(
                "SELECT deleted_at FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            linked = conn.execute(
                "SELECT COUNT(*) AS n FROM links WHERE note_a = ? OR note_b = ?",
                (note_id, note_id),
            ).fetchone()
        assert row["deleted_at"] is None
        assert linked["n"] == 0
    # Every judged pair - exactly one call (8 pairs: 6 known + ... the
    # control pair is judged too; the earlier notes of the pairs are not).
    assert len(judge.calls) == 7  # 6 pair notes + the control pair
    # The counters mirror the journal.
    snapshot = dedup_stats.snapshot(dim8.dedup_action_daily_limit)
    assert snapshot["actions"] == {
        "merge": 3,
        "conflict": 2,
        "related": 1,
        "nothing": 1,
        "uncertain": 0,
        "deferred": 0,
    }
    assert snapshot["used_today"] == 6

    # --- /health shows the same numbers ----------------------------------------
    settings = get_settings()
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    decision = response.json()["operations"]["decision"]
    assert decision["actions"] == snapshot["actions"]
    assert decision["used_today"] == snapshot["used_today"]
