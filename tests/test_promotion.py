"""Domain trigger and automatic leaf creation (Phase 10, Step 5): PromotionService.

SQL aggregation (threshold/minimum confidence/default only/registered
domain/node not created/no verdict), a cosine prefilter for antisynonyms
(a merge without LLM), the structure judge (CREATE/MERGE/REJECT + a cooldown
written to promotions), per-day and per-leaf limits, the retro-reclassification
with a single UPDATE and a hint canonicalization. The units run on
deterministic fakes (FixedDescriber, ScriptedStructureJudge, HashEmbedder);
the live model is covered by the integration tests
(test_integration_live.py).
"""

from __future__ import annotations

import httpx
import json
import sqlite3
from pathlib import Path

import pytest
from fakes import FailingEmbedder, FixedDescriber, HashEmbedder, ScriptedStructureJudge

import app.services.promotion
from app.config import get_settings
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.services.promotion import (
    PromotionService,
    StructureJudgeService,
    Verdict,
)
from app.storage.db import init_db, session, transaction

THRESHOLD = 15  # NAMESPACE_PROMOTION_THRESHOLD (§8)


@pytest.fixture
def settings(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


def _seed_group(
    settings,
    domain: str | None,
    slug: str | None,
    count: int,
    confidence: float = 0.7,
    namespace: str = "default",
) -> None:
    """default notes with ready-made markup (the trigger input is the SQL aggregation)."""
    with session(settings) as conn, transaction(conn):
        for i in range(count):
            conn.execute(
                "INSERT INTO notes (text, summary, summary_status, namespace, "
                "hint_path, confidence, classified_at) "
                "VALUES (?, ?, 'ok', ?, ?, ?, ?)",
                (
                    f"заметка {i} про {slug}: детали проекта",
                    f"суммари {i} по {slug}",
                    namespace,
                    (f"{domain}/{slug}" if domain and slug else None),
                    confidence,
                    "2026-09-03T00:00:00Z",
                ),
            )


def _notes_in(settings, namespace: str) -> list[sqlite3.Row]:
    """Active notes of the node: id, hint slug, vector status."""
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, namespace, hint_path, vector_status "
            "FROM notes WHERE namespace = ? AND deleted_at IS NULL",
            (namespace,),
        ).fetchall()


def _verdict_row(settings, path: str) -> sqlite3.Row | None:
    with session(settings) as conn:
        return conn.execute(
            "SELECT status, canonical_path FROM promotions WHERE hint_path = ?",
            (path,),
        ).fetchone()


def _promoter(settings, describer=None, judge=None) -> PromotionService:
    return PromotionService(
        settings,
        embedding=HashEmbedder(8),
        describer=describer,
        judge=judge,
        namespaces=NamespaceService(settings),
    )


class TestCandidates:
    def test_threshold_group_becomes_candidate(self, settings) -> None:
        """15 default notes with a common hint → a candidate."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == [
            {"domain": "work", "subdomain": "subo", "count": THRESHOLD,
             "avg_confidence": 0.7}
        ]

    def test_below_threshold_not_candidate(self, settings) -> None:
        """14 notes — below the threshold: there are no candidates."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD - 1)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_update_clears_stale_hints_from_trigger(self, settings) -> None:
        """v2.1.1: memory_update resets the markup — a note with a changed
        text drops out of the hint group until a new classification: stale
        hints do not feed the trigger (audit 2026-09-05)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert len(promoter.candidates()) == 1  # the group is at the threshold

        # one note of the group was updated — the hints are reset, the counter dropped
        with session(settings) as conn:
            note_id = conn.execute(
                "SELECT id FROM notes WHERE hint_path = 'work/subo' LIMIT 1"
            ).fetchone()[0]
        NoteService(settings, FailingEmbedder()).update(note_id, "обновлённый текст")
        # 14 < the threshold; the reset hint is not counted
        assert promoter.candidates() == []

    def test_low_confidence_notes_not_counted(self, settings) -> None:
        """confidence < NAMESPACE_PROMOTION_MIN_CONFIDENCE (0.60) is not counted."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD, confidence=0.59)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_non_default_notes_not_counted(self, settings) -> None:
        """The aggregation covers the default notes only (§5.7): the nested ones are not counted."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD, namespace="work")
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_null_hints_not_counted(self, settings) -> None:
        """Common notes (null hints) are not candidates."""
        _seed_group(settings, None, None, THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_unregistered_domain_not_candidate(self, settings) -> None:
        """An unregistered hint domain is not a candidate (the roots belong to the operator)."""
        _seed_group(settings, "ghost", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_existing_leaf_not_candidate(self, settings) -> None:
        """The node is already registered — the group is not a candidate (cooldown)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/subo", "СУБО 2020: сервисы HR.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_decided_hint_not_candidate(self, settings) -> None:
        """The judge verdict is already recorded (merged/rejected) — not a candidate."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO promotions (hint_path, status) "
                "VALUES ('work/subo', 'rejected')"
            )
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []


class TestRunCreate:
    def test_judge_create_makes_provisional_leaf(self, settings) -> None:
        """The CREATE verdict: a provisional leaf + the full retro-reclassification."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        describer = FixedDescriber("Заметки о СУБО 2020.")
        judge = ScriptedStructureJudge(default=Verdict("create"))
        promoter = _promoter(settings, describer, judge)
        report = promoter.run()
        assert report["created"] == ["work/subo"]
        node = NamespaceService(settings).get("work/subo")
        assert node is not None
        assert node["status"] == "provisional"
        assert node["description"] == "Заметки о СУБО 2020."
        rows = _notes_in(settings, "work/subo")
        assert len(rows) == THRESHOLD
        assert all(row["hint_path"] == "work/subo" for row in rows)
        assert all(row["vector_status"] == "pending" for row in rows)
        # The judge is called with the candidate and the thematic nodes of the registry
        # (default — a system swap, there are never merges with it — §5.7).
        assert len(judge.review_calls) == 1
        description, slug, domain, existing, _, _ = judge.review_calls[0]
        assert (domain, slug) == ("work", "subo")
        assert {node["path"] for node in existing} == {"work"}
        # The description is built from the summary of the group.
        assert describer.calls and describer.calls[0][1:] == ("subo", "work")

    def test_judge_merge_merges_into_existing(self, settings) -> None:
        """The MERGE <path> verdict: the merge with a hint canonicalization."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/other", "Другой лист.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("merge", "work/other"))
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report["merged"] == ["work/subo"]
        rows = _notes_in(settings, "work/other")
        assert len(rows) == THRESHOLD
        assert all(row["hint_path"] == "work/other" for row in rows)
        assert all(row["vector_status"] == "pending" for row in rows)
        assert NamespaceService(settings).get("work/subo") is None  # there is no node
        verdict_row = _verdict_row(settings, "work/subo")
        assert verdict_row is not None
        assert verdict_row["status"] == "merged"
        assert verdict_row["canonical_path"] == "work/other"

    def test_cosine_prefilter_merges_without_judge(self, settings) -> None:
        """Cosine ≥ NAMESPACE_SYNONYM_SIMILARITY (0.85) → a merge without LLM."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/other", "Сервисы HR: зарплаты.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        # The candidate description matches the description of work/other word for word —
        # HashEmbedder gives a cosine of 1.0 ≥ 0.85: the judge is not needed.
        describer = FixedDescriber("Сервисы HR: зарплаты.")
        judge = ScriptedStructureJudge()
        promoter = _promoter(settings, describer, judge)
        report = promoter.run()
        assert report["merged"] == ["work/subo"]
        assert judge.review_calls == []  # the gate was not triggered (the prefilter decided)
        assert len(_notes_in(settings, "work/other")) == THRESHOLD


class TestRunRejectAndCooldown:
    def test_judge_reject_keeps_notes_and_cooldowns(self, settings) -> None:
        """REJECT: the notes stay in default, the record is rejected, the judge is not triggered."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "junk", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("reject"))
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report["rejected"] == ["work/junk"]
        assert len(_notes_in(settings, "default")) == THRESHOLD
        assert NamespaceService(settings).get("work/junk") is None
        # Cooldown: the repeated run does not ask the judge again.
        promoter.run()
        assert len(judge.review_calls) == 1

    def test_judge_failure_keeps_candidate_without_verdict(self, settings) -> None:
        """Judge failure: nothing was created, there is no record, the retry triggers it again."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("create"), fail=True)
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report == {"created": [], "merged": [], "rejected": []}
        assert NamespaceService(settings).get("work/subo") is None
        assert len(_notes_in(settings, "default")) == THRESHOLD
        with session(settings) as conn:
            assert conn.execute("SELECT COUNT(*) FROM promotions").fetchone()[0] == 0
        # The judge recovered — the next run decides the group.
        judge.fail = False
        report = promoter.run()
        assert report["created"] == ["work/subo"]

    def test_describer_failure_keeps_candidate(self, settings) -> None:
        """Failure of the description generator: the judge was not called, the candidate stays."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        describer = FixedDescriber(fail=True)
        judge = ScriptedStructureJudge(default=Verdict("create"))
        promoter = _promoter(settings, describer, judge)
        report = promoter.run()
        assert report == {"created": [], "merged": [], "rejected": []}
        assert judge.review_calls == []
        assert promoter.candidates() != []  # the candidate waits for the next run


class TestRunLimits:
    def test_daily_limit_skips_excess(self, settings, monkeypatch) -> None:
        """NAMESPACE_AUTO_MAX_PER_DAY: the second provisional within a day — skip."""
        monkeypatch.setenv("NAMESPACE_AUTO_MAX_PER_DAY", "1")
        get_settings.cache_clear()
        init_db(settings)
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("projects", "Личные проекты.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        _seed_group(settings, "projects", "site", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("create"))
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report["created"] == ["projects/site"]  # 'projects/site' < 'work/subo'
        assert NamespaceService(settings).get("projects/site") is not None
        assert NamespaceService(settings).get("work/subo") is None

    def test_leaves_limit_skips_candidate(self, settings, monkeypatch) -> None:
        """NAMESPACE_MAX_LEAVES_PER_DOMAIN: the cap of the leaves in the root."""
        monkeypatch.setenv("NAMESPACE_MAX_LEAVES_PER_DOMAIN", "1")
        get_settings.cache_clear()
        init_db(settings)
        namespaces = NamespaceService(settings)
        namespaces.create("work", "Рабочие заметки.")
        namespaces.create("work/full", "Единственный лист.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        report = promoter.run()
        assert report == {"created": [], "merged": [], "rejected": []}
        assert namespaces.get("work/subo") is None


class TestMergeIntoRoot:
    def test_merge_into_domain_canonicalizes_hint_to_null(self, settings) -> None:
        """Merge with the root: namespace=domain, hint_path=root (shared for the domain)."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("merge", "work"))
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report["merged"] == ["work/subo"]
        rows = _notes_in(settings, "work")
        assert len(rows) == THRESHOLD
        assert all(row["hint_path"] == "work" for row in rows)


class TestJudgeThinkFlag:
    """NAMESPACE_JUDGE_THINK: the think flag of the structure judge is separated
    from the dedup judge (E2E of Step 7: a thinking verdict took ~40–60 s per
    call at 20 tok/s and "hung", starving the summarization; a verdict —
    10–50 tokens). Phase 11: think is collected on the client of the judge
    slot — we check the actual body of the chat request."""

    def _payload(self, settings) -> dict:
        """The body of the structure judge's chat request (MockTransport, no network)."""
        captured: dict = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["payload"] = json.loads(request.read().decode())
            return httpx.Response(
                200, json={"message": {"role": "assistant", "content": "**CREATE**"}}
            )

        judge = StructureJudgeService(settings, transport=httpx.MockTransport(handler))
        try:
            judge.review("описание кандидата", "slug", "work", [], None, None)
        finally:
            judge.close()
        return captured["payload"]

    def test_structure_judge_think_false_sends_think_false(self, settings, monkeypatch) -> None:
        """The think flag of the `structure_judge` operation (single mode, LSBN-S-21)."""
        monkeypatch.setenv("STRUCTURE_JUDGE_THINK", "false")
        get_settings.cache_clear()
        settings = get_settings()
        assert self._payload(settings).get("think") is False

    def test_the_legacy_source_is_not_read(self) -> None:
        """Watchdog P6: `namespace_judge_think` is not read (LSBN-S-21).

        The think flag of the structure judge comes from the operation env
        only (`STRUCTURE_JUDGE_THINK`); the historical source was removed
        together with the slot field.
        """
        from app.config import Settings

        assert not hasattr(Settings, "namespace_judge_think")
        source = Path(app.services.promotion.__file__).read_text(encoding="utf-8")
        assert "namespace_judge_think" not in source

    def test_none_inherits_judge_think(self, settings, monkeypatch) -> None:
        """The flag is not set → it inherits JUDGE_THINK (the thinking dedup config:
        the think field is NOT sent in the payload — the model thinks by
        default)."""
        monkeypatch.setenv("JUDGE_THINK", "true")
        monkeypatch.setenv("JUDGE_NUM_PREDICT", "4096")
        monkeypatch.delenv("STRUCTURE_JUDGE_THINK", raising=False)
        get_settings.cache_clear()
        payload = self._payload(get_settings())
        assert "think" not in payload

    def test_structure_judge_think_true_inherits(self, settings, monkeypatch) -> None:
        monkeypatch.setenv("STRUCTURE_JUDGE_THINK", "true")
        get_settings.cache_clear()
        assert "think" not in self._payload(get_settings())


class ScaleEmbedder:
    """Fake embedder: HashEmbedder × a coefficient by index (deterministic).

    The vector directions are the same as in HashEmbedder; every i-th text in
    the batch is multiplied by (i + 1). The coefficients grow (1, 2, 3, ...) —
    the test checks that the scale does not affect the choice of the nearest
    node (the L2 normalization in _nearest_node cancels the difference)."""

    def __init__(self, dim: int = 8) -> None:
        self._base = HashEmbedder(dim)
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        self._base.embed(text)
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        base = self._base.embed_texts(texts)
        return [
            [v * (i + 1) for v in vec] for i, vec in enumerate(base)
        ]

    def close(self) -> None:
        return None


class ZeroEmbedder:
    """Fake embedder: always zero vectors (the null handling test)."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        return [0.0] * self.dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dim for _ in texts]

    def close(self) -> None:
        return None


class TestCosineScaleInvariance:
    """The prefilter does not depend on the scale of the provider vectors (a pool of 8)."""

    def test_scaled_vectors_give_same_nearest_node(self, settings) -> None:
        """ScaleEmbedder × the coefficient = the same nearest node as with HashEmbedder."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/hr", "Сервисы HR: зарплаты.")
        NamespaceService(settings).create("work/dev", "Разработка: фичи.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        describer = FixedDescriber("Сервисы HR: зарплаты.")
        # HashEmbedder: the L2 normalization is inside → an honest cosine.
        promoter_base = _promoter(settings, describer, ScriptedStructureJudge())
        path_base, cosine_base = promoter_base._nearest_node(
            "Сервисы HR: зарплаты."
        )
        # ScaleEmbedder: the vectors × (i+1), but the L2 normalization in _nearest_node
        # cancels the scale → the same path, the same cosine.
        promoter_scaled = PromotionService(
            settings,
            embedding=ScaleEmbedder(8),
            describer=describer,
            judge=ScriptedStructureJudge(),
            namespaces=NamespaceService(settings),
        )
        path_scaled, cosine_scaled = promoter_scaled._nearest_node(
            "Сервисы HR: зарплаты."
        )
        assert path_base == path_scaled == "work/hr"
        assert abs(cosine_base - cosine_scaled) < 1e-9

    def test_zero_vector_skips_prefilter(self, settings) -> None:
        """A zero candidate vector → the prefilter returns None, the judge gate fires."""
        NamespaceService(settings).create("work", "Рабочие заметки.")
        NamespaceService(settings).create("work/hr", "Сервисы HR: зарплаты.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        describer = FixedDescriber("Сервисы HR: зарплаты.")
        judge = ScriptedStructureJudge(verdicts=[Verdict("create")])
        promoter = PromotionService(
            settings,
            embedding=ZeroEmbedder(8),
            describer=describer,
            judge=judge,
            namespaces=NamespaceService(settings),
        )
        # A direct call of _nearest_node: a zero vector → (None, None).
        path, cosine = promoter._nearest_node("Сервисы HR: зарплаты.")
        assert path is None
        assert cosine is None
        # Through run(): the prefilter is None → the judge gate fires, the verdict is CREATE.
        report = promoter.run()
        assert "created" in report
        # The judge is called with nearest_path=None, nearest_cosine=None (the prefilter
        # found no nearest node because of the zero vector).
        assert len(judge.review_calls) == 1
        call = judge.review_calls[0]
        assert call[0] == "Сервисы HR: зарплаты."  # description
        assert call[1] == "subo"  # slug
        assert call[2] == "work"  # domain
        assert call[4] is None  # nearest_path
        assert call[5] is None  # nearest_cosine
        # The node is created provisional.
        ns = NamespaceService(settings)
        leaf = ns.get("work/subo")
        assert leaf is not None
        assert leaf["status"] == "provisional"


class TestCandidatesDepth:
    """Automatic promotion along a hint_path of depth 2 and 3 (lsb-0005-03)."""

    def test_depth2_candidate(self, settings) -> None:
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        _seed_group(settings, "work", "subo", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == [
            {"domain": "work", "subdomain": "subo", "count": THRESHOLD,
             "avg_confidence": 0.7}
        ]

    def test_depth3_candidate(self, settings) -> None:
        """Depth 3: hint_path 'work/proj/task', the parent of depth 2 exists."""
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        ns.create("work/proj", "СУБО проект.")
        _seed_group(settings, "work", "proj/task", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == [
            {"domain": "work", "subdomain": "proj/task", "count": THRESHOLD,
             "avg_confidence": 0.7}
        ]

    def test_depth3_without_parent_not_candidate(self, settings) -> None:
        """Depth 3 without a parent of depth 2 → not a candidate (a hierarchy without holes)."""
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        # 'work/proj' does not exist — the group 'work/proj/task' waits for the
        # creation of the depth 2 parent and is not a candidate.
        _seed_group(settings, "work", "proj/task", THRESHOLD)
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []

    def test_depth1_not_candidate(self, settings) -> None:
        """Depth 1 (domain-wide) is not promoted — it stays in default."""
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        with session(settings) as conn, transaction(conn):
            for i in range(THRESHOLD):
                conn.execute(
                    "INSERT INTO notes (text, summary, summary_status, namespace, "
                    "hint_path, confidence, classified_at) "
                    "VALUES (?, ?, 'ok', 'default', 'work', 0.7, ?)",
                    (f"общая #{i} о работе", f"суммари {i}",
                     "2026-09-03T00:00:00Z"),
                )
        promoter = _promoter(settings, FixedDescriber(), ScriptedStructureJudge())
        assert promoter.candidates() == []


class TestDepth3Run:
    def test_depth3_run_creates_provisional_leaf(self, settings) -> None:
        """The CREATE verdict at depth 3: a leaf under an existing depth 2 node."""
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        ns.create("work/proj", "СУБО проект.")
        _seed_group(settings, "work", "proj/task", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("create"))
        promoter = _promoter(
            settings, FixedDescriber("Описания задач проекта."), judge
        )
        report = promoter.run()
        assert report["created"] == ["work/proj/task"]
        node = ns.get("work/proj/task")
        assert node is not None and node["status"] == "provisional"
        rows = _notes_in(settings, "work/proj/task")
        assert len(rows) == THRESHOLD
        assert all(r["hint_path"] == "work/proj/task" for r in rows)
        assert all(r["vector_status"] == "pending" for r in rows)

    def test_depth3_merge_canonicalizes_hint_path(self, settings) -> None:
        """A depth 3 merge: hint_path = the canonical full path (into the leaf)."""
        ns = NamespaceService(settings)
        ns.create("work", "Рабочие заметки.")
        ns.create("work/proj", "СУБО проект.")
        ns.create("work/proj/task", "Задачи.")
        _seed_group(settings, "work", "proj/junk", THRESHOLD)
        judge = ScriptedStructureJudge(default=Verdict("merge", "work/proj/task"))
        promoter = _promoter(settings, FixedDescriber(), judge)
        report = promoter.run()
        assert report["merged"] == ["work/proj/junk"]
        rows = _notes_in(settings, "work/proj/task")
        assert len(rows) == THRESHOLD
        assert all(r["hint_path"] == "work/proj/task" for r in rows)
        assert _verdict_row(settings, "work/proj/junk") is not None


class TestPromotionsMigration:
    def test_legacy_key_migrated_to_hint_path(self, monkeypatch, tmp_path) -> None:
        """Migration of promotions from the key (domain, subdomain) → a single hint_path."""
        db = tmp_path / "legacy.db"
        monkeypatch.setenv("DB_PATH", str(db))
        monkeypatch.setenv("EMBEDDING_DIM", "8")
        get_settings.cache_clear()
        settings = get_settings()
        # The old schema (the key (domain, subdomain)) — BEFORE init_db.
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TABLE promotions ("
                " domain TEXT NOT NULL, subdomain TEXT NOT NULL, "
                " status TEXT NOT NULL, canonical_path TEXT, "
                " decided_at TEXT NOT NULL DEFAULT '', "
                " PRIMARY KEY (domain, subdomain))"
            )
            conn.execute(
                "INSERT INTO promotions (domain, subdomain, status, canonical_path) "
                "VALUES ('work', 'subo', 'merged', 'work/other')"
            )
            conn.execute(
                "INSERT INTO promotions (domain, subdomain, status) "
                "VALUES ('work', 'junk', 'rejected')"
            )
        init_db(settings)
        with session(settings) as conn:
            rows = conn.execute(
                "SELECT hint_path, status, canonical_path FROM promotions "
                "ORDER BY hint_path"
            ).fetchall()
        assert [(r["hint_path"], r["status"], r["canonical_path"]) for r in rows] == [
            ("work/junk", "rejected", None),
            ("work/subo", "merged", "work/other"),
        ]
        # Idempotent: a repeated init_db neither duplicates nor fails.
        init_db(settings)
        with session(settings) as conn:
            assert conn.execute("SELECT COUNT(*) FROM promotions").fetchone()[0] == 2