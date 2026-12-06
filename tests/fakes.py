"""Deterministic fakes for the service unit tests (ARCHITECTURE §7).

HashEmbedder substitutes EmbeddingService where the external network is not needed
(search/dedup/save in steps 3.3–3.5):
- the interface is identical to the real service (`embed`/`embed_texts`/`close`);
- deterministic: the same text -> a byte-identical vector, no network and
  no randomness;
- meaningful proximity: shared character trigrams give a non-zero
  cosine, incompatible texts — a near-zero one (enough for the
  SCORE_THRESHOLD/DEDUP_SIMILARITY thresholds in unit tests);
- L2 normalisation: the cosine scale of a natural Ollama vectorisation.

The quality of "real" paraphrases is the domain of integration tests with a live Ollama
(step 3.6); the fake gives a coarse similarity by matching substrings.

vectorize_notes — a Phase 8 helper: one run of the worker notes queue
(process_pending) catches up the pending_vector queue in tests that need
the "vector ready" state (save no longer calls the encoder).

RecordingDedup (Phase 8, Stage 2.1) substitutes DeduplicationService in the worker:
a ready list of cosine candidates + a call journal — the tests check
that the background pipeline asks for candidates and cuts them to "the earlier ones only".

The summarizers (Phase 4, mode "B") substitute SummaryService in the worker:
FixedSummarizer — a deterministic successful response (with a call log);
FailingSummarizer — always a refusal (degradation: back-off, pending stays).
Phase 8, Stage 2.2: the summarizers also have `merge` (merging duplicates);
MergeFailingSummarizer — summarisation works, merging refuses
(the fail flag is toggled by the test — a repeated merge by back-off).
LSBN-F-22 M2: they also have `split` (migration splitting) — the parts/the refusal
mode are set by `split_parts`/`split_mode`.

Both maintain `last_attempt_ok` — like the real SummaryService: the e2e tests
with the DI assembly also check `/health.summarizer_ok` (NFR-4).

ScriptedJudge (Phase 8, Stage 3.2) substitutes JudgeService in the worker
(the Judge interface): the verdicts are drained from the scripted queue
(True — "DUPLICATE"), an exhausted queue is replaced by the default; `fail=True` —
a JudgeError refusal (the test of a repeated merge by back-off, NFR-3). The journal
`judge_calls` — the text pairs (text_new, text_candidate) in polling order:
the tests check that the judge is asked exactly about the live cosine candidates,
and the first "DUPLICATE" verdict decides.
"""

from __future__ import annotations

import hashlib
import math

from app.services.classifier import Classification, ClassificationError
from app.services.embedding import EmbeddingError
from app.services.judge import JudgeError, JudgeResult
from app.services.llm_client import ChatMeta
from app.services.promotion import (
    DescriberError,
    StructureJudgeError,
    Verdict,
)
from app.services.summary import (
    MergeIncompleteError,
    MergePart,
    MergeResult,
    SummaryError,
    SummaryResult,
)
from app.services.slot_outcome import SlotOutcome
from app.services.worker import BackgroundWorker
from app.storage.db import CREATOR_SKILL_NAME, session, transaction


def fake_meta(slot: str = "summary", operation: str | None = None) -> ChatMeta:
    """Minimal call metadata for the fakes (№49): the worker reads them in
    `slot_call`. The values are deterministic and do not affect the test behaviour."""
    return ChatMeta(
        slot=slot,
        provider="ollama",
        model="fake-model",
        operation=operation,
        model_type="generation",
        budget=1000,
        budget_source="legacy",
        prompt_tokens=10,
        completion_tokens=5,
        reasoning_tokens=None,
        had_thinking=False,
        thinking_chars=0,
        finish_reason="stop",
        truncated=False,
        duration_ms=1,
        answer_budget=1000,
        reasoning_budget=0,
        sent_budget=1000,
        answer_source="legacy",
        reasoning_source="legacy",
    )


class HashEmbedder:
    """Character trigrams -> hashing trick -> L2-normalised vector."""

    def __init__(self, dim: int = 64) -> None:
        if dim < 2:
            raise ValueError("dim: ожидается ≥ 2")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        """Encode one text (the EmbeddingService interface)."""
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch; the result order = the input order."""
        if not texts:
            raise ValueError("embed_texts: пустой список текстов")
        return [self._one(text) for text in texts]

    def close(self) -> None:  # interface compatibility with EmbeddingService
        return None

    # --- internals ---------------------------------------------------------

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for index in range(len(text) - 2):
            digest = hashlib.md5(text[index : index + 3].encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vec[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(value * value for value in vec))
        if norm == 0.0:
            # A short text (fewer than 3 characters): a deterministic vector
            # instead of a zero one — the cosine with it is meaningful, NaNs excluded.
            digest = hashlib.md5(("seed:" + text).encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            vec[bucket] = 1.0
            norm = 1.0
        return [value / norm for value in vec]


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine for normalised vectors (dot product)."""
    return sum(x * y for x, y in zip(a, b))


def vectorize_notes(settings, embedder) -> int:
    """Phase 8: catch up the pending_vector queue — the way the worker does in production.

    Since Stage 1 save/update write the text instantly, with
    vector_status='pending', and do NOT call the encoder. Tests that need the
    "vector ready" state (search by vector, cosine dedup) should call
    this helper: one run of the BackgroundWorker notes queue
    (process_pending) — the same code the live worker runs. Returns
    the number of re-vectorised notes.
    """
    return BackgroundWorker(settings, embedder).process_pending()


class FailingEmbedder:
    """A refusal fake: vectorisation is always unavailable (NFR-3, degradation).

    It counts the calls (`calls`) — the tests check that an external call is not wasted
    (for example, update of a non-existent id).
    """

    def __init__(self, message: str = "векторизация недоступна") -> None:
        self.message = message
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        raise EmbeddingError(self.message)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    def close(self) -> None:  # interface compatibility with EmbeddingService
        return None


class FixedSummarizer:
    """A summarizer fake: a fixed response, it remembers the call facts.

    The Summarizer interface (`summarize`/`close`); deterministic — always the same
    response. `calls` — the list of requested texts (in call order):
    the tests check that the worker runs exactly the pending texts.
    """

    def __init__(
        self,
        summary: str = "Фикс-суммари одной строкой.",
        merged: str = "Объединённый текст дубликатов одной строкой.",
    ) -> None:
        self.summary = summary
        self.merge_result = merged
        self.calls: list[str] = []
        self.merge_calls: list[tuple[str, str]] = []
        self.merge_rounds: int = 1  # merge rounds in MergeResult (F-23 item 7)
        self.last_attempt_ok: bool | None = None  # for /health.summarizer_ok
        # LSBN-F-22 M2: the split parts and the refusal mode of the migration job
        # ("ok" | "transient" | "incomplete" — see split).
        self.split_parts: list[MergePart] = [
            MergePart(title="Первая часть", text="Первая самодостаточная часть."),
            MergePart(title="Вторая часть", text="Вторая самодостаточная часть."),
        ]
        self.split_mode: str = "ok"
        self.split_calls: list[str] = []

    def summarize(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        self.calls.append(text)
        self.last_attempt_ok = True
        return SummaryResult(text=self.summary, meta=fake_meta("summary", "summary"))

    def title(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        """Title generation (Phase 11, decision №9): the same fixed text;
        the worker does the cutting to 5 words."""
        self.calls.append(text)
        self.last_attempt_ok = True
        return SummaryResult(text=self.summary, meta=fake_meta("summary", "title"))

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ) -> MergeResult:
        """Merging duplicates (Stage 2.2; the F-23 contract): a fixed response —
        one self-contained part, the pair journal. `title` — the title of the earlier
        note (LSBN-S-12): in the new contract the first part keeps it."""
        self.merge_calls.append((text_a, text_b))
        self.last_attempt_ok = True
        meta = fake_meta("summary", "merge")
        return MergeResult(
            parts=[MergePart(title="Объединённая заметка", text=self.merge_result)],
            meta=meta,
            metas=[meta],
            rounds=self.merge_rounds,
        )

    def split(
        self, text: str, *, note_id: int | None = None, older_id: int | None = None
    ) -> MergeResult:
        """Splitting of a long note (LSBN-F-22 M2): fixed parts,
        the source journal. `split_parts`/`split_mode` are set by the test."""
        self.split_calls.append(text)
        self.last_attempt_ok = True
        meta = fake_meta("summary", "split")
        if self.split_mode == "transient":
            # #39 (12.11.2026): a transient — with the UNAVAILABLE outcome (network/5xx/429);
            # the classification in the migration reads `outcome`, not the text.
            raise SummaryError(
                "нарезка недоступна", outcome=SlotOutcome.UNAVAILABLE
            )
        if self.split_mode == "off_contract":
            raise SummaryError("модель вернула мусор")
        if self.split_mode == "incomplete":
            raise MergeIncompleteError(
                "split incomplete after 2 rounds: coverage 0.40",
                metas=[meta],
                rounds=2,
            )
        return MergeResult(
            parts=list(self.split_parts), meta=meta, metas=[meta], rounds=1
        )

    def close(self) -> None:  # interface compatibility with SummaryService
        return None


class FailingSummarizer:
    """A refusal fake: summarisation is always unavailable (degradation §5.5).

    The note statuses stay pending — the worker waits for the back-off; the calls
    are logged (`calls`) so the test checks both the attempts and the futility.
    """

    def __init__(self, message: str = "суммаризация недоступна") -> None:
        self.message = message
        self.calls: list[str] = []
        self.last_attempt_ok: bool | None = None  # for /health.summarizer_ok

    def summarize(self, text: str, *, note_id: int | None = None) -> str:
        self.calls.append(text)
        self.last_attempt_ok = False
        raise SummaryError(self.message)

    def title(self, text: str, *, note_id: int | None = None) -> str:
        """Title generation always refuses (like summarize)."""
        self.calls.append(text)
        self.last_attempt_ok = False
        raise SummaryError(self.message)

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ) -> str:
        """Merging duplicates always refuses (like summarize)."""
        self.merge_calls.append((text_a, text_b))
        self.last_attempt_ok = False
        raise SummaryError(self.message)

    def split(
        self, text: str, *, note_id: int | None = None, older_id: int | None = None
    ) -> str:
        """Migration splitting always refuses (like summarize)."""
        self.split_calls.append(text)
        self.last_attempt_ok = False
        raise SummaryError(self.message)

    def close(self) -> None:  # interface compatibility with SummaryService
        return None


class RecordingDedup:
    """A dedup fake for the worker background pipeline (Phase 8, Stage 2.1).

    It implements only what the worker calls (`find_candidates`): it returns
    a predefined candidate list and keeps a call journal
    `calls: [(exclude_id, vector), ...]` — the test checks that
    process_pending searches candidates for every re-vectorised note
    with exclude_id = its id, and the worker keeps only the earlier ones (id < note_id).
    """

    def __init__(self, candidates: list[tuple[int, float]] | None = None) -> None:
        self.candidates = list(candidates or [])
        self.calls: list[tuple[int | None, list[float], str | None]] = []

    def find_candidates(
        self,
        vector: list[float],
        exclude_id: int | None = None,
        namespace: str | None = None,
    ) -> list[tuple[int, float]]:
        # Phase 10: namespace — dedup within a namespace (the worker passes
        # the namespace of the owning note); the journal is extended accordingly.
        self.calls.append((exclude_id, list(vector), namespace))
        return list(self.candidates)

    def close(self) -> None:  # interface compatibility with DeduplicationService
        return None


class MergeFailingSummarizer(FixedSummarizer):
    """A fake: summarisation works, dedup merging refuses (Phase 8, 2.2).

    For the NFR-3 merge test: merge() raises SummaryError while `fail` is True
    (both notes stay, the fresh one returns to pending_vector); the test
    flips `fail = False` — the worker repeat completes the merge.
    """

    def __init__(
        self,
        summary: str = "Фикс-суммари одной строкой.",
        merged: str = "Объединённый текст после исправления слияния.",
    ) -> None:
        super().__init__(summary)
        self.merge_result = merged
        self.merge_calls: list[tuple[str, str]] = []
        self.fail: bool = True  # False — the merge recovered
        # F-23 item 6: True — the recovered merge does not reach completeness
        # (MergeIncompleteError, the pair is deferred), and not a SummaryError.
        self.incomplete: bool = False

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ) -> MergeResult:
        self.merge_calls.append((text_a, text_b))
        if self.fail:
            self.last_attempt_ok = False
            raise SummaryError("слияние недоступно")
        self.last_attempt_ok = True
        if self.incomplete:
            raise MergeIncompleteError(
                "merge incomplete after 2 rounds: coverage 0.42",
                metas=[fake_meta("summary", "merge")],
                rounds=2,
            )
        meta = fake_meta("summary", "merge")
        return MergeResult(
            parts=[MergePart(title="Объединённая заметка", text=self.merge_result)],
            meta=meta,
            metas=[meta],
            rounds=1,
        )


class FixedClassifier:
    """A classifier fake (Phase 10, Step 4): deterministic classification.

    The Classifier interface (`classify`/`close`); it returns a predefined
    `Classification` (or a refusal with `fail=True` — ClassificationError,
    the grooming degradation). The journal `calls` — the (text, known_nodes) pairs in
    polling order: the tests check that the worker classifies exactly the default notes
    and passes the known registry nodes.
    """

    def __init__(
        self,
        result: Classification | None = None,
        fail: bool = False,
    ) -> None:
        self.result = result
        self.fail = fail
        self.calls: list[tuple[str, list]] = []
        self.last_attempt_ok: bool | None = None

    def classify(self, text: str, known_nodes: list) -> Classification:
        self.calls.append((text, known_nodes))
        if self.fail:
            self.last_attempt_ok = False
            raise ClassificationError("классификатор недоступен")
        self.last_attempt_ok = True
        if self.result is None:
            return Classification(None, 0.0)
        return self.result

    def close(self) -> None:  # interface compatibility with ClassificationService
        return None


class FixedDescriber:
    """A fake generator of node descriptions (Phase 10, Step 5).

    The Describer interface (`describe`/`close`): it returns a predefined
    `description` (or a DescriberError refusal with `fail=True` — the trigger
    degradation). The journal `calls` — the (summaries, slug, domain) pairs: the tests
    check that the description is built from the group summaries.
    """

    def __init__(
        self,
        description: str = "Заметки по теме группы.",
        fail: bool = False,
    ) -> None:
        self.description = description
        self.fail = fail
        self.calls: list[tuple[list[str], str, str]] = []
        self.last_attempt_ok: bool | None = None

    def describe(self, summaries: list[str], slug: str, domain: str) -> str:
        self.calls.append((list(summaries), slug, domain))
        if self.fail:
            self.last_attempt_ok = False
            raise DescriberError("генератор описаний недоступен")
        self.last_attempt_ok = True
        return self.description

    def close(self) -> None:  # interface compatibility with DescriptionService
        return None


class ScriptedStructureJudge:
    """A structure judge fake (Phase 10, Step 5): scripted verdicts.

    `review()` drains `verdicts` in order (Verdict objects);
    an exhausted queue is replaced by `default`. `fail=True` —
    StructureJudgeError on every call (gate degradation: the candidate
    stays without a verdict, a repeat on the next run, NFR-3). The journal
    `review_calls` — the call arguments in polling order: the tests check
    that the judge is asked exactly about the ready candidates with known nodes.
    """

    def __init__(
        self,
        verdicts: list[Verdict] | None = None,
        default: Verdict | None = None,
        fail: bool = False,
    ) -> None:
        self.verdicts = list(verdicts or [])
        self.default = default
        self.fail = fail
        self.review_calls: list[tuple[str, str, str, list, object, object]] = []
        self.last_attempt_ok: bool | None = None

    def review(
        self,
        description: str,
        slug: str,
        domain: str,
        existing: list,
        nearest_path: str | None,
        nearest_cosine: float | None,
    ) -> Verdict:
        self.review_calls.append(
            (description, slug, domain, list(existing), nearest_path, nearest_cosine)
        )
        if self.fail:
            self.last_attempt_ok = False
            raise StructureJudgeError("судья структуры недоступен")
        self.last_attempt_ok = True
        if self.verdicts:
            return self.verdicts.pop(0)
        if self.default is None:
            raise StructureJudgeError("вердикт не скриптован")
        return self.default

    def close(self) -> None:  # interface compatibility with StructureJudgeService
        return None


class ScriptedJudge:
    """A dedup judge fake (Phase 8, Stage 3.2): scripted verdicts.

    `judge()` drains `verdicts` in order (True — "DUPLICATE", False —
    "NOT A DUPLICATE"); an exhausted queue is replaced by `default`. `fail=True` —
    JudgeError on every call (degradation: the worker keeps both notes
    and repeats by back-off, NFR-3; the test clears the flag — "the judge
    recovered"). The journal `judge_calls` — the (text_new,
    text_candidate) pairs in polling order; `last_attempt_ok` — as in
    JudgeService (NFR-4, /health).
    """

    def __init__(
        self,
        verdicts: list[bool] | None = None,
        default: bool = False,
        fail: bool = False,
    ) -> None:
        self.verdicts = list(verdicts or [])
        self.default = default
        self.fail = fail
        self.judge_calls: list[tuple[str, str]] = []
        self.last_attempt_ok: bool | None = None

    def judge(self, text_new: str, text_candidate: str) -> JudgeResult:
        """A verdict from the queue; a refusal — JudgeError (the Judge interface)."""
        self.judge_calls.append((text_new, text_candidate))
        if self.fail:
            self.last_attempt_ok = False
            raise JudgeError("судья недоступен")
        self.last_attempt_ok = True
        verdict = self.verdicts.pop(0) if self.verdicts else self.default
        return JudgeResult(verdict=verdict, meta=fake_meta("judge", "judge"))

    def close(self) -> None:  # interface compatibility with JudgeService
        return None


def clear_seeded_skills(settings) -> None:
    """Remove the creator skill seed (lsb-0007-04) — an "empty area" in tests.

    The seed is a regular `init_db` record (the "Create skills" skill, arch lsb-0007
    §3.6/§3.8), so the registry of a fresh DB is NOT empty: pools 01–03 (form, version
    archive, search/listing, MCP tools) check their contracts on an
    empty registry (including numbering: the first created skill is id=1) — in the
    fixtures of those pools the seed is physically removed, the area FTS index
    is rebuilt (`rebuild` of the external content: no ghost rows
    remain). The seed marker in `skills_meta` prevents a repeated insert —
    the area stays empty; the seed itself is checked in tests/test_skills_announce.py.

    №41 (3.2.0): a hard delete of the seed row releases its id for reuse
    (rowid), so we also remove its baseline in `record_versions` — otherwise a new
    skill gets the same id and `record_initial` would hit the history PK. In production
    skills are not hard-deleted (soft delete only), there is no collision — this is
    an accommodation of the test helper.
    """
    with session(settings) as conn, transaction(conn):
        seeded = conn.execute(
            "SELECT id FROM skills WHERE name = ?", (CREATOR_SKILL_NAME,)
        ).fetchone()
        conn.execute("DELETE FROM skills WHERE name = ?", (CREATOR_SKILL_NAME,))
        if seeded is not None:
            conn.execute(
                "DELETE FROM record_versions WHERE entity = 'skill' AND entity_id = ?",
                (int(seeded["id"]),),
            )
        conn.execute("INSERT INTO skills_fts(skills_fts) VALUES('rebuild')")


def _expected_fields(name: str) -> set[str]:
    """The fields of the entry of the operation (spec 6.9, design 4.7).

    The shared helper of the tests (nit 1, P-23): the composition used to be
    copied word for word in test_api.py, test_api_health_slots.py,
    test_operations.py and test_health_repair.py - a new field meant four
    edits. The repair part belongs to the eight generative operations; `embed`
    has no repair cycle (design 4.7); the defects belong to the summary alone.
    LSBN-D-33 (release 3.10.0): `decision` is a channel of its own - its own
    env, its own gate, no repair cycle.
    The import is lazy: `fakes` stays importable by the lightest unit test.
    """
    from app.services.operations import GENERATIVE_OPERATIONS

    if name == "decision":
        # LSBN-F-31 (OQ-4): the action counters and the day quota joined the
        # D-33 channel (model/provider/source/paused keep their shape).
        return {
            "model",
            "provider",
            "source",
            "paused",
            "actions",
            "daily_limit",
            "used_today",
        }
    fields = {
        "model",
        "provider",
        "source",
        "answer_budget",
        "reasoning_budget",
        "sent_budget",
        "answer_source",
        "reasoning_source",
        "budget_mode",
        "budget_mode_reason",
        "context_tokens",
        "context_source",
    }
    if name in GENERATIVE_OPERATIONS:
        fields |= {
            "max_rounds",
            "watchdog_sec",
            "rounds_last",
            "rounds_avg",
            "last_repair_reason",
            "last_repair_detail",
            "counters",
        }
    if name == "summarize":
        fields |= {"defects"}
    return fields
