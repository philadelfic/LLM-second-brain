"""SummaryService — the summary slot's summarization client (ARCH §3.2, §4.7; REQ §5.5).

    The system's second external call: generating a note's brief summary —
    1–2 capacious sentences in the note's language. The summary length limit is 150
    CHARACTERS (the 3.1.0 gate decision, 2026-09-19): the prompt asks for it ("no
    more than 150 characters in total"), but code enforces it hard — `cap_summary`
    is applied at the point where a model summary is saved
    (worker.process_summary_pending, the settings.max_summary_chars limit). The
    slot call itself does not trim the result:
    the transport returns content as is (the prompt — ARCH §4.7, the text lives in
    the prompt registry app/services/prompts.py — Phase 11, decision #7).

    Phase 11: the HTTP transport is factored out into `LLMClient`
    (app/services/llm_client.py) — one client per summary slot (provider `ollama` |
    `openai`, per-slot address/model/key from Settings, decision #1). The service
    no longer keeps httpx or builds payloads itself: system+user, non-stream,
    num_predict and think go through `LLMClient.chat`; the F1 queue (ollama_slot —
    ollama provider only), Bearer when a key is set, and response parsing
    (`message.content` / `choices[0].message.content`, reasoning fields discarded)
    live inside the client. keep_alive is not sent to anyone (decision #6: the
    server governs the model, OLLAMA_KEEP_ALIVE).

    Mode "B": the call is made **only by the background worker** (the
    pending_summary flow, and since Phase 8 Stage 2.2 — the duplicate-merge loop
    too), never from the synchronous write path — save/update are not blocked
    (REQUIREMENTS §5.5, NFR-5: a warm call with reasoning takes seconds).

    `merge(text_a, text_b)` (Phase 8, Stage 2.2 — the dedup variant B; the
    LSBN-F-23 contract): a duplicate pair is not thrown away but **merged** — both
    texts go in one call with the merge prompt, the answer is a **list of
    self-sufficient parts** (`parts-by-delimiter`: free text, the parts separated
    by the delimiter line), each part with text ≤ settings.max_note_chars (3.4.1:
    the note's soft limit lives in the config, LSBN-S-1/LSBN-T-26). Release
    3.10.0 (LSBN-E-2, P-18): both parts operations run on the SHARED repair
    loop — the `merge`/`split` validators check AND parse every round's answer
    (limits, coverage), a violation comes back as a claim in the same thread
    (≤ `<OP>_MAX_ROUNDS` rounds, the transition env value 2); no convergence —
    `MergeIncompleteError` with the loop's numbers, the pair is deferred by the
    worker (OQ-4: both notes stay alive). Only the worker calls it (the dedup
    merge) — the synchronous write path is not blocked.

    Release 3.9.0 (LSBN-S-11): the split got its own answer contract. The model
    answers with FREE TEXT, the parts are separated by a delimiter line (a code
    constant), and the code makes the structure - no JSON and no titles in the
    answer (the title of every part is a separate `title` call, the owner's
    decision Q1 of 15.11.2026). LSBN-S-21 (3.10.0): the mode of the slot layer
    is gone - the contract is read from the registry of the operations
    (`split_contract`) - ONE switch point, one place of the prompt assembly, one
    place of the parser; the historical JSON contract is gone with the mode that
    selected it.

    Key decisions:
    - The F1 queue (after the E2E): summarize and merge go through the ollama_gate
      slot inside the client — one request to the server at a moment; the judge on
      the same base_url shares this slot (an E2E finding: without the queue the
      verdict burned out on a timeout while idling behind a merge generation).
    - Thinking is not limited (REQUIREMENTS §5.5, the 2026-08-29 decision): with
      `SUMMARY_THINK=true` (the default) the `think` field is NOT sent in the
      request; with false — `"think": false`. Reasoning comes in a separate field
      (`message.thinking` at ollama; `reasoning_content` at openai) —
      **discarded**; only content reaches the DB. The num_predict budget is shared
      over thinking+content and split per operation:
      the digest — SUMMARY_NUM_PREDICT (35000), the duplicate merge — its own
      MERGE_NUM_PREDICT (35000: the merged text can be long). Time control — the
      client read timeout of the SUMMARY_TIMEOUT_SEC slot (default
      60 s; prod — 750 s: for merging 35k-char notes).
    - No retries — the only repeat is the worker's back-off
      (PENDING_RETRY_SEC → ×2 → 15 min); there is nothing here to manage a retry
      with (the client does not retry a chat either — NFR-3).
    - Contract checks are strict: empty content — a violation of the repair
      cycle (`empty`/`no_parts` — a claim, not a quarantine), `LLMClient.chat`
      guarantees the transport facts; the summary's character limit is held by
      two: the prompt (≤ 150 characters) and the validator of the repair loop —
      the save-point cap (`cap_summary`, the worker) stays as the fuse until
      P-15b; the parts operations are held by the validators (the limit, the
      scrap floor, the coverage) before the result is returned to the worker;
      the hard CHECK (MAX_NOTE_CHARS=35000) does not change meanwhile.
    - Failure — `SummaryError`, and only it: the client's error text (including
      the HTTP status and the {SLOT}_API_KEY hint on an auth failure, decision #4)
      is preserved; the worker decides the degradation itself (the fallback
      truncation is already in the outputs, the status stays pending). No failure
      breaks a user operation (NFR-3).
    - `last_attempt_ok` (NFR-4) — the source of `/health.summarizer_ok`: None —
      no attempts yet, True/False — the last one's outcome. The slot startup check
      (main.py, decision #5) initializes it before the first real call.
    - Prompts — from the registry (decision #7): system ones (`summary_system`,
      `summary_merge_system`) — editable; the user template (`merge_user`) — a
      baked-in constant; `registry` is injected by the build (build_services),
      without DI — the registry's built-in texts.
    - Unit tests — transport without the network: `transport` accepts
      httpx.MockTransport or a handler; for the worker's tests — fake
      summarizers (tests/fakes.py).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.config import TITLE_MAX_WORDS, Settings
from app.services.llm_client import ChatMeta, ChatResult, LLMClient, LLMError, SlotSpec
from app.services.operations import OPERATION_REGISTRY
from app.services.parts_contract import MergePart
from app.services.prompts import PromptRegistry
from app.services.repair import (
    NO_PROGRESS,
    ROUNDS_EXHAUSTED,
    STATUS_OK,
    RepairError,
    RepairOutcome,
    outcome_for,
    repair,
)
from app.services.slot_outcome import SlotOutcome, classify_llm_error
from app.services.validators import (
    ValidationContext,
    Violation,
    validate_merge,
    validate_split,
    validate_summarize,
    validate_title,
)

# --- the answer contract of the operations (release 3.9.0) -------------------
#
#: The contract of the operations of the parts: free text, the parts separated by
#: a delimiter line (the contract of the operation in the registry - the design
#: B7; `OPERATION_REGISTRY["merge"].contract` / `["split"].contract`). ONE
#: contract for the two operations of the parts (LSBN-S-11, LSBN-S-12).
#: LSBN-S-21 (3.10.0): the mode of the slot layer is gone - the registry is the
#: only source of the contract, and the closed set of the contracts (canon
#: §4.2.8) has no JSON shape: the historical `json-parts` contract is gone
#: with the mode that selected it.
CONTRACT_DELIMITER = "parts-by-delimiter"

#: The name of the split step (LSBN-S-11) — the same value; the merge of the
#: step LSBN-S-12 uses it too (the contracts are shared).
SPLIT_CONTRACT_DELIMITER = CONTRACT_DELIMITER

#: The delimiter line between the parts of the answer and the minimum length
#: of a part live in `prompts.py` (the module of the prompt that names them
#: and of their editable key) - imported here:
#:   * the delimiter - a CODE constant: the prompt names it verbatim, the
#:     parser splits the answer by it; a line equal to it (the edge spaces
#:     trimmed) is the separator, the same text inside a line is not;
#:   * the minimum length of a part (LSBN-D-17) - a part shorter than it is
#:     a SCRAP, not a note: it is not written, the split goes to the follow-up
#:     call; if the follow-up does not help - `MergeIncompleteError`, the note
#:     is deferred (the work is not lost). The "one fact per part" era
#:     produced exactly that: the median length of a part on the live data
#:     was 102 characters - scraps instead of notes.


def operation_contract(settings: Settings, operation: str) -> str:
    """The answer contract of an operation - the ONE switch point.

            The contract of the operation from the registry
            (`OPERATION_REGISTRY[operation]` - "parts-by-delimiter", the design
            B7). ONE function for the two operations of the parts (the merge
            and the split): the contract is a fact of the operation, not of the
            call site.

            LSBN-S-21 (3.10.0): the mode of the slot layer is gone — there is
            no second contract any more (the historical JSON contract was
            selected by the removed mode). The registry is the only source.
    """
    spec = OPERATION_REGISTRY.get(operation)
    if spec is None:
        return CONTRACT_DELIMITER
    return spec.contract


def split_contract(settings: Settings) -> str:
    """The answer contract of the `split` operation (the name of the step S-11).

            A thin alias of `operation_contract` — the switch point is ONE
            function; the alias keeps the old name of the split step working.
    """
    return operation_contract(settings, "split")


@dataclass(frozen=True)
class MergeResult:
    """The merge result as a list of parts + call metadata (for the journal).

            `parts` — the model answer's parts; `meta` — the call of the LAST round
            (`/health.last_meta` carries that one); `metas` — all completed calls by
            rounds (the jobs journal writes a `slot_call` per call); `rounds` — how
            many rounds there actually were (1 — no follow-up was needed).
    """

    parts: list[MergePart]
    meta: ChatMeta
    metas: list[ChatMeta] = field(default_factory=list)
    rounds: int = 1


class SummaryError(RuntimeError):
    """Summarization failed: the server is unavailable or the response is invalid.

            `outcome` — the single call-outcome type of a slot (#39, arch §6.4): the
            service sets it on a client failure (`classify_llm_error`), and on "the
            marker/structure not found" — explicitly `OFF_CONTRACT` (the default). The
            worker reads the outcome via `slot_outcome.outcome_of` and writes it to
            the journal.
    """

    def __init__(
        self,
        message: str,
        *,
        outcome: SlotOutcome = SlotOutcome.OFF_CONTRACT,
        meta: ChatMeta | None = None,
        rounds: int = 0,
        stop_reason: str | None = None,
        violation: Violation | None = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        # Metadata of a completed call (#49/#50): a failure after the model's response
        # carries them to the worker — the truncation reason is visible in the journal (§7.2).
        self.meta = meta
        # The repair loop's numbers (release 3.10.0, F-40; design §4.3): how many
        # rounds ran, why the loop stopped (QUARANTINE_STOPS for a cycle quarantine,
        # None for a transport failure) and the last violation with its numbers.
        # The worker routes the carrier by `stop_reason` and writes the numbers
        # into the carrier payload / the warnings.
        self.rounds = rounds
        self.stop_reason = stop_reason
        self.violation = violation


class MergeIncompleteError(SummaryError):
    """The merge/split never produced a valid answer on the repair loop
    (LSBN-F-23 p. 6; release 3.10.0: rounds exhausted / no progress —
    FR-40.12 keeps the exception on the shared cycle).

            It differs from the transient `SummaryError` (that one retries on
            back-off): the sources did not change — a retry would give the same
            rounds, so the pair is DEFERRED (OQ-4): the worker releases the
            merge work, keeps both notes alive, writes an event to the jobs
            journal and a record into `warnings` with the numbers. "Silent
            truncation" is forbidden — not saving beats losing text.

            The loop's numbers: `rounds`, `stop_reason`
            (`rounds_exhausted`/`no_progress`) and the last `violation` with
            its numbers (design §4.3/FR-40.12).
    """

    def __init__(
        self,
        message: str,
        *,
        metas: list[ChatMeta] | None = None,
        rounds: int = 0,
        stop_reason: str | None = None,
        violation: Violation | None = None,
    ) -> None:
        last = metas[-1] if metas else None
        super().__init__(
            message,
            outcome=SlotOutcome.OFF_CONTRACT,
            meta=last,
            rounds=rounds,
            stop_reason=stop_reason,
            violation=violation,
        )
        self.metas = list(metas or [])
        self.rounds = rounds


# The truncated summary's ellipsis: one character — the limit's budget is spent on text
# (U+2026; "..." would eat three characters of the same 150).
_ELLIPSIS = "…"


def cap_summary(text: str, limit: int) -> str:
    """Hard-limit the summary by a CHARACTER limit at a word boundary.

            A safety net against an undisciplined model (the 3.1.0 gate decision,
            2026-09-19): the length is held by both the prompt (≤ 150 characters) and
            code — this function is applied wherever a model summary is saved (the
            single write point — `worker.process_summary_pending`), so the limit does
            not depend on a concrete model's discipline. Truncation by STRING
            characters (not bytes): Cyrillic is measured honestly, as in the fallback
            output (app/services/emit.py).

            The word boundary: when the budget breaks inside a word — the stub is
            dropped entirely (the ellipsis is placed instead of it, not on top), so the
            result is always ≤ `limit`. A word longer than the budget itself (no
            delimiters) is cut by characters — no word boundary exists there. A text
            shorter than the limit is returned as is, without an ellipsis.
    """
    if limit < 1:
        raise ValueError("cap_summary: limit должен быть ≥ 1")
    text = text.strip()
    if len(text) <= limit:
        return text
    # One budget character is reserved for the ellipsis.
    head = text[: limit - 1]
    if not text[limit - 1].isspace():
        # Broken inside a word — roll back to its start (the stub is not kept).
        head = re.sub(r"\S+$", "", head)
    head = head.rstrip()
    if not head:
        # A word longer than the budget: no word boundary — cut by characters.
        return text[:limit]
    return f"{head}{_ELLIPSIS}"


# The title-generation prompt (Phase 11, decision #9): baked in — needed only for
# migration notes (title IS NULL), never created by a file. A thinking call
# of the summary slot (like summarization); the trimming to TITLE_MAX_WORDS is the worker's job.
TITLE_PROMPT = (
    "Сформулируй короткое название заметки: 1–5 слов, по сути текста, "
    "без кавычек и точки в конце."
)


@dataclass(frozen=True)
class SummaryResult:
    """The summarization result together with the call metadata (#49, §6.3).

            `text` — the answer's content (what the service returned before); `meta` —
            the budget, the counters, the done reason and the call duration (for the
            worker's `slot_call` journal entry).
    """

    text: str
    meta: ChatMeta


class Summarizer(Protocol):
    """The summarizer contract: it knows nothing about the implementation nature.

            Implementations: SummaryService (the live summary slot) and test fakes
            (tests/fakes.py) — the worker depends on the protocol, not the client
            class.
    """

    def summarize(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        """Generate the brief summary of one text."""
        ...

    def title(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        """A note title of ≤5 words (Phase 11, decision #9: the title generation
                    of migration notes; a thinking call of the summary slot; the trimming
                    to TITLE_MAX_WORDS is the worker's job).
        """
        ...

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ) -> MergeResult:
        """Merge a pair of duplicate texts into a list of self-sufficient parts
                    (dedup, Stage 2.2; LSBN-F-23).

                    `title` — the title of the earlier note (release 3.9.0,
                    LSBN-S-12): in the `parts-by-delimiter` contract the first
                    part keeps it, the other parts are named later (the `title`
                    queue).
        """
        ...

    def split(
        self, text: str, *, note_id: int | None = None, older_id: int | None = None
    ) -> MergeResult:
        """Split a long note into self-sufficient parts ≤ the limit
                    (self-migration, LSBN-F-22 M2; the `split` operation — SPLIT_* env).
        """
        ...

    def probe(self) -> str:
        """A cheap probe knock on the slot (#39, arch §6.4): `check()` without
                    generation; the outcome — a CheckResult from llm_client
                    (`ok`/`auth_failed`/`unreachable`/`model_missing`).
        """
        ...

    def close(self) -> None:
        """Close resources (interface-compatible with EmbeddingService)."""
        ...


class SummaryService:
    """Generate `summary` via the summary slot's chat (non-stream)."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport
        | Callable[[httpx.Request], httpx.Response]
        | None = None,
        *,
        llm: LLMClient | Mapping[str, LLMClient] | None = None,
        registry: PromptRegistry | None = None,
    ) -> None:
        self._settings = settings
        # 3.4.1 (LSBN-T-26): the number in the merge/split prompts — from the build settings.
        self._prompts = (
            registry
            if registry is not None
            else PromptRegistry(max_note_chars=settings.max_note_chars)
        )
        # Clients PER OPERATION (LSBN-F-34): the flat env SUMMARIZE_/TITLE_/
        # MERGE_/SPLIT_* overrides the model/provider/address/key/timeout/
         # budget of one process on top of the summary slot; without overrides
        # the specs are identical (the build shares one client). DI: one client (the other
        # interfaces) — for all operations; the mapping — for point substitutions
        # by tests. "split" — migration splitting (LSBN-F-22 M2).
        if llm is None:
            self._llms: dict[str, LLMClient] = {
                operation: LLMClient(
                    SlotSpec.for_operation(operation, settings)[0],
                    transport=transport,
                )
                for operation in ("summarize", "title", "merge", "split")
            }
        elif isinstance(llm, Mapping):
            self._llms = dict(llm)
        else:
            self._llms = {
                "summarize": llm,
                "title": llm,
                "merge": llm,
                "split": llm,
            }
        # The main client (summarize) — the former field of DI builds and tests.
        self._llm = self._llms["summarize"]
        # None — no attempts yet (health does not lie before the first data).
        self.last_attempt_ok: bool | None = None
        # Metadata of the last call (#49/#50): diagnostics in /health.slots
        # without reading the journal (None — no call yet).
        self.last_meta: ChatMeta | None = None

    def summarize(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        """Generate the brief summary of one text on the shared repair loop.

                Release 3.10.0 (LSBN-E-2, P-15): the answer is validated by the
                `summarize` validator (spec 6.2) and repaired in the same thread —
                a violation (length, language) comes back as a claim and the loop
                calls the model again (≤ `<OP>_MAX_ROUNDS` rounds). The VALID
                answer is returned verbatim — the hard summary limit stays at the
                save point (the worker, cap_summary — P-15b will make it a
                counted defect). A cycle quarantine (rounds exhausted, no
                progress, runaway/timeout) raises `SummaryError` with the loop's
                numbers (`rounds`, `stop_reason`, `violation`) — the worker
                freezes the note-carrier row (`_quarantine_note`, attention).
        """
        if not text or not text.strip():
            raise ValueError("summarize: пустой текст заметки")
        ctx = ValidationContext(
            operation="summarize",
            contract=operation_contract(self._settings, "summarize"),
            sources=(text,),
            max_summary_chars=self._settings.max_summary_chars,
            max_note_chars=self._settings.max_note_chars,
        )
        try:
            outcome = self._repair_job(
                "summarize",
                system_prompt=self._prompts.summary_system,
                user_text=text,
                validator=validate_summarize,
                ctx=ctx,
                sources=(text,),
                ids=self._job_ids(note_id=note_id),
            )
        except SummaryError:
            self.last_attempt_ok = False  # the degradation becomes visible in /health
            raise
        if outcome.status != STATUS_OK:
            # The repair quarantine (FR-40.7): nothing saved, nothing trimmed —
            # the worker applies the carrier and keeps the note out of the loop.
            self.last_attempt_ok = False
            raise self._quarantine_error("summarize", outcome)
        self.last_attempt_ok = True
        return SummaryResult(text=outcome.answer, meta=outcome.meta)

    def title(self, text: str, *, note_id: int | None = None) -> SummaryResult:
        """A note title of ≤5 words on the shared repair loop (P-16).

                Phase 11, decision #9: the title generation of migration notes; a
                thinking call of the summary slot. Release 3.10.0 (LSBN-E-2): the
                answer is validated by the `title` validator (≤ title_max_words
                words, no markdown, no quotes — spec 6.2) and repaired in the
                same thread; the MECHANICAL trimming is gone (`_truncate_title`
                deleted) — the title is written only when it is VALID. A cycle
                quarantine raises `SummaryError` with the loop's numbers — the
                worker freezes the note-carrier row (attention); the nested
                title of a split part follows the same path (design §4.5: its
                quarantine is the failure of the whole split).
        """
        if not text or not text.strip():
            raise ValueError("title: пустой текст заметки")
        ctx = ValidationContext(
            operation="title",
            contract=operation_contract(self._settings, "title"),
            sources=(text,),
            max_note_chars=self._settings.max_note_chars,
            title_max_words=TITLE_MAX_WORDS,
        )
        try:
            outcome = self._repair_job(
                "title",
                system_prompt=TITLE_PROMPT,
                user_text=text,
                validator=validate_title,
                ctx=ctx,
                ids=self._job_ids(note_id=note_id),
            )
        except SummaryError:
            self.last_attempt_ok = False  # the degradation becomes visible in /health
            raise
        if outcome.status != STATUS_OK:
            self.last_attempt_ok = False
            raise self._quarantine_error("title", outcome)
        self.last_attempt_ok = True
        return SummaryResult(text=outcome.answer, meta=outcome.meta)

    def merge(
        self,
        text_a: str,
        text_b: str,
        *,
        title: str | None = None,
        note_id: int | None = None,
        older_id: int | None = None,
    ) -> MergeResult:
        """Merge a pair of duplicate texts into a list of self-sufficient parts
                    on the SHARED repair loop (dedup, Stage 2.2; LSBN-F-23;
                    release 3.10.0, P-18 — FR-40.12: the private cycle is gone).

                    The answer contract (`parts-by-delimiter`) decides the shape;
                    the `merge` validator checks AND parses every round's answer
                    (the parts limit, the coverage of the joined sources); a
                    violation comes back as a claim in the same thread
                    (≤ `<OP>_MAX_ROUNDS` rounds — the operation env, the
                    transition value 2). No valid answer on cycle stops
                    (`rounds_exhausted`/`no_progress`) — `MergeIncompleteError`
                    with the loop's numbers; the worker defers the pair (OQ-4).
                    Watchdog stops (runaway/timeout) — `SummaryError`, a retry
                    on back-off, as before.

                    `title` — the title of the EARLIER note (the caller passes
                    it): the first part keeps it (the owner's decision Q1 of
                    15.11.2026: a merge does not create a new entity, so no
                    model call is made for the titles).
        """
        if not text_a or not text_a.strip() or not text_b or not text_b.strip():
            raise ValueError("merge: пустая заметка недопустима")
        contract = self._merge_contract()
        system = self._merge_system_prompt(contract)
        base_user = self._prompts.merge_user.format(text_a=text_a, text_b=text_b)
        base_user += self._size_hint(len(text_a) + len(text_b))
        ctx = ValidationContext(
            operation="merge",
            contract=contract,
            sources=(text_a, text_b),
            max_note_chars=self._settings.max_note_chars,
        )
        try:
            outcome = self._repair_job(
                "merge",
                system_prompt=system,
                user_text=base_user,
                validator=validate_merge,
                ctx=ctx,
                sources=(text_a, text_b),
                ids=self._job_ids(note_id=note_id, older_id=older_id),
            )
        except SummaryError:
            self.last_attempt_ok = False  # the degradation becomes visible in /health
            raise
        if outcome.status != STATUS_OK:
            self.last_attempt_ok = False
            raise self._incomplete_error("merge", outcome)
        # The titles of the parts - the code's business (the owner's
        # decision Q1 of 15.11.2026): the first part keeps the title of
        # the earlier note, the other parts wait for the `title` queue.
        parsed = [MergePart(title="", text=text) for text in outcome.value or []]
        parts = self._merge_titles(parsed, title)
        self.last_attempt_ok = True
        return MergeResult(
            parts=parts,
            meta=outcome.meta,
            metas=list(outcome.metas),
            rounds=outcome.rounds,
        )

    def split(
        self, text: str, *, note_id: int | None = None, older_id: int | None = None
    ) -> MergeResult:
        """Split a long note into self-sufficient parts ≤ the limit on the
                    SHARED repair loop (self-migration, LSBN-F-22 M2;
                    release 3.10.0, P-18 — FR-40.12: the private cycle is gone).

                    The `split` validator checks AND parses every round's answer
                    (the parts count, the scrap floor, the hard-facts coverage);
                    a violation comes back as a claim in the same thread
                    (≤ `<OP>_MAX_ROUNDS` rounds — the operation env, the
                    transition value 2). No valid answer on cycle stops —
                    `MergeIncompleteError` with the loop's numbers; the
                    migration handler sets attention immediately (OQ-5).
                    Watchdog stops — `SummaryError`, a retry-later, as before.

                    The titles of the parts - the nested `title` operation, one
                    call per part (design §4.5: the same repair loop; the
                    quarantine of a nested title is the failure of the whole
                    split).
        """
        if not text or not text.strip():
            raise ValueError("split: пустая заметка недопустима")
        contract = self._split_contract()
        system = self._split_system_prompt(contract)
        base_user = self._prompts.split_user.format(text=text)
        base_user += self._parts_hint(len(text))
        ctx = ValidationContext(
            operation="split",
            contract=contract,
            sources=(text,),
            max_note_chars=self._settings.max_note_chars,
        )
        try:
            outcome = self._repair_job(
                "split",
                system_prompt=system,
                user_text=base_user,
                validator=validate_split,
                ctx=ctx,
                sources=(text,),
                ids=self._job_ids(note_id=note_id, older_id=older_id),
            )
        except SummaryError:
            self.last_attempt_ok = False  # the degradation becomes visible in /health
            raise
        if outcome.status != STATUS_OK:
            self.last_attempt_ok = False
            raise self._incomplete_error("split", outcome)
        parsed = [MergePart(title="", text=text) for text in outcome.value or []]
        # The titles of the parts - the `title` operation, one call per
        # part (the owner's decision Q1 of 15.11.2026).
        parts = self._title_parts(parsed, note_id=note_id)
        self.last_attempt_ok = True
        return MergeResult(
            parts=parts,
            meta=outcome.meta,
            metas=list(outcome.metas),
            rounds=outcome.rounds,
        )

    # --- internal -------------------------------------------------------------

    @staticmethod
    def _job_ids(
        note_id: int | None = None, older_id: int | None = None
    ) -> dict[str, int] | None:
        """The address of the job for the round journal (M-4 of the review G1).

            `repair_job` carries `note_id`/`older_id`, so a quarantine can be
            tied to the note not only by the time of the failure event. Only
            the keys the caller gave are written; without an address - None
            (the record keeps no ids, as before).
        """
        ids: dict[str, int] = {}
        if note_id is not None:
            ids["note_id"] = note_id
        if older_id is not None:
            ids["older_id"] = older_id
        return ids or None

    def _repair_job(
        self,
        operation: str,
        *,
        system_prompt: str,
        user_text: str,
        validator: Callable[[str, ValidationContext], object],
        ctx: ValidationContext,
        sources: Sequence[str] = (),
        ids: Mapping[str, Any] | None = None,
    ) -> RepairOutcome:
        """One operation job on the SHARED repair loop (release 3.10.0, F-40).

            The loop is operation-agnostic (FR-40.3): here live only the call
            (this operation's client; the follow-up rounds go as the
            `followups` thread — system, user, assistant, claim), the
            validator and the context. The rounds budget is the operation
            spec's `max_rounds` (`<OP>_MAX_ROUNDS`, the env chain resolved by
            `SlotSpec.for_operation`). The journal (`repair_job`/`repair_round`
            /`repair_result`, the `app.rounds` channel) is the loop's own;
            the model/provider/budget facts come from the spec. The carrier of
            a quarantine is chosen by the CALLING side (design 6.5) — here it
            is only named for the `repair_result` record.
        """
        spec = self._llms[operation].spec

        def call(pairs: tuple[tuple[str, str], ...]) -> ChatResult:
            return self._chat(
                system_prompt, user_text, operation=operation, followups=pairs
            )

        try:
            return repair(
                call,
                system_prompt,
                user_text,
                validator,
                ctx,
                operation=operation,
                job=operation,
                max_rounds=spec.max_rounds,
                carrier=self._carrier_of(operation),
                ids=ids,
                sources=tuple(sources),
                slot=spec.name,
                model=spec.model,
                provider=spec.provider,
                model_type=spec.model_type,
                budget_mode=spec.budget_mode,
                budget_mode_reason=spec.budget_mode_reason,
            )
        except LLMError as exc:
            # A client refusal the cycle cannot act on (auth, unreachable,
            # HTTP 5xx) escapes the loop (`repair` re-raises it): the domain
            # error for the callers' `except SummaryError` blocks. The client
            # text is preserved (decision #4: the HTTP status, the slot
            # address, the {SLOT}_API_KEY hint); the call outcome —
            # `classify_llm_error` (#39, arch §6.4).
            raise SummaryError(
                str(exc), outcome=classify_llm_error(exc), meta=exc.meta
            ) from exc
        except RepairError as exc:
            # The validator crash (NFR-11) is a wiring bug, not a model's
            # answer: the loop has already written the type, the message and
            # the traceback to the journal; here it becomes the domain error
            # with the round's numbers, so the existing `except SummaryError`
            # blocks work (the design §4.3 promise). `stop_reason=off_contract`
            # — the acting non-transient route (attention / deferral at the
            # ceiling), not a repeat of the same answer.
            job_outcome = exc.outcome
            raise SummaryError(
                f"{operation}: {exc}",
                outcome=SlotOutcome.OFF_CONTRACT,
                meta=job_outcome.meta if job_outcome is not None else None,
                rounds=job_outcome.rounds if job_outcome is not None else 0,
                stop_reason=exc.stop_reason,
            ) from exc

    @staticmethod
    def _carrier_of(operation: str) -> str:
        """The quarantine carrier of an operation for the `repair_result` record.

            `attention` — the note-carrier row of summarize/title (D-4) and the
            split's immediate attention of the migration handler (OQ-5);
            `deferred` — the merge pair's acting deferral (OQ-4: the job is
            closed, both notes kept, a warnings record — no attention row).
        """
        return "deferred" if operation == "merge" else "attention"

    @staticmethod
    def _quarantine_error(operation: str, outcome: RepairOutcome) -> SummaryError:
        """The domain error of a repair quarantine (design §4.3).

            The exception carries the loop's numbers — `rounds`, `stop_reason`
            (a QUARANTINE_STOPS value) and the last `violation` — so the worker
            routes the carrier by `stop_reason` and writes the numbers into
            the payload without re-parsing anything. The slot outcome for the
            journal/breaker — `outcome_for(stop_reason)`.
        """
        violation = outcome.violations[0] if outcome.violations else None
        return SummaryError(
            f"{operation}: the repair stopped after {outcome.rounds} round(s) "
            f"({outcome.stop_reason}) — nothing saved",
            outcome=outcome_for(outcome.stop_reason),
            meta=outcome.meta,
            rounds=outcome.rounds,
            stop_reason=outcome.stop_reason,
            violation=violation,
        )

    def _incomplete_error(self, operation: str, outcome: RepairOutcome) -> SummaryError:
        """The domain error of a PARTS job that never became valid (P-18).

            A cycle stop (`rounds_exhausted`/`no_progress`) —
            `MergeIncompleteError` with the loop's numbers: the sources did not
            change, a retry would repeat the same rounds — the caller DEFERS
            (merge, OQ-4) or sets attention immediately (split in the
            migration handler, OQ-5). A watchdog stop (runaway/timeout/
            budget_eaten_by_reasoning) or a validator crash (`off_contract`) —
            the acting `SummaryError` path (a retry on back-off / retry-later),
            as before.
        """
        if outcome.stop_reason in (NO_PROGRESS, ROUNDS_EXHAUSTED):
            violation = outcome.violations[0] if outcome.violations else None
            # The LAST round's meta carries the loop's numbers (rounds,
            # repair_reasons, stop_reason — design 4.3); the earlier rounds
            # stay as the loop recorded them.
            metas = list(outcome.metas)
            if outcome.meta is not None and metas:
                metas[-1] = outcome.meta
            return MergeIncompleteError(
                f"{operation} incomplete after {outcome.rounds} round(s) "
                f"({outcome.stop_reason}) — nothing saved",
                metas=metas,
                rounds=outcome.rounds,
                stop_reason=outcome.stop_reason,
                violation=violation,
            )
        return self._quarantine_error(operation, outcome)

    def _size_hint(self, chars: int) -> str:
        """The part-count hint for merge/split (LSBN-D-13).

            The model is bad at arithmetic under a limit: without the number it
            returns one oversized part or silently shortens the text. The hint gives
            the exact size of the source and the MINIMUM number of parts, so "two
            notes instead of one" is asked for in numbers, not in prose.
        """
        limit = max(1, int(self._settings.max_note_chars))
        parts = max(1, -(-chars // limit))
        return (
            f"\n\nSIZE: the source is {chars} characters; the note limit is {limit}. "
            f"Return at least {parts} part(s), each within {limit} characters. "
            "Dropping, shortening or summarizing the content is a failure: every fact, "
            "name, number and date must be present in the parts."
        )

    def _parts_hint(self, chars: int) -> str:
        """The dense-packing hint for splitting (2026-11-12).

            Replaces the "ONE PART PER FACT" hint of 2026-11-11: it fragmented
            one live note into 75 scraps of a few lines each — the parts stopped
            being self-sufficient notes. The hint gives the exact size of the
            source and the MINIMUM number of parts (the model is bad at
            arithmetic under a limit) and asks for DENSE parts: a part well
            under the limit means wasted notes, related facts belong in one
            part unless a fact stands completely on its own.
        """
        limit = max(1, int(self._settings.max_note_chars))
        minimum = max(1, -(-chars // limit))
        return (
            f"\n\nSIZE: the source is {chars} characters; the note limit is {limit}. "
            f"Return at least {minimum} part(s), each within {limit} characters. "
            "Pack the facts DENSELY: a part well under the limit means wasted "
            "notes — merge related facts into one part unless a fact stands "
            "completely on its own. Keep every number, date, version, path and "
            "command verbatim; only the connecting prose may be tightened. "
            "Dropping, shortening or summarizing the content is a failure."
        )

    def _split_contract(self) -> str:
        """The answer contract of the split operation (the switch of the step).

            Release 3.9.0 (LSBN-S-11): the contract comes from the registry of
            the operations (`split_contract`) — the `parts-by-delimiter`
            contract. Everything else (the prompt, the parser, the follow-up
            instruction) follows this value.
        """
        return split_contract(self._settings)

    def _split_system_prompt(self, contract: str) -> str:
        """The split system prompt of the contract - the ONE assembly point.

            The `parts-by-delimiter` contract: the editable prompt of the
            contract (`summary_split_system_delimiter` — the operator's file
            wins over the built-in text), free text, the parts separated by
            the delimiter line, no JSON and no titles in the answer (the
            titles are a separate `title` call), the facts packed DENSELY (the
            "one fact per part" wording of the old contract is the root of
            LSBN-D-17 - the micro-parts).
        """
        return self._prompts.summary_split_system_delimiter

    def _merge_contract(self) -> str:
        """The answer contract of the merge operation (the switch of the step).

            Release 3.9.0 (LSBN-S-12): the contract comes from the registry of
            the operations (`operation_contract`) — the `parts-by-delimiter`
            contract. Everything else (the prompt, the parser, the follow-up
            instruction) follows this value.
        """
        return operation_contract(self._settings, "merge")

    def _merge_system_prompt(self, contract: str) -> str:
        """The merge system prompt of the contract - the ONE assembly point.

            The `parts-by-delimiter` contract: the editable prompt of the
            contract (`summary_merge_system_delimiter` — the operator's file
            wins over the built-in text), free text, the parts separated by the
            delimiter line, no JSON and no titles in the answer (the code names
            the parts: the first one keeps the title of the earlier note, the
            others wait for the `title` queue).
        """
        return self._prompts.summary_merge_system_delimiter

    @staticmethod
    def _merge_titles(parts: list[MergePart], title: str | None) -> list[MergePart]:
        """The titles of the merged parts - the code's business (no model call).

            Release 3.9.0 (LSBN-S-12; the owner's decision Q1 of 15.11.2026):
            in the `operation` mode the answer of the merge carries no titles.
            The FIRST part keeps the title of the EARLIER note (the caller
            passes it: a merge does not create a new entity, so the title
            stays). The OTHER parts get no title here: they are written with a
            NULL title and go to the `title` queue (the notes with
            `title IS NULL`) — the title job names them later.

            An empty title of the earlier note (a titleless note) — the first
            part is titleless too: it waits for the `title` queue as well.
        """
        words = (title or "").split()
        kept = " ".join(words[:TITLE_MAX_WORDS])
        titled: list[MergePart] = []
        for number, part in enumerate(parts):
            titled.append(MergePart(title=kept if number == 0 else "", text=part.text))
        return titled

    def _title_parts(
        self, parts: list[MergePart], *, note_id: int | None = None
    ) -> list[MergePart]:
        """The titles of the parts - the `title` operation, one call per part.

            Release 3.9.0 (LSBN-S-11; the owner's decision Q1 of 15.11.2026):
            in the `operation` mode the answer of the split carries no titles
            - the code asks the model for the title of every part (the same
            path as the title job).

            A FAILURE of the title call is a failure of the SPLIT (the unit of
            work is the split): it is recorded at the breaker of the `split`
            operation, and the breaker of the `title` operation is NOT touched
            (one failure - one count). An EMPTY title is NO LONGER kept:
            since 3.10.0 (P-16) `title` returns only a VALID title - an empty
            or invalid answer comes back as a claim and the loop repeats; on a
            cycle stop the quarantine fails the whole split (nothing is
            saved). The part never keeps an empty title here.
        """
        titled: list[MergePart] = []
        for part in parts:
            generated = self.title(part.text, note_id=note_id)
            words = generated.text.split()
            title = " ".join(words[:TITLE_MAX_WORDS]) if words else ""
            titled.append(MergePart(title=title, text=part.text))
        return titled

    def close(self) -> None:
        """Close resources (interface-compatible with EmbeddingService)."""
        closed: list[int] = []
        for client in self._llms.values():
            if id(client) not in closed:
                client.close()
                closed.append(id(client))

    def probe(self) -> str:
        """A cheap probe knock on the slot (#39, arch §6.4): `check()` without
                    generation; the outcome — a CheckResult from llm_client
                    (`ok`/`auth_failed`/`unreachable`/`model_missing`).
        """
        return self._llm.check()

    def _chat(
        self,
        system_prompt: str,
        user_text: str,
        *,
        operation: str,
        followups: Sequence[tuple[str, str]] = (),
    ) -> ChatResult:
        """One chat call BY THE OPERATION CLIENT (no retries — the worker decides on repeats).

                    system_prompt/user_text — the summarize/merge differences; the client
                    is chosen by the operations registry (LSBN-F-34): its spec already
                    carries the effective chain operation env → slot env → default,
                    including the output ceiling
                    (`SUMMARIZE_/TITLE_/MERGE_NUM_PREDICT`; None — the auto-budget "as much
                    as fits", #49). think — the spec flag; keep_alive is not sent
                    (decision #6). `followups` (release 3.10.0, FR-40.1/40.2) — the
                    (answer, claim) pairs of the previous repair rounds: they go as
                    the assistant/user continuation of the SAME thread (round N+1
                    carries exactly four messages). Content is returned as is: the
                    character limits are held by the save points (cap_summary — the
                    worker; the merge/split parts limit — the validators).
        """
        try:
            result = self._llms[operation].chat_result(
                system_prompt,
                user_text,
                operation=operation,
                followups=followups,
            )
        except LLMError as exc:
            # Call metadata for diagnostics; the refusal itself stays an
            # LLMError — the REPAIR CYCLE classifies the transport facts
            # (empty → a claim round, timeout / eaten budget / the client's
            # stop_reason → a one-round quarantine, FR-40.13/40.14). The
            # translation into the domain SummaryError happens OUTSIDE
            # `repair()` (`_repair_job`) — the pre-cycle conversion here made
            # the cycle's branches dead (the review I-1).
            self.last_meta = exc.meta
            raise
        self.last_meta = result.meta
        # The thinking/reasoning_content field goes only into the call metadata:
        # we read only content. The character safety net is no longer needed here:
        # merge holds the parts limit itself (the completeness/limit checks — pp. 1/4
        # of F-23); the summary limit is held by the caller (the worker) — cap_summary at
        # the save point (the 3.1.0 gate decision, 2026-09-19).
        return result