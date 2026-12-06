"""The shared repair cycle (release 3.10.0, P-14/P-14b, LSBN-F-40).

The cycle is POLICY: rounds, the progress rule, the claims, the journal and
the counters (design D-2, option (b)). The model call comes in as the
parameter `call`, the client stays the mechanism (budgets, deadlines, the
completion classification). The services move onto this cycle in wave 3
(P-15/P-18); until then the loop is exercised by its own tests.

The loop (design 4.3):

1. round N calls `call(pairs)` - for the first round `pairs` is empty, for
   round N+1 it carries exactly one pair `(answer, claim)` of round N;
2. the answer goes to the validator (one call: check AND parse, D-1);
3. valid - the cycle is done (`ok` in the first round, `repair_ok` later);
4. invalid - the claim of the FIRST violation is the next round;
5. the cycle stops on `no_progress`, `rounds_exhausted`, `runaway`,
   `timeout`, `budget_eaten_by_reasoning` (`QUARANTINE_STOPS` - the one
   dictionary the worker uses too).

The `repair_job`/`repair_round` records are written through
`round_journal.RoundJournal`; the terminal `repair_result` is written in the
`finally` block, so one `repair_job` always has one `repair_result` - even
when the cycle leaves by an exception (D-9).

The `repair_result` names the carrier of the calling side (`attention` or
`deferred`) - but ONLY when the carrier was really applied: a transport
failure (auth/unreachable/HTTP 5xx - the exception leaves the cycle, the job
is repeated with a back-off) and a validator crash (`off_contract`) leave the
field empty. The journal must not report a carrier that was not applied
(release 3.10.0, the carrier honesty fix).

A validator that raises is an off-contract wiring bug (NFR-11): the rounds do
NOT continue, the round trace goes to the journal and the caller gets
`RepairError` with `stop_reason = off_contract`.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from app.services import repair_stats
from app.services.llm_client import ChatMeta, ChatResult, LLMError
from app.services.round_journal import RoundJournal
from app.services.slot_outcome import SlotOutcome
from app.services.validators import (
    ValidationContext,
    Verdict,
    Violation,
    format_claim,
)

#: The statuses of the outcome (the `ok`/`quarantine` of `RepairOutcome`).
STATUS_OK = "ok"
STATUS_QUARANTINE = "quarantine"

#: The stop reasons (spec 6.7/6.8).
NO_PROGRESS = "no_progress"
ROUNDS_EXHAUSTED = "rounds_exhausted"
RUNAWAY = "runaway"
TIMEOUT = "timeout"
BUDGET_EATEN_BY_REASONING = "budget_eaten_by_reasoning"
#: The validator itself failed (NFR-11) - not a stop of the model, but the
#: job still ends and the reason must be nameable.
OFF_CONTRACT = "off_contract"

#: The one dictionary of the stop reasons that end a job without a result.
QUARANTINE_STOPS = frozenset(
    {
        NO_PROGRESS,
        ROUNDS_EXHAUSTED,
        RUNAWAY,
        TIMEOUT,
        BUDGET_EATEN_BY_REASONING,
    }
)

#: The pilot refinement of the 25.11 review: `empty` and `no_parts` are ONE
#: class "an empty/unparsed answer" for the progress rule of the cycle
#: (oq-resolutions-e2). The kinds themselves are NOT renamed - the validators
#: are already matched against the base.
EMPTY_KINDS = frozenset({"empty", "no_parts"})

#: The field names of the journal records (spec 6.10). Kept as tuples so the
#: tests can pin them: a typo in a metric name breaks FR-42.5/T-45 silently.
REQUEST_FIELDS: tuple[str, ...] = (
    "prompt_tokens",
    "sent_budget",
    "num_predict_sent",
    "deadline_sec",
    "watchdog_sec",
)
ANSWER_FIELDS: tuple[str, ...] = (
    "done_reason",
    "thinking_chars",
    "eval_count",
    "completion_tokens",
    "reasoning_tokens",
    "wall_ms",
    "answer_chars",
    "answer_text",
)
RESULT_FIELDS: tuple[str, ...] = (
    "job",
    "slot",
    "rounds",
    "outcome",
    "stop_reason",
    "violation",
    "watchdog",
    "saved",
    "carrier",
)

_MEASURED_KINDS = frozenset(
    {
        "too_long",
        "too_many_words",
        "too_many_sentences",
        "too_many_parts",
        "part_too_long",
        "short_part",
        "low_coverage",
        "wrong_language",
        "bad_confidence",
    }
)


class RepairError(RuntimeError):
    """The cycle could not finish: a validator raised (NFR-11, off_contract).

    `outcome` - the record of the job that was already written to the journal;
    `stop_reason` - `off_contract`.
    """

    def __init__(
        self,
        message: str,
        *,
        outcome: RepairOutcome | None = None,
        stop_reason: str = OFF_CONTRACT,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.stop_reason = stop_reason


@dataclass(frozen=True)
class RepairOutcome:
    """The result of one job (design 4.3).

    `status` - `ok` | `quarantine`; `meta` - the metadata of the LAST round
    with `rounds`/`repair_reasons`/`stop_reason` filled in; `metas` - every
    round; `history` - the per-round records that went to the journal.
    """

    status: str
    answer: str
    value: Any = None
    violations: tuple[Violation, ...] = ()
    rounds: int = 0
    repair_reasons: tuple[str, ...] = ()
    stop_reason: str | None = None
    watchdog: str | None = None
    history: tuple[dict[str, Any], ...] = ()
    meta: ChatMeta | None = None
    metas: tuple[ChatMeta, ...] = ()


def outcome_for(stop_reason: str | None) -> SlotOutcome:
    """The slot outcome of a stop reason (the journal and the breaker, 4.3).

    `timeout`/`runaway` -> TIMEOUT; `budget_eaten_by_reasoning` -> TRUNCATED;
    everything else -> OFF_CONTRACT (a contract failure, not a transport one).
    """
    if stop_reason in (TIMEOUT, RUNAWAY):
        return SlotOutcome.TIMEOUT
    if stop_reason == BUDGET_EATEN_BY_REASONING:
        return SlotOutcome.TRUNCATED
    return SlotOutcome.OFF_CONTRACT


# --- the progress rule (P-14b, spec 6.4) ---------------------------------------


def _measure(violation: Violation) -> float | None:
    """The non-negative deviation d of one violation (spec 6.4).

    `None` - the kind has no measure (the answer merely changed).
    """
    kind = violation.kind
    if kind in ("too_long", "too_many_words", "too_many_sentences", "too_many_parts"):
        if violation.need is None or violation.got is None:
            return None
        return max(0.0, float(violation.got) - float(violation.need))
    if kind in ("part_too_long", "short_part"):
        # `got` already carries the summed excess/shortfall of all parts.
        return float(violation.got) if violation.got is not None else None
    if kind in ("low_coverage", "wrong_language"):
        if violation.need is None or violation.got is None:
            return None
        return max(0.0, float(violation.need) - float(violation.got))
    if kind == "bad_confidence":
        if violation.got is None:
            return None
        value = float(violation.got)
        if value < 0.0:
            return -value
        if value > 1.0:
            return value - 1.0
        return 0.0
    return None


def _split(round_value: Any) -> tuple[tuple[Violation, ...], str | None]:
    """The violations and the normalized answer of a round value."""
    if isinstance(round_value, Verdict):
        return tuple(round_value.violations), round_value.normalized
    if isinstance(round_value, Mapping):
        return tuple(round_value.get("violations") or ()), round_value.get("normalized")
    return tuple(round_value or ()), None


def _measures(violations: Iterable[Violation]) -> tuple[dict[str, float], bool]:
    """The per-kind measures; the flag - a measureless kind is present."""
    measures: dict[str, float] = {}
    measureless = False
    for violation in violations:
        value = _measure(violation)
        if value is None:
            measureless = True
            continue
        measures[violation.kind] = measures.get(violation.kind, 0.0) + value
    return measures, measureless


def round_progress(previous: Any, current: Any) -> tuple[bool, dict[str, float]]:
    """Whether round N+1 moved away from the violation of round N (spec 6.4).

    Both arguments are the `Verdict`s (or the violation sequences) of two
    INVALID rounds. Three steps, in order: the normalized answers are equal -
    no progress; only measurable kinds with the SAME set of kinds - progress
    when at least one measure strictly decreased and none increased; otherwise
    (the set changed or a measureless kind is present) - the answer changed.
    Returns `(progress, measures of the current round)`.
    """
    previous_violations, previous_norm = _split(previous)
    current_violations, current_norm = _split(current)
    current_measures, _ = _measures(current_violations)
    if (
        previous_norm is not None
        and current_norm is not None
        and previous_norm == current_norm
    ):
        return False, current_measures
    previous_measures, previous_measureless = _measures(previous_violations)
    _, current_measureless = _measures(current_violations)
    same_set = set(previous_measures) == set(current_measures)
    if (
        not previous_measureless
        and not current_measureless
        and same_set
        and previous_measures
    ):
        decreased = any(
            current_measures[kind] < value
            for kind, value in previous_measures.items()
        )
        increased = any(
            current_measures[kind] > value
            for kind, value in previous_measures.items()
        )
        return (decreased and not increased), current_measures
    if previous_norm is not None and current_norm is not None:
        return (previous_norm != current_norm), current_measures
    return True, current_measures


# --- the journal field builders (spec 6.10) ------------------------------------


def request_record(meta: ChatMeta | None, deadline_sec: float | None = None) -> dict[str, Any]:
    """The `request` part of `repair_round` - the typed field builder."""
    return {
        "prompt_tokens": getattr(meta, "prompt_tokens", None),
        "sent_budget": getattr(meta, "sent_budget", None),
        "num_predict_sent": getattr(meta, "num_predict_sent", None),
        "deadline_sec": deadline_sec,
        "watchdog_sec": None,
    }


def answer_record(meta: ChatMeta | None, answer: str) -> dict[str, Any]:
    """The `answer` part of `repair_round` - the typed field builder.

    `eval_count`/`done_reason`/`wall_ms` are formatted here from the
    `ChatMeta` fields (D-10, Q-6): `ChatMeta` has no `eval_count` of its own.
    """
    completion = getattr(meta, "completion_tokens", None)
    return {
        "done_reason": getattr(meta, "finish_reason", None),
        "thinking_chars": getattr(meta, "thinking_chars", 0),
        "eval_count": completion,
        "completion_tokens": completion,
        "reasoning_tokens": getattr(meta, "reasoning_tokens", None),
        "wall_ms": getattr(meta, "duration_ms", None),
        "answer_chars": len(answer),
        "answer_text": answer,
    }


def _empty_verdict(kind: str, meta: ChatMeta | None) -> Verdict:
    """The violation of an empty client answer (D-3: the client still raises)."""
    detail = "empty content"
    got: int | None = None
    if kind == "empty_with_thinking":
        detail = "empty content with thinking"
        # The claim of this kind names the number of reasoning characters; the
        # number comes from the metadata of the call (a false "None" in the
        # claim is the same defect class as the lying measure, lot B M-2).
        if meta is not None:
            got = meta.thinking_chars
    return Verdict((Violation(kind, detail=detail, got=got),), None, "")


# --- the loop ------------------------------------------------------------------


def repair(
    call: Callable[[tuple[tuple[str, str], ...]], ChatResult],
    system_prompt: str,
    user_text: str,
    validator: Callable[[str, ValidationContext], Verdict],
    ctx: ValidationContext,
    *,
    operation: str,
    job: str,
    max_rounds: int = 3,
    subject: Any = None,
    carrier: str | None = None,
    mask: Sequence[str] = (),
    journal: RoundJournal | None = None,
    ids: Mapping[str, Any] | None = None,
    sources: Sequence[str] = (),
    slot: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    model_type: str | None = None,
    budget_mode: str | None = None,
    budget_mode_reason: str | None = None,
    stats: Any = repair_stats,
) -> RepairOutcome:
    """Run one job: up to `max_rounds` calls, a claim between them.

    `call` receives the pairs `(answer, claim)` of the previous rounds (an
    empty tuple for the first round) and returns `ChatResult`. `mask` - the
    secret values for the journal; `journal` - an already built journal (tests
    inject their own). `subject`/`ids` - the address of the job in `repair_job`
    (`note_id`/`older_id`/`candidate_id` or `subject`).
    """
    journal = journal if journal is not None else RoundJournal(mask)
    slot = slot or operation
    max_rounds = max(1, int(max_rounds))
    job_ids: dict[str, Any] = dict(ids or {})
    if subject is not None and "subject" not in job_ids:
        job_ids["subject"] = str(subject)
    journal.job(
        job=job,
        slot=slot,
        model=model,
        provider=provider,
        model_type=model_type,
        budget_mode=budget_mode,
        budget_mode_reason=budget_mode_reason,
        max_rounds=max_rounds,
        sources=tuple(sources),
        **job_ids,
    )

    pairs: tuple[tuple[str, str], ...] = ()
    previous_verdict: Verdict | None = None
    repair_reasons: list[str] = []
    history: list[dict[str, Any]] = []
    metas: list[ChatMeta] = []
    answer = ""
    value: Any = None
    violations: tuple[Violation, ...] = ()
    stop_reason: str | None = None
    watchdog: str | None = None
    status = STATUS_QUARANTINE
    outcome = repair_stats.OUTCOME_QUARANTINE
    saved = False
    meta: ChatMeta | None = None
    rounds = 0
    last_violation: Violation | None = None
    # The carrier of the calling side - it is written in the record ONLY when
    # the carrier was really applied (release 3.10.0, the carrier honesty
    # fix). A transport failure (the exception leaves the cycle, the job is
    # repeated with a back-off) and a validator crash (`off_contract`) are not
    # carrier quarantines: the record must not name a carrier that was not
    # applied.
    carrier_applied = True

    try:
        while rounds < max_rounds:
            rounds += 1
            content: str | None = None
            verdict: Verdict | None = None
            try:
                result = call(pairs)
            except LLMError as exc:
                meta = exc.meta
                if meta is not None:
                    metas.append(meta)
                if meta is not None and meta.stop_reason in QUARANTINE_STOPS:
                    stop_reason = meta.stop_reason
                    watchdog = meta.watchdog
                    _write_round(
                        journal, job, slot, rounds, meta, "", None,
                        claim=None, progress=None,
                    )
                    history.append(
                        _history_entry(rounds, meta, "", None, None, None)
                    )
                    break
                if exc.empty:
                    kind = (
                        "empty_with_thinking"
                        if (meta is not None and meta.had_thinking)
                        else "empty"
                    )
                    content = ""
                    verdict = _empty_verdict(kind, meta)
                elif exc.truncated:
                    stop_reason = BUDGET_EATEN_BY_REASONING
                    _write_round(
                        journal, job, slot, rounds, meta, "", None,
                        claim=None, progress=None,
                    )
                    break
                elif exc.timeout:
                    stop_reason = (
                        meta.stop_reason if meta is not None and meta.stop_reason
                        else TIMEOUT
                    )
                    watchdog = meta.watchdog if meta is not None else None
                    _write_round(
                        journal, job, slot, rounds, meta, "", None,
                        claim=None, progress=None,
                    )
                    break
                else:
                    # A transport failure (auth/unreachable/HTTP 5xx): the
                    # client classified nothing, the exception leaves the
                    # cycle and the job is repeated with a back-off - the
                    # carrier is NOT applied.
                    carrier_applied = False
                    raise
            else:
                meta = result.meta
                metas.append(meta)
                content = result.content
                if meta.stop_reason in QUARANTINE_STOPS:
                    # The client classified the run (runaway length, soft wall):
                    # the answer is NOT checked (spec 6.7).
                    stop_reason = meta.stop_reason
                    watchdog = meta.watchdog
                    _write_round(
                        journal, job, slot, rounds, meta, content, None,
                        claim=None, progress=None,
                    )
                    # M-1: the round is in the journal AND in the outcome
                    # history - the same as on the exception path.
                    history.append(
                        _history_entry(rounds, meta, content, None, None, None)
                    )
                    break
                try:
                    verdict = validator(content, ctx)
                except Exception as exc:  # noqa: BLE001 - off_contract (NFR-11)
                    stop_reason = OFF_CONTRACT
                    # A wiring bug is not a carrier quarantine: the calling
                    # side does not freeze the carrier for it.
                    carrier_applied = False
                    # NFR-11: the journal keeps the TYPE, the MESSAGE and the
                    # TRACEBACK of the failure - the operator sees the cause, not
                    # only the fact (the chain would otherwise live only in the
                    # raised RepairError and be lost if the caller does not log).
                    validator_error = {
                        "validator_error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": "".join(
                                traceback.format_exception(
                                    type(exc), exc, exc.__traceback__
                                )
                            ),
                        }
                    }
                    _write_round(
                        journal, job, slot, rounds, meta, content,
                        validator_error, claim=None, progress=None,
                    )
                    raise RepairError(
                        f"валидатор операции {operation} упал: {exc}",
                        outcome=RepairOutcome(
                            status=STATUS_QUARANTINE,
                            answer=content or "",
                            rounds=rounds,
                            repair_reasons=tuple(repair_reasons),
                            stop_reason=OFF_CONTRACT,
                            history=tuple(history),
                            meta=meta,
                            metas=tuple(metas),
                        ),
                        stop_reason=OFF_CONTRACT,
                    ) from exc

            if verdict is not None and not verdict.violations:
                answer = content or ""
                value = verdict.value
                violations = ()
                status = STATUS_OK
                saved = True
                outcome = (
                    repair_stats.OUTCOME_OK
                    if rounds == 1
                    else repair_stats.OUTCOME_REPAIR_OK
                )
                _write_round(
                    journal, job, slot, rounds, meta, answer, "ok",
                    claim=None, progress=None,
                )
                history.append(
                    _history_entry(rounds, meta, answer, verdict, None, None)
                )
                break

            assert verdict is not None
            violations = tuple(verdict.violations)
            last_violation = violations[0]
            for violation in violations:
                stats.note_defect(violation.kind, slot=slot)
            claim = format_claim(last_violation, ctx)
            repair_reasons.append(last_violation.kind)
            progress: dict[str, Any] | None = None
            progressed = True
            if previous_verdict is not None:
                progressed, measures = round_progress(previous_verdict, verdict)
                progress = {"progress": progressed, "measures": measures}
            _write_round(
                journal, job, slot, rounds, meta, content or "", verdict,
                claim=claim, progress=progress,
            )
            history.append(
                _history_entry(
                    rounds, meta, content or "", verdict, claim, progress
                )
            )
            previous_verdict = verdict
            pairs = ((content or "", claim),)
            if rounds >= max_rounds:
                stop_reason = ROUNDS_EXHAUSTED
                break
            if not progressed:
                stop_reason = NO_PROGRESS
                break
    finally:
        journal.result(
            job=job,
            slot=slot,
            rounds=rounds,
            outcome=outcome,
            stop_reason=stop_reason,
            violation=last_violation,
            watchdog=watchdog,
            saved=saved,
            carrier=carrier if carrier_applied else None,
        )
        stats.finish_job(
            outcome,
            rounds,
            stop_reason=stop_reason,
            watchdog=watchdog,
            # The slice of the counters is the slot of the journal (P-R1): the
            # block of the operation in `/health.operations` is the slice of
            # its slot, and the slices add up to the global snapshot.
            slot=slot,
        )

    final_meta = None
    if meta is not None:
        final_meta = replace(
            meta,
            rounds=rounds,
            repair_reasons=tuple(repair_reasons),
            stop_reason=stop_reason,
        )
    return RepairOutcome(
        status=status,
        answer=answer,
        value=value,
        violations=violations,
        rounds=rounds,
        repair_reasons=tuple(repair_reasons),
        stop_reason=stop_reason,
        watchdog=watchdog,
        history=tuple(history),
        meta=final_meta,
        metas=tuple(metas),
    )


def _write_round(
    journal: RoundJournal,
    job: str,
    slot: str,
    number: int,
    meta: ChatMeta | None,
    answer: str,
    verdict: Any,
    *,
    claim: str | None,
    progress: Any,
) -> None:
    """One `repair_round` record with the typed request/answer builders."""
    verdict_payload: Any = verdict
    part_numbers: tuple[int, ...] = ()
    if isinstance(verdict, Verdict):
        verdict_payload = list(verdict.violations) if verdict.violations else "ok"
        # M-2: the numbers of the violated parts are derivable from the
        # verdict already (spec 6.10); they were always empty.
        numbers: set[int] = set()
        for violation in verdict.violations:
            if violation.part:
                numbers.add(int(violation.part))
            numbers.update(int(part) for part in violation.parts)
        part_numbers = tuple(sorted(numbers))
    journal.round(
        job=job,
        slot=slot,
        number=number,
        request=request_record(meta),
        answer=answer_record(meta, answer),
        verdict=verdict_payload,
        claim=claim,
        part_numbers=part_numbers,
        progress=progress,
        untouched_changed=(),
    )


def _history_entry(
    number: int,
    meta: ChatMeta | None,
    answer: str,
    verdict: Verdict | None,
    claim: str | None,
    progress: dict[str, Any] | None,
) -> dict[str, Any]:
    """The in-memory record of a round (the `history` of the outcome)."""
    return {
        "round": number,
        "request": request_record(meta),
        "answer": answer_record(meta, answer),
        "verdict": (
            None
            if verdict is None
            else (verdict if isinstance(verdict, str) else list(verdict.violations))
        ),
        "claim": claim,
        "progress": progress,
    }
