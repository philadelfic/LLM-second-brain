"""The LLM operations registry (LSBN-F-34, 3.4.0): a model per process.

    Historically the model was chosen by the slot group (canon 4.2.8): the
    `summary` slot served `summarize`, `title` and `merge`; the `judge` slot - the
    dedup verdict and the structure judge. Changing the model for one process
    only (for example, only for merging duplicates - the live T-23 case) was
    impossible. The registry cuts slot groups into OPERATIONS: a flat env
    override `<OP>_<FIELD>` (no `OP_` prefix) acts over the slot env.

    Release 3.9.0 (LSBN-S-5): the OPERATION REGISTRY - `OperationSpec` +
    `OPERATION_REGISTRY` (ten operations with their contract).

    Release 3.10.0 (LSBN-S-21): the slot layer is GONE from the code - there is
    ONE model, the operation. The resolution chain per field is
    `operation env -> default` (the group layer does not take part), the
    breaker of an operation is its own, and the flag `SLOT_MODEL` is not a
    setting any more (`slot_model()` is a CONSTANT of the code).

    The boundaries (the brief decisions):
    - the `SPLIT_*` slot as a separate slot group stays retired - the registry
      does not restore it; `split` remains an OPERATION (registered ahead of
      use, like `describe` - not called today);
    - an operation override acts on the primary (generative) path only; the
      reserve slot (decision, the F-12 mechanics) is senior: switching to the
      reserve takes the `DECISION_*` settings with its model;
    - secrets (`*_API_KEY`) are overridden by the operation env but never reach
      the config fingerprint or the outer surfaces (/health).

    The module is pure: it knows only `app.config.Settings`, no clients, DB or
    network - the configuration resolution is testable without booting the app.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.services import dedup_stats, repair_stats
from app.services.slot_budget import resolve_budgets

if TYPE_CHECKING:  # annotations only - the module stays pure
    from app.config import Settings
    from app.services.validators import AnswerValidator, ValidationContext, Verdict

# The override fields (the brief's decision No1): the flat env `<OP>_<FIELD>`.
# The order is part of the contract (/health and the tests list the sources this way).
# LSBN-T-33: `reasoning_num_predict` - the operation's REASONING budget (apart from
# the answer budget `num_predict`); its default layer is the global
# `slot_reasoning_num_predict` (see resolve_operation).
OPERATION_FIELDS: tuple[str, ...] = (
    "model",
    "provider",
    "base_url",
    "api_key",
    "think",
    "num_predict",
    "reasoning_num_predict",
    "timeout_sec",
    "context_tokens",
    "model_type",
    # Release 3.10.0 (LSBN-E-2, P-01): the budget knobs of the operation -
    # `<OP>_BUDGET_MODE`, `<OP>_MAX_ROUNDS`, `<OP>_WATCHDOG_SEC`.
    "budget_mode",
    "max_rounds",
    "watchdog_sec",
)

# --- the operation registry (release 3.9.0, LSBN-S-5) ----------------------
# The contracts of the operations (the design, B7): the CLOSED set of the
# answer shapes. A contract is a fact about the code (the shape of the answer
# the operation expects from the model), not an operator switch - there is no
# env for it.
CONTRACTS: frozenset[str] = frozenset(
    {"text", "marker", "label", "probability", "parts-by-delimiter"}
)

# The per-operation CONTROL fields (release 3.9.0): the thresholds of the
# operation and its enable switch. They are operation env names too, so the
# typo scanner must know them (`MERG_PAUSE_AFTER` is a typo like `MERG_MODEL`).
OPERATION_CONTROL_FIELDS: tuple[str, ...] = ("pause_after", "pause_sec", "enabled")

# The default provider of an operation (the code default of the slot layer:
# the native ollama API).
DEFAULT_PROVIDER = "ollama"

# The mode of the slot layer (release 3.10.0, LSBN-S-21): ONE mode —
# `operation` (the slot layer is out of the chain, every operation owns its
# env and its breaker). The `legacy` mode is removed from the code; the
# constant of the removed mode is gone with it.
SLOT_MODEL_OPERATION = "operation"


class BoundValidator:
    """The validator of an operation, bound on the first call.

    Release 3.10.0 (LSBN-E-2, P-06b): the registry of the operations knows
    its validators (FR-39.1). The binding is LATE, because the import graph
    is `app.services.validators -> app.services.prompts ->
    app.services.decision -> app.services.llm_client -> app.services.operations`
    and this module is ALWAYS loaded during the import of
    `app.services.decision` (the package `__init__` pulls classifier ->
    decision -> llm_client -> operations). Importing the validators here
    would close that cycle and die with "cannot import name 'DECISION_KINDS'
    from partially initialized module 'app.services.decision'".

    The class implements the protocol `AnswerValidator` (a callable of the
    answer and the context), so the field of `OperationSpec` keeps the type
    of the contract; the target is the very function of
    `app.services.validators` (the guard test checks the identity).
    """

    __slots__ = ("function_name",)

    def __init__(self, function_name: str) -> None:
        self.function_name = function_name

    @property
    def target(self) -> AnswerValidator:
        """The validator function itself (resolved on every call).

        No cache (M-2, review P-06b): a cached target made a monkeypatched
        validator depend on whether the field had been called before.
        """
        from app.services import validators

        return getattr(validators, self.function_name)

    def __call__(self, answer: str, ctx: ValidationContext) -> Verdict:
        return self.target(answer, ctx)

    def __eq__(self, other: object) -> bool:
        """Value semantics (M-3): same bound target - equal fields."""
        if not isinstance(other, BoundValidator):
            return NotImplemented
        return self.target is other.target

    def __hash__(self) -> int:
        return hash(self.target)


@dataclass(frozen=True)
class OperationSpec:
    """One operation of the registry (release 3.9.0, LSBN-S-5).

            name - the operation name: the env prefix `<OP>` and the breaker
            key of the operation;
            contract - the shape of the answer the operation expects (B7): a
            fact about the code, not an operator switch;
            enabled - the code state of the operation (the operator's switch
            is the per-operation env `<OP>_ENABLED`);
            fields - the flat env fields of the operation (`<OP>_<FIELD>`);
            pause_after / pause_sec - the code defaults of the operation's
            thresholds: None = "not set" -> the global base applies (the
            owner's decision, 15.11.2026: base + override - a numeric default
            would always beat the base);
            validator - the validator of the operation (release 3.10.0,
            LSBN-E-2, P-06b, FR-39.1): the callable that checks and parses the
            answer of the operation. None = the operation has no validator
            (`embed` returns a vector, `decision` a probability).

    """

    name: str
    contract: str
    enabled: bool
    fields: tuple[str, ...]
    pause_after: int | None = None
    pause_sec: int | None = None
    validator: AnswerValidator | None = None


# The registry of the ten operations (release 3.9.0, LSBN-S-5). The order is
# part of the contract (the health block lists the operations this way).
OPERATION_REGISTRY: dict[str, OperationSpec] = {
    "summarize": OperationSpec(
        name="summarize",
        contract="text",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_summarize"),
    ),
    "title": OperationSpec(
        name="title",
        contract="text",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_title"),
    ),
    "merge": OperationSpec(
        name="merge",
        contract="parts-by-delimiter",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_merge"),
    ),
    "split": OperationSpec(
        name="split",
        contract="parts-by-delimiter",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_split"),
    ),
    "classify": OperationSpec(
        name="classify",
        contract="label",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_classify"),
    ),
    "describe": OperationSpec(
        name="describe",
        contract="text",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_describe"),
    ),
    "judge": OperationSpec(
        name="judge",
        contract="marker",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_judge"),
    ),
    "structure_judge": OperationSpec(
        name="structure_judge",
        contract="marker",
        enabled=True,
        fields=OPERATION_FIELDS,
        validator=BoundValidator("validate_structure_judge"),
    ),
    "embed": OperationSpec(
        name="embed",
        # The embedding call returns a vector, not a text answer: there is no
        # JSON/marker/label/probability contract. `text` is the closest value
        # of the closed set - "no structured answer" (the contract of the
        # embedding operation is settled in a later stage of the release).
        contract="text",
        enabled=True,
        fields=OPERATION_FIELDS,
    ),
    "decision": OperationSpec(
        name="decision",
        contract="probability",
        enabled=True,
        # The reserve decision slot (F-12): the operation has NO job queue
        # (it answers questions).
        fields=OPERATION_FIELDS,
    ),
}


def generative_operations(registry: dict[str, OperationSpec]) -> tuple[str, ...]:
    """The names of the operations that carry a validator - the order of the registry."""
    return tuple(
        name for name, spec in registry.items() if spec.validator is not None
    )


# The generative operations by the VALIDATOR binding (release 3.10.0, LSBN-E-2,
# P-06b, FR-39.1): the operations of the registry that carry a validator. The
# order is the order of the registry. `embed` (a vector) and `decision` (a
# probability) have no validator and are NOT among them.
GENERATIVE_OPERATIONS: tuple[str, ...] = generative_operations(OPERATION_REGISTRY)

# The operations of the registry that own a client of the pipeline (the order
# is the contract of `/health.operations` and of the clients' assembly). The
# `decision` operation is not among them: the reserve slot (F-12) has its own
# client (`SlotSpec.for_decision`) and its own health entry.
OPERATION_NAMES: tuple[str, ...] = tuple(
    name for name in OPERATION_REGISTRY if name != "decision"
)

# An operation field -> a SlotSpec attribute (llm_client.SlotSpec): the operation timeout
# lands in the client read timeout; the rest map by name.
SPEC_FIELDS: dict[str, str] = {
    "model": "model",
    "provider": "provider",
    "base_url": "base_url",
    "api_key": "api_key",
    "think": "think",
    "num_predict": "num_predict",
    "reasoning_num_predict": "reasoning_num_predict",
    "timeout_sec": "read_timeout",
    "context_tokens": "context_tokens",
    "model_type": "model_type",
    # Release 3.10.0 (LSBN-E-2, P-01): the budget knobs of the operation.
    "budget_mode": "budget_mode",
    "max_rounds": "max_rounds",
    "watchdog_sec": "watchdog_sec",
}

# The code defaults of the operation fields (the lowest chain layer - BEFORE the SlotSpec default):
# the node description historically ran with an explicit budget of 128 and no
# reasoning (promotion.py, DESCRIBE_NUM_PREDICT + think=False) - the defaults
# move here so DESCRIBE_NUM_PREDICT/DESCRIBE_THINK and slot inheritance
# work through the shared chain.
OPERATION_FIELD_DEFAULTS: dict[tuple[str, str], object] = {
    ("describe", "num_predict"): 512,
    ("describe", "think"): False,
}

# The known top-level env prefixes (for the WARN about an unknown operation
# name): the registry operations — the only prefixes that act (LSBN-S-21,
# 3.10.0: the slot groups are gone with their layer, so `SUMMARY_*` and
# `EMBEDDING_*` are no longer known names — they reach nothing).
KNOWN_ENV_PREFIXES: frozenset[str] = frozenset(OPERATION_REGISTRY)

# The env names of the REMOVED mode (release 3.10.0, LSBN-S-21): the flag
# `SLOT_MODEL` is not a setting any more — the name is known (it is not a
# typo), it is accepted and ignored. A value other than `operation` is a fatal
# refusal at the startup (app/main.py).
REMOVED_MODE_ENV_NAMES: frozenset[str] = frozenset({"SLOT_MODEL"})

# The "flat operator" env mask: `<PREFIX>_<FIELD>` over the registry fields
# (the configuration fields of an operation + its control fields).
_OPERATION_ENV_RE = re.compile(
    r"^([A-Z][A-Z0-9_]*)_("
    + "|".join(
        field.upper() for field in OPERATION_FIELDS + OPERATION_CONTROL_FIELDS
    )
    + r")$"
)


def env_name(operation: str, field: str) -> str:
    """The operation's flat env name: `<OP>_<FIELD>` (the brief's decision No1)."""
    return f"{operation.upper()}_{field.upper()}"


def _settings_field(operation: str, field: str) -> str:
    """The Settings field name of the operation's flat env (pydantic reads env itself)."""
    return f"{operation}_{field}"


def slot_model(settings: "Settings") -> str:
    """The mode of the slot layer: `operation` — the only mode (3.10.0).

            LSBN-S-21 (3.10.0): the flag `SLOT_MODEL` is gone from the
            configuration, so the mode is a CONSTANT. The function stays (the
            acceptance scripts and the code read the mode through it) and the
            settings are not consulted any more.

    """
    return SLOT_MODEL_OPERATION


def operation_mode(settings: "Settings") -> bool:
    """Whether the operation model is active — it always is (3.10.0).

            LSBN-S-21 (3.10.0): the `legacy` mode is removed from the code, so
            the answer is always `True`. The function stays (every point that
            depends on the mode reads it).

    """
    return True


def breaker_key(operation: str, settings: "Settings") -> str:
    """The breaker dictionary key of an operation: the operation name.

            LSBN-S-21 (3.10.0): the slot groups are gone — there is one breaker
            per operation, and the breakers of the operations stay isolated
            (a failure of one operation never touches the others).

    """
    if operation not in OPERATION_REGISTRY:
        raise ValueError(f"неизвестная операция: {operation}")
    return operation


def pause_after(operation: str, settings: "Settings") -> int:
    """The breaker threshold of an operation: the per-operation value, else the
    global base `SLOT_PAUSE_AFTER` (base + override, the owner's decision of
    15.11.2026).

            The resolution answers "the threshold of THIS operation": the
            per-operation value, else the global base.

    """
    spec = OPERATION_REGISTRY.get(operation)
    if spec is None:
        raise ValueError(f"неизвестная операция: {operation}")
    override = getattr(settings, f"{operation}_pause_after", None)
    if override is not None:
        return int(override)
    return int(settings.slot_pause_after)


def pause_sec(operation: str, settings: "Settings") -> int:
    """The pause of an operation: the per-operation value, else the global base
    `SLOT_PAUSE_SEC` (base + override, 15.11.2026). See `pause_after`."""
    spec = OPERATION_REGISTRY.get(operation)
    if spec is None:
        raise ValueError(f"неизвестная операция: {operation}")
    override = getattr(settings, f"{operation}_pause_sec", None)
    if override is not None:
        return int(override)
    return int(settings.slot_pause_sec)


def operation_enabled(operation: str, settings: "Settings") -> bool:
    """Whether an operation is enabled: the code state (`OperationSpec.enabled`)
    AND the operator's switch (`<OP>_ENABLED`).

            Unset switch - the operation is on. The `decision` operation reuses
            the F-12 field `DECISION_ENABLED` (the reserve decision slot, off
            by default) - there is no second env with that name.

    """
    spec = OPERATION_REGISTRY.get(operation)
    if spec is None:
        raise ValueError(f"неизвестная операция: {operation}")
    if operation == "decision":
        override: bool | None = bool(settings.decision_enabled)
    else:
        override = getattr(settings, f"{operation}_enabled", None)
    if override is None:
        return spec.enabled
    return bool(override) and spec.enabled


def operation_think(operation: str, settings: "Settings") -> bool | None:
    """The effective think flag of an operation (the inheritance chain).

            LSBN-S-21 (3.10.0, S-19d9): the chain of the canon
            (7.1:35,173; 4.2.8:74; 3.3.3-Services:12) is restored: the think
            flag of the operation `structure_judge` inherits `JUDGE_THINK` when
            the operation does not set its own (`STRUCTURE_JUDGE_THINK`). The
            middle layer acts ONLY when the operator set `JUDGE_THINK`
            explicitly (the env of pydantic-settings lands in
            `model_fields_set`): an unset `JUDGE_THINK` is not a value to
            inherit - the answer is the client's default (None - "thinking
            allowed"), as in 3.9.0 operation.

            Every other operation: None - the think flag comes from its own env
            (`resolve_operation`).
    """
    if operation == "structure_judge":
        own = getattr(settings, "structure_judge_think", None)
        if own is not None:
            return own
        if "judge_think" in settings.model_fields_set:
            return bool(settings.judge_think)
    return None


def resolve_operation(
    operation: str, settings: "Settings"
) -> tuple[dict[str, object], dict[str, str]]:
    """The operation fields' effective values and each one's source: (values, sources).

            The chain is the operation's own: `operation env -> default` (the
            design, B1). The slot groups are GONE from the code (LSBN-S-21,
            3.10.0) — the layer does not take part in the chain any more.

            values - ONLY the fields set by the flat operation env (the `op` layer);
            sources - the full coverage of OPERATION_FIELDS: `op` | `default`.
            `merge_num_predict` (a historical field, config.py) is already an
            operation env: a value of 0 ("auto") counts as SET by the operation.
            An empty value is "not set" (the rule of the config validator): its
            source is `default`, not `op` (an empty model with the source `op`
            is a lie).

            The exception - `reasoning_num_predict` (LSBN-T-33): the global
            `SLOT_REASONING_NUM_PREDICT` stays the default layer of the
            reasoning budget (a global safeguard, the owner's decision Q4).

    """
    if operation not in OPERATION_REGISTRY:
        raise ValueError(f"неизвестная операция: {operation}")
    sources: dict[str, str] = {}
    values: dict[str, object] = {}
    for field in OPERATION_FIELDS:
        value = getattr(settings, _settings_field(operation, field), None)
        if field == "budget_mode" and isinstance(value, str):
            # The mode is a closed set - the value is normalized here, so the
            # chain and the client see the same spelling.
            value = value.strip().lower()
        if value is None or (isinstance(value, str) and not value.strip()):
            # LSBN-S-19: an empty value is "not set" (the rule of the config
            # validator) — the source of an unset value must be `default`,
            # not `op`.
            sources[field] = "default"
            continue
        values[field] = value
        sources[field] = "op"
    return values, sources


def _operation_budgets(operation: str, settings: "Settings") -> dict[str, object]:
    """The operation budgets for /health.operations (LSBN-T-33, the brief 3.7).

            The effective field values are assembled by the same chain as
            `for_operation` (operation env -> default), then the split budget is
            computed (`slot_budget.resolve_budgets`, a pure function - no
            import cycle). `prompt_tokens=0` - this is the operation's CONFIGURED
            ceiling (the maximum), not a specific call's budget: the actual budgets
            live in `ChatMeta` and the journal (`slot_call`). `think=None`/True -
            thinking allowed (the reserve counts); False - not (sent = the answer).

            M-4 (release 3.10.0, the gate decision): `sent_budget` is the
            operation's CONFIGURED ceiling (the same value the call would carry
            in `capped`). It does NOT follow the call's `budget_mode`: in
            `unlimited` the limit is not sent to the provider at all
            (`budget_mode` next to it says so), so `sent_budget` here is the
            ceiling, never the "room" the unlimited check targets (spec 6.9).

    """
    values, _sources = resolve_operation(operation, settings)

    def effective(field: str, fallback: object) -> object:
        if field in values:
            return values[field]
        # The global safeguard of the reasoning budget stays the default layer.
        if field == "reasoning_num_predict":
            return settings.slot_reasoning_num_predict
        return fallback

    budgets = resolve_budgets(
        operation=operation,
        prompt_tokens=0,
        explicit_answer=int(effective("num_predict", 0) or 0),  # type: ignore[arg-type]
        explicit_reasoning=effective("reasoning_num_predict", None),  # type: ignore[arg-type]
        context_tokens=int(effective("context_tokens", 0) or 0),  # type: ignore[arg-type]
        reserve_tokens=settings.slot_prompt_reserve_tokens,
        defensive_cap=settings.slot_max_output_tokens,
        think_enabled=(
            effective("think", operation_think(operation, settings)) is not False
        ),
    )
    return {
        "answer_budget": budgets.answer_budget,
        "reasoning_budget": budgets.reasoning_budget,
        "sent_budget": budgets.sent_budget,
        "answer_source": budgets.answer_source,
        "reasoning_source": budgets.reasoning_source,
    }


def operations_health(
    settings: "Settings", *, decision_paused: bool = False
) -> dict[str, dict[str, object]]:
    """The /health.operations snapshot: {operation: {model, provider, source, budgets}}.

            `source` - the source of the operation's MODEL (`op` | `default`);
            with LSBN-T-33 the budgets sit next to it
            (`answer_budget`/`reasoning_budget`/`sent_budget` + their sources) - the
            operation's configured ceiling with an empty prompt. Addresses and keys
            are deliberately absent (the brief's decision No4): /health is open
            without Bearer; the address lives in the journal (`slot_call`) and the job
            error event.

            The block shows the EFFECTIVE value of the operation (LSBN-S-19): the
            slot group does not act, so it is not shown — an operation without its
            own model is visible as an empty model with the source `default`
            ("not configured").

            Release 3.10.0 (LSBN-F-42, P-23): the repair part (spec 6.9,
            design 4.7) - the mode of the budget and its reason, the window,
            the rounds of the last job, the counters of the outcomes and the
            last repair reason. The counters come from `repair_stats` (the leaf
            module of D-7), the last job from its state (M-2, P-23): no SQL,
            no model calls.

            LSBN-D-33 (release 3.10.0): the channel of the decision slot - the
            decision is not one of the operations of the pipeline, but it is a
            channel of the contour: its own `DECISION_*` env, its own gate.

    """
    block: dict[str, dict[str, object]] = {}
    # M-3: ONE snapshot of the repair per call - the eight blocks of one
    # answer cannot show different jobs.
    repair = _repair_slices()
    for operation in OPERATION_NAMES:
        values, sources = resolve_operation(operation, settings)
        entry: dict[str, object] = {
            "model": str(values.get("model") or ""),
            "provider": str(values.get("provider") or DEFAULT_PROVIDER),
            "source": sources["model"],
        }
        entry.update(_operation_budgets(operation, settings))
        # LSBN-F-42 (P-23): the repair part of the block (spec 6.9, design
        # 4.7) - the mode of the budget, the window, the rounds of the last
        # job, the counters of the outcomes and the last repair reason.
        entry.update(_operation_repair(operation, settings, repair[operation]))
        if operation == "summarize":
            # The defects belong to the summary alone (design 4.7).
            entry["defects"] = _summary_defects(repair[operation]["defects"])
        block[operation] = entry
    # LSBN-D-33 (release 3.10.0): the channel of the decision slot - the
    # decision is not one of the operations of the pipeline (its own env, its
    # own gate), so the block of the operations did not show it at all.
    block["decision"] = _decision_channel(settings, decision_paused)
    return block


# --- the repair part of `/health.operations` (release 3.10.0, P-23, LSBN-F-42) --

# The last finished job comes from the STATE of the counters
# (`repair_stats.note_last_job`), NOT from the journal of the rounds: the
# channel `app.rounds` inherits LOG_LEVEL, so above INFO its records do not
# reach the reader and the fields of the health freeze (M-2, P-23). The
# journal stays the observability of the cycle (spec 6.10).

#: The repair fields of the block of an operation (spec 6.9, design 4.7). The
#: set is fixed: the fields of the block do not change (P-R1) - the counters of
#: the block are the slice of the slot of the operation, not the global ones.
REPAIR_FIELDS: tuple[str, ...] = (
    "counters",
    "rounds_avg",
    "rounds_last",
    "last_repair_reason",
    "last_repair_detail",
)


def _decision_channel(
    settings: "Settings", decision_paused: bool
) -> dict[str, object]:
    """The channel of the decision slot (LSBN-D-33, release 3.10.0).

    The decision is not one of the operations of the pipeline: it is the
    reserve slot (F-12) with its own `DECISION_*` env and its own gate. The
    channel shows the minimum in the same spirit as the operations: the model,
    the provider, the source of the model and the pause of the channel.

    The pause is the state of the breaker of the decision service (the F-12
    mechanics) - the caller reads it from the slot block (`/health.slots`).

    LSBN-F-31 (OQ-4, to the gate): the process counters of the dedup actions
    (`actions`), the day quota of the auto-actions and the used slots are
    added ALONGSIDE (`update`) - the existing four fields keep their shape.
    The counters come from `dedup_stats` (the leaf module of D-7): no SQL, no
    model calls, process-local (a restart resets them, the journal keeps the
    history).
    """
    values, sources = resolve_operation("decision", settings)
    channel: dict[str, object] = {
        "model": str(values.get("model") or ""),
        "provider": str(values.get("provider") or DEFAULT_PROVIDER),
        "source": sources["model"],
        "paused": decision_paused,
    }
    channel.update(
        dedup_stats.snapshot(settings.dedup_action_daily_limit)
    )
    return channel


def _last_repair_reason(last: dict[str, object] | None) -> str | None:
    """The reason of the last job (spec 6.9): the stop reason or the kind.

    A valid answer in the first round - None; a stop - the stop reason; a
    repaired answer - the kind of the last eliminated violation; a termination
    the cycle could not classify (no stop reason) - `transport`, the same rule
    as the counter of the job (`repair_stats.outcome_counter`): the reason and
    the counter of the state name the SAME outcome (release 3.10.0).
    """
    if not last:
        return None
    outcome = last.get("outcome")
    if outcome == repair_stats.OUTCOME_OK:
        return None
    stop_reason = last.get("stop_reason")
    if stop_reason:
        return str(stop_reason)
    if repair_stats.outcome_counter(
        str(outcome or ""), stop_reason
    ) == repair_stats.COUNTER_TRANSPORT:
        # The unclassified termination (a quarantine without a stop reason): the
        # counter of the state names it `transport` - the reason names it too
        # (release 3.10.0: the mirror and the counter agree).
        return repair_stats.COUNTER_TRANSPORT
    detail = last.get("detail")
    kind = detail.get("kind") if isinstance(detail, dict) else None
    if kind:
        return str(kind)
    if outcome == repair_stats.OUTCOME_REPAIR_OK:
        return None
    return repair_stats.COUNTER_TRANSPORT


def _repair_slices() -> dict[str, dict[str, object]]:
    """The repair part of EVERY operation: the slice of the journal by its slot.

    Release 3.10.0 (P-R1): the block of an operation shows the counters of the
    jobs of ITS slot (the slot of the journal) - never the global snapshot.
    The global snapshot is the sum of the slices, so the blocks add up to it.

    The counters are the SEVEN outcomes of the CODE
    (`repair_stats.COUNTER_NAMES` - the seventh is `transport`; the fork
    QA-E-1: the canon of spec 6.9 still names five, the canon is fixed at
    the gate).

    The snapshot is taken ONCE per `operations_health` call (M-3): the
    counters and the state of the last job are read together, so the eight
    blocks of one answer cannot show different jobs.
    """
    slots = repair_stats.snapshot_by_slot()
    slices: dict[str, dict[str, object]] = {}
    for operation in OPERATION_NAMES:
        state = slots.get(operation) or {}
        last = state.get("last_job") or None
        counters = state.get("counters") or {}
        slices[operation] = {
            # The seven outcomes of the CODE - a slice without a job shows the
            # zeros: the field set of the block does not change (P-R1).
            "counters": {
                name: int(counters.get(name, 0))
                for name in repair_stats.COUNTER_NAMES
            },
            "rounds_avg": state.get("avg_rounds", 0.0),
            "rounds_last": int(last["rounds"]) if last else 0,
            "last_repair_reason": _last_repair_reason(last),
            "last_repair_detail": last.get("detail") if last else None,
            "defects": {
                str(kind): int(count)
                for kind, count in (state.get("defects") or {}).items()
            },
        }
    return slices


def _operation_repair(
    operation: str, settings: "Settings", repair: dict[str, object]
) -> dict[str, object]:
    """The repair part of the operation's entry (spec 6.9, design 4.7).

    The mode of the budget and its reason come from the client's spec (the
    same resolution the call uses - `SlotSpec.for_operation`), the window from
    the same spec (`window_tokens` + `context_source`), and the soft deadline
    from the client's watchdog. The client is imported lazily: it imports this
    module.

    I-1: the mode shown is the EFFECTIVE one - the degradation of the process
    (the provider rejected a request without a limit) is applied here too, the
    same way `SlotClient._budgets` applies it: the operation goes in `capped`
    for the lifetime of the process and the reason is
    `provider_rejected_unlimited` (spec 6.6, design 4.7).
    """
    from app.services import llm_client  # the client imports this module

    spec, _sources = llm_client.SlotSpec.for_operation(operation, settings)
    budget_mode = spec.budget_mode
    budget_mode_reason = spec.budget_mode_reason
    if operation in llm_client.capped_operations():
        # The provider rejected a request of this operation without a limit:
        # the call goes in `capped` for the lifetime of the process.
        budget_mode = "capped"
        budget_mode_reason = "provider_rejected_unlimited"
    entry: dict[str, object] = {
        "budget_mode": budget_mode,
        "budget_mode_reason": budget_mode_reason,
        "context_tokens": spec.window_tokens,
        "context_source": spec.context_source,
    }
    if operation not in GENERATIVE_OPERATIONS:
        # `embed` (a vector) and `decision` (a probability) have no repair
        # cycle: no rounds, no counters, no soft deadline (design 4.7).
        return entry
    # M-5 (release 3.10.0): the READ does not mutate the watchdog state - the
    # explicit base is used for the computation but is not registered; only a
    # real call registers it (`register_base` default in `watchdog_deadline`).
    deadline, kind = llm_client.watchdog_deadline(
        operation,
        spec.read_timeout,
        spec.watchdog_sec or None,
        register_base=False,
    )
    entry["max_rounds"] = spec.max_rounds
    entry["watchdog_sec"] = deadline if kind == "soft" else None
    entry["counters"] = dict(repair["counters"])
    for key in REPAIR_FIELDS:
        if key != "counters":
            entry[key] = repair[key]
    return entry


def _summary_defects(defects: dict[str, int]) -> dict[str, int]:
    """The defects of the summary (design 4.7) - the kinds of the violations.

    I-2: the canon (spec 6.9, design 4.7) names `cap_summary` - the writer of
    that counter does not exist in the branch (the task of the fuse, P-15b),
    so the key is NOT emitted: a zero of a counter nobody writes is a lie. The
    kinds of the violations are the counters of the process
    (`repair_stats.note_defect`) - the slice of the summary's own slot
    (P-R1): the violations of another operation are not shown here.
    """
    return dict(defects)


def _settings_class() -> type["Settings"]:
    """The Settings class, imported lazily: the module stays config-free
    at import time (the settings type is an annotation above only)."""
    from app.config import Settings

    return Settings


def settings_env_names(settings: "Settings | None" = None) -> frozenset[str]:
    """The env names pydantic reads INTO Settings (upper-cased field names).

            3.8.1: the scanner must not mistake a *setting* for an operation name.
            The global `*_TIMEOUT_SEC` knobs (`BACKUP_SHIP_TIMEOUT_SEC`,
            `SHUTDOWN_TIMEOUT_SEC`, `SLOT_MIN_TIMEOUT_SEC`, ...) are Settings
            fields, but the flat `<PREFIX>_<FIELD>` mask reads them as
            `BACKUP_SHIP` + `TIMEOUT_SEC` - a legitimate setting looked like an
            unknown operation. Field names ARE the env names (see
            `Settings.model_config`: no `env_prefix`, no aliases), so the Settings
            field set is the authoritative list.

    """
    target = type(settings) if settings is not None else _settings_class()
    return frozenset(name.upper() for name in target.model_fields)


def unknown_operation_warnings(
    settings: "Settings | None" = None,
) -> list[tuple[str, str]]:
    """The WARN about env with an unknown operation name (the brief's decision No4).

            Scans the environment against the `<PREFIX>_<FIELD>` mask (the registry's
            fields); a prefix outside the known operations/slot groups is a typo
            candidate (`MERG_MODEL` instead of `MERGE_MODEL`). Returns
            `(code, EN text)` - like `LLMClient.slot_config_warnings`; the caller
            (main.py) logs; the service starts, the warning is not fatal.

            A name that is a Settings field is a SETTING, not an operation
            (3.8.1): it never warns, whatever the mask splits off it. Only
            a name unknown to both the settings and the registry stays a
            typo candidate.

    """
    known_settings = settings_env_names(settings)
    warnings: list[tuple[str, str]] = []
    for name in sorted(os.environ):
        match = _OPERATION_ENV_RE.match(name)
        if match is None:
            continue
        if name in known_settings:
            continue
        if name in REMOVED_MODE_ENV_NAMES:
            # LSBN-S-21 (3.10.0): the flag of the mode is removed — the name is
            # KNOWN (it is not a typo): it is accepted and ignored (the start
            # refuses a value other than `operation` — see app/main.py).
            continue
        prefix = match.group(1).lower()
        if prefix in KNOWN_ENV_PREFIXES:
            continue
        warnings.append(
            (
                "unknown_operation",
                f"unknown operation env {name} — operation names are: "
                + ", ".join(sorted(OPERATION_NAMES))
                + "; the variable is ignored (typo? check the registry in "
                "docs/CONFIG.md).",
            )
        )
    return warnings
