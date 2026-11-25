"""The guard of the validator binding in the operation registry (P-06b, LSBN-F-39
/ E-2, FR-39.1): every generative operation has a callable validator, the
generative set is exactly the eight, and the validator of an operation is the
very function of `VALIDATORS` under the same key.

The registry knows its validators - the divergence of the registry and the
validator table must fail the build, not the production. The checks that name a
criterion run over the EXPLICIT list `THE_EIGHT`, never over the derived tuple,
so a binding cannot make its own guard pass (M-1, review P-06b).
"""

from __future__ import annotations

import copy

from app.services import validators as validators_module
from app.services.operations import (
    GENERATIVE_OPERATIONS,
    OPERATION_REGISTRY,
    OperationSpec,
    generative_operations,
)
from app.services.validators import VALIDATORS, ValidationContext, Verdict

# The eight generative operations of the registry (the explicit list: the
# derivation must not be able to drift, and the order is part of the contract).
THE_EIGHT: tuple[str, ...] = (
    "summarize",
    "title",
    "merge",
    "split",
    "classify",
    "describe",
    "judge",
    "structure_judge",
)


def _target(validator: object) -> object:
    """The validator function of the field (a late-bound one resolves itself)."""
    return getattr(validator, "target", validator)


def test_generative_operations_are_exactly_the_eight() -> None:
    assert GENERATIVE_OPERATIONS == THE_EIGHT
    assert "embed" not in GENERATIVE_OPERATIONS
    assert "decision" not in GENERATIVE_OPERATIONS


def test_the_registry_holds_only_the_ten_operations() -> None:
    """An eleventh operation must not slip in unnoticed (I-1, review P-06b)."""
    assert set(OPERATION_REGISTRY) == set(THE_EIGHT) | {"embed", "decision"}


def test_generative_operations_keep_the_order_of_the_registry() -> None:
    registry_order = [name for name in OPERATION_REGISTRY if name in set(THE_EIGHT)]
    assert list(GENERATIVE_OPERATIONS) == registry_order


def test_every_generative_operation_has_a_callable_validator() -> None:
    for name in THE_EIGHT:
        spec = OPERATION_REGISTRY[name]
        assert spec.validator is not None, name
        assert callable(spec.validator), name


def test_every_generative_validator_runs_through_the_field() -> None:
    """The field is really called (M-1): an empty answer is a violation.

    The kind follows the contract of the operation (the parts validators
    report their own missing-part violation), the fact of a verdict with a
    violation proves the late binding really executes `__call__`.
    """
    for name in THE_EIGHT:
        spec = OPERATION_REGISTRY[name]
        validator = spec.validator
        assert validator is not None, name
        ctx = ValidationContext(operation=name, contract=spec.contract)
        verdict = validator("", ctx)
        assert isinstance(verdict, Verdict), name
        assert verdict.violations, name
    # FR-39.5: a text operation with an empty answer reports `empty`.
    title = OPERATION_REGISTRY["title"].validator
    assert title is not None
    verdict = title("", ValidationContext(operation="title", contract="text"))
    assert [v.kind for v in verdict.violations] == ["empty"]


def test_the_validator_of_an_operation_is_the_validator_of_the_same_key() -> None:
    for name in THE_EIGHT:
        spec = OPERATION_REGISTRY[name]
        expected = VALIDATORS[name]
        assert callable(expected), name
        assert _target(spec.validator) is expected, name
        assert expected.__name__ == f"validate_{name}", name


def test_the_validator_table_has_no_extra_key() -> None:
    """The divergence is checked both ways (M-4): an extra key fails too."""
    assert set(VALIDATORS) == set(GENERATIVE_OPERATIONS)


def test_the_bound_validator_follows_a_late_rebinding(monkeypatch) -> None:
    """No cached target (M-2): the result does not depend on call order."""
    spec = OPERATION_REGISTRY["title"]
    validator = spec.validator
    assert validator is not None
    ctx = ValidationContext(operation="title", contract="text")
    validator("a plain title", ctx)  # warm any cache before the rebinding
    calls: list[str] = []

    def stub(answer: str, ctx: ValidationContext) -> Verdict:
        calls.append(answer)
        return Verdict(violations=())

    monkeypatch.setattr(validators_module, "validate_title", stub)
    assert validator("x", ctx) == Verdict(violations=())
    assert calls == ["x"]


def test_a_copy_of_a_generative_spec_is_equal_to_the_original() -> None:
    """Value semantics (M-3): a deep copy of a bound spec equals its source."""
    spec = OPERATION_REGISTRY["title"]
    assert copy.deepcopy(spec) == spec
    assert hash(copy.deepcopy(spec)) == hash(spec)


def test_the_operations_without_a_validator_are_not_generative() -> None:
    for name in ("embed", "decision"):
        assert OPERATION_REGISTRY[name].validator is None, name
        assert name not in GENERATIVE_OPERATIONS, name


def test_the_derivation_skips_the_specs_without_a_validator() -> None:
    """The semantics of the derivation - checked on a mini registry, not on the live one."""
    mini: dict[str, OperationSpec] = {
        "with": OperationSpec(
            name="with",
            contract="text",
            enabled=True,
            fields=(),
            validator=validators_module.validate_summarize,
        ),
        "without": OperationSpec(
            name="without",
            contract="text",
            enabled=True,
            fields=(),
        ),
    }
    assert generative_operations(mini) == ("with",)


def test_the_default_of_the_field_is_none() -> None:
    spec = OperationSpec(
        name="plain",
        contract="text",
        enabled=True,
        fields=(),
    )
    assert spec.validator is None
