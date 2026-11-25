"""The guard of the validator binding in the operation registry (P-06b, LSBN-F-39
/ E-2, FR-39.1): every generative operation has a callable validator, the
generative set is exactly the eight, and the validator of an operation is the
very function of `VALIDATORS` under the same key.

The registry knows its validators - the divergence of the registry and the
validator table must fail the build, not the production.
"""

from __future__ import annotations

from app.services import validators as validators_module
from app.services.operations import (
    GENERATIVE_OPERATIONS,
    OPERATION_REGISTRY,
    OperationSpec,
    generative_operations,
)
from app.services.validators import VALIDATORS

# The eight generative operations of the registry (the explicit list: the
# derivation must not be able to drift).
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
    assert len(GENERATIVE_OPERATIONS) == 8
    assert set(GENERATIVE_OPERATIONS) == set(THE_EIGHT)
    assert "embed" not in GENERATIVE_OPERATIONS
    assert "decision" not in GENERATIVE_OPERATIONS


def test_generative_operations_keep_the_order_of_the_registry() -> None:
    registry_order = [name for name in OPERATION_REGISTRY if name in set(THE_EIGHT)]
    assert list(GENERATIVE_OPERATIONS) == registry_order


def test_every_generative_operation_has_a_callable_validator() -> None:
    for name in GENERATIVE_OPERATIONS:
        spec = OPERATION_REGISTRY[name]
        assert spec.validator is not None, name
        assert callable(spec.validator), name


def test_the_validator_of_an_operation_is_the_validator_of_the_same_key() -> None:
    for name in GENERATIVE_OPERATIONS:
        spec = OPERATION_REGISTRY[name]
        expected = VALIDATORS[name]
        assert callable(expected), name
        assert _target(spec.validator) is expected, name
        assert expected.__name__ == f"validate_{name}", name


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
