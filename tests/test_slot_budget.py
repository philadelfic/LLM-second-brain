"""The output budget policy of the slot (#49, release 3.2.0; arch §6.1, §13.2).

Pure functions without a network and a DB: the explicit budget of the operator, "how much fits" of
the declared context and the degradation to the previous ceilings when it is unknown.
LSBN-T-33 (release 3.5.0): separate budgets of the answer and the reasoning
(`resolve_budgets`) — the reasoning takes the rest of the context window and does not
take the budget away from the answer.
"""

from __future__ import annotations

from app.services.slot_budget import (
    LEGACY_OUTPUT_BUDGET,
    resolve_budgets,
    resolve_output_budget,
)

CAP = 32768


def resolve(**kwargs) -> tuple[int, str]:
    params = {
        "operation": "summary",
        "prompt_tokens": 0,
        "explicit": None,
        "context_tokens": 0,
        "reserve_tokens": 512,
        "defensive_cap": CAP,
    }
    params.update(kwargs)
    return resolve_output_budget(**params)


def split(**kwargs):
    """A call of resolve_budgets with the defaults (the context/the ceiling/the reserve — shared)."""
    params = {
        "operation": "summary",
        "prompt_tokens": 0,
        "explicit_answer": None,
        "explicit_reasoning": None,
        "context_tokens": 0,
        "reserve_tokens": 512,
        "defensive_cap": CAP,
        "think_enabled": True,
    }
    params.update(kwargs)
    return resolve_budgets(**params)


def test_explicit_wins() -> None:
    """The explicit budget of the operator is not clamped even with a given context."""
    assert resolve(explicit=1024, context_tokens=8192, prompt_tokens=1000) == (
        1024,
        "explicit",
    )


def test_context_minus_prompt() -> None:
    """The "how much fits" = the context − the prompt − the reserve."""
    assert resolve(context_tokens=8192, prompt_tokens=1000) == (6680, "context")


def test_capped_by_defensive_cap() -> None:
    """The safety ceiling is applied to the auto budget."""
    assert resolve(context_tokens=100000, prompt_tokens=10) == (CAP, "context")


def test_unknown_context_legacy() -> None:
    """An unknown context — the previous ceilings of the operations (a degradation)."""
    assert resolve(operation="judge", context_tokens=0) == (256, "legacy")
    assert resolve(operation="summary", context_tokens=0) == (35000, "legacy")
    assert LEGACY_OUTPUT_BUDGET["classify"] == 768


def test_never_below_one() -> None:
    """The prompt + the reserve are longer than the context — the budget is not negative, but 1."""
    assert resolve(context_tokens=100, prompt_tokens=500) == (1, "context")
    assert resolve(context_tokens=100, prompt_tokens=100, reserve_tokens=512) == (
        1,
        "context",
    )


# --- separate budgets (LSBN-T-33, TKR 4.1) ----------------------------------


class TestResolveBudgets:
    def test_explicit_answer_and_reasoning_sum(self) -> None:
        """The explicit budgets add up: sent = 8000 + 32000 (TKR 4.1.1)."""
        budgets = split(
            explicit_answer=8000,
            explicit_reasoning=32000,
            context_tokens=100000,
            defensive_cap=100000,
        )
        assert budgets.answer_budget == 8000
        assert budgets.answer_source == "explicit"
        assert budgets.reasoning_budget == 32000
        assert budgets.reasoning_source == "explicit"
        assert budgets.sent_budget == 40000
        # The default safety ceiling 32768 clamps the sum.
        clamped = split(explicit_answer=8000, explicit_reasoning=32000, context_tokens=100000)
        assert clamped.sent_budget == 32768

    def test_think_off_sends_answer_only(self) -> None:
        """think=false: the reasoning is not reserved, sent = the answer (TKR 4.1.2)."""
        budgets = split(
            explicit_answer=8000,
            explicit_reasoning=32000,
            context_tokens=100000,
            think_enabled=False,
        )
        assert budgets.sent_budget == 8000
        # The reasoning field is counted, but it does not go into the call.

    def test_sent_capped_by_context_window(self) -> None:
        """A known context: sent = min(the answer+the reasoning, the window) (TKR 4.1.3)."""
        budgets = split(
            explicit_answer=20000,
            explicit_reasoning=32000,
            context_tokens=32768,
            prompt_tokens=1000,
        )
        assert budgets.sent_budget == 32768 - 1000 - 512
        assert budgets.reasoning_budget == 32000

    def test_context_derived_reasoning_fills_the_window(self) -> None:
        """An explicit answer + an auto reasoning: the reasoning — the rest of the window."""
        budgets = split(
            explicit_answer=12000, context_tokens=32768, prompt_tokens=1000
        )
        window = 32768 - 1000 - 512
        assert budgets.answer_budget == 12000
        assert budgets.reasoning_budget == window - 12000
        assert budgets.sent_budget == window

    def test_unknown_context_degrades_like_341(self) -> None:
        """An unknown context — a degradation: the answer by the previous ceiling,
        the reasoning 0, sent = the answer (TKR 4.1.4, the behaviour of 3.4.1)."""
        budgets = split(operation="merge", explicit_answer=None, context_tokens=0)
        assert budgets.answer_budget == 35000
        assert budgets.answer_source == "legacy"
        assert budgets.reasoning_budget == 0
        assert budgets.reasoning_source == "legacy"
        assert budgets.sent_budget == 35000

    def test_long_prompt_never_negative(self) -> None:
        """The prompt is longer than the context: the answer is not below 1, the reasoning is not below 0
        (TKR 4.1.5)."""
        budgets = split(context_tokens=100, prompt_tokens=500)
        assert budgets.answer_budget == 1
        assert budgets.reasoning_budget == 0
        assert budgets.sent_budget == 1

    def test_explicit_reasoning_zero_is_not_set(self) -> None:
        """0 of the explicit reasoning = "not set" (auto), as at the slot level."""
        budgets = split(
            explicit_answer=12000, explicit_reasoning=0, context_tokens=32768
        )
        assert budgets.reasoning_source == "context"

    def test_reasoning_capped_by_defensive_cap(self) -> None:
        """The safety ceiling clamps the reasoning as well."""
        budgets = split(
            explicit_answer=100,
            context_tokens=1000000,
            defensive_cap=32768,
        )
        assert budgets.reasoning_budget == 32768
        assert budgets.sent_budget == 32768


# --- the unlimited mode (LSBN-E-2, P-02) ---------------------------------------


class TestUnlimitedMode:
    def test_sent_is_the_room_of_the_window(self) -> None:
        """In unlimited `sent` = min(the window − the prompt − the reserve, the ceiling)."""
        budgets = split(
            context_tokens=8192, prompt_tokens=1000, budget_mode="unlimited"
        )
        assert budgets.sent_budget == 6680
        assert budgets.budget_mode == "unlimited"
        assert budgets.budget_mode_reason is None

    def test_the_cap_does_not_raise_sent_above_the_window(self) -> None:
        """The ceiling does not raise `sent` above the window."""
        budgets = split(
            context_tokens=8192,
            prompt_tokens=1000,
            defensive_cap=100000,
            budget_mode="unlimited",
        )
        assert budgets.sent_budget == 6680

    def test_sent_is_the_same_with_and_without_thinking(self) -> None:
        """think=true and think=false — `sent` is the same (there is no limit in the request)."""
        thinking = split(
            context_tokens=8192,
            prompt_tokens=1000,
            think_enabled=True,
            budget_mode="unlimited",
        )
        plain = split(
            context_tokens=8192,
            prompt_tokens=1000,
            think_enabled=False,
            budget_mode="unlimited",
        )
        assert thinking.sent_budget == plain.sent_budget == 6680

    def test_the_window_too_small_degrades_to_capped(self) -> None:
        """The window is smaller than the prompt and the reserve — `capped` with a reason."""
        budgets = split(
            context_tokens=2000, prompt_tokens=1500, budget_mode="unlimited"
        )
        assert budgets.budget_mode == "capped"
        assert budgets.budget_mode_reason == "window_too_small"

    def test_the_capped_numbers_are_the_previous_ones(self) -> None:
        """In capped the numbers are the previous ones (the default mode — capped)."""
        budgets = split(context_tokens=8192, prompt_tokens=1000)
        assert budgets.sent_budget == 6680
        assert budgets.budget_mode == "capped"
        assert budgets.budget_mode_reason is None
