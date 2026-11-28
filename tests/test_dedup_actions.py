"""LSBN-F-31 P-1: the dedup action rules - all 16 label combinations.

The normative table of spec 5.2.1 is written out EXPLICITLY here (the AC
forbids computing the expectation): `derive` is a pure function of the four
labels, the conflict has priority over the duplicate, the uncertain band
(`not a and (b or c)`) never produces an action, `complements` does not
participate (OQ-2). The rank formulas of FR-31.7 are order-only: a small
probability change reorders the pairs without changing the action.
"""

import pytest

from app.services.dedup_actions import (
    Action,
    LINK,
    LINK_CONFLICT,
    LINK_RELATED,
    MERGE,
    NOTHING,
    QUESTION_NAMES,
    derive,
    labels_of,
    rank,
)


class _Answer:
    """A minimal stand-in for DecisionAnswer (label only, duck-typed)."""

    def __init__(self, label: str) -> None:
        self.label = label


def _labels(a: bool, b: bool, c: bool, d: bool) -> dict[str, bool]:
    return {
        "same_entity": a,
        "facts_match": b,
        "contradicts": c,
        "complements": d,
    }


def _probs(pa: float, pb: float, pc: float, pd: float) -> dict[str, float]:
    return {
        "same_entity": pa,
        "facts_match": pb,
        "contradicts": pc,
        "complements": pd,
    }


# The normative table 5.2.1, EXPLICIT (all 16 combinations of the four bits):
# (a, b, c, d) -> (kind, link_kind, uncertain).
TABLE = {
    (False, False, False, False): (NOTHING, None, False),
    (False, False, False, True): (NOTHING, None, False),
    (False, False, True, False): (NOTHING, None, True),
    (False, False, True, True): (NOTHING, None, True),
    (False, True, False, False): (NOTHING, None, True),
    (False, True, False, True): (NOTHING, None, True),
    (False, True, True, False): (NOTHING, None, True),
    (False, True, True, True): (NOTHING, None, True),
    (True, False, False, False): (LINK, LINK_RELATED, False),
    (True, False, False, True): (LINK, LINK_RELATED, False),
    (True, False, True, False): (LINK, LINK_CONFLICT, False),
    (True, False, True, True): (LINK, LINK_CONFLICT, False),
    (True, True, False, False): (MERGE, None, False),
    (True, True, False, True): (MERGE, None, False),
    (True, True, True, False): (LINK, LINK_CONFLICT, False),
    (True, True, True, True): (LINK, LINK_CONFLICT, False),
}


def test_all_16_combinations_match_the_table() -> None:
    assert len(TABLE) == 16
    for (a, b, c, d), (kind, link_kind, uncertain) in TABLE.items():
        action = derive(_labels(a, b, c, d), _probs(0.9, 0.9, 0.9, 0.9))
        assert action == Action(kind=kind, link_kind=link_kind, uncertain=uncertain), (
            a,
            b,
            c,
            d,
        )


@pytest.mark.parametrize("d", [False, True])
def test_subject_duplicate_plus_contradiction_is_never_a_merge(d: bool) -> None:
    """(T,T,T,*) -> link/conflict: the conflict priority (FR-31.4)."""
    action = derive(_labels(True, True, True, d), _probs(0.9, 0.9, 0.8, 0.1))
    assert action.kind == LINK
    assert action.link_kind == LINK_CONFLICT
    assert not action.uncertain


@pytest.mark.parametrize(
    ("a", "b", "c"),
    [(False, True, False), (False, False, True)],
)
def test_inconsistent_sets_are_nothing_and_uncertain(a: bool, b: bool, c: bool) -> None:
    """a=F with b or c true -> nothing + uncertain (FR-31.9)."""
    action = derive(_labels(a, b, c, False), _probs(0.1, 0.9, 0.9, 0.1))
    assert action.kind == NOTHING
    assert action.uncertain
    assert action.link_kind is None


def test_complements_never_changes_the_action() -> None:
    """d flips nothing: OQ-2 - the action is a function of a, b, c only."""
    for a in (False, True):
        for b in (False, True):
            for c in (False, True):
                without = derive(_labels(a, b, c, False))
                with_ = derive(_labels(a, b, c, True))
                assert without == with_


def test_derive_ignores_probabilities_even_when_extreme() -> None:
    """No probability value may flip the action (FR-31.6: no numeric gate)."""
    labels = _labels(True, False, False, False)
    assert derive(labels, _probs(0.01, 0.99, 0.99, 0.99)) == derive(labels, None)
    assert derive(labels, _probs(0.01, 0.99, 0.99, 0.99)).kind == LINK


def test_rank_formulas() -> None:
    """The four formulas of FR-31.7, exact values."""
    probs = _probs(0.9, 0.8, 0.3, 0.6)
    assert rank(Action(MERGE), probs) == pytest.approx(0.9 * 0.8 * (1 - 0.3))
    assert rank(Action(LINK, LINK_CONFLICT), probs) == pytest.approx(0.9 * 0.3)
    assert rank(Action(LINK, LINK_RELATED), probs) == pytest.approx(
        0.9 * (1 - 0.8) * (1 - 0.3)
    )
    assert rank(Action(NOTHING), probs) == 0.0
    assert rank(Action(NOTHING, None, True), probs) == 0.0


def test_rank_orders_three_pairs_as_expected() -> None:
    """Three pairs with predictable probabilities rank in the expected order."""
    pair_x = (Action(MERGE), _probs(0.95, 0.95, 0.05, 0.1))  # ~0.857
    pair_y = (Action(LINK, LINK_CONFLICT), _probs(0.95, 0.1, 0.8, 0.1))  # 0.76
    pair_z = (Action(LINK, LINK_RELATED), _probs(0.9, 0.2, 0.1, 0.9))  # 0.648
    ranks = {name: rank(action, probs) for name, (action, probs) in
             {"x": pair_x, "y": pair_y, "z": pair_z}.items()}
    assert ranks["x"] > ranks["y"] > ranks["z"]
    # The action never follows the rank: a 0.01 nudge reorders x/y... here it
    # must NOT, because the actions are different - so the same action is
    # checked below.
    pair_x2 = (Action(MERGE), _probs(0.95, 0.90, 0.05, 0.1))  # 0.812
    pair_y2 = (Action(MERGE), _probs(0.95, 0.90, 0.06, 0.1))  # 0.804
    assert rank(*pair_x2) > rank(*pair_y2)
    assert pair_x2[0] == pair_y2[0]  # the action is untouched by the nudge


def test_rank_tie_stays_a_tie_for_the_caller() -> None:
    """Equal probabilities give equal ranks: the tie is resolved by the
    caller (cosine, then the smaller id - P-5), not by `rank`."""
    first = rank(Action(MERGE), _probs(0.9, 0.9, 0.1, 0.5))
    second = rank(Action(MERGE), _probs(0.9, 0.9, 0.1, 0.2))
    assert first == second  # d (complements) never enters the rank either


def test_labels_of_reads_true_labels() -> None:
    answers = {
        "same_entity": _Answer("true"),
        "facts_match": _Answer("false"),
        "contradicts": _Answer("true"),
        "complements": _Answer("false"),
    }
    assert labels_of(answers) == _labels(True, False, True, False)


def test_labels_of_missing_answer_is_value_error() -> None:
    answers = {
        "same_entity": _Answer("true"),
        "facts_match": _Answer("true"),
        "contradicts": _Answer("false"),
        # complements is missing
    }
    with pytest.raises(ValueError, match="complements"):
        labels_of(answers)


def test_question_names_are_the_four_fixed_questions() -> None:
    """The group's make-up is fixed by the code (FR-31.1): the registry and
    the judge read exactly these names."""
    assert QUESTION_NAMES == (
        "same_entity",
        "facts_match",
        "contradicts",
        "complements",
    )
