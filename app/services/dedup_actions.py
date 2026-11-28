"""The dedup judge action rules (LSBN-F-31, release 3.10.0).

A LEAF module (the `repair_stats.py` precedent, design D-7): pure functions
over the four judge answers - no model, DB, settings or logging here. The
combinatorics the card demands ("the action is derived in CODE, with tests on
every combination") lives exactly here and nowhere else.

The judge of the multilabel mode asks four questions about a note pair:

- `same_entity` - the two texts are about the same entity/topic;
- `facts_match` - the facts of the two texts match (a duplicate of content);
- `contradicts` - the texts contradict each other on a fact;
- `complements` - one text adds facts the other does not carry.

The answers are `noul` booleans; `labels_of` turns them into a dict of bools,
`derive` turns the labels into an `Action` by the normative table of spec
5.2.1 (four branches, no computed conditions), `rank` turns the action and
the answer probabilities into an ordering score.

The owner decisions of 20.10.2026 (not renegotiated here): the action set is
exactly `merge` / `link` / `nothing`; "complements" is NOT a separate action -
it is expressed as `link kind='related'`; the CONFLICT has priority over the
duplicate (same entity + contradicts is never a merge, LSBN-F-28); the
probabilities NEVER gate the action - they only rank the pairs of a day
("ranking + floor", the floor is the cosine prefilter) and go to the journal
only. `complements` does not affect the action either (OQ-2) - it is journaled
and reads as the explanation of `related`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# The four question names of the `judge_actions` group (spec FR-31.1). The
# SINGLE source: the built-in group of the prompt registry (prompts.py) and
# the judge (judge.py) read the names from here - a rename is one edit.
SAME_ENTITY = "same_entity"
FACTS_MATCH = "facts_match"
CONTRADICTS = "contradicts"
COMPLEMENTS = "complements"

#: The name of the multilabel judge group in the question registry (the
#: binary `judge` group stays untouched - both modes run on one build).
JUDGE_ACTIONS_GROUP = "judge_actions"

#: The required make-up of the `judge_actions` group, in the normative order.
#: The registry validates a group (built-in or file-override) against this
#: tuple: the code rules below cannot work on a renamed subset.
QUESTION_NAMES: tuple[str, ...] = (
    SAME_ENTITY,
    FACTS_MATCH,
    CONTRADICTS,
    COMPLEMENTS,
)

# The action kinds (spec 5.2.1).
MERGE = "merge"
LINK = "link"
NOTHING = "nothing"

# The link kinds of the `link` action (spec 6.1): the writer stores them in
# `links.kind` (LSBN-F-28 owns the conflict surface, F-31 registers both).
LINK_CONFLICT = "conflict"
LINK_RELATED = "related"


@dataclass(frozen=True)
class Action:
    """The action derived from the four labels (spec 5.2.1).

        `kind` - `merge` | `link` | `nothing`; `link_kind` - `conflict` |
        `related` | None (set for `link` only); `uncertain` - the inconsistent
        label set `not same_entity and (facts_match or contradicts)` (spec
        FR-31.9): the action is `nothing` and the caller journals
        `dedup_uncertain` instead of touching the data.
    """

    kind: str
    link_kind: str | None = None
    uncertain: bool = False


def derive(
    labels: Mapping[str, bool],
    probabilities: Mapping[str, float] | None = None,
) -> Action:
    """Labels (plus probabilities, NOT consulted) -> `Action`, spec table 5.2.1.

        The table is normative and branch-for-branch: a=T,b=T,c=F -> merge;
        a=T,b=T,c=T -> link/conflict; a=T,b=F,c=T -> link/conflict; a=T,b=F,c=F
        -> link/related; a=F -> nothing (uncertain when b or c is true). The
        conflict priority over the duplicate is the first-version decision of
        the owner (20.10.2026): a "duplicate by subject + contradicts" pair is
        never silently merged. `complements` (d) does not participate - OQ-2.

        `probabilities` is accepted so the caller passes the pair's full
        verdict once; the ACTION never depends on a probability (FR-31.6: no
        numeric threshold on a probability exists in this mode).

        Raises:
            KeyError: a label of the four questions is missing (the caller
                builds the dict via `labels_of` - completeness is checked
                there).
    """
    del probabilities  # the action is a function of the labels only (spec 5.2.1)
    if not labels[SAME_ENTITY]:
        # a=F: nothing at all; b/c true without a - an inconsistent set,
        # journaled as uncertain (FR-31.9), never an action.
        return Action(
            NOTHING,
            None,
            uncertain=labels[FACTS_MATCH] or labels[CONTRADICTS],
        )
    if labels[CONTRADICTS]:
        # a=T,c=T: the conflict wins over both the duplicate (b=T) and the
        # complement (b=F) - spec 5.2.1 rows 2-3.
        return Action(LINK, LINK_CONFLICT)
    if labels[FACTS_MATCH]:
        # a=T,b=T,c=F: the classic duplicate - the only merge branch.
        return Action(MERGE, None)
    # a=T,b=F,c=F: the same entity, different facts (incl. "complements").
    return Action(LINK, LINK_RELATED)


def rank(action: Action, probabilities: Mapping[str, float]) -> float:
    """The pair's rank - an ordering score, NEVER a gate (spec FR-31.7).

        The formulas of the spec: `merge p_a*p_b*(1-p_c)`, `conflict p_a*p_c`,
        `related p_a*(1-p_b)*(1-p_c)`, `nothing 0.0`. `p_*` - P(true) of the
        answer (`DecisionAnswer.probability`, llm_client.py): the transport
        cuts `noul` at 0.5, so the label and the probability agree. Equal
        ranks are resolved by the caller (cosine, then the smaller id) - the
        resolution is not part of the rank.

        Raises:
            KeyError: a probability of the four questions is missing.
    """
    if action.kind == MERGE:
        return (
            probabilities[SAME_ENTITY]
            * probabilities[FACTS_MATCH]
            * (1.0 - probabilities[CONTRADICTS])
        )
    if action.kind == LINK:
        if action.link_kind == LINK_CONFLICT:
            return probabilities[SAME_ENTITY] * probabilities[CONTRADICTS]
        return (
            probabilities[SAME_ENTITY]
            * (1.0 - probabilities[FACTS_MATCH])
            * (1.0 - probabilities[CONTRADICTS])
        )
    return 0.0


def labels_of(answers: Mapping[str, Any]) -> dict[str, bool]:
    """The judge's answers -> `{question: bool}` (`label == "true"`).

        `answers` - the `DecisionResult.answers` mapping (question name ->
        the answer object with a `.label`); a duck-typed read keeps this
        module dependency-free. A missing answer of the four is a caller's
        bug (the group is validated complete): `ValueError`, not a silent
        false.
    """
    labels: dict[str, bool] = {}
    for name in QUESTION_NAMES:
        answer = answers.get(name)
        if answer is None:
            raise ValueError(
                f"dedup_actions: no answer for the question {name!r}"
            )
        labels[name] = getattr(answer, "label", None) == "true"
    return labels
