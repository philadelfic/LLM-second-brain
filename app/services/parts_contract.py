"""The contract of the parts (release 3.10.0, P-10, LSBN-F-39).

The contract of the parts of merge and split — the part itself, the
completeness check (the coverage of the merge and of the split), the parser of
the answer and the constants of the thresholds — lives in ONE module. The
service (`summary.py`) keeps the same names as a re-export, so `worker.py`,
`migration.py` and the tests import the same names as before.

The formulas and the values are NOT changed: this is a move, not a change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.prompts import SPLIT_PARTS_DELIMITER

# --- the merge contract (LSBN-F-23) -----------------------------------------
#
#: The required share of the sources' significant tokens in the normalized text
#: of the parts (the completeness check, brief p. 4): "the parts' sum covers
#: the merged text; if not — we do not save and go into a follow-up call" — the contract
#: is STRICT, full coverage after normalization (the pilot's decision of 2026-10-26;
#: the 0.9 threshold of an orphaned pass — a bug, not canon). Normalization removes
#: shape noise: case, punctuation and compound-word splitting — so
#: no tolerance is needed; a missing significant token = a lost fact/name/
#: number (silent truncation is forbidden).
MERGE_COVERAGE_MIN = 1.0


#: The split's mechanical GARBAGE floor (2026-11-12): below this hard-fact
#: coverage the parts are not "a retelling" but a loss — the migration refuses
#: to burn the judge's call on them and quarantines the note right away. Above
#: it (up to 1.0) the judge decides — a retelling legitimately rephrases prose
#: (the live case of 2026-11-11: a clean split measured 0.86, the judge passed
#: it; the blocking gate of 0.72/0.90 never let the judge speak).
SPLIT_FACTS_FLOOR = 0.3

#: The fragmentation ceiling's slack (2026-11-12): a split may return at most
#: the arithmetic minimum (ceil(source chars / the note limit)) plus this many
#: parts. The "one part per fact" era of 2026-11-11 fragmented one live note
#: into 75 scraps — each part must be a self-sufficient NOTE, not a factlet;
#: beyond the minimum + slack the model is padding, not decomposing.
SPLIT_PARTS_SLACK = 2


@dataclass(frozen=True)
class MergePart:
    """One self-sufficient merge part: its own title (≤5 words) and text,
            fitting the note's soft limit settings.max_note_chars
            (LSBN-S-1; 3.4.1 — the number from the config).
    """

    title: str
    text: str


#: The hard-token classes of the fact check: digits and ASCII identifiers
#: (versions, paths, commands, configs) - the parts of a fact that must survive
#: verbatim even when the connecting prose is tightened.
_HARD_TOKEN_RE = re.compile(r"[0-9A-Za-z_./:=-]{2,}")

#: Separators INSIDE a digit group ("5 000", "1_000", "3-5"): folded away
#: before the fact comparison so formatting is not mistaken for a lost fact.
_DIGIT_SEPARATOR_RE = re.compile(r"(?<=\d)[\s_.\u00a0]+(?=\d)")


def facts_coverage(source: str, parts: list[str]) -> float:
    """The share of the source's HARD tokens (numbers, latin identifiers,
            paths, versions) found in the parts' text (LSBN-D-13, split only).

            Oleg's decision of 2026-11-11: split = one note per fact, so the model
            legitimately rephrases the prose. Checking it with the strict word
            coverage (merge_coverage) would quarantine every note (the live case:
            0.86 on a clean split). What must not be lost is the skeleton of facts:
            numbers, dates, versions, paths and commands. Cyrillic words are allowed
            to change; a missing number or path is still a lost fact.
    """
    def hard(text: str) -> set[str]:
        # Number shapes drift in the model's answer: "5 000" / "5_000" / "5-000"
        # instead of "5000", or "1 000 000". The separators inside digit groups are
        # folded before the tokens are compared (LSBN-D-13, the live 0.72 coverage
        # case: facts that were present but written with a space).
        folded = _DIGIT_SEPARATOR_RE.sub("", text)
        return {
            token.casefold()
            for token in _HARD_TOKEN_RE.findall(folded)
            if any(char.isdigit() for char in token)
        }

    source_tokens = hard(source)
    if not source_tokens:
        return 1.0
    parts_tokens = hard(" ".join(parts))
    return len(source_tokens & parts_tokens) / len(source_tokens)


def merge_coverage(source: str, parts: list[str]) -> float:
    """The share of the sources' significant tokens found in the parts' text (F-23, p. 4).

            The normalization of BOTH sides is the same: casefold + a split into
            alphanumeric runs of ≥3 characters (the same character class as the search's
            canonical significant tokens: "open-webui" → "open", "webui";
            punctuation and case are not shape noise — "home." and "home;" are one
            token). The check — EVERY source token's occurrence in the parts'
            combined text: a coherent retelling legitimately changes the order and
            service words; losing facts/names/numbers — no. A source without
            significant tokens (a degenerate case) counts as covered. The threshold —
            MERGE_COVERAGE_MIN (1.0, strict coverage: a missing token = a lost fact;
            a follow-up call, then deferring the pair — pp. 2/4/6 of the brief).
    """
    source_tokens = _significant_normalized(source)
    if not source_tokens:
        return 1.0
    parts_tokens = _significant_normalized(" ".join(parts))
    return len(source_tokens & parts_tokens) / len(source_tokens)


#: The significant token's character class — like ranking._TOKEN_SPLIT_RE (words and
#: compound-word parts over Cyrillic/latin/digits).
_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")


def _significant_normalized(text: str) -> set[str]:
    """Significant tokens of a normalized text: alphanumeric runs of ≥3 characters
            of the casefolded text, no duplicates (the merge_coverage normalization).
    """
    return {
        token
        for token in _TOKEN_RE.findall(text.casefold())
        if len(token) >= 3
    }


def _parse_parts_by_delimiter(content: str, label: str = "split") -> list[MergePart]:
    """Parse the free-text answer into parts by the delimiter line (LSBN-S-11).

            The contract `parts-by-delimiter`: the answer is plain text, the
            parts are separated by a line that equals the delimiter (the edge
            spaces trimmed). The delimiter inside a line of text is NOT a
            separator - only a line of its own. Empty segments are skipped.
            No part at all - the answer is off-contract (`SummaryError`): the
            same refusal as "no parts list" of the old contract.

            The titles are NOT here: in this contract the answer carries no
            titles - the code asks the model for the title of every part
            separately (the `title` operation; `_title_parts`).
    """
    # The domain error of the summary service lives in `summary.py`, and the
    # service imports THIS module — the import is inside the function, so the
    # two modules do not import each other at the import time (the cycle would
    # break the half-initialized module of the service).
    from app.services.summary import SummaryError

    segments: list[str] = []
    current: list[str] = []
    for line in content.splitlines():
        if line.strip() == SPLIT_PARTS_DELIMITER:
            segments.append("\n".join(current).strip())
            current = []
            continue
        current.append(line)
    segments.append("\n".join(current).strip())
    texts = [segment for segment in segments if segment]
    if not texts:
        raise SummaryError(f"{label}: в ответе модели нет ни одной части")
    return [MergePart(title="", text=text) for text in texts]
