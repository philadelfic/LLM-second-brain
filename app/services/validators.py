"""Operation answer validators (release 3.10.0, LSBN-F-39 / E-2, wave 1 lot B).

    One place where each of the eight generative operations CHECKS and PARSES
    the model's answer in a single call (design D-1: today every service fuses
    the check with the parse - `classifier._parse` (the retired `promotion._parse` moved here),
    `judge._verdict`, `summary._incomplete_reason` (for the last one the parts
    formulas now come from `parts_contract`, P-10); splitting the two roles
    apart would let them drift, so one callable answers both questions and
    `validate()` is a thin wrapper over it).

    Pure functions, no I/O (NFR-5): no model, no DB, no network. The Russian
    claim texts live ONLY as string constants of `prompts.py` (spec 6.3,
    FR-39.12); this module substitutes the numbers (`format_claim`). The
    judge's marker set comes from the prompt-side constant
    (`prompts.JUDGE_MARKERS`, OQ-7) - no marker literals are written here.

    The violations of one operation come out in the FIXED priority order of
    spec 6.2; the repair claim is built from the FIRST violation only, and the
    whole list feeds the round-progress rule (spec 6.4, the cycle's side).

    Surfaces of this module (design-e2 5.3, lot B): P-06 - the framework and
    the empty/normalization contract; P-07 - summarize/title; P-08 -
    judge/structure_judge; P-09 - classify/describe; P-10b - merge/split.

    Integration note: the parts-coverage helpers and the delimiter parser live
    in `parts_contract.py` (P-10, landed with lot C) and are imported from
    there; they are the live formulas the merge/split checks use
    (`summary._incomplete_reason`, which moves onto the shared repair loop in
    wave 3, P-15/P-18), so the validator and the parser cannot diverge (D-1).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

from app.services.prompts import (
    CLAIM_BAD_PATH_NO_NODES,
    CLAIM_DESCRIBE_FORMAT,
    CLAIM_FORMAT_COMMANDS,
    CLAIM_FORMAT_MARKERS,
    CLAIM_FORMAT_OUTSIDE,
    CLAIM_PARTS_MORE,
    CLAIM_PARTS_TAIL,
    CLAIM_TEMPLATES,
    CLAIM_TITLE_FORMAT_BOTH,
    CLAIM_TITLE_FORMAT_MD,
    CLAIM_TITLE_FORMAT_QUOTES,
    JUDGE_MARKERS,
    SPLIT_PARTS_DELIMITER,
)

# --- the answer contracts (the closed set of OPERATION_REGISTRY) -------------

CONTRACT_TEXT = "text"
CONTRACT_PARTS = "parts-by-delimiter"
CONTRACT_LABEL = "label"
CONTRACT_MARKER = "marker"

# --- the language check (spec 6.2, the Q-4 resolution) ------------------------

#: The language check is skipped when the note carries fewer letters.
LANG_MIN_LETTERS = 20
#: The answer passes when the share of the note's dominant-script letters
#: among the answer's letters is STRICTLY greater than this.
LANG_MIN_SHARE = 0.5
#: The ONLY script the check is tied to (the pilot refinement of Q-4(a) on
#: 25.11): the check applies when the note is strictly CYRILLIC-dominant.
#: For a latin-dominant note (code, identifiers, English) latin letters in
#: the answer are not a language deviation - no check at all.
LANG_SOURCE_SCRIPT = "CYRILLIC"

# --- the normalization (spec 6.1) ---------------------------------------------

#: The symmetric whole-answer wraps removed for the marker/label/JSON
#: contracts: ONE pair, longest first.
_WRAPS: tuple[str, ...] = ("**", "__", "~~", "`", "*")
#: The characters that count as framing when nothing else is left (the empty
#: answer check, spec 6.1).
_FRAMING_CHARS = frozenset("`*~_")


@dataclass(frozen=True)
class Violation:
    """One contract violation of a model answer (spec 6.1).

            `need`/`got` - the numbers of a MEASURABLE violation (the limit and
            the actual value; the coverage floor and the coverage; None for a
            shape violation). `part`/`parts` - the numbers of the violated parts
            (1-based among the non-empty parts). `detail` - the specifics of a
            numberless violation, at most 160 characters (FR-39.3).

            The detail payload conventions per kind (read back by
            `format_claim`; the payload is produced by this module only):
            `part_too_long`/`short_part` - "N=LEN" pairs joined by ";", the
            summarized tail "+N" (pairs not listed - see `_pairs_detail`);
            `bad_schema` - the missing key names joined by ", ";
            `bad_path` - the offending path;
            `format` - the variant key ("markdown"/"quotes"/"markdown+quotes"
            for title, "commands"/"outside" for the structure judge).
    """

    kind: str
    need: float | int | None = None
    got: float | int | None = None
    part: int | None = None
    parts: tuple[int, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        if len(self.detail) > 160:
            object.__setattr__(self, "detail", self.detail[:160])


@dataclass(frozen=True)
class ValidationContext:
    """The pure input data of one validation call (spec 6.1) - no I/O.

            `contract` - the answer contract of the operation. The registry
            (`OPERATION_REGISTRY[operation].contract`, LSBN-S-21) stays the
            single source; the caller copies the value here, because importing
            `operations` from this module would close a cycle once the registry
            itself wires the validators in (P-06b).
    """

    operation: str
    contract: str
    sources: tuple[str, ...] = ()
    max_summary_chars: int = 150
    max_note_chars: int = 2000
    title_max_words: int = 5
    known_paths: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Verdict:
    """The one-call result (D-1): the violations AND the parsed value.

            `value` is filled ONLY when `violations` is empty (I-8: an empty
            violation list means the parsed value exists and the service saves
            exactly it - the repair loop never parses the answer twice).
    """

    violations: tuple[Violation, ...]
    value: Any = None
    normalized: str = ""


class AnswerValidator(Protocol):
    """The callable wired into `OperationSpec.validator` (P-06b, FR-39.1)."""

    def __call__(self, answer: str, ctx: ValidationContext) -> Verdict:
        """Check AND parse one answer against the operation contract."""
        ...


# --- the normalization and the empty answer (spec 6.1) ------------------------


def _strip_one_wrap(text: str) -> str:
    """Remove ONE symmetric whole-answer wrap, longest wrap first (spec 6.1).

            A fence-opened text (```) is not a backtick-wrapped one: the
            backtick wrap would eat the opening fence marker and the fence
            would never open (review I-3: ```json ... ``` decayed into
            ``json ... ``), so the backtick wrap is skipped for it and the
            fence is opened by `_strip_fence` instead.
    """
    for wrap in _WRAPS:
        if wrap == "`" and text.startswith("```"):
            continue
        if len(text) >= 2 * len(wrap) and text.startswith(wrap) and text.endswith(wrap):
            return text[len(wrap) : -len(wrap)].strip()
    return text


def _strip_fence(text: str) -> str:
    """Remove the code-fence lines around a JSON answer (spec 6.1)."""
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        return "\n".join(lines).strip()
    return text


def normalize_answer(answer: str, contract: str) -> str:
    """The spec 6.1 normalization: the edge whitespace always; for the
            marker/label/JSON contracts - one symmetric whole-answer wrap on
            top; for the JSON contract - the code fences as well. A
            fence-opened answer is never treated as backtick-wrapped (I-3).
            The INNER markup stays: it is a `format` violation, not shape
            noise.
    """
    text = (answer or "").strip()
    if contract in (CONTRACT_MARKER, CONTRACT_LABEL):
        text = _strip_one_wrap(text)
    if contract == CONTRACT_LABEL:
        text = _strip_fence(text)
    return text


def _is_empty(normalized: str) -> bool:
    """The spec 6.1 empty answer: no characters left, or only framing signs."""
    chars = [ch for ch in normalized if not ch.isspace()]
    return not chars or all(ch in _FRAMING_CHARS for ch in chars)


def _empty_violation(normalized: str) -> Violation:
    chars = [ch for ch in normalized if not ch.isspace()]
    detail = (
        "only framing signs left after normalization"
        if chars
        else "no characters left after normalization"
    )
    return Violation("empty", detail=detail)


def _empty_verdict(normalized: str) -> Verdict:
    return Verdict((_empty_violation(normalized),), None, normalized)


# --- the claim text (spec 6.3) -------------------------------------------------


def _fmt_number(value: float | None) -> str:
    """The deterministic number formatting of a claim: a float carries two
            decimals, an integer stays an integer."""
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


#: The detail budget of FR-39.3 - `Violation.__post_init__` truncates at 160.
_DETAIL_BUDGET = 160


def _pairs_detail(pairs: list[tuple[int, int]]) -> str:
    """The "N=LEN" pairs payload of a parts violation (`Violation.detail`).

            When the whole list does not fit into the detail budget
            (FR-39.3), the FIRST pairs are kept verbatim - their numbers
            stay true - and the tail is summarized as "+N" (N - the number
            of the pairs not listed). A pair is never cut in half: the blind
            truncation would give the claim false numbers (review M-2: 30
            parts read back as "Part 1 - 0 chars").
    """
    chunks = [f"{number}={length}" for number, length in pairs]
    if len(";".join(chunks)) <= _DETAIL_BUDGET:
        return ";".join(chunks)
    kept = 1  # the first pair is always listed with its true numbers
    while kept < len(chunks):
        tail = f";+{len(chunks) - kept - 1}" if kept + 1 < len(chunks) else ""
        if len(";".join(chunks[: kept + 1])) + len(tail) > _DETAIL_BUDGET:
            break
        kept += 1
    return ";".join(chunks[:kept] + [f"+{len(chunks) - kept}"])


def _parse_pairs(detail: str) -> list[tuple[int, int]]:
    """Read back the "N=LEN" pairs written by `_pairs_detail`; the "+N"
            summarized tail ends the walk (it is read by `_extra_pairs`)."""
    pairs: list[tuple[int, int]] = []
    for chunk in detail.split(";"):
        if not chunk or chunk.startswith("+"):
            break
        number, _, length = chunk.partition("=")
        try:
            pairs.append((int(number), int(length)))
        except ValueError:
            return []
    return pairs


def _extra_pairs(detail: str) -> int:
    """The "+N" tail of `_pairs_detail`: how many pairs the budget took out."""
    for chunk in detail.split(";"):
        if chunk.startswith("+") and chunk[1:].isdigit():
            return int(chunk[1:])
    return 0


def _marker_set(operation: str) -> tuple[str, ...]:
    """The marker set named by the bad_marker claim (OQ-7: the judge's set is
            the prompt constant, never a local literal)."""
    if operation == "judge":
        return tuple(JUDGE_MARKERS)
    if operation == "structure_judge":
        return ("CREATE", "REJECT", "MERGE <path>")
    return ("-",)


def format_claim(violation: Violation, ctx: ValidationContext) -> str:
    """The Russian claim text for ONE violation (spec 6.1/6.3): deterministic
            - the same violation always yields the same text (FR-39.7). The
            signature takes the operation from the context (spec 6.1 has no
            separate operation argument - review M-4). The repair loop sends
            ONE claim per round - by the first violation of the validator's
            list.
    """
    operation = ctx.operation
    kind = violation.kind
    if kind == "format":
        return _format_variant_claim(operation, violation)
    template = CLAIM_TEMPLATES[kind]
    if kind == "too_long":
        got = violation.got or 0
        need = violation.need or 0
        return template.format(
            got=_fmt_number(violation.got),
            need=_fmt_number(violation.need),
            delta=_fmt_number(got - need),
        )
    if kind in ("part_too_long", "short_part"):
        need = _fmt_number(violation.need)
        template = CLAIM_TEMPLATES[kind]
        pairs = _parse_pairs(violation.detail)
        if not pairs:
            pairs = [(violation.part or 0, 0)]
        lines = [template.format(n=number, len=length, need=need) for number, length in pairs]
        extra = _extra_pairs(violation.detail)
        if extra:
            lines.append(CLAIM_PARTS_MORE.format(n=extra))
        if kind == "part_too_long":
            lines.append(CLAIM_PARTS_TAIL)
        return " ".join(lines)
    if kind == "no_parts":
        return template.format(delimiter=SPLIT_PARTS_DELIMITER)
    if kind == "bad_schema":
        return template.format(missing=violation.detail)
    if kind == "bad_path":
        known = sorted(ctx.known_paths)
        nodes = ", ".join(known[:20]) if known else CLAIM_BAD_PATH_NO_NODES
        return template.format(path=violation.detail, nodes=nodes, count=len(known))
    if kind == "bad_marker":
        return template.format(set=" / ".join(_marker_set(operation)))
    if kind == "empty_with_thinking":
        return template.format(n=_fmt_number(violation.got))
    return template.format(got=_fmt_number(violation.got), need=_fmt_number(violation.need))


def _format_variant_claim(operation: str, violation: Violation) -> str:
    """The `format` claim: three variants by operation (spec 6.3)."""
    if operation == "title":
        detail = violation.detail or "markdown"
        template = {
            "markdown": CLAIM_TITLE_FORMAT_MD,
            "quotes": CLAIM_TITLE_FORMAT_QUOTES,
        }.get(detail, CLAIM_TITLE_FORMAT_BOTH)
        return template.format(got=_fmt_number(violation.got))
    if operation == "describe":
        return CLAIM_DESCRIBE_FORMAT.format(got=_fmt_number(violation.got))
    if operation == "structure_judge":
        if violation.detail == "commands":
            return CLAIM_FORMAT_COMMANDS.format(got=_fmt_number(violation.got))
        return CLAIM_FORMAT_OUTSIDE
    return CLAIM_FORMAT_MARKERS.format(got=_fmt_number(violation.got))


# --- the validators (spec 6.2; one section per surface) ------------------------


def _script(ch: str) -> str:
    """The script bucket of a letter: the first word of its Unicode name."""
    try:
        return unicodedata.name(ch).split()[0]
    except ValueError:
        return ""


def _language_share(note: str, answer: str) -> float | None:
    """The share of the note's dominant-script letters among the answer's
            letters; None - the check is skipped (spec 6.2, Q-4 as refined by
            the pilot on 25.11): fewer than LANG_MIN_LETTERS letters in the
            note, no strictly dominant script, or the dominant script is not
            LANG_SOURCE_SCRIPT - a latin-dominant note (code, identifiers,
            English) gets NO language check.
    """
    note_letters = [ch for ch in note if ch.isalpha()]
    if len(note_letters) < LANG_MIN_LETTERS:
        return None
    counts = Counter(_script(ch) for ch in note_letters)
    (dominant, top), *rest = counts.most_common()
    if dominant != LANG_SOURCE_SCRIPT:
        return None
    if rest and top <= rest[0][1]:
        return None
    answer_letters = [ch for ch in answer if ch.isalpha()]
    if not answer_letters:
        return 0.0
    same = sum(1 for ch in answer_letters if _script(ch) == dominant)
    return same / len(answer_letters)


def validate_summarize(answer: str, ctx: ValidationContext) -> Verdict:
    """The summarize validator (spec 6.2): non-empty; the length within
            max_summary_chars - the same measure as `cap_summary` (the stripped
            text by code points, spaces included); the note's dominant script
            kept (Q-4, cyrillic-dominant notes only), terms and identifiers on
            other scripts allowed.
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    violations: list[Violation] = []
    length = len(normalized)
    if length > ctx.max_summary_chars:
        violations.append(
            Violation("too_long", need=ctx.max_summary_chars, got=length)
        )
    share = _language_share("\n".join(ctx.sources), normalized)
    if share is not None and share <= LANG_MIN_SHARE:
        violations.append(Violation("wrong_language", need=LANG_MIN_SHARE, got=share))
    value = None if violations else normalized
    return Verdict(tuple(violations), value, normalized)


# --- P-07: title ----------------------------------------------------------------

#: The title quotes (spec 6.2): both corner pairs and both straight marks.
_QUOTE_CHARS = "«»„“”‘’\"'"
#: A markdown list marker at a line start (the `*` lines are counted per
#: character already - only `-`/`+` are counted as list lines here).
_LIST_LINE_RE = re.compile(r"^\s*[-+]\s")
_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")


def _title_markdown_count(text: str) -> int:
    """The markdown elements of a title (spec 6.2): the stars, backticks and
            tilde characters; the `#`/`>` and the list markers at a line start;
            the `[text](link)` constructs; `_` - only at a token's edge.
    """
    count = text.count("*") + text.count("`") + text.count("~")
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("#", ">")):
            count += 1
        if _LIST_LINE_RE.match(line):
            count += 1
    count += len(_LINK_RE.findall(text))
    for token in text.split():
        if token.startswith("_") or token.endswith("_"):
            count += 1
    return count


def _title_quote_count(text: str) -> int:
    """The quote characters of a title."""
    return sum(text.count(ch) for ch in _QUOTE_CHARS)


def validate_title(answer: str, ctx: ValidationContext) -> Verdict:
    """The title validator (spec 6.2): non-empty, at most title_max_words
            words (a word - a whitespace token, as `notes.is_valid_title`),
            no markdown, no quotes. The language and the trailing period are
            not checked (the rules have none).
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    violations: list[Violation] = []
    words = len(normalized.split())
    if words > ctx.title_max_words:
        violations.append(
            Violation("too_many_words", need=ctx.title_max_words, got=words)
        )
    markdown = _title_markdown_count(normalized)
    quotes = _title_quote_count(normalized)
    if markdown or quotes:
        variant = "markdown"
        if markdown and quotes:
            variant = "markdown+quotes"
        elif quotes and not markdown:
            variant = "quotes"
        violations.append(
            Violation("format", need=0, got=markdown + quotes, detail=variant)
        )
    value = None if violations else normalized
    return Verdict(tuple(violations), value, normalized)


# --- P-08: judge and structure_judge --------------------------------------------

#: The commands of the structure judge (the protocol of the promotion gate).
_STRUCTURE_COMMANDS = ("CREATE", "REJECT", "MERGE")
#: The token-edge punctuation ignored when a command is recognized.
_TOKEN_PUNCT = ".,;:!?"
#: The markdown markup characters dropped from a MERGE path token - the same
#: cleanup the former live parser applied (`promotion._parse` searched the slug path
#: in the answer with the markup characters removed; review I-2).
_PATH_MARKUP = str.maketrans("", "", "*`~_")


def _clean_token(token: str) -> str:
    return token.strip(_TOKEN_PUNCT)


def validate_structure_judge(answer: str, ctx: ValidationContext) -> Verdict:
    """The structure judge validator (spec 6.2): exactly ONE command - CREATE,
            REJECT or MERGE with a non-empty path. The case does not matter;
            the path token is cleaned of markdown markup (the former `promotion._parse`
            cleanup, review I-2 - the clean path goes into the value). The path
            membership in the known nodes is NOT checked in 3.10.0 (the rules
            have none). The value - (command, path).
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    collapsed = " ".join(normalized.split())
    tokens = collapsed.split()
    command_indexes = [
        index
        for index, token in enumerate(tokens)
        if _clean_token(token).upper() in _STRUCTURE_COMMANDS
    ]
    if not command_indexes:
        violation = Violation(
            "bad_marker",
            detail=f"none of {', '.join(_STRUCTURE_COMMANDS)} found",
        )
        return Verdict((violation,), None, normalized)
    if len(command_indexes) > 1:
        violation = Violation(
            "format", need=1, got=len(command_indexes), detail="commands"
        )
        return Verdict((violation,), None, normalized)
    index = command_indexes[0]
    command = _clean_token(tokens[index]).upper()
    consumed = {index}
    path: str | None = None
    if command == "MERGE":
        if index + 1 >= len(tokens):
            violation = Violation(
                "missing_path", detail="MERGE command without a target path"
            )
            return Verdict((violation,), None, normalized)
        path = _clean_token(tokens[index + 1]).translate(_PATH_MARKUP)
        if not path:
            violation = Violation(
                "missing_path", detail="MERGE command without a target path"
            )
            return Verdict((violation,), None, normalized)
        consumed.add(index + 1)
    outside = [token for position, token in enumerate(tokens) if position not in consumed]
    if outside:
        violation = Violation("format", detail="outside")
        return Verdict((violation,), None, normalized)
    return Verdict((), (command.lower(), path), normalized)


def validate_judge(answer: str, ctx: ValidationContext) -> Verdict:
    """The dedup judge validator (spec 6.2): exactly one marker of the prompt
            set (OQ-7 - `prompts.JUDGE_MARKERS`, no literals here), no text
            outside the marker. The counting follows the live parser's rule
            (`judge._verdict`): the longest marker first, the shorter outside
            its occurrences. The value - the verdict boolean.
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    collapsed = " ".join(normalized.upper().split())
    markers = sorted((marker.upper() for marker in JUDGE_MARKERS), key=len, reverse=True)
    rest = collapsed
    found: list[str] = []
    for marker in markers:
        count = rest.count(marker)
        found.extend([marker] * count)
        rest = rest.replace(marker, " ")
    if not found:
        violation = Violation(
            "bad_marker", need=1, got=0, detail="no marker of the judge set found"
        )
        return Verdict((violation,), None, normalized)
    if len(found) > 1:
        violation = Violation(
            "bad_marker", need=1, got=len(found), detail="more than one marker found"
        )
        return Verdict((violation,), None, normalized)
    outside = sum(1 for ch in rest if not ch.isspace())
    if outside:
        violation = Violation("format", need=0, got=outside, detail="outside")
        return Verdict((violation,), None, normalized)
    # JUDGE_MARKERS[0] is the negative verdict marker, [1] the positive one.
    value = found[0] == JUDGE_MARKERS[1].upper()
    return Verdict((), value, normalized)


# --- P-09: classify and describe ------------------------------------------------


def _strip_reasoning_wrapper(text: str) -> str:
    """Cut the thinking/response wrapper - the same walk as
            `classifier._extract_json`. Mirrored here because the validators
            must not import the services that move onto the shared repair loop
            in wave 3 (an import cycle); the algorithm stays the same.
    """
    lines = text.splitlines()
    response_markers = {"response", "<response>", "</response>"}
    all_markers = response_markers | {"thinking", "<thinking>", "</thinking>"}
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip().lower() in response_markers:
            return "\n".join(lines[index + 1 :]).strip()
    stripped = [line for line in lines if line.strip().lower() not in all_markers]
    result = "\n".join(stripped).strip()
    return result if result != text.strip() else text


def _extract_json(text: str) -> Any:
    """The label-contract JSON extraction - the same algorithm as
            `classifier._extract_json`: the fences, the reasoning wrapper, a
            direct parse, then the {...} span. None - no JSON object found.
    """
    import json

    if text.startswith("```"):
        text = _strip_fence(text)
    text = _strip_reasoning_wrapper(text)
    try:
        return json.loads(text)
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except ValueError:
            pass
    return None


def _normalize_path(path: str) -> str:
    """The known-node comparison normalization (P-09): the edge spaces, the
            case, the edge slashes."""
    return path.strip().casefold().strip("/")


def validate_classify(answer: str, ctx: ValidationContext) -> Verdict:
    """The classify validator (spec 6.2): one JSON object with `hint_path` (a
            string or null) and `confidence` (a number 0..1, NaN rejected -
            review M-1); a non-null path must be one of the known nodes
            (`ctx.known_paths`, compared after the normalization) and the
            parsed value carries the CANONICAL known path, not the raw string
            (review I-4 / I-8: the service saves exactly the parsed value);
            the extra keys are allowed, as today.
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    data = _extract_json(normalized)
    if not isinstance(data, dict):
        violation = Violation("not_json", detail="no JSON object in the answer")
        return Verdict((violation,), None, normalized)
    hint = data.get("hint_path")
    confidence = data.get("confidence")
    missing: list[str] = []
    if "hint_path" not in data or (hint is not None and not isinstance(hint, str)):
        missing.append("hint_path")
    if (
        "confidence" not in data
        or isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
    ):
        missing.append("confidence")
    if missing:
        violation = Violation("bad_schema", detail=", ".join(missing))
        return Verdict((violation,), None, normalized)
    violations: list[Violation] = []
    conf = float(confidence)
    if not 0.0 <= conf <= 1.0:
        bound = 0.0 if conf < 0.0 else 1.0
        violations.append(Violation("bad_confidence", need=bound, got=conf))
    if hint is not None:
        known = {_normalize_path(path): path for path in ctx.known_paths}
        canonical = known.get(_normalize_path(hint))
        if canonical is None:
            violations.append(Violation("bad_path", detail=hint))
        else:
            hint = canonical
    value = None if violations else {"hint_path": hint, "confidence": conf}
    return Verdict(tuple(violations), value, normalized)


#: The sentence split - the same measure as the former `promotion._trim`.
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s|$)")
#: A list marker or a heading at a line start (the describe format check).
_LIST_OR_HEADING_RE = re.compile(r"^\s*(?:[-+*]\s+|[#>])")


def _sentence_count(text: str) -> int:
    """The sentence count - the same measure as the former `promotion._trim`: the
            whitespace collapsed, the split on the sentence-ending punctuation,
            the empty pieces dropped."""
    collapsed = " ".join(text.split())
    pieces = [piece.strip() for piece in _SENTENCE_SPLIT_RE.split(collapsed)]
    return len([piece for piece in pieces if piece])


def _describe_format_count(text: str) -> int:
    """The list/heading lines of the ORIGINAL answer (spec 6.2: searched line
            by line in the source text)."""
    return sum(1 for line in text.splitlines() if _LIST_OR_HEADING_RE.match(line))


def validate_describe(answer: str, ctx: ValidationContext) -> Verdict:
    """The describe validator (spec 6.2): 1-2 sentences (the former `promotion._trim`
            measure), no lists or headings; no length limit. An answer with
            no sentences at all ("...", "!!!", ". . .") is an `empty`
            violation - the same behavior as the former `promotion._trim`
            (review I-1). The value - the normalized text (the silent sentence
            trim is gone with 3.10.0).
    """
    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        return _empty_verdict(normalized)
    violations: list[Violation] = []
    sentences = _sentence_count(normalized)
    if sentences == 0:
        violations.append(Violation("empty", detail="no sentences in the answer"))
    if sentences > 2:
        violations.append(Violation("too_many_sentences", need=2, got=sentences))
    elements = _describe_format_count(answer)
    if elements:
        violations.append(Violation("format", need=0, got=elements, detail="lists"))
    value = None if violations else normalized
    return Verdict(tuple(violations), value, normalized)


# --- P-10b: merge and split ------------------------------------------------------


def _validate_parts(answer: str, ctx: ValidationContext, operation: str) -> Verdict:
    """The shared core of the merge/split validators. The checks and the
            numbers follow the live `summary._incomplete_reason` order EXACTLY:
            the part limit; for split - the fragmentation ceiling, the part
            minimum and the hard-facts floor; for merge - the strict coverage.
            The empty answer is the parts contract's `no_parts` (the spec 6.2
            rows of the parts operations carry no separate `empty` kind). The
            value - the list of the parts' texts (the titles are a separate
            `title` operation, not part of this answer contract).

            The import is deliberately LAZY: the parts contract leaf
            (`parts_contract`, P-10) is the shared source now, while `summary`
            (only `SummaryError` is still needed from it) must stay lazy -
            `summary` moves onto the shared repair loop in wave 3 (P-15/P-18)
            and `repair` imports this module, so a module-level import would
            close a cycle. The imported names (`facts_coverage`,
            `merge_coverage`, `_parse_parts_by_delimiter`, the coverage
            constants) are THE live formulas, so the validator cannot diverge
            from the parser (D-1); lot C has landed `parts_contract.py` and
            this import points there.
    """
    from app.services.parts_contract import (
        MERGE_COVERAGE_MIN,
        SPLIT_FACTS_FLOOR,
        SPLIT_PARTS_SLACK,
        _parse_parts_by_delimiter,
        facts_coverage,
        merge_coverage,
    )
    from app.services.prompts import SPLIT_PART_MIN_CHARS
    from app.services.summary import SummaryError

    normalized = normalize_answer(answer, ctx.contract)
    if _is_empty(normalized):
        violation = Violation(
            "no_parts", need=1, got=0, detail="no characters after normalization"
        )
        return Verdict((violation,), None, normalized)
    try:
        parts = [
            part.text
            for part in _parse_parts_by_delimiter(normalized, label=operation)
        ]
    except SummaryError:
        violation = Violation(
            "no_parts",
            need=1,
            got=0,
            detail="no non-empty part after the delimiter split",
        )
        return Verdict((violation,), None, normalized)
    violations: list[Violation] = []
    limit = max(1, ctx.max_note_chars)
    long_pairs = [
        (number, len(part))
        for number, part in enumerate(parts, start=1)
        if len(part) > limit
    ]
    if long_pairs:
        violations.append(
            Violation(
                "part_too_long",
                need=limit,
                got=sum(length - limit for _, length in long_pairs),
                part=long_pairs[0][0],
                parts=tuple(number for number, _ in long_pairs),
                detail=_pairs_detail(long_pairs),
            )
        )
    merged = "\n".join(ctx.sources)
    if operation == "split":
        minimum = max(1, -(-len(merged) // limit))
        if len(parts) > minimum + SPLIT_PARTS_SLACK:
            violations.append(
                Violation(
                    "too_many_parts",
                    need=minimum + SPLIT_PARTS_SLACK,
                    got=len(parts),
                )
            )
        short_pairs = [
            (number, len(part))
            for number, part in enumerate(parts, start=1)
            if len(part) < SPLIT_PART_MIN_CHARS
        ]
        if short_pairs:
            violations.append(
                Violation(
                    "short_part",
                    need=SPLIT_PART_MIN_CHARS,
                    got=sum(
                        SPLIT_PART_MIN_CHARS - length for _, length in short_pairs
                    ),
                    part=short_pairs[0][0],
                    parts=tuple(number for number, _ in short_pairs),
                    detail=_pairs_detail(short_pairs),
                )
            )
        coverage = facts_coverage(merged, parts)
        floor = SPLIT_FACTS_FLOOR
    else:
        coverage = merge_coverage(merged, parts)
        floor = MERGE_COVERAGE_MIN
    if coverage < floor:
        violations.append(Violation("low_coverage", need=floor, got=coverage))
    value = None if violations else parts
    return Verdict(tuple(violations), value, normalized)


def validate_merge(answer: str, ctx: ValidationContext) -> Verdict:
    """The merge validator (spec 6.2): at least one part, each within
            max_note_chars, the strict coverage of the joined sources."""
    return _validate_parts(answer, ctx, "merge")


def validate_split(answer: str, ctx: ValidationContext) -> Verdict:
    """The split validator (spec 6.2): at least one part within the limit, at
            most the arithmetic minimum + SPLIT_PARTS_SLACK parts, no scrap
            below SPLIT_PART_MIN_CHARS, the hard facts above
            SPLIT_FACTS_FLOOR (0.3)."""
    return _validate_parts(answer, ctx, "split")


VALIDATORS: dict[str, AnswerValidator] = {
    "summarize": validate_summarize,
    "title": validate_title,
    "structure_judge": validate_structure_judge,
    "judge": validate_judge,
    "classify": validate_classify,
    "describe": validate_describe,
    "merge": validate_merge,
    "split": validate_split,
}


# --- the entry points ----------------------------------------------------------


def validate_answer(answer: str, ctx: ValidationContext) -> Verdict:
    """The ONE entry point: check AND parse (D-1). An operation without a
            validator in `VALIDATORS` is a wiring bug - a loud error, not a
            pass.
    """
    try:
        validator = VALIDATORS[ctx.operation]
    except KeyError:
        raise ValueError(f"no validator registered for {ctx.operation!r}") from None
    return validator(answer, ctx)


def validate(answer: str, ctx: ValidationContext) -> list[Violation]:
    """The spec 6.1 wrapper: [] - the answer passes."""
    return list(validate_answer(answer, ctx).violations)
