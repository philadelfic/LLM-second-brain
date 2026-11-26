"""The baseline of merge/split on untouched code (release 3.10.0, P-10, LSBN-F-39).

The release 3.10.0 moves merge and split onto the common repair loop (P-18,
wave 3). The transition promise (spec 6.11, "the transition period of merge and
split") is measured against THIS baseline: the number of model calls, the
validity outcome and the coverage of the pair 2000 + 2000.

The measurement is a scenario: a scripted provider answers the operations with
canned texts, so the numbers depend on the code, not on a live model. The
provider dispatches by the operation host (`<OP>_BASE_URL`), so the calls of
the merge, split and title operations are counted apart.

The frozen reference lives in `tests/fixtures/e2/merge_split_baseline.json`;
`tests/test_merge_split_baseline.py` compares the measurement with it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import httpx

from app.config import Settings, get_settings
from app.services.parts_contract import facts_coverage, merge_coverage
from app.services.summary import MergeIncompleteError, SummaryService

#: The delimiter line of the answer contract `parts-by-delimiter`.
DELIMITER = "=== PART ==="

#: The pair of the baseline: two notes of 2000 characters each.
PAIR_CHARS = 2000

#: The operation hosts of the scenario provider — one address per operation,
#: so the calls are counted per operation.
OPERATION_HOSTS = {
    "merge": "http://merge.e2.local:1",
    "split": "http://split.e2.local:1",
    "title": "http://title.e2.local:1",
}

#: The numbers of the facts (four digits — the skeleton the coverage measures).
_NUMBER_RE = re.compile(r"\d{4}")


def _chat(content: str, *, done_reason: str = "stop") -> dict:
    """The body of the ollama-compatible chat route."""
    return {
        "model": "scenario-e2",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": 120,
        "eval_count": 40,
    }


@dataclass
class ScenarioProvider:
    """The scripted provider: a list of answers per operation.

    `answers` — the answers of the operation in the order of the calls; the
    last one repeats when the calls run out (the follow-up call of merge/split
    gets the same answer — the model does not learn).
    """

    answers: dict[str, list[str]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        index = self.calls.get(operation, 0)
        self.calls[operation] = index + 1
        scripted = self.answers.get(operation) or [""]
        content = scripted[min(index, len(scripted) - 1)]
        return httpx.Response(200, json=_chat(content))


def scenario_settings(monkeypatch) -> Settings:
    """The settings of the scenario: one address per operation, the note limit
    of the build (2000 — the default), the merge and the split of the pair."""
    for operation, url in OPERATION_HOSTS.items():
        monkeypatch.setenv(f"{operation.upper()}_BASE_URL", url)
    monkeypatch.setenv("MAX_NOTE_CHARS", "2000")
    get_settings.cache_clear()
    settings = get_settings()
    return settings


def note_text(seed: str, length: int = PAIR_CHARS, *, start: int = 1000) -> str:
    """A deterministic note of exactly `length` characters.

    The text carries numbers and dates — the skeleton of the facts, which the
    coverage of the merge and the split measures. Every block carries its own
    number, so the coverage is a ratio of distinct facts.
    """
    block = (
        "Запись {seed}: релиз {number} вышел 12 сентября 2026, миграция базы "
        "заняла {number} минут, бюджет составил {number} тысяч рублей, рисков "
        "зафиксировано {number}, команда проверила снимок журнала репликации. "
    )
    text = ""
    index = 0
    while len(text) < length:
        text += block.format(seed=seed, number=start + 13 * index)
        index += 1
    return text[:length]


def drop_numbers(text: str, keep: int = 1) -> str:
    """The answer that loses the facts: the numbers are taken out, the first
    `keep` of them stay. The coverage of the merge falls below 1.0, the coverage
    of the hard tokens of the split falls below its floor."""
    pieces: list[str] = []
    cursor = 0
    seen = 0
    for match in _NUMBER_RE.finditer(text):
        pieces.append(text[cursor : match.start()])
        pieces.append(match.group() if seen < keep else "X")
        cursor = match.end()
        seen += 1
    pieces.append(text[cursor:])
    return "".join(pieces)


@dataclass
class Measurement:
    """The measured baseline of one scenario."""

    scenario: str
    model_calls: dict[str, int]
    outcome: str
    rounds: int
    coverage: float
    coverage_kind: str

    def as_dict(self) -> dict:
        return {
            "scenario": self.scenario,
            "model_calls": dict(sorted(self.model_calls.items())),
            "outcome": self.outcome,
            "rounds": self.rounds,
            "coverage": self.coverage,
            "coverage_kind": self.coverage_kind,
        }


def _measure(
    settings: Settings,
    provider: ScenarioProvider,
    scenario: str,
    *,
    operation: str,
    sources: list[str],
    answer_parts: list[str],
    coverage_kind: str,
) -> Measurement:
    """One scenario: the scripted answer, the run of the service, the coverage.

    The coverage is measured on the ANSWER (the parts of the scripted reply)
    against the sources — the same numbers the code checks.
    """
    if coverage_kind == "merge_coverage":
        coverage = merge_coverage("\n".join(sources), answer_parts)
    else:
        coverage = facts_coverage("\n".join(sources), answer_parts)
    service = SummaryService(settings, transport=provider.transport)
    try:
        if operation == "merge":
            result = service.merge(sources[0], sources[1])
        else:
            result = service.split(sources[0])
    except MergeIncompleteError as exc:
        outcome = "incomplete"
        rounds = exc.rounds
    else:
        outcome = "ok"
        rounds = result.rounds
    return Measurement(
        scenario=scenario,
        model_calls=dict(provider.calls),
        outcome=outcome,
        rounds=rounds,
        coverage=round(coverage, 4),
        coverage_kind=coverage_kind,
    )


def measure_all(settings: Settings) -> list[Measurement]:
    """The four scenarios of the baseline.

    `merge_valid` — the answer keeps every fact: one call, the merge is done.
    `merge_incomplete` — the answer loses a fact: the follow-up call happens,
    the merge is refused.
    `split_valid` — the answer keeps the facts: one split call + the title of
    every part.
    `split_incomplete` — the answer loses the facts: the follow-up call, the
    split is refused.
    """
    text_a = note_text("1743", start=1000)
    text_b = note_text("2907", start=5000)
    split_source = f"{text_a}{text_b}"

    measurements: list[Measurement] = []

    provider = ScenarioProvider(
        {"merge": [f"{text_a}\n{DELIMITER}\n{text_b}"], "title": ["Сводка"]}
    )
    measurements.append(
        _measure(
            settings,
            provider,
            "merge_valid",
            operation="merge",
            sources=[text_a, text_b],
            answer_parts=[text_a, text_b],
            coverage_kind="merge_coverage",
        )
    )

    lossy_a = drop_numbers(text_a, keep=1)
    provider = ScenarioProvider(
        {"merge": [f"{lossy_a}\n{DELIMITER}\n{text_b}"], "title": ["Сводка"]}
    )
    measurements.append(
        _measure(
            settings,
            provider,
            "merge_incomplete",
            operation="merge",
            sources=[text_a, text_b],
            answer_parts=[lossy_a, text_b],
            coverage_kind="merge_coverage",
        )
    )

    provider = ScenarioProvider(
        {"split": [f"{text_a}\n{DELIMITER}\n{text_b}"], "title": ["Сводка"]}
    )
    measurements.append(
        _measure(
            settings,
            provider,
            "split_valid",
            operation="split",
            sources=[split_source],
            answer_parts=[text_a, text_b],
            coverage_kind="facts_coverage",
        )
    )

    lossy_b = drop_numbers(text_b, keep=1)
    provider = ScenarioProvider(
        {"split": [f"{lossy_a}\n{DELIMITER}\n{lossy_b}"], "title": ["Сводка"]}
    )
    measurements.append(
        _measure(
            settings,
            provider,
            "split_incomplete",
            operation="split",
            sources=[split_source],
            answer_parts=[lossy_a, lossy_b],
            coverage_kind="facts_coverage",
        )
    )

    return measurements


def baseline_document(settings: Settings) -> dict:
    """The baseline document: the pair size and the four measurements."""
    return {
        "pair_chars": PAIR_CHARS,
        "note_limit": settings.max_note_chars,
        "scenarios": [m.as_dict() for m in measure_all(settings)],
    }


def load_reference(path) -> dict:
    """The frozen reference of the baseline."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
