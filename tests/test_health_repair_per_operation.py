"""The repair part of `/health.operations` is PER OPERATION (release 3.10.0, R-1).

The block of an operation is the slice of the journal of the repair cycle by
its slot - never the global snapshot (D-32: "only its own state"), and the
sum of the blocks is the global snapshot of the counters.

The provider is scripted (httpx.MockTransport, one host per operation); no
network.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

import httpx
import pytest
from e2_baseline import DELIMITER, note_text

from app.config import get_settings
from app.services import repair_stats
from app.services.llm_client import ChatMeta, ChatResult
from app.services.operations import GENERATIVE_OPERATIONS, operations_health
from app.services.repair import repair
from app.services.round_journal import RoundJournal
from app.services.summary import SummaryService
from app.services.validators import ValidationContext, Verdict, Violation

SPLIT_HOST = "split.e2.local"
TITLE_HOST = "title.e2.local"

TEXT_A = note_text("1743", start=1000)
TEXT_B = note_text("2907", start=5000)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """The settings of the snapshot: own database, no background areas job."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "health.db"))
    monkeypatch.setenv("BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setenv("JOB_AREAS_ENABLED", "false")
    monkeypatch.setenv("SPLIT_BASE_URL", f"http://{SPLIT_HOST}:1")
    monkeypatch.setenv("TITLE_BASE_URL", f"http://{TITLE_HOST}:1")
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture(autouse=True)
def _clean_counters():
    """The counters are global - every test starts clean."""
    repair_stats.reset()
    yield
    repair_stats.reset()


def _meta(**over: object) -> ChatMeta:
    base: dict[str, object] = {
        "slot": "summarize",
        "provider": "ollama",
        "model": "m",
        "operation": "summarize",
        "model_type": "generation",
        "budget": 100,
        "budget_source": "context",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "reasoning_tokens": None,
        "had_thinking": False,
        "thinking_chars": 0,
        "finish_reason": "stop",
        "truncated": False,
        "duration_ms": 1000,
    }
    base.update(over)
    return ChatMeta(**base)  # type: ignore[arg-type]


def _run(operation: str, *, rounds: int = 1) -> None:
    """One job of the operation through the shared cycle (the writer path).

    `rounds` - the number of the rounds of the job: the first rounds are
    invalid (a violation), the last one is valid.
    """
    verdicts = [
        Verdict(
            (Violation("too_long", need=150, got=213 - 33 * index),),
            None,
            f"норма-{index}",
        )
        for index in range(rounds - 1)
    ] + [Verdict((), "выжимка", "выжимка")]

    def validator(answer: str, context: ValidationContext) -> Verdict:
        return verdicts.pop(0)

    repair(
        lambda pairs: ChatResult(content="выжимка", meta=_meta()),
        "sys",
        "user",
        validator,
        ValidationContext(operation=operation, contract="text"),
        operation=operation,
        job=f"job-{operation}",
        journal=RoundJournal(()),
    )


@dataclass
class _ScriptedProvider:
    """A scripted ollama-compatible provider: canned answers per operation."""

    answers: dict[str, list[str]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        operation = request.url.host.split(".")[0]
        self.calls[operation] = self.calls.get(operation, 0) + 1
        json.loads(request.content.decode("utf-8"))
        scripted = self.answers.get(operation) or [""]
        content = scripted[min(self.calls[operation] - 1, len(scripted) - 1)]
        return httpx.Response(
            200,
            json={
                "model": "scripted-e2",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 120,
                "eval_count": 40,
            },
        )


def test_two_operations_are_two_slices(settings) -> None:
    """R-1: the block of an operation is the slice of ITS slot - the counters
    of a neighbour never appear in it."""
    _run("summarize")
    _run("title")
    block = operations_health(settings)
    assert block["summarize"]["counters"]["repair_ok"] == 1
    assert block["title"]["counters"]["repair_ok"] == 1
    # The operations that worked nothing show the zeros.
    assert block["classify"]["counters"]["repair_ok"] == 0
    assert block["merge"]["counters"]["repair_ok"] == 0
    assert sum(block["classify"]["counters"].values()) == 0


def test_the_sum_of_the_blocks_is_the_global_snapshot(settings) -> None:
    """R-1: the sum of the blocks of the operations is the global snapshot -
    the global counters are the sum of the slices."""
    _run("summarize")
    _run("summarize", rounds=2)
    _run("title")
    _run("classify")
    global_snapshot = repair_stats.snapshot()
    total: Counter[str] = Counter()
    for operation in GENERATIVE_OPERATIONS:
        total.update(operations_health(settings)[operation]["counters"])
    assert total == Counter(global_snapshot["counters"])
    assert global_snapshot["jobs"] == 4
    assert global_snapshot["rounds"] == 5


def test_the_average_of_the_rounds_is_the_average_of_the_operation(settings) -> None:
    """R-1: the average of the rounds is the average of THAT operation."""
    _run("summarize")
    _run("summarize", rounds=3)
    _run("title")
    block = operations_health(settings)
    assert block["summarize"]["rounds_avg"] == 2.0
    assert block["title"]["rounds_avg"] == 1.0


def test_the_nested_title_of_a_split_counts_in_the_title(settings) -> None:
    """R-1: the nested title of a split source is counted in the `title`
    block - the key is the slot of the journal, not the breaker of the
    split (the known caveat of the breakers is not fixed here)."""
    provider = _ScriptedProvider(
        {"split": [f"{TEXT_A}\n{DELIMITER}\n{TEXT_B}"], "title": ["Сводка"]}
    )
    service = SummaryService(settings, transport=provider.transport)
    service.split(f"{TEXT_A}{TEXT_B}")
    block = operations_health(settings)
    # One split job and one title job per part.
    assert block["split"]["counters"]["repair_ok"] == 1
    assert block["title"]["counters"]["repair_ok"] == 2
    assert block["summarize"]["counters"]["repair_ok"] == 0


def test_the_defects_of_another_operation_are_not_shown(settings) -> None:
    """R-1: the defects under the summary are the violations of the summary
    itself - the violations of another operation stay in its own slice."""
    _run("summarize")
    repair_stats.note_defect("too_long", slot="summarize")
    repair_stats.note_defect("low_coverage", slot="title")
    block = operations_health(settings)
    assert block["summarize"]["defects"] == {"too_long": 1}
    assert "defects" not in block["title"]
    # The global counters keep the sum of the slices.
    assert repair_stats.snapshot()["defects"] == {
        "too_long": 1,
        "low_coverage": 1,
    }


def test_the_last_job_is_the_last_job_of_the_operation(settings) -> None:
    """R-1: the last job of the block is the last job of THAT operation."""
    _run("summarize")
    _run("title")
    block = operations_health(settings)
    assert block["summarize"]["rounds_last"] == 1
    assert block["title"]["rounds_last"] == 1
    assert block["merge"]["rounds_last"] == 0
    assert block["merge"]["last_repair_reason"] is None
    assert block["merge"]["last_repair_detail"] is None


def test_the_field_set_of_the_block_does_not_change(settings) -> None:
    """R-1: the set of the fields of the block is the same - only the values
    are the ones of the operation."""
    _run("summarize")
    entry = operations_health(settings)["summarize"]
    assert set(entry) >= {
        "counters",
        "rounds_avg",
        "rounds_last",
        "last_repair_reason",
        "last_repair_detail",
        "budget_mode",
        "budget_mode_reason",
        "context_tokens",
        "context_source",
        "max_rounds",
        "watchdog_sec",
        "defects",
    }


def test_the_health_read_is_idempotent(settings) -> None:
    """The read of the health does not change the slices."""
    _run("summarize")
    first = operations_health(settings)["summarize"]
    second = operations_health(settings)["summarize"]
    assert first == second
