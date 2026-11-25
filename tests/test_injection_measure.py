"""Injected-text measurement tests (LSBN-F-11, spec f11-01).

The methodology is the only one for the release: `scripts/measure_injected_text.py` measures
three places (A — connection static, B — tool descriptions with schemas,
C — call weight over answer samples) in characters and `tiktoken
cl100k_base` tokens; the token counter is project-wide — `app.services.injection_budget`.

The tests check the STRUCTURE and reproducibility of the measurement, not concrete numbers:
the numbers depend on the state of the texts (`f11-02` shortens them) and live in
`release/3.2.0/acceptance/injected-text-before.*`. The test environment is
shared (`tests/conftest.py`): the required env is set, the DB is in a temporary
folder, the production DB is never opened.
"""

from __future__ import annotations

import asyncio
import json

import tiktoken

from app.config import get_settings
from app.services import build_services
from app.services.injection_budget import count_tokens
from app.transport.mcp import build_mcp
from scripts.measure_injected_text import collect_measurement, render_markdown

# Surface of blocks 1–5 (arch §7.1): 31 tools; block 6 adds no new handles,
# so the number below is the lower bound of the measurement, not a dogma: the test
# requires that no registered tool be lost from the measurement.
EXPECTED_TOOL_FLOOR = 31


def _registered_tool_names() -> list[str]:
    """Tools actually registered in the MCP build under these settings."""
    settings = get_settings()
    mcp = build_mcp(settings, build_services(settings))
    return sorted(tool.name for tool in asyncio.run(mcp.list_tools()))


def test_count_tokens_matches_tiktoken() -> None:
    """`count_tokens` — exactly `len(cl100k_base.encode(text))`, empty string → 0."""
    encoding = tiktoken.get_encoding("cl100k_base")
    for text in (
        "",
        "a",
        "Привет, мир!",
        "memory_search — единственная точка поиска по смыслу.\n",
        "LSB 3.1.0: слот эмбеддингов переключён на mainsrv .109 (в 2 раза быстрее).",
    ):
        assert count_tokens(text) == len(encoding.encode(text))
    assert count_tokens("") == 0


def test_measure_covers_three_places() -> None:
    """The measurement contains non-empty A/B/C places with characters and tokens."""
    data = collect_measurement(phase="before")

    assert data["phase"] == "before"
    assert data["metric"]["encoder"] == "cl100k_base"

    place_a = data["place_a"]
    assert place_a["total"]["chars"] > 0
    assert place_a["total"]["tokens"] > 0
    # Breakdown of instruction terms: base, namespace rules, map,
    # skill announce, logs section, lifetime line.
    assert len(place_a["components"]) >= 5
    assert place_a["components"][0]["block"] == "SERVER_INSTRUCTIONS"

    place_b = data["place_b"]
    assert place_b["tool_count"] == len(place_b["tools"]) > 0
    assert place_b["total_block"]["tokens"] > 0
    assert place_b["total_description"]["tokens"] > 0

    place_c = data["place_c"]
    assert place_c["samples"], "место C пусто: образцы ответов не собраны"
    assert place_c["total"]["tokens"] > 0
    assert all(sample["name"] for sample in place_c["samples"])


def test_measure_deterministic() -> None:
    """Two runs on the same input give identical JSON (no time in the metrics)."""
    first = collect_measurement(phase="before")
    second = collect_measurement(phase="before")
    def dump(data: dict) -> str:
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    assert dump(first) == dump(second)


def test_measure_reports_all_tools() -> None:
    """Place B covers all registered tools of the surface."""
    registered = _registered_tool_names()
    assert len(registered) >= EXPECTED_TOOL_FLOOR

    measured = [tool["name"] for tool in collect_measurement(phase="before")["place_b"]["tools"]]
    assert sorted(measured) == registered


def test_markdown_table_has_required_columns() -> None:
    """Markdown report — a table "place, block, chars, tokens, comment"."""
    markdown = render_markdown(collect_measurement(phase="before"))
    assert "| Место | Блок | Символы | Токены | Комментарий |" in markdown
    assert "A" in markdown and "B" in markdown and "C" in markdown
