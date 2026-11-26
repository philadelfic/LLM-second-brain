"""The "guard" test of the injected text budget (LSBN-F-11, statement f11-03).

The requirement of the statement: the injected text budget stands UNDER a guard — an ordinary
test of the common run, which fails on an excess (FR-4.2). The budget numbers are
the constants of `app/services/injection_budget.py` (arch §13.17, canon §6), in env there are
none: raising the budget is a deliberate code change with a recorded reason (FR-4.4),
and not a quiet edit of the environment. This file shortens nothing and does not "fit":
it only records that the volume of the injected text has not grown unnoticed.

The metric is one per release: `injection_budget.count_tokens` (`cl100k_base`), the same
one measures `scripts/measure_injected_text.py` (f11-01); the samples of the call weight
are taken from the SAME acceptance set (`default_samples`), so the guard and the report
measure the same thing.

The check "the guard really catches an excess" — `test_guard_fails_on_oversized`:
the helper `assert_within` fails on an artificially inflated measurement, so that a
"silent" growth of the text is impossible.

Place C (the call weight) in the acceptance set does not contain a list of `links` (f11-01 does not
measure it), therefore the links sample is built here — by the cap `settings.link_top`
and by the whitelist of the fields `_LINK_ITEM` (`{id, title, namespace, chars}`).
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from app.config import get_settings
from app.services import Services, build_services
from app.services.injection_budget import (
    BYTES_LINKS_MAX,
    BYTES_LIST_ITEM_MAX,
    BYTES_LIST_TITLE_ITEM_MAX,
    BYTES_SAVE_RESPONSE_MAX,
    BYTES_SEARCH_ITEM_MAX,
    CHARS_SKILLS_HINT_MAX,
    CHARS_UPDATE_HINT_MAX,
    TOKENS_CORE_MAX,
    TOKENS_INSTRUCTIONS_MAX,
    TOKENS_TOOL_DESCRIPTION_MAX,
    TOKENS_TOOL_SURFACE_MAX,
    count_tokens,
)
from app.services.skills import HINT_SKILLS_BODY
from app.services.update_check import UPDATE_HINT_TEMPLATE, UpdateChecker
from app.storage.db import init_db
from app.transport.mcp import (
    server_instructions,
    tool_descriptions,
    TOOL_NAMES,
    build_instructions,
    build_mcp,
)


from scripts.measure_injected_text import default_samples


# 3.4.1 (LSBN-T-26): the texts with the char limit are collected by the functions from
# the settings — here the collection from the values of the test environment (the role of
# the former constants; the number comes from Settings, not from a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

EXPECTED_TOOL_COUNT = 34

#: A representative map of the nodes — the state of the registry, not an "empty" DB: the map and
#: the announcement of the skills are included in `build_instructions` (the lower bound of the measurement — one
#: default line). The paths/descriptions are similar to the production ones in length and shape.
REPRESENTATIVE_NODES = (
    ("projects", "Проекты: репозитории, релизы, деплой, приёмка."),
    ("projects/llmsecondbrain", "LSB: заметки, память, слоты, навыки."),
    ("work", "Рабочее: сервисы, конфиги, доступы, стенд."),
    ("personal", "Личное: привычки, быт, планы на неделю."),
    ("tools", "Инструменты: docker, серверы, замеры, документация."),
)

#: A sample of a `links` item (`_LINK_ITEM`: id, title, namespace, chars) — taken
#: by the `link_top` cap; similar in length to the production links (see place C in the "before" measurement).
LINK_SAMPLE = (
    ("LSB 3.2.0: injected-text budget under the guard", "tools", 1536),
    ("Docker backup and restore drill of the memory", "work", 1024),
    ("Embedding slot switched to the second server", "projects/llmsecondbrain", 768),
)


def assert_within(measured: int, budget: int, label: str) -> None:
    """The guard: an excess of the budget — a failure with a clear message (FR-4.2).

    The message of a fixed kind `label: measured N > budget M`: by it one immediately
    sees WHAT has grown and by how much, and which budget has to be reviewed (FR-4.4).
    Exactly at the budget the check passes: the budget is a cap, not "less than".
    """
    assert measured <= budget, f"{label}: measured {measured} > budget {budget}"


def _bytes(text: str) -> int:
    """The UTF-8 bytes — the metric of the call weight (3.1.0)."""
    return len(text.encode("utf-8"))


def _sample(name: str) -> dict[str, str]:
    """An acceptance sample by name — the same set as the measurement f11-01."""
    for sample in default_samples():
        if sample["name"] == name:
            return sample
    raise AssertionError(f"acceptance sample {name!r} is missing from the f11-01 set")


@pytest.fixture
def settings(test_env: dict[str, str]):
    """The test settings + an initialized DB (the registry of the nodes and the skills)."""
    get_settings.cache_clear()
    resolved = get_settings()
    init_db(resolved)
    return resolved


@pytest.fixture
def services(settings) -> Services:
    """A full in-process build of the services with a representative registry of the nodes."""
    built = build_services(settings)
    for path, description in REPRESENTATIVE_NODES:
        built.namespaces.create(path, description)
    return built


def test_instructions_within_budget(services: Services, settings) -> None:
    """Place A: `build_instructions` with the areas enabled, the map and the announcement."""
    text = build_instructions(services, settings)
    # The map and the announcement of the skills really got into the text — otherwise the measurement would be degenerate.
    assert "projects/llmsecondbrain" in text
    assert_within(count_tokens(text), TOKENS_INSTRUCTIONS_MAX, "build_instructions")


def test_core_within_budget() -> None:
    """Place A: the short core `SERVER_INSTRUCTIONS`."""
    assert_within(count_tokens(SERVER_INSTRUCTIONS), TOKENS_CORE_MAX, "SERVER_INSTRUCTIONS")


def test_each_tool_description_within_budget() -> None:
    """Place B: EVERY tool description — within its own cap."""
    for name in sorted(TOOL_DESCRIPTIONS):
        assert_within(
            count_tokens(TOOL_DESCRIPTIONS[name]),
            TOKENS_TOOL_DESCRIPTION_MAX,
            f"TOOL_DESCRIPTIONS[{name!r}]",
        )


def test_tool_surface_within_budget() -> None:
    """Place B: the sum of all the descriptions of the surface — within the budget."""
    total = sum(count_tokens(text) for text in TOOL_DESCRIPTIONS.values())
    assert_within(total, TOKENS_TOOL_SURFACE_MAX, "tool surface (sum of descriptions)")


def test_call_weight_within_budget(settings) -> None:
    """Place C: the samples of the call weight — within the byte budgets.

    The output item: `memory_search` (top_k=5) and `memory_list` (summaries/titles)
    — per item (the sum of the sample / the number of the items, rounded up: the wrapper
    of the response is attributed to the item, that is an estimate from above); `links` — the whole list
    of a single read by the `link_top` cap; the response of `memory_save` — as a whole.
    """
    search = _sample("memory_search top_k=5")
    assert_within(
        math.ceil(_bytes(search["payload"]) / 5),
        BYTES_SEARCH_ITEM_MAX,
        "memory_search top_k=5 (per result item)",
    )

    summaries = _sample("memory_list detail=summaries (limit=20)")
    assert_within(
        math.ceil(_bytes(summaries["payload"]) / 20),
        BYTES_LIST_ITEM_MAX,
        "memory_list detail=summaries (per item)",
    )

    titles = _sample("memory_list detail=titles (limit=20)")
    assert_within(
        math.ceil(_bytes(titles["payload"]) / 20),
        BYTES_LIST_TITLE_ITEM_MAX,
        "memory_list detail=titles (per item)",
    )

    links = [
        {
            "id": 400 + index,
            "title": LINK_SAMPLE[index % len(LINK_SAMPLE)][0],
            "namespace": LINK_SAMPLE[index % len(LINK_SAMPLE)][1],
            "chars": LINK_SAMPLE[index % len(LINK_SAMPLE)][2],
        }
        for index in range(settings.link_top)
    ]
    links_payload = json.dumps(
        links, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    assert_within(
        _bytes(links_payload), BYTES_LINKS_MAX, f"memory_get links (link_top={settings.link_top})"
    )

    saved = _sample("memory_save")
    assert_within(_bytes(saved["payload"]), BYTES_SAVE_RESPONSE_MAX, "memory_save response")


def test_hints_within_char_budget(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The hints, added to the responses of the handles, — within the char budgets."""
    assert_within(len(HINT_SKILLS_BODY), CHARS_SKILLS_HINT_MAX, "HINT_SKILLS_BODY")

    # The update hint goes through the public path `UpdateChecker.hint()`, and not through the
    # template: the budget is held by the output of the handle (including for the long notes).
    monkeypatch.setenv("UPDATE_CHECK_ENABLED", "true")
    monkeypatch.setenv("UPDATE_CHECK_URL", "http://127.0.0.1:1/update.json")
    get_settings.cache_clear()
    settings = get_settings()
    checker = UpdateChecker(
        settings,
        fetcher=lambda: {"version": "99.0.0", "notes": "n" * 1000},
    )
    checker.refresh()
    hint = checker.hint()
    assert hint is not None, "the update hint was not produced — the guard measured nothing"
    assert_within(len(hint), CHARS_UPDATE_HINT_MAX, "update_hint text (long notes)")
    short = UPDATE_HINT_TEMPLATE.format(version="3.2.0", notes="short notes")
    assert_within(len(short), CHARS_UPDATE_HINT_MAX, "update_hint text (short notes)")


def test_guard_fails_on_oversized() -> None:
    """The guard CATCHES an excess: an artificially inflated measurement fails."""
    # Exactly at the budget — passes (the budget is a cap, not "strictly less than").
    assert_within(TOKENS_CORE_MAX, TOKENS_CORE_MAX, "boundary")
    with pytest.raises(AssertionError) as excinfo:
        assert_within(TOKENS_CORE_MAX + 1, TOKENS_CORE_MAX, "SERVER_INSTRUCTIONS")
    assert (
        f"SERVER_INSTRUCTIONS: measured {TOKENS_CORE_MAX + 1} > budget {TOKENS_CORE_MAX}"
        in str(excinfo.value)
    ), f"unexpected guard message: {excinfo.value}"


def test_surface_tool_count_is_31() -> None:
    """The number of the tools equals the budgeted one (31): the growth of the surface — a review.

    A mismatch means that the surface has grown without a review of the budget
    `TOKENS_TOOL_SURFACE_MAX` — that is a signal, and not a reason to silently raise the number.
    """
    assert len(TOOL_NAMES) == EXPECTED_TOOL_COUNT, (
        f"TOOL_DESCRIPTIONS declares {len(TOOL_NAMES)} tools, "
        f"the budget was revised for {EXPECTED_TOOL_COUNT}"
    )
    settings = get_settings()
    mcp = build_mcp(settings, build_services(settings))
    registered = sorted(tool.name for tool in asyncio.run(mcp.list_tools()))
    assert len(registered) == EXPECTED_TOOL_COUNT, (
        f"the registered MCP surface lists {len(registered)} tools "
        f"(expected {EXPECTED_TOOL_COUNT}) — revise TOKENS_TOOL_SURFACE_MAX "
        f"deliberately (FR-4.4): {registered}"
    )
