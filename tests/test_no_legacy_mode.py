"""There is no trace of the mode of the slot layer in the code (3.10.0).

Why this file. The mode of the slot layer was a CHOICE (`SLOT_MODEL=legacy` or
`SLOT_MODEL=operation`) until release 3.10.0: the groups and the operations
were two spellings of the same thing. The release removes the choice — one
form, the operation's own. The guard below keeps it that way: it looks for the
TRACES OF THE MODE, not for the word "legacy" (the budget label `"legacy"`,
the old database, the name of an old test — those are other things).

What it looks for:

  * the removed flag `SLOT_MODEL` and the mode helper `slot_model(` in the
    scripts — the scripts must not choose a mode (the app has one);
  * the flag in the app — it is allowed in exactly the two places that speak
    ABOUT the removed flag: the loud refusal of the startup and the list of
    the removed env names;
  * the group helpers (`for_summary`, `for_judge`, `for_embedding`,
    `legacy_slot`) — the groups are gone;
  * the env names of the old slot GROUPS in the scripts and in the compose —
    the contour stands on the operation names;
  * a quoted mode literal (`"legacy"`) in the app — the mode is not chosen
    anywhere.
"""

from __future__ import annotations

import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = REPO_ROOT / "app"
SCRIPTS = REPO_ROOT / "scripts"

# The helpers of the removed groups.
GROUP_HELPERS = ("legacy_slot", "for_summary", "for_judge", "for_embedding")

# The env names of the old slot GROUPS — they are not read any more.
GROUP_ENV_NAMES = (
    "EMBEDDING_PROVIDER", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL", "SUMMARY_PROVIDER", "SUMMARY_BASE_URL",
    "SUMMARY_API_KEY", "SUMMARY_MODEL", "SUMMARY_MODEL_TYPE", "SUMMARY_THINK",
    "SUMMARY_NUM_PREDICT", "SUMMARY_TIMEOUT_SEC", "SUMMARY_CONTEXT_TOKENS",
)

# The places of the app that speak ABOUT the removed flag: the loud refusal of
# the startup (`main.py`), the list of the removed env names and the constant
# of the mode (`operations.py`), the local copy of that constant
# (`slot_budget.py`).
APP_FLAG_ALLOWED = {"main.py", "operations.py", "slot_budget.py"}


def _script_files() -> list[pathlib.Path]:
    """The scripts of the contour — the python, the shell and the env ones."""
    found: list[pathlib.Path] = []
    for pattern in ("*.py", "*.sh", "*.env"):
        found.extend(
            path for path in SCRIPTS.rglob(pattern)
            if "__pycache__" not in path.parts
        )
    return sorted(found)


def _files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(
        path for path in root.rglob("*.py") if "__pycache__" not in path.parts
    )


def test_the_scripts_do_not_choose_a_mode() -> None:
    """No script reads the removed flag or asks the app for a mode."""
    for path in _files(SCRIPTS):
        text = path.read_text(encoding="utf-8")
        assert "SLOT_MODEL" not in text, path
        assert "slot_model(" not in text, path


def test_the_app_has_no_choosable_mode() -> None:
    """The flag survives only in the places that speak about its removal."""
    for path in _files(APP):
        text = path.read_text(encoding="utf-8")
        if "SLOT_MODEL" in text:
            assert path.name in APP_FLAG_ALLOWED, path
        for helper in GROUP_HELPERS:
            assert helper not in text, (path, helper)
        # A mode is not chosen anywhere: the literal "legacy" is not a value.
        # (The budget SOURCE label "legacy" is another thing — it is not a
        # mode, and it is not warned about.)
        for line in text.splitlines():
            if not re.search(r"[\"']legacy[\"']", line):
                continue
            assert ("SOURCE_LEGACY" in line or "budget_source" in line), (path, line)


def test_no_script_names_the_env_of_a_group() -> None:
    """The scripts of the contour address the operations — no group env name.

    The scripts of the acceptance contour (the gate, the fake hook, the
    acceptance runner, the live tier, the ranking measurement) are the ones
    that stand between the operator and the model — they must speak only the
    names of the operations.
    """
    for path in _script_files():
        text = path.read_text(encoding="utf-8")
        for env_name in GROUP_ENV_NAMES:
            assert env_name not in text, (path, env_name)


def test_the_compose_has_neither_the_flag_nor_a_group_env() -> None:
    """The reference compose stands on the operation names."""
    for name in ("docker-compose.yml", "docker-compose.override.yml"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert "SLOT_MODEL" not in text, name
        for env_name in GROUP_ENV_NAMES:
            assert env_name not in text, (name, env_name)


def test_the_docs_describe_the_one_mode() -> None:
    """`docs/CONFIG.md` describes the one mode and the table of the transition."""
    text = (REPO_ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    # The flag may be NAMED (the table of the transition) but it is not a
    # setting of the contour any more.
    assert not re.search(r"^\s*SLOT_MODEL\s*[:=]", text, re.MULTILINE)
    assert "3.10.0" in text
    assert "SUMMARIZE_MODEL" in text
    assert "EMBED_MODEL" in text
