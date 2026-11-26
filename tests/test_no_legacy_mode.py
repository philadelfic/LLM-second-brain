"""There is no trace of the mode of the slot layer in the code (3.10.0).

Why this file. The mode of the slot layer was a CHOICE (`SLOT_MODEL=legacy` or
`SLOT_MODEL=operation`) until release 3.10.0: the groups and the operations
were two spellings of the same thing. The release removes the choice — one
form, the operation's own. The guard below keeps it that way: it looks for the
TRACES OF THE MODE, not for the word "legacy" (the budget label `"legacy"`,
the old database, the name of an old test — those are other things).

What it looks for:

  * the removed flag `SLOT_MODEL` — in the app only in the places that speak
    ABOUT the removal (the loud refusal of the startup, the list of the removed
    env names, the constant of the mode); in the scripts nowhere; in the tests
    only where the refusal of the flag is checked — a test never SETS the flag
    to choose a mode;
  * the mode helper `slot_model(` — in the scripts nowhere; in the app only
    where the CONSTANT of the one mode lives;
  * the helpers of the old slot GROUPS (`for_summary`, `for_judge`,
    `for_embedding`, `legacy_slot`) — nowhere;
  * a quoted mode literal (`"legacy"`) — only the budget source of the app.

Two rules of the comparison:

  * by CODE, not by the prose: the comments and the docstrings do not decide —
    a word in a comment is not a trace of the mode;
  * by the files of the REPOSITORY: a local file outside git (the operator's
    `docker-compose.override.yml`, the local `scripts/run_live_tests.env`) is
    not the code of the release — the guard must pass in a clean checkout.
"""

from __future__ import annotations

import io
import pathlib
import re
import tokenize

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = REPO_ROOT / "app"
SCRIPTS = REPO_ROOT / "scripts"
TESTS = REPO_ROOT / "tests"

#: The helpers of the removed groups.
GROUP_HELPERS = ("legacy_slot", "for_summary", "for_judge", "for_embedding")

#: The env names of the old slot GROUPS — they are not read any more.
GROUP_ENV_NAMES = (
    "EMBEDDING_PROVIDER", "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL", "SUMMARY_PROVIDER", "SUMMARY_BASE_URL",
    "SUMMARY_API_KEY", "SUMMARY_MODEL", "SUMMARY_MODEL_TYPE", "SUMMARY_THINK",
    "SUMMARY_NUM_PREDICT", "SUMMARY_TIMEOUT_SEC", "SUMMARY_CONTEXT_TOKENS",
)

#: The files of the app that speak ABOUT the removed flag: the loud refusal of
#: the startup (`main.py`), the list of the removed env names and the constant
#: of the mode (`operations.py`), the local copy of that constant
#: (`slot_budget.py`).
APP_FLAG_ALLOWED = {"main.py", "operations.py", "slot_budget.py"}

#: The files of the app that hold the mode CONSTANT (`slot_model()`): its
#: definition and its one reader (the health form).
APP_MODE_CONSTANT_ALLOWED = {"services/operations.py", "transport/rest.py"}

#: The test that sets the removed flag ON PURPOSE — it checks that the contour
#: refuses it at the startup.
TESTS_FLAG_SET_ALLOWED = {"test_startup_check.py"}

#: The tests that read the mode CONSTANT (`slot_model()`) — they assert that
#: the mode is one, they do not choose it.
TESTS_MODE_CONSTANT_ALLOWED = {
    "test_acceptance_scenarios.py",
    "test_slot_fingerprint.py",
}


def _python_files(root: pathlib.Path) -> list[pathlib.Path]:
    """The python files of a directory (the caches are not code)."""
    return sorted(
        path for path in root.rglob("*.py") if "__pycache__" not in path.parts
    )


def _shell_files(root: pathlib.Path) -> list[pathlib.Path]:
    """The shell files of a directory."""
    return sorted(
        path for path in root.rglob("*.sh") if "__pycache__" not in path.parts
    )


def _tokens_of_python(path: pathlib.Path) -> list[tokenize.TokenInfo]:
    """The tokens of a python file — the comments are not among them."""
    source = path.read_text(encoding="utf-8")
    return list(tokenize.generate_tokens(io.StringIO(source).readline))


def _code_of_python(path: pathlib.Path) -> tuple[set[str], set[str]]:
    """The CODE of a python file: (the identifiers, the string literals).

    The comments and the docstrings are not code — a word in a comment is not
    a trace of the mode. (The tokenizer is used, not the parser: the parser
    would compile the file and report the escape sequences of its docstrings.)
    """
    names: set[str] = set()
    literals: set[str] = set()
    for token in _tokens_of_python(path):
        if token.type == tokenize.NAME:
            names.add(token.string)
        elif token.type == tokenize.STRING:
            literals.add(token.string.strip("\"'"))
    return names, literals


def _code_of_shell(path: pathlib.Path) -> str:
    """The code of a shell file — the comments are cut off."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        lines.append(line.split("#", 1)[0])
    return "\n".join(lines)


def _sets_the_flag(path: pathlib.Path) -> bool:
    """Whether the code of a test SETS the removed flag (a choice of a mode).

    The two forms of a choice: `monkeypatch.setenv("SLOT_MODEL", ...)` and
    `os.environ["SLOT_MODEL"] = ...`.
    """
    for token in _tokens_of_python(path):
        if token.type != tokenize.STRING:
            continue
        if token.string.strip("\"'") != "SLOT_MODEL":
            continue
        # The line of the literal: the call that sets the flag is on it.
        line = token.line
        if "setenv" in line or "environ" in line:
            return True
    return False


def test_the_scripts_do_not_choose_a_mode() -> None:
    """The scripts of the contour: no flag, no mode helper, no group helper.

    The scripts of the contour (the gate, the fake hook, the acceptance
    runner, the live tier, the ranking measurement) stand between the operator
    and the model — they must not choose a mode and must not speak the names
    of the old slot GROUPS.
    """
    for path in _python_files(SCRIPTS) + _shell_files(SCRIPTS):
        if path.suffix == ".py":
            names, literals = _code_of_python(path)
            code = "\n".join(sorted(names | literals))
        else:
            code = _code_of_shell(path)
        assert "SLOT_MODEL" not in code, path
        assert "slot_model" not in code, path
        for helper in GROUP_HELPERS:
            assert helper not in code, (path, helper)
        for env_name in GROUP_ENV_NAMES:
            assert env_name not in code, (path, env_name)


def test_the_app_has_no_choosable_mode() -> None:
    """The app: the flag and the mode constant only where they are spoken about.

    The mode is a CONSTANT (`operation`); the flag is accepted and ignored
    (a value other than `operation` is a fatal refusal at the startup).
    """
    for path in _python_files(APP):
        rel = path.relative_to(APP).as_posix()
        names, literals = _code_of_python(path)
        if "SLOT_MODEL" in names or "SLOT_MODEL" in literals:
            assert path.name in APP_FLAG_ALLOWED, rel
        if "slot_model" in names:
            assert rel in APP_MODE_CONSTANT_ALLOWED, rel
        for helper in GROUP_HELPERS:
            assert helper not in names, (rel, helper)
        # A quoted mode literal is only the budget source — a word in a comment
        # is not a trace of the mode.
        for token in _tokens_of_python(path):
            if token.type != tokenize.STRING:
                continue
            if token.string.strip("\"'") != "legacy":
                continue
            line = token.line
            assert "SOURCE_LEGACY" in line or "budget_source" in line, (
                rel, line,
            )


def test_the_tests_do_not_choose_a_mode() -> None:
    """The tests: the mode is one — no test chooses it.

    A test may NAME the removed flag (the guard of the removal itself, the
    refusal at the startup), but it never SETS it to choose a mode. The mode
    CONSTANT may be read (the tests that assert the mode is one).
    """
    for path in _python_files(TESTS):
        rel = path.relative_to(REPO_ROOT).as_posix()
        names, _literals = _code_of_python(path)
        for helper in GROUP_HELPERS:
            assert helper not in names, (rel, helper)
        if "slot_model" in names:
            assert path.name in TESTS_MODE_CONSTANT_ALLOWED, rel
        if _sets_the_flag(path):
            assert path.name in TESTS_FLAG_SET_ALLOWED, rel


def test_the_compose_has_neither_the_flag_nor_a_group_env() -> None:
    """The reference compose of the repository stands on the operation names.

    Only the TRACKED compose file is checked: the operator's
    `docker-compose.override.yml` lives outside git (it holds the secrets of
    the contour) — the guard must pass in a clean checkout.
    """
    text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "SLOT_MODEL" not in text
    for env_name in GROUP_ENV_NAMES:
        assert env_name not in text, env_name


def test_the_docs_describe_the_one_mode() -> None:
    """`docs/CONFIG.md` describes the one mode and the table of the transition."""
    text = (REPO_ROOT / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    # The flag may be NAMED (the table of the transition) but it is not a
    # setting of the contour any more.
    assert not re.search(r"^\s*SLOT_MODEL\s*[:=]", text, re.MULTILINE)
    assert "3.10.0" in text
    assert "SUMMARIZE_MODEL" in text
    assert "EMBED_MODEL" in text
