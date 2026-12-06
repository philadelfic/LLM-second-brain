"""The layering of `observability` (I-1, design §2.2 fact 1 / §4.1).

`observability` is a LEAF: it imports nothing from `app` at import time. The
greedy `app/services/__init__.py` loads every service on any `app.services.*`
import, so a module-level import of the operation registry here would close a
cycle for the waves 2-3 (services -> repair -> round_journal -> observability).
The registry is read lazily (`OPERATION_API_KEY_FIELDS`, `secret_values`).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OBSERVABILITY = ROOT / "app" / "observability.py"


def _module_level_app_imports(tree: ast.Module) -> list[str]:
    """The `app.*` modules imported at the TOP level of the module."""
    found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "app":
                found.append(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "app":
                    found.append(alias.name)
    return found


def test_observability_has_no_module_level_import_from_app() -> None:
    """A module-level `app.*` import in `observability` breaks the leaf."""
    tree = ast.parse(
        OBSERVABILITY.read_text(encoding="utf-8"), filename=str(OBSERVABILITY)
    )
    assert _module_level_app_imports(tree) == []


def test_import_of_observability_does_not_load_the_services() -> None:
    """A fresh interpreter: `import app.observability` pulls no `app.services.*`."""
    code = (
        "import json, sys\n"
        "import app.observability\n"
        "print(json.dumps({\n"
        "    'file': app.observability.__file__,\n"
        "    'services': sorted(\n"
        "        name for name in sys.modules if name.startswith('app.services')\n"
        "    ),\n"
        "}))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    # `app` must resolve to this worktree, not to the editable install in `dev`.
    assert Path(payload["file"]).resolve().is_relative_to(ROOT)
    assert payload["services"] == []
