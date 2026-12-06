"""The env names of the operations (release 3.10.0, LSBN-S-21).

Why this file. The slot layer of 3.9.0 had two modes: the `legacy` one, where
the slot GROUPS owned the env chain (one name per group), and the `operation`
one, where every operation owned its own env (`SUMMARIZE_MODEL`). Release
3.10.0 removes the choice: the groups are gone and every operation has its own
flat env (`<OP>_*`). There is nothing to choose any more — so this module is
NOT a mode detector any more; it is the one place that knows HOW an operation
is spelled in the environment.

The scripts of the contour (the gate, the fake hook, the acceptance runner,
the live tier, the ranking measurement) must not invent a second spelling of
the names — they take them from here.

Usage (as a command):

    python scripts/operation_env.py summarize   # the env prefix of the operation
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # a direct run `python scripts/operation_env.py`

from app.config import Settings  # noqa: E402
from app.services.llm_client import SlotSpec  # noqa: E402
from app.services.operations import OPERATION_NAMES  # noqa: E402

__all__ = ["OPERATION_NAMES", "effective_embed", "env_name", "env_prefix"]


def env_prefix(operation: str) -> str:
    """The env PREFIX that acts for the operation (`SUMMARIZE`, `EMBED`)."""
    return operation.upper()


def env_name(operation: str, field: str) -> str:
    """The env name that acts for the operation's field (`SUMMARIZE_MODEL`)."""
    return f"{env_prefix(operation)}_{field.upper()}"


def effective_embed(settings: Settings) -> tuple[str, str]:
    """The effective MODEL and ADDRESS of the `embed` operation.

    The same resolution the app uses (`SlotSpec.for_operation`): the values of
    the `EMBED_*` env of that operation.
    """
    spec, _sources = SlotSpec.for_operation("embed", settings)
    return spec.model, spec.base_url


def main(argv: list[str] | None = None) -> int:
    """Print the env prefix of an operation."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: operation_env.py <operation>", file=sys.stderr)
        return 2
    operation = args[0]
    if operation not in OPERATION_NAMES:
        print(f"unknown operation: {operation}", file=sys.stderr)
        return 2
    print(env_prefix(operation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
