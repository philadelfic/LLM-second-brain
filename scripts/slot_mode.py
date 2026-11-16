"""The mode of the slot layer for the acceptance scripts (release 3.10.0, LSBN-S-19).

Why this file. The scripts of the acceptance contour must work in BOTH modes of
the slot layer (release 3.9.0):

  * `legacy` — the slot GROUPS own the env chain and the breakers; the env that
    acts for an operation is the env of its group (`SUMMARY_MODEL` for the
    `summarize` operation, `EMBEDDING_MODEL` for the `embed` one);
  * `operation` — every OPERATION owns its env (`SUMMARIZE_MODEL`,
    `EMBED_MODEL`); the group env does not act at all.

The ONE source of truth is `slot_model(settings)`
(`app/services/operations.py`) — the same function the app uses. The scripts
must not invent a second way to tell the modes apart.

Release 3.10.0 (LSBN-S-21): the mode of the slot layer is a CONSTANT of the
app — the `legacy` mode is removed from the code, so `slot_model(settings)`
always answers `operation`. The scripts keep their own spelling of the old
mode until they are rewritten for the one mode (the step S-19d8).

Whose mode is it? The flag `SLOT_MODEL` is read from the environment of the
process that acts:

  * the LOCAL run (the live tier, the ranking measurement) — the env of the
    process itself: the settings of the app are built from it;
  * the CONTOUR (the hooks `scripts/slot_gate.sh`, `scripts/slot_fake.sh`) —
    the env of the running container: the contour is the thing the hook acts
    on, so the hook reads the flag from the container
    (`docker exec <container> printenv SLOT_MODEL`).

The settings here are built LENIENTLY: the app requires the group fields
(`EMBEDDING_BASE_URL`, `SUMMARY_BASE_URL`, `SUMMARY_MODEL`) in the `legacy`
mode and the always-required ones (`JUDGE_BASE_URL`, `JUDGE_MODEL`,
`MCP_AUTH_TOKEN`) in every mode — but a script that only asks "which mode is
it" must not fall over them (a contour in the `operation` mode has no group
fields at all).

Usage (as a command):

    python scripts/slot_mode.py            # the mode of this environment
    python scripts/slot_mode.py summarize  # the env prefix that acts for it
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # a direct run `python scripts/slot_mode.py`

from app.config import Settings  # noqa: E402
from app.services.llm_client import SlotSpec  # noqa: E402
from app.services.operations import (  # noqa: E402
    OPERATIONS,
    SLOT_MODEL_OPERATION,
    operation_mode,
    slot_model,
)

__all__ = [
    "SLOT_MODEL_OPERATION",
    "current_settings",
    "current_slot_model",
    "effective_embed",
    "env_name",
    "env_prefix",
    "slot_model_of",
]


def current_settings() -> Settings:
    """The settings of the current environment (the mode is what matters).

            The validation is skipped when the required fields are absent: the
            MODE must be readable even where the group fields are not set (the
            `operation` mode has no group fields at all).
    """
    try:
        return Settings()
    except Exception:  # noqa: BLE001 — any validation error means "not a full env"
        values = {
            name: "" for name, field in Settings.model_fields.items() if field.is_required()
        }
        # LSBN-S-21 (3.10.0): the mode is a constant of the app - there is no
        # `slot_model` field in the settings any more.
        return Settings.model_construct(**values)


def current_slot_model() -> str:
    """The mode of the slot layer of the current environment (`legacy`|`operation`)."""
    return slot_model(current_settings())


def slot_model_of(settings: Settings) -> str:
    """The mode of the slot layer of the given settings (the app's own flag)."""
    return slot_model(settings)


def env_prefix(operation: str, settings: Settings | None = None) -> str:
    """The env PREFIX that acts for the operation in the given mode.

            `operation` mode — the prefix of the operation itself (`SUMMARIZE`,
            `EMBED`, `STRUCTURE_JUDGE`);
            `legacy` mode — the prefix of the slot GROUP of the operation
            (`SUMMARY`, `EMBEDDING`, `JUDGE`).
    """
    settings = settings if settings is not None else current_settings()
    if operation_mode(settings):
        return operation.upper()
    group = OPERATIONS.get(operation, operation)
    return group.upper()


def env_name(operation: str, field: str, settings: Settings | None = None) -> str:
    """The env name that acts for the operation's field (`SUMMARIZE_MODEL` /
    `SUMMARY_MODEL`)."""
    return f"{env_prefix(operation, settings)}_{field.upper()}"


def effective_embed(settings: Settings) -> tuple[str, str]:
    """The effective MODEL and ADDRESS of the `embed` operation.

            The same resolution the app uses (`SlotSpec.for_operation`): in the
            `legacy` mode the embedding slot's values, in the `operation` mode
            the values of the `EMBED_*` env.
    """
    spec, _sources = SlotSpec.for_operation("embed", settings)
    return spec.model, spec.base_url


def main(argv: list[str] | None = None) -> int:
    """Print the mode of this environment (or the env prefix of an operation)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) > 1:
        print("usage: slot_mode.py [operation]", file=sys.stderr)
        return 2
    mode = current_slot_model()
    if not args:
        print(mode)
        return 0
    operation = args[0]
    if operation not in OPERATIONS and operation != "decision":
        print(f"unknown operation: {operation}", file=sys.stderr)
        return 2
    print(env_prefix(operation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
