"""Observability (NFR-4): JSON logs to stdout + tool-call instrumentation.

Key decisions:
- **One JSON per line** — docker logs / journalctl parsing without regexp:
  `JsonFormatter` serializes a LogRecord into `{"ts", "level", "logger",
  "message", ...}`; arbitrary fields (event, tool, latency_ms, ...) arrive
  via `extra=`.
- **stdout, not stderr**: the logs are collected together with the process's
  regular output (`docker logs`). `setup_logging` hangs a JSON handler on the
  root logger (idempotent — create_app runs on every test/restart) — own and
  library records share one format.
- **uvicorn** — the same format: `uvicorn_log_config` replaces the branded
  colored logs with JSON (access/error/default) so the process stdout is
  fully parseable.
- **Privacy (NFR-4)**: note content is NEVER logged in the main flow —
  `log_tool_call` takes aggregates only (the result count, the `note_chars`
  text length, ids, flags); search queries get a `preview` cut to 80
  characters (a query, not a note). The uvicorn access log is a second
  channel: `AccessQueryTruncate` cuts the query part of full_path to the same
  80 characters so a full query string never reaches the JSON log.
  **One exception**: the journal of the repair rounds (channel `app.rounds`,
  spec 6.10) carries the full texts of the sources and the answers — that is
  its purpose; the secrets are masked there (`mask_secrets`), the note content
  is not. The channel is separate: it never reaches the main stream.
- **Leaf**: this module imports nothing from `app` at import time — the
  registry of the operations is read lazily (`OPERATION_API_KEY_FIELDS`), so
  the leaf modules stand without import cycles.

`latency_ms` — `perf_counter()` (monotonic clock, not wall time).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime

# The application logger: app.* children and the root — one JSON stdout flow.
APP_LOGGER = "app"

# The channel of the rounds (spec 6.10): the journal of the repair rounds.
# The channel is SEPARATE: its records do NOT go into the main stream.
ROUNDS_LOGGER = "app.rounds"

# NFR-4: query texts — the first 80 characters (notes are not logged at all).
QUERY_PREVIEW_CHARS = 80

# Standard LogRecord attributes never reach the JSON as "extra" — otherwise
# formatException fields and service content would clutter the line.
_RESERVED_FIELDS = frozenset(
    {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "taskName", "message", "asctime",
        # uvicorn puts a colored copy of message into extra — noise in JSON.
        "color_message",
    }
)


class AccessQueryTruncate(logging.Filter):
    """Cuts the query part of full_path in uvicorn.access to QUERY_PREVIEW_CHARS.

    uvicorn.access puts the tuple
    `(client_addr, method, full_path, http_version, status)` into record.args;
    full_path may carry the full query string. NFR-4 requires query previews
    of at most 80 characters — only the query is cut, the path is kept.
    Records without a query (or non-access ones) are untouched.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 3:
            return True
        full_path = args[2]
        if not isinstance(full_path, str) or "?" not in full_path:
            return True
        path, _, query = full_path.partition("?")
        if len(query) <= QUERY_PREVIEW_CHARS:
            return True
        record.args = args[:2] + (f"{path}?{query[:QUERY_PREVIEW_CHARS]}",) + args[3:]
        return True


class JsonFormatter(logging.Formatter):
    """Every record — one JSON line (ts/level/logger/message + extra)."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC)
        payload: dict[str, object] = {
            "ts": timestamp.isoformat(timespec="milliseconds").replace(
                "+00:00", "Z"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key.startswith("_") or key in _RESERVED_FIELDS or key in payload:
                continue
            payload[key] = value
        if record.exc_info is not None:
            payload["exception"] = self.formatException(record.exc_info)
        # ensure_ascii=False: the log stays readable OUTSIDE; docker logs have
        # no encoding other than UTF-8. JSON garbage from foreign extra objects
        # is not hidden: serialization must fail loudly, not silently trim.
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(
    level: str,
    log_file: str | None = None,
    max_bytes: int = 50_000_000,
    backups: int = 5,
) -> None:
    """Point the root logger at JSON stdout (idempotent).

    Repeated calls (pytest builds an application per test) do not duplicate
    the handler and do not lower the level below the existing configuration —
    they just set it to the given one.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not getattr(root, "_second_brain_json_handler", False):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
        root._second_brain_json_handler = True  # type: ignore[attr-defined]
    # 12.11.2026: the same JSON into a rotating file. `docker logs` lives only as
    # long as the container, and every deploy recreates it — the analysis of the
    # split (and of any failure) needs history that survives restarts.
    if log_file and not getattr(root, "_second_brain_file_handler", False):
        from logging.handlers import RotatingFileHandler
        from pathlib import Path

        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
        )
        file_handler.setFormatter(JsonFormatter())
        root.addHandler(file_handler)
        root._second_brain_file_handler = True  # type: ignore[attr-defined]
    # The channel of the rounds (spec 6.10) — its own flow, out of the main one.
    _setup_rounds_channel(level, log_file, max_bytes, backups)


def _setup_rounds_channel(
    level: str,
    log_file: str | None,
    max_bytes: int,
    backups: int,
) -> None:
    """The channel `app.rounds` (spec 6.10): its own handler, no propagation.

    The records of the rounds do NOT go into the main stream: the logger does
    not propagate to the root. With `LOG_FILE` — a rotating file NEXT TO it
    with the same parameters (`LOG_MAX_BYTES` 50 MB, `LOG_BACKUPS` 5 — up to
    250 MB); otherwise — stdout with the same JSON format.
    """
    logger = logging.getLogger(ROUNDS_LOGGER)
    logger.setLevel(level)
    # The main flow must not see the records of the rounds.
    logger.propagate = False
    if getattr(logger, "_second_brain_rounds_handler", False):
        return
    if log_file:
        from logging.handlers import RotatingFileHandler
        from pathlib import Path

        path = Path(log_file)
        rounds_file = path.with_name(f"{path.stem}.rounds{path.suffix}")
        rounds_file.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            rounds_file, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
        )
    else:
        handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger._second_brain_rounds_handler = True  # type: ignore[attr-defined]


# The secrets of the OPERATIONS that must never reach a journal text (LSBN-S-21,
# 3.10.0). The group keys (`embedding_api_key`, `summary_api_key`) are GONE with
# the group layer — the keys that act are the keys of the operations, so the
# mask covers EVERY `<OP>_API_KEY`. A key that leaks into an error text is a
# leaked credential: the mask is the last line before the journal.
# The list is built from the REGISTRY: a new operation is masked automatically
# (a hand-written list would miss it — the key would reach the journal).
# The REGISTRY is read LAZILY: a module-level import of `app.services.*` would
# stop this module from being a leaf and close an import cycle for the waves
# 2-3 (§4.1 of the design: services -> repair -> round_journal -> observability).


def _operation_api_key_fields() -> tuple[str, ...]:
    """The `<OP>_API_KEY` fields of the operations — read from the registry now."""
    from app.services.operations import OPERATION_REGISTRY

    return tuple(f"{name}_api_key" for name in OPERATION_REGISTRY)


def __getattr__(name: str) -> object:
    """`OPERATION_API_KEY_FIELDS` on demand — the module stays a leaf.

    The name is kept public and importable (`from app.observability import
    OPERATION_API_KEY_FIELDS`): the first access builds the tuple from the
    registry and caches it in the module globals.
    """
    if name == "OPERATION_API_KEY_FIELDS":
        fields = _operation_api_key_fields()
        globals()["OPERATION_API_KEY_FIELDS"] = fields
        return fields
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def secret_values(settings: object) -> tuple[str, ...]:
    """The secret values of the settings: the API keys of the OPERATIONS and the
    MCP token. The values are trimmed — the mask acts on the trimmed key.
    """
    raw = [
        getattr(settings, field, None) or "" for field in _operation_api_key_fields()
    ]
    raw.append(getattr(settings, "mcp_auth_token", None) or "")
    return tuple(str(value).strip() for value in raw if value and value.strip())


def mask_secrets(text: str, secrets: Iterable[str]) -> str:
    """The text with the secrets masked (4 chars + `***`) — WITHOUT truncation.

    The mask is a pure function: the cut to the 160 characters is the business
    of the caller (`worker._mask_detail`), and the journal of the rounds
    (spec 6.10) needs the whole text — only the secret is cut.
    """
    if not text:
        return text
    masked = str(text)
    for secret in secrets:
        secret = str(secret).strip()
        if secret and secret in masked:
            masked = masked.replace(secret, secret[:4] + "***")
    return masked


def uvicorn_log_config(level: str) -> dict[str, object]:
    """A dictConfig for uvicorn.run: access/error in the same JSON format.

    `access` — the full HTTP request (path/status/latency), `error` —
    lifecycle errors and the application. Both go to stdout (docker logs).
    """
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {"()": f"{__name__}.JsonFormatter"},
        },
        "filters": {
            "access_query_truncate": {"()": f"{__name__}.AccessQueryTruncate"},
        },
        "handlers": {
            "stdout": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "filters": ["access_query_truncate"],
                "stream": "ext://sys.stdout",
            },
        },
        "loggers": {
            "uvicorn": {
                "handlers": ["stdout"],
                "level": level,
                "propagate": False,
            },
            # error/loggers inherit the uvicorn handler (propagate=True).
            "uvicorn.error": {"level": level},
            # access — its own handler: does not disturb error levels,
            # is switched off by LOG_LEVEL (for example, WARNING).
            "uvicorn.access": {
                "handlers": ["stdout"],
                "level": level,
                "propagate": False,
            },
        },
    }


def preview(text: str, limit: int = QUERY_PREVIEW_CHARS) -> str:
    """The first `limit` characters of a query (NFR-4: 80) — no suffix gluing."""
    return text[:limit]


def log_tool_call(tool: str, started: float, **fields: object) -> None:
    """The `tool_call` event (NFR-4): latency + result fields.

    Latency — from `started` (perf_counter) to the log write; the enrichment
    values (results / query / id / flags) come from the transport layer —
    already stripped of note content.
    """
    logging.getLogger(APP_LOGGER).info(
        "tool call",
        extra={
            "event": "tool_call",
            "tool": tool,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            **fields,
        },
    )