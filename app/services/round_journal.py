"""The journal of the rounds (release 3.10.0, P-24, LSBN-F-42).

The channel `app.rounds` (spec 6.10): the records of the repair loop — the
start of the job, one record per round, the result of the job. The channel is
SEPARATE from the main flow of the application: the records do not go into the
root logger (the channel is configured in `observability.setup_logging`).

What the records hold:

- `repair_job` — the beginning of the job: the operation, the model, the budget
  mode, the number of rounds and the SOURCES (the number of the characters, the
  sha256 and the full text of every source);
- `repair_round` — a round: the request (the tokens, the sent budget, the
  deadline), the answer (the finish reason, the counters, the wall time, the
  text) and the verdict (the violations, `ok` or `null` — no verdict), the
  claim, the numbers of the parts, the progress and the parts the claim did not
  name;
- `repair_result` — the end of the job: the number of the rounds, the outcome,
  the reason of the stop, the last violation with its numbers, the watchdog, the
  sign of the save and the carrier of the quarantine.

The text fields pass the mask of the secrets — WITHOUT the cut to 160
characters (that cut is the business of `worker._mask_detail`): the operator
must see the whole answer, and the secret must not be visible in it.

The history of the rounds is NOT written into the database: the "journal" here
is the journal of the application (`logging`), not the area `assistant_logs` of
the service.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from app.observability import _RESERVED_FIELDS, ROUNDS_LOGGER, mask_secrets
from app.services import repair_stats

#: The events of the journal (spec 6.10).
JOB_EVENT = "repair_job"
ROUND_EVENT = "repair_round"
RESULT_EVENT = "repair_result"

#: The names an `extra` key must not take: a `LogRecord` (or the JSON formatter)
#: already owns them — `logger.info()` would crash with `KeyError: Attempt to
#: overwrite 'message' in LogRecord`, and `ts`/`level`/`logger` would be
#: silently dropped by the formatter.
_RESERVED_IDS_KEYS = _RESERVED_FIELDS | frozenset({"event", "ts", "level", "logger"})


def source_record(text: str) -> dict[str, Any]:
    """The source of a job: the number of the characters, the sha256 and the text.

    The digest is the fingerprint of the source (the operator sees WHICH text
    the job was about); the full text is in the record — after the quarantine
    the operator must be able to read it.
    """
    return {
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text": text,
    }


def violation_record(violation: object | None) -> dict[str, Any] | None:
    """The violation of a round: the kind, the numbers and the detail.

    `violation` — the object of the validator (`kind`, `need`, `got`, `part`,
    `parts`, `detail`) or a mapping with the same keys.
    """
    if violation is None:
        return None
    if isinstance(violation, Mapping):
        source: Any = violation
    else:
        source = {
            key: getattr(violation, key, None)
            for key in ("kind", "need", "got", "part", "parts", "detail")
        }
    return {
        "kind": source.get("kind"),
        "need": source.get("need"),
        "got": source.get("got"),
        "part": source.get("part"),
        "parts": list(source.get("parts") or ()),
        "detail": source.get("detail"),
    }


class RoundJournal:
    """The journal of the rounds of one job (spec 6.10).

    `secrets` — the secret values to mask (the API keys of the operations and
    the MCP token; `observability.secret_values(settings)` builds them). The
    argument is MANDATORY: a journal built without secrets masks nothing, and
    AC-42.4 must not depend on the caller remembering the default.
    """

    def __init__(
        self,
        secrets: Iterable[str],
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._secrets = tuple(str(value).strip() for value in secrets if value)
        self._logger = logger or logging.getLogger(ROUNDS_LOGGER)
        # The channel of the rounds is SEPARATE: the records must not reach the
        # root logger even when the journal is built without `setup_logging`.
        self._logger.propagate = False

    # --- the records ---------------------------------------------------------

    def job(
        self,
        *,
        job: str,
        slot: str,
        model: str | None = None,
        provider: str | None = None,
        model_type: str | None = None,
        budget_mode: str | None = None,
        budget_mode_reason: str | None = None,
        max_rounds: int | None = None,
        sources: Sequence[str] = (),
        **ids: Any,
    ) -> None:
        """The `repair_job` record: the beginning of the job.

        `ids` — the address of the subject: `note_id` / `older_id` /
        `candidate_id` or `subject` (the operations of the promotion).
        """
        payload: dict[str, Any] = {
            "job": job,
            "slot": slot,
            "model": model,
            "provider": provider,
            "model_type": model_type,
            "budget_mode": budget_mode,
            "budget_mode_reason": budget_mode_reason,
            "max_rounds": max_rounds,
            "sources": [source_record(text) for text in sources],
        }
        payload.update({key: value for key, value in ids.items() if value is not None})
        reserved = _RESERVED_IDS_KEYS.intersection(ids)
        if reserved:
            raise ValueError(
                "the journal ids must not take the reserved names of a LogRecord: "
                + ", ".join(sorted(reserved))
            )
        self._write(JOB_EVENT, payload)

    def round(
        self,
        *,
        job: str,
        slot: str,
        number: int,
        request: Mapping[str, Any] | None = None,
        answer: Mapping[str, Any] | None = None,
        verdict: Any = None,
        claim: str | None = None,
        part_numbers: Sequence[int] = (),
        progress: Any = None,
        untouched_changed: Sequence[int] = (),
    ) -> None:
        """The `repair_round` record: one round of the job.

        `verdict` — `ok`, the list of the violations, or `None` (no verdict —
        it is NOT `ok`); `progress` — the decision of the progress rule and its
        measures; `untouched_changed` — the numbers of the parts the claim did
        not name and that changed (the operations of the parts only).
        """
        payload: dict[str, Any] = {
            "job": job,
            "slot": slot,
            "round": number,
            "request": dict(request or {}),
            "answer": dict(answer or {}),
            "verdict": _verdict_payload(verdict),
            "claim": claim,
            "part_numbers": list(part_numbers),
            "progress": progress,
            "untouched_changed": list(untouched_changed),
        }
        self._write(ROUND_EVENT, payload)

    def result(
        self,
        *,
        job: str,
        slot: str,
        rounds: int,
        outcome: str,
        stop_reason: str | None = None,
        violation: object | None = None,
        watchdog: str | None = None,
        saved: bool | None = None,
        carrier: str | None = None,
    ) -> None:
        """The `repair_result` record: the end of the job.

        `saved` — "the valid answer was given to be saved" (D-9), not "the row
        of the database was written"; `carrier` — the carrier of the quarantine
        (the calling side passes the constant of the matrix of spec 6.5).
        """
        payload: dict[str, Any] = {
            "job": job,
            "slot": slot,
            "rounds": rounds,
            "outcome": outcome,
            "stop_reason": stop_reason,
            "violation": violation_record(violation),
            "watchdog": watchdog,
            "saved": saved,
            "carrier": carrier,
        }
        self._write(RESULT_EVENT, payload)
        # M-2 (P-23): the writer hands the violation of the job over to the
        # counters' state - the health reads the fields of the last job from
        # there, NOT from this channel (the channel inherits LOG_LEVEL: above
        # INFO its records do not reach the reader and the fields freeze).
        repair_stats.note_detail(
            rounds, outcome, stop_reason, payload["violation"], slot=slot
        )

    # --- the writing ---------------------------------------------------------

    def _write(self, event: str, payload: Mapping[str, Any]) -> None:
        """One record of the channel: the event, the masked payload.

        A field that JSON cannot carry is REJECTED here: the formatter would
        otherwise leave the whole record in stderr ("Logging error") and the
        terminal record of the job (D-9) would be lost without a signal.
        """
        masked = self._masked(payload)
        _require_json_serializable(masked, path=event)
        self._logger.info(event, extra={"event": event, **masked})

    def _masked(self, value: Any) -> Any:
        """The payload with the secrets masked — every text field, at any depth."""
        if isinstance(value, str):
            return mask_secrets(value, self._secrets)
        if isinstance(value, Mapping):
            return {key: self._masked(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._masked(item) for item in value]
        return value


def _require_json_serializable(value: Any, *, path: str) -> None:
    """Reject a field the JSON formatter cannot carry (a lost record is worse)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"the journal field {path} has a non-string key {key!r}"
                )
            _require_json_serializable(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _require_json_serializable(item, path=f"{path}[{index}]")
        return
    raise TypeError(
        f"the journal field {path} is not JSON-serializable "
        f"({type(value).__name__}): the record would be lost silently"
    )


def _verdict_payload(verdict: Any) -> Any:
    """The verdict of a round: `ok`, the list of the violations, or `None`.

    `None` — the round gave NO verdict. It must not read as `ok`: a forgotten
    verdict would look like a success.
    """
    if verdict is None:
        return None
    if isinstance(verdict, str):
        return verdict
    if isinstance(verdict, Mapping):
        return dict(verdict)
    if isinstance(verdict, (list, tuple)):
        return [violation_record(item) for item in verdict]
    return verdict
