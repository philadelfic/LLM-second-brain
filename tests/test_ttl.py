"""TTL parser tests (lsb-0004-02, stage 2): relative TTL → expires_at.

Valid formats: 1d, 2h, 30m, 45s, 2w. Invalid: empty, 0d, -1h, 1x,
abc, 1.5d. Invalid format — soft refusal (TTLValidationError, a subclass of
NoteValidationError — the transport wraps it into fail+hint).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pytest

from app.services.notes import NoteValidationError
from app.services.ttl import TTL_HINT, TTLValidationError, parse_ttl

# ISO-8601 UTC format, as in the DB (strftime('%Y-%m-%dT%H:%M:%SZ','now')).
_ISO_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# Seconds in one TTL unit (mirror of _UNIT_SECONDS in app/services/ttl.py).
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def _parse_iso(value: str) -> datetime:
    """Parse ISO-8601 UTC (without the Z suffix) into an aware datetime."""
    return datetime.strptime(value, _ISO_FORMAT).replace(tzinfo=timezone.utc)


def _floor_seconds(dt: datetime) -> datetime:
    """Round down to a whole second: expires_at has second precision."""
    return dt.replace(microsecond=0)


class TestParseTtlValid:
    """Valid formats: 1d, 2h, 30m, 45s, 2w."""

    @pytest.mark.parametrize(
        ("ttl", "unit"),
        [
            ("1d", "d"),
            ("2h", "h"),
            ("30m", "m"),
            ("45s", "s"),
            ("2w", "w"),
        ],
    )
    def test_valid_formats(self, ttl: str, unit: str) -> None:
        """Valid TTL → absolute expires_at in the future, exactly TTL ahead."""
        value = int(ttl[:-1])  # number from "2w" → 2
        expected_seconds = value * _UNIT_SECONDS[unit]
        before = _floor_seconds(datetime.now(timezone.utc))
        expires_at = parse_ttl(ttl)
        after = _floor_seconds(datetime.now(timezone.utc))
        parsed = _parse_iso(expires_at)
        # Format — ISO-8601 UTC, as in the DB.
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", expires_at)
        # expires_at ≈ now + TTL: parsed - TTL falls into the call window [before, after].
        assert before <= parsed - timedelta(seconds=expected_seconds) <= after

    def test_seconds(self) -> None:
        """45s — exactly 45 seconds ahead."""
        before = _floor_seconds(datetime.now(timezone.utc))
        parsed = _parse_iso(parse_ttl("45s"))
        after = _floor_seconds(datetime.now(timezone.utc))
        assert before <= parsed - timedelta(seconds=45) <= after

    def test_weeks(self) -> None:
        """2w — exactly 2 weeks (14 days) ahead."""
        before = _floor_seconds(datetime.now(timezone.utc))
        parsed = _parse_iso(parse_ttl("2w"))
        after = _floor_seconds(datetime.now(timezone.utc))
        assert before <= parsed - timedelta(weeks=2) <= after

    def test_large_value(self) -> None:
        """A large integer is valid (e.g. 365d)."""
        before = _floor_seconds(datetime.now(timezone.utc))
        parsed = _parse_iso(parse_ttl("365d"))
        after = _floor_seconds(datetime.now(timezone.utc))
        assert before <= parsed - timedelta(days=365) <= after


class TestParseTtlInvalid:
    """Invalid formats: empty, 0d, -1h, 1x, abc, 1.5d."""

    @pytest.mark.parametrize(
        "ttl",
        [
            "",       # empty string
            "   ",    # whitespace-only string
            "0d",     # zero number
            "0s",     # zero number (seconds)
            "-1h",    # negative number
            "1x",     # unknown unit
            "abc",    # garbage
            "1.5d",   # fractional number
            "1d2h",   # several units
            "d",      # no number
            "1",      # no unit
            "1D",     # uppercase unit (case matters)
        ],
    )
    def test_invalid_raises(self, ttl: str) -> None:
        """Invalid TTL → TTLValidationError (soft refusal)."""
        with pytest.raises(TTLValidationError):
            parse_ttl(ttl)

    def test_is_note_validation_error(self) -> None:
        """TTLValidationError is a subclass of NoteValidationError (the transport catches it)."""
        assert issubclass(TTLValidationError, NoteValidationError)

    def test_hint_in_message(self) -> None:
        """The exception message carries TTL_HINT (fail+hint for the client)."""
        with pytest.raises(TTLValidationError) as excinfo:
            parse_ttl("1x")
        assert TTL_HINT in str(excinfo.value)

    def test_empty_hint(self) -> None:
        """Empty string → TTL_HINT (no garbage in the hint)."""
        with pytest.raises(TTLValidationError) as excinfo:
            parse_ttl("")
        assert str(excinfo.value) == TTL_HINT

    def test_non_string(self) -> None:
        """Non-string (None) → TTLValidationError."""
        with pytest.raises(TTLValidationError):
            parse_ttl(None)  # type: ignore[arg-type]
