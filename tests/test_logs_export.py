"""Export of the work journal for a period (LSBN-F-26, release 3.5.0).

`logs_export` — a read-only layer over the logs area: full field text
(not excerpt), order from old to new, grouping by day, a header with
period/slice/N/version, the file in `<db_dir>/exports/` and a short summary in
the answer. The period boundary is mandatory (at least one of the dates); no
writing into memory, vectors or the journal itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app import __version__
from app.config import Settings, get_settings
from app.services.logs import (
    HINT_EXPORT_PERIOD_REQUIRED,
    LogsService,
    LogValidationError,
)
from app.storage.db import init_db, session

DIM = 8


@pytest.fixture
def settings(test_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings


@pytest.fixture
def logs(settings: Settings) -> LogsService:
    return LogsService(settings)


def _save(
    logs: LogsService,
    action: str,
    reason: str,
    *,
    created_at: str | None = None,
    **extra: object,
) -> None:
    """Write a journal entry; `created_at` is inserted into the DB directly (day pinning)."""
    result = logs.save(action=action, reason=reason, **extra)
    if created_at is not None:
        with session(logs._settings) as conn:  # noqa: SLF001 — test pinning
            conn.execute(
                "UPDATE assistant_logs SET created_at = ? WHERE id = ?",
                (created_at, result["id"]),
            )


class TestPeriodGate:
    def test_period_is_required(self, logs: LogsService) -> None:
        """Without at least one date — soft refusal: a file with the whole history
        is not born by a random call."""
        with pytest.raises(LogValidationError) as exc:
            logs.export()
        assert str(exc.value) == HINT_EXPORT_PERIOD_REQUIRED

    def test_one_bound_is_enough(self, logs: LogsService, tmp_path: Path) -> None:
        """One boundary is a valid call; the missing side is "all"."""
        result = logs.export(date_from="2026-10-01")
        assert result["date_from"] == "2026-10-01"
        assert result["date_to"] is None
        assert result["file"] == "logs-2026-10-01_all.md"

    def test_bad_dates_are_rejected(self, logs: LogsService) -> None:
        """Slices are validated by the same rules as in search/list."""
        with pytest.raises(LogValidationError, match="swap the bounds"):
            logs.export(date_from="2026-10-31", date_to="2026-10-01")


class TestDigest:
    def test_full_text_and_order(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """Entries go from old to new; fields are the FULL text (not excerpt)."""
        long_action = "а" * 450  # > excerpt (~300), < limit 500
        self  # noqa: B018 — readability: two days, order above the file
        _save(
            logs,
            "первая запись",
            "причина первая",
            created_at="2026-10-01T08:00:00Z",
        )
        _save(
            logs,
            long_action,
            "причина вторая",
            created_at="2026-10-03T12:30:00Z",
        )
        result = logs.export(date_from="2026-10-01", date_to="2026-10-31")
        assert result["records"] == 2
        text = (Path(result["path"])).read_text(encoding="utf-8")
        # The full action text is not truncated by an excerpt.
        assert long_action in text
        # Days in ascending order, day headers in place.
        assert text.index("## 2026-10-01") < text.index("## 2026-10-03")
        assert "# Журнал работ — выгрузка (logs_export)" in text
        assert "- Записей: 2" in text
        assert f"- Версия LSB: {__version__}" in text
        assert "2026-10-01..2026-10-31" in text

    def test_object_and_missing_fields(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """The object is `entity:id@version` or `entity_ref`; empty fields — "—"."""
        _save(
            logs,
            "правка заметки",
            "уточнение факта",
            entity="note",
            entity_id=45,
            entity_version=3,
            outcome="ок",
            created_at="2026-10-05T10:00:00Z",
        )
        _save(
            logs,
            "внешняя ссылка",
            "фиксация шага",
            entity_ref="releases/3.5.0/plan.md",
            created_at="2026-10-05T11:00:00Z",
        )
        text = Path(logs.export(date_from="2026-10-05")["path"]).read_text(
            encoding="utf-8"
        )
        assert "note:45@3" in text
        assert "releases/3.5.0/plan.md" in text
        # The second entry has no entity → "—" in outcome/verified.
        assert "- outcome: —" in text

    def test_empty_period_is_header_only(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """Empty period — an empty summary WITH A HEADER (the gate sees "0 records")."""
        result = logs.export(date_from="2026-09-01", date_to="2026-09-30")
        assert result["records"] == 0
        text = Path(result["path"]).read_text(encoding="utf-8")
        assert "- Записей: 0" in text
        assert "Записей за период нет" in text

    def test_slices_limit_the_file(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """Slices (entity/session/source) work as in search/list; the slice
        is described in the header."""
        _save(
            logs,
            "запись mcp",
            "по делу",
            source="mcp",
            entity="note",
            entity_id=7,
            created_at="2026-10-10T09:00:00Z",
        )
        _save(
            logs,
            "запись job",
            "фон",
            created_at="2026-10-10T09:05:00Z",
        )
        result = logs.export(
            date_from="2026-10-01", date_to="2026-10-31", source="mcp"
        )
        assert result["records"] == 1
        text = Path(result["path"]).read_text(encoding="utf-8")
        assert "source=mcp" in text
        assert "запись job" not in text

    def test_soft_deleted_rows_are_excluded(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """Soft-deleted entries do not get into the export (as in list/search)."""
        saved = logs.save(action="временная", reason="уберём")
        logs.delete(saved["id"])
        result = logs.export(date_from="2026-01-01")
        assert result["records"] == 0

    def test_read_only_journal_untouched(
        self, logs: LogsService, settings: Settings
    ) -> None:
        """Read-only: the export writes neither memory, vectors nor the journal itself."""
        _save(logs, "запись", "причина", created_at="2026-10-12T08:00:00Z")
        with session(settings) as conn:
            before = len(conn.execute("SELECT * FROM assistant_logs").fetchall())
        logs.export(date_from="2026-10-01", date_to="2026-10-31")
        with session(settings) as conn:
            after = len(conn.execute("SELECT * FROM assistant_logs").fetchall())
        assert before == after == 1


class TestMcpTool:
    def _mcp(self, settings: Settings):
        from tests.test_mcp_logs import _services
        from tests.fakes import HashEmbedder
        from app.transport.mcp import build_mcp

        return build_mcp(settings, _services(settings, HashEmbedder(DIM)))

    def test_tool_registered(self, settings: Settings) -> None:
        """The `logs_export` handler in the registry of an enabled area."""
        from tests.test_mcp_logs import _tool_names

        assert "logs_export" in _tool_names(self._mcp(settings))

    @pytest.mark.asyncio
    async def test_tool_compact_summary_and_refusal(
        self, settings: Settings
    ) -> None:
        """Compact summary: file/path/N/slice; refusal without a period — {hint}."""
        from tests.test_mcp_logs import _call

        mcp = self._mcp(settings)
        saved = await _call(
            mcp,
            "logs_save",
            {"action": "шаг релиза", "reason": "гейту нужна выжимка"},
        )
        assert saved["created"] is True
        result = await _call(
            mcp, "logs_export", {"date_from": "2026-01-01", "date_to": "2030-01-01"}
        )
        assert result["records"] == 1
        assert result["file"].startswith("logs-")
        assert set(result) == {
            "file",
            "path",
            "records",
            "date_from",
            "date_to",
            "entity",
            "entity_id",
            "entity_version",
            "session",
            "source",
        }
        refusal = await _call(mcp, "logs_export", {})
        assert refusal == {"hint": HINT_EXPORT_PERIOD_REQUIRED}
