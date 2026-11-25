"""BackupService (Phase 5, NFR-3): the online snapshots, the rotation, the loop in the lifespan.

A unit: the copy is consistent (a plain sqlite3 without the extensions reads `notes`),
the name is sortable (UTC to the second), the directory is created automatically, the rotation
keeps the latest BACKUP_KEEP and does not touch the foreign files, an event in the JSON log.
The asynchronous loop — it takes a snapshot by the interval until stop(). E2E: the application
(TestClient) snapshots right after the start and then by BACKUP_INTERVAL_SEC,
the rotation by BACKUP_KEEP; a failure of BACKUP_DIR does not kill the service (NFR-3) —
the event `backup_failed` in the log, /health is alive.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.services.backup import (
    IMAGE_PREFIX,
    IMAGE_SUFFIX,
    BackupService,
)
from app.storage.db import init_db

SNAPSHOT_PATTERN = rf"^{IMAGE_PREFIX}\d{{8}}T\d{{6}}Z{IMAGE_SUFFIX}$"


def _seed_notes(settings: Settings, count: int) -> None:
    """Direct INSERTs into notes (without the services: a pure unit of the DB copy)."""
    conn = sqlite3.connect(settings.db_path)
    try:
        for index in range(count):
            conn.execute(
                "INSERT INTO notes(text) VALUES (?)",
                (f"заметка backup №{index} — копия исходной БД",),
            )
        conn.commit()
    finally:
        conn.close()


def _count_active(path: Path) -> int:
    """The number of the active notes in an arbitrary SQLite file (without the vec extension)."""
    conn = sqlite3.connect(path)
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM notes WHERE deleted_at IS NULL"
            ).fetchone()[0]
        )
    finally:
        conn.close()


def _with_event(caplog: pytest.LogCaptureFixture, event: str) -> list[Any]:
    """The caplog records with a given event (the foreign records without extra do not tolerate an AttributeError)."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == event
    ]


@pytest.fixture
def backup_service(tmp_path: Path):
    """A BackupService over an initialized DB; the copies — in tmp/backups (created)."""
    settings = get_settings()
    init_db(settings)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True)  # in the rotation units the files are written BEFORE the snapshot
    adjusted = settings.model_copy(update={"backup_dir": str(backup_dir)})
    return BackupService(adjusted), backup_dir


class TestSnapshot:
    def test_creates_named_utc_file(
        self, backup_service: tuple[BackupService, Path]
    ) -> None:
        service, backup_dir = backup_service
        target = service.snapshot()
        assert target.exists()
        assert re.match(SNAPSHOT_PATTERN, target.name)
        assert target.parent == backup_dir

    def test_copy_contains_active_notes(
        self, backup_service: tuple[BackupService, Path]
    ) -> None:
        service, _ = backup_service
        _seed_notes(get_settings(), 3)
        assert _count_active(service.snapshot()) == 3

    def test_copy_is_consistent_after_write(
        self, backup_service: tuple[BackupService, Path]
    ) -> None:
        """A record AFTER the snapshot does not change the copy already taken."""
        service, _ = backup_service
        _seed_notes(get_settings(), 2)
        first = service.snapshot()
        _seed_notes(get_settings(), 1)
        assert _count_active(first) == 2

    def test_backup_dir_is_created_automatically(self, tmp_path: Path) -> None:
        settings = get_settings()
        deep = tmp_path / "deep" / "nested" / "backups"
        service = BackupService(settings.model_copy(update={"backup_dir": str(deep)}))
        assert service.snapshot().parent == deep
        assert deep.is_dir()

    def test_snapshot_event_is_logged(
        self,
        backup_service: tuple[BackupService, Path],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        service, _ = backup_service
        with caplog.at_level(logging.INFO, logger="app"):
            service.snapshot()
        record = _with_event(caplog, "backup_created")[-1]
        assert record.size_bytes > 0  # type: ignore[attr-defined]
        assert record.latency_ms >= 0  # type: ignore[attr-defined]
        assert record.removed >= 0  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_copy_failure_leaves_no_partial_file(
        self,
        backup_service: tuple[BackupService, Path],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A copy failure: the partial target is removed, the old snapshots are intact.

        The loop catches the failure (the event `backup_failed`); the partial file does not
        stay in the directory, the previously created snapshot is in place, the rotation
        did not delete anything extra.
        """
        service, backup_dir = backup_service
        # A previously created valid snapshot — must survive the failure.
        previous = service.snapshot()
        assert previous.exists()
        # The snapshot names — with an accuracy to the second: we wait for the second to change, so that
        # the loop snapshots do not overwrite `previous` (the same timestamp in the name).
        time.sleep(1.1)

        def _boom(source_path: str, target_path: Path) -> None:
            # We imitate a partial write: the file is created, but the copy did not finish.
            target_path.write_bytes(b"partial")
            raise OSError("disk full")

        monkeypatch.setattr(service, "_copy", _boom)
        patched = service._settings.model_copy(update={"backup_interval_sec": 0.05})
        monkeypatch.setattr(service, "_settings", patched)
        with caplog.at_level(logging.INFO, logger="app"):
            task = asyncio.create_task(service.run())
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if _with_event(caplog, "backup_failed"):
                        break
                    await asyncio.sleep(0.05)
            finally:
                service.stop()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        # There is no partial file; the old snapshot is in place; the rotation touched nothing.
        snapshots = list(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))
        assert snapshots == [previous]
        assert previous.exists()
        assert _with_event(caplog, "backup_failed")


class TestRotation:
    def test_keeps_backup_keep_newest(
        self, backup_service: tuple[BackupService, Path]
    ) -> None:
        service, backup_dir = backup_service
        keep = service._settings.backup_keep
        # 10 «old» files with the names earlier than the current date: the name — a UTC timestamp,
        # the lexicography = the chronology, the rotation cuts off exactly the old ones.
        for index in range(10):
            (backup_dir / f"{IMAGE_PREFIX}2026010{index}T000000Z{IMAGE_SUFFIX}").write_bytes(b"x")
        service.snapshot()
        files = sorted(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))
        assert len(files) == keep  # 11 files → 7 stay (BACKUP_KEEP by default)
        # The freshest one — a real snapshot, not one of the fakes.
        assert re.match(SNAPSHOT_PATTERN, files[-1].name)

    def test_ignores_foreign_files(
        self, backup_service: tuple[BackupService, Path]
    ) -> None:
        service, backup_dir = backup_service
        foreign = backup_dir / "operator-notes.txt"
        foreign.write_text("полка оператора", encoding="utf-8")
        service.snapshot()
        service.rotate()
        assert foreign.exists()


class TestLoop:
    @pytest.mark.asyncio
    async def test_run_takes_snapshots_until_stopped(
        self,
        backup_service: tuple[BackupService, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        service, backup_dir = backup_service
        patched = service._settings.model_copy(
            update={"backup_interval_sec": 0.05}
        )
        monkeypatch.setattr(service, "_settings", patched)
        task = asyncio.create_task(service.run())
        try:
            # A deterministic wait: the polling of the directory, not a blind sleep
            # (under the load of a full run the to_thread does not start instantly).
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if len(list(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))) >= 2:
                    break
                await asyncio.sleep(0.05)
        finally:
            service.stop()
            task.cancel()  # if the loop sleeps on the interval — we interrupt it early
            with contextlib.suppress(asyncio.CancelledError):
                await task
        snapshots = list(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))
        assert len(snapshots) >= 2  # the loop has surely taken several


class TestAppIntegration:
    def test_app_snapshots_periodically_and_rotates(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """The lifespan starts the loop: a snapshot right away + then by the interval."""
        backup_dir = tmp_path / "app-backups"
        monkeypatch.setenv("BACKUP_INTERVAL_SEC", "1")
        monkeypatch.setenv("BACKUP_KEEP", "2")
        monkeypatch.setenv("BACKUP_DIR", str(backup_dir))
        get_settings.cache_clear()
        try:
            app = create_app()
            with caplog.at_level(logging.INFO, logger="app"), TestClient(app):
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    if len(list(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))) >= 3:
                        break
                    time.sleep(0.2)
            files = list(backup_dir.glob(f"{IMAGE_PREFIX}*{IMAGE_SUFFIX}"))
            assert len(files) == 2  # the rotation keeps BACKUP_KEEP
            assert _with_event(caplog, "backup_created")
        finally:
            get_settings.cache_clear()

    def test_backup_failure_does_not_kill_app(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """BACKUP_DIR is a file instead of a directory: the mkdir fails, the service lives."""
        blocked = tmp_path / "blocked-backups"
        blocked.write_text("не каталог", encoding="utf-8")
        monkeypatch.setenv("BACKUP_DIR", str(blocked))
        get_settings.cache_clear()
        try:
            with (
                caplog.at_level(logging.INFO, logger="app"),
                TestClient(create_app()) as client,
            ):
                response = client.get("/health")
            assert response.status_code == 200
            assert _with_event(caplog, "backup_failed")
        finally:
            get_settings.cache_clear()