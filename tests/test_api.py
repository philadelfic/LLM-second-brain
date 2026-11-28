"""Tests of the FastAPI frame (Phase 1, Step 2): /health and the Bearer middleware."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.config import get_settings
from app.main import create_app
from app.services.notes import NoteService
from app.services.worker import SHARED_SERVICE_OPERATIONS, BackgroundWorker, build_judge_job
from app.storage.db import init_db, session, transaction
from app.transport.auth import BearerAuthMiddleware
from fakes import HashEmbedder, RecordingDedup, _expected_fields, clear_seeded_skills


class TestHealth:
    def test_open_without_token(self, client: TestClient) -> None:
        """/health is available without Authorization — an exception from NFR-2."""
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        # №14 (arch §7.2): the field `backups` is assembled by a scan of the BACKUP_DIR;
        # the number of the snapshots depends on the race with the first iteration of the
        # backup loop (0 or 1 with a daily interval) — the form and the other fields are
        # checked separately.
        backups = body.pop("backups")
        assert set(backups) == {
            "count",
            "newest_age_sec",
            "oldest_age_sec",
            "total_bytes",
            "bad",
            "last_verify",
            "last_ship",
        }
        assert backups["count"] in (0, 1)
        assert backups["bad"] == 0
        assert backups["total_bytes"] >= 0
        # LSBN-F-34 (decision №4 of the brief): the model/provider/source per operation,
        # WITHOUT the addresses and the keys (the form is checked here, the values — in
        # tests/test_api_health_slots.py).
        operations = body.pop("operations")
        assert set(operations) == {
            "summarize",
            "title",
            "merge",
            "split",
            "classify",
            "describe",
            "judge",
            "structure_judge",
            "embed",
            # LSBN-D-33: the decision channel - the reserve slot (F-12).
            "decision",
        }
        for name, snapshot in operations.items():
            # LSBN-T-33: next to the model — the separate budgets of the operation.
            assert set(snapshot) == _expected_fields(name)
        assert body == {
            "status": "ok",
            "version": __version__,
            "embedding_ok": None,
            "summarizer_ok": None,
            "judge_ok": None,
            "decision_ok": None,
            "notes_count": 0,
            # LSBN-F-29 (FR-7): the state counters — the notes and the vectors
            # by state (an empty database — zeros).
            "notes_active": 0,
            "notes_trash_user": 0,
            "notes_trash_merge": 0,
            "notes_trash_other": 0,
            "vectors_active": 0,
            "vectors_trash": 0,
            "vectors_orphan": 0,
            # LSBN-S-1: the soft limit of a note — from the settings (LSBN-T-26).
            "note_chars_limit": 2000,
            # LSBN-D-14 (3.6.2): the operator brake of the background dedup — from the settings.
            "dedup_enabled": True,
            "pending_vector": 0,
            "pending_summary": 0,
            "queues": {
                queue: {"pending": 0, "oldest_pending_sec": None, "waiting": 0, "attention": 0}
                # migration — the slicing queue (LSBN-F-22 M2). The mode is one (3.10.0):
                # the operation queues are added to the old job keys.
                for queue in (
                    "vector", "summary", "judge", "areas", "links", "nodes",
                    "warnings", "terms-normalize", "migration",
                    "summarize", "title", "merge", "embed", "classify",
                )
            },
            "slots": {
                slot: {
                    # LSBN-D-32: the `ok` of an operation is its OWN state — the quartet
                    # of the shared summarizer service reads its own traces: a clean
                    # breaker before the first attempt is an available channel (`True`).
                    # The dedicated services keep `last_attempt_ok` (no attempt yet — `None`).
                    "ok": True if slot in SHARED_SERVICE_OPERATIONS else None,
                    "last_outcome": None,
                    "paused_until": None,
                    "attention": 0,
                    "last_finish_reason": None,
                    "last_budget": None,
                    "last_budget_source": None,
                    "last_had_thinking": None,
                    "last_answer_budget": None,
                    "last_reasoning_budget": None,
                    "last_sent_budget": None,
                }
                # The mode is one (3.10.0): the key of the slot — the operation; there are no
                # group keys in the block (LSBN-S-21).
                for slot in (
                    "summarize", "title", "merge", "split", "classify",
                    "describe", "judge", "structure_judge", "embed", "decision",
                )
            }
            | {
                # The `split` operation carries its nested calls (the operation
                # splits the note and asks the model for the titles).
                "split": {
                    # LSBN-D-32: `split` is in the quartet — a clean breaker = `True`.
                    "ok": True,
                    "last_outcome": None,
                    "paused_until": None,
                    "attention": 0,
                    "last_finish_reason": None,
                    "last_budget": None,
                    "last_budget_source": None,
                    "last_had_thinking": None,
                    "last_answer_budget": None,
                    "last_reasoning_budget": None,
                    "last_sent_budget": None,
                    "nested_calls": ["title"],
                },
            },
            # LSBN-S-21: the deprecated aggregates of the old groups are gone together with
            # the groups themselves — the block of the slots gives only the operations.
            "areas": {
                name: {"enabled": True, "pending": 0}
                for name in ("skills", "terms", "user", "logs")
            },
            "warnings": {"by_kind": {}, "total": 0},
            "decision": {
                "enabled": False,
                "ok": None,
                "answers": 0,
                "fallbacks": 0,
                "by_reason": {
                    "unavailable": 0,
                    "unsupported": 0,
                    "low_confidence": 0,
                },
            },
            "update": {
                "enabled": False,
                "current": __version__,
                "latest": None,
                "checked_at": None,
                "hint_shown_at": None,
            },
            # LSBN-F-22 (M3): the base without a migration — the block only with the stub phase.
            # slot — the delimiter of the slicing slot (LSBN-T-27): the values from the config
            "migration": {"phase": None, "slot": {"batch": 5, "pause_sec": 600}},
            # LSBN-S-15 (the design, B6): the mode of the slot layer and the
            # number of the rows that still carry an old slot value. The mode is one
            # (3.10.0): the value is always `operation`.
            "slot_mode": "operation",
            "slot_migration_pending": 0,
        }

    def test_contract_fields(self, client: TestClient) -> None:
        """The previous fields of NFR-4 + queues (FR-2.7) + version + areas (№40)."""
        body = client.get("/health").json()
        assert set(body) == {
            "status",
            "version",
            "embedding_ok",
            "summarizer_ok",
            "judge_ok",
            "decision_ok",
            "notes_count",
            # LSBN-F-29 (FR-7): the state counters.
            "notes_active",
            "notes_trash_user",
            "notes_trash_merge",
            "notes_trash_other",
            "vectors_active",
            "vectors_trash",
            "vectors_orphan",
            "note_chars_limit",
            "dedup_enabled",  # LSBN-D-14 (3.6.2): the brake of the background dedup
            "pending_vector",
            "pending_summary",
            "queues",
            "slots",
            "operations",
            "areas",
            "warnings",
            "decision",
            "update",
            "backups",
            "migration",  # LSBN-F-22 M3: the phase/reason/progress of the self-migration
            "slot_mode",  # LSBN-S-15: the mode of the slot (3.10.0: always `operation`)
            "slot_migration_pending",  # LSBN-S-15: the rows in the old values
        }
        assert body["status"] == "ok"
        # techdebt-0036 (FR-4.2): the version — from the application, not from the environment.
        assert body["version"] == __version__
        assert body["version"].count(".") == 2
        # Each observable queue gives pending + the age of the oldest;
        # the expiration queue has none and does not get into the object.
        assert set(body["queues"]) == {
            "vector",
            "summary",
            "judge",
            "areas",
            "links",
            "nodes",
            "warnings",
            "terms-normalize",
            "migration",  # LSBN-F-22 M2: the slicing queue
            # The mode is one (3.10.0): the operation queues.
            "summarize",
            "title",
            "merge",
            "embed",
            "classify",
        }
        for stat in body["queues"].values():
            assert set(stat) == {"pending", "oldest_pending_sec", "waiting", "attention"}
        # №39 (arch §7.2): /health.slots — per slot the origin and the pause.
        # №50 (lsbdef-0008): plus the diagnostics of the last call of the slot.
        # LSBN-S-21: the key of the slot — the OPERATION; the old group keys are gone together
        # with the groups themselves (the deprecated aggregates are no longer given).
        assert set(body["slots"]) == {
            "summarize",
            "title",
            "merge",
            "split",
            "classify",
            "describe",
            "judge",
            "structure_judge",
            "embed",
            "decision",
        }
        for name, stat in body["slots"].items():
            assert set(stat) == {
                "ok",
                "last_outcome",
                "paused_until",
                "attention",
                "last_finish_reason",
                "last_budget",
                "last_budget_source",
                "last_had_thinking",
                # LSBN-T-33: the separate budgets of the last call.
                "last_answer_budget",
                "last_reasoning_budget",
                "last_sent_budget",
            } | ({"nested_calls"} if name == "split" else set())
        # LSBN-D-33: the decision channel is in the operations block - the
        # reserve slot (F-12) with its own env and its own gate.
        decision = body["operations"]["decision"]
        # LSBN-F-31 (OQ-4): the action counters and the day quota joined the
        # D-33 channel.
        assert set(decision) == {
            "model",
            "provider",
            "source",
            "paused",
            "actions",
            "daily_limit",
            "used_today",
        }
        assert decision["source"] in ("op", "default")
        # №40 (FR-4.3): /health.areas — for all the areas {enabled, pending}.
        assert set(body["areas"]) == {"skills", "terms", "user", "logs"}
        for stat in body["areas"].values():
            assert set(stat) == {"enabled", "pending"}
        # №12 (no12-02): /health.warnings — {by_kind, total} (SQL only).
        assert body["warnings"] == {"by_kind": {}, "total": 0}

    def test_health_backups(self, client: TestClient) -> None:
        """№14 (arch §7.2): /health.backups — a scan of the directory without opening the DB.

        The form of the fields is agreed; the number of the snapshots depends on the race with
        the first iteration of the backup loop (0 or 1 with a daily interval), therefore
        we check the composition and the types, and not the concrete values.
        """
        backups = client.get("/health").json()["backups"]
        assert set(backups) == {
            "count",
            "newest_age_sec",
            "oldest_age_sec",
            "total_bytes",
            "bad",
            "last_verify",
            "last_ship",
        }
        assert isinstance(backups["count"], int)
        assert isinstance(backups["total_bytes"], int)
        assert backups["bad"] == 0
        assert backups["last_ship"] is None
        assert backups["newest_age_sec"] is None or isinstance(
            backups["newest_age_sec"], int
        )

    def test_query_string_does_not_break_openness(self, client: TestClient) -> None:
        assert client.get("/health", params={"verbose": 1}).status_code == 200

    def test_health_update(self, client: TestClient) -> None:
        """№45 (arch §7.2): `/health.update` carries the agreed fields (the default — empty)."""
        assert client.get("/health").json()["update"] == {
            "enabled": False,
            "current": __version__,
            "latest": None,
            "checked_at": None,
            "hint_shown_at": None,
        }

    def test_health_areas(self, client: TestClient) -> None:
        """The default: all the areas are enabled, there are no queues (№40, FR-4.3)."""
        assert client.get("/health").json()["areas"] == {
            "skills": {"enabled": True, "pending": 0},
            "terms": {"enabled": True, "pending": 0},
            "user": {"enabled": True, "pending": 0},
            "logs": {"enabled": True, "pending": 0},
        }

    def test_health_areas_pending_visible_when_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A disabled area: enabled=false, but its accumulation of pending is visible."""
        monkeypatch.setenv("AREA_TERMS_ENABLED", "false")
        get_settings.cache_clear()
        settings = get_settings()
        init_db(settings)
        clear_seeded_skills(settings)
        with session(settings) as conn, transaction(conn):
            conn.execute(
                "INSERT INTO terms (term, term_norm, context, context_norm, definition) "
                "VALUES ('ГЗ', 'гз', 'студенты МГУ', 'студенты мгу', 'госэкзамен')"
            )
        with TestClient(create_app(settings)) as area_client:
            body = area_client.get("/health").json()
        assert body["areas"]["terms"] == {"enabled": False, "pending": 1}
        assert body["areas"]["skills"] == {"enabled": True, "pending": 0}

    def test_dedup_brake_keeps_judge_queue_visible(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """LSBN-D-14 (3.6.2): DEDUP_ENABLED=false — the operator brake of the dedup.

        The flag is visible in /health, the job of the judge does not start (the spec — enabled=False),
        but its queue stays in /health.queues: the backlog honestly accumulates and
        will be dealt with after the enabling (the canon JOB_NODES_ENABLED).
        """
        monkeypatch.setenv("DEDUP_ENABLED", "false")
        get_settings.cache_clear()
        settings = get_settings()
        assert settings.dedup_enabled is False
        init_db(settings)
        clear_seeded_skills(settings)
        # The backlog of the judge is a real one: two notes, the second one finds the first as a candidate.
        notes = NoteService(settings, HashEmbedder(settings.embedding_dim))
        notes.save("заметка для бэклога судьи — первая")
        notes.save("заметка для бэклога судьи — вторая")
        worker = BackgroundWorker(
            settings,
            HashEmbedder(settings.embedding_dim),
            dedup=RecordingDedup(candidates=[(1, 0.94)]),
        )
        worker.process_pending()
        # The work of the first note — it is its own candidate (we take it away, as in the worker tests).
        with session(settings) as conn, transaction(conn):
            conn.execute("DELETE FROM worker_jobs WHERE note_id = 1")
        assert worker.queues_health()["judge"]["pending"] == 1
        spec = build_judge_job(worker, settings)
        assert spec.enabled is False
        with TestClient(create_app(settings)) as brake_client:
            body = brake_client.get("/health").json()
        assert body["dedup_enabled"] is False
        # The queue is visible even with a disabled job: the registry keeps it.
        assert body["queues"]["judge"]["pending"] == 1
        assert set(body["queues"]["judge"]) == {
            "pending",
            "oldest_pending_sec",
            "waiting",
            "attention",
        }

    def test_startup_areas_event(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The start event `areas_enabled` carries the composition of the enabled areas."""
        monkeypatch.setenv("AREA_TERMS_ENABLED", "false")
        get_settings.cache_clear()
        settings = get_settings()
        with caplog.at_level(logging.INFO, logger="app"):
            with TestClient(create_app(settings)):
                pass
        events = {
            getattr(record, "event", None): record for record in caplog.records
        }
        assert "areas_enabled" in events
        assert events["areas_enabled"].areas == {  # type: ignore[attr-defined]
            "skills": True,
            "terms": False,
            "user_facts": True,
            # LSBN-F-10 (f10-02): the logs area in the start event.
            "logs": True,
        }


class TestBearerMiddleware:
    def test_missing_token_401(self, client: TestClient) -> None:
        response = client.get("/notes")
        assert response.status_code == 401

    def test_wrong_token_401(self, client: TestClient) -> None:
        response = client.get("/notes", headers={"Authorization": "Bearer wrong"})
        assert response.status_code == 401

    def test_non_bearer_scheme_401(self, client: TestClient, token: str) -> None:
        response = client.get("/notes", headers={"Authorization": f"Basic {token}"})
        assert response.status_code == 401

    def test_empty_bearer_value_401(self, client: TestClient) -> None:
        response = client.get("/notes", headers={"Authorization": "Bearer"})
        assert response.status_code == 401

    def test_bearer_scheme_case_insensitive(
        self, client: TestClient, token: str
    ) -> None:
        """The scheme is case-insensitive (RFC 7235)."""
        response = client.get("/notes", headers={"Authorization": f"bearer {token}"})
        assert response.status_code == 200  # the authorization passed, the REST route exists
        assert response.json()["items"] == []

    def test_valid_token_passes(self, client: TestClient, token: str) -> None:
        """A valid token → the request reaches the router (GET /notes — the REST of Phase 2)."""
        response = client.get("/notes", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200
        body = response.json()
        assert body["items"] == []  # the environment is clean, there are no notes yet
        assert body["total"] == 0

    def test_post_to_mcp_path_requires_token(self, client: TestClient) -> None:
        """The MCP path (POST /mcp, Step 3) is also behind the middleware."""
        response = client.post("/mcp", json={})
        assert response.status_code == 401

    def test_root_and_unknown_paths_protected(self, client: TestClient) -> None:
        assert client.get("/").status_code == 401
        assert client.get("/openapi.json").status_code == 401

    def test_401_shape(self, client: TestClient) -> None:
        """The body and WWW-Authenticate — per RFC 6750."""
        response = client.get("/notes")
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json() == {"detail": "Unauthorized"}


class TestStartup:
    def test_missing_required_env_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
    ) -> None:
        """Without the required variables create_app terminates the process (code 2)."""
        from tests.conftest import TEST_ENV

        get_settings.cache_clear()
        for name in TEST_ENV:
            monkeypatch.delenv(name, raising=False)

        with pytest.raises(SystemExit) as exc_info:
            create_app()

        assert exc_info.value.code == 2
        stderr = capsys.readouterr().err
        assert "FATAL" in stderr
        assert "mcp_auth_token" in stderr  # the message names the variable


class TestNonAsciiBearerMiddleware:
    """A non-ASCII value in the Bearer — 401, not 500 (a direct call of the ASGI middleware).

    TestClient/httpx does not let one send a non-ASCII header (it encodes into ASCII),
    therefore we check the middleware directly through an ASGI scope with the byte
    headers — as a real server sees it.
    """

    @staticmethod
    def _scope(headers: list[tuple[bytes, bytes]]) -> dict:
        return {
            "type": "http",
            "path": "/notes",
            "method": "GET",
            "headers": headers,
            "query_string": b"",
            "scheme": "http",
            "server": ("test", 80),
            "client": ("test", 123),
        }

    @staticmethod
    async def _app(scope: dict, receive: object, send: object) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def _status(self, middleware: BearerAuthMiddleware, scope: dict) -> int:
        status: dict[str, int] = {}

        async def send(message: dict) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]

        async def receive() -> dict:
            return {"type": "http.request", "body": b"", "more_body": False}

        await middleware(scope, receive, send)
        return status["code"]

    @pytest.mark.asyncio
    async def test_non_ascii_bearer_401(self) -> None:
        middleware = BearerAuthMiddleware(self._app, "correct-token", frozenset())
        scope = self._scope([(b"authorization", "Bearer ñ".encode("utf-8"))])
        assert await self._status(middleware, scope) == 401

    @pytest.mark.asyncio
    async def test_correct_ascii_token_200(self) -> None:
        middleware = BearerAuthMiddleware(self._app, "correct-token", frozenset())
        scope = self._scope([(b"authorization", b"Bearer correct-token")])
        assert await self._status(middleware, scope) == 200

    @pytest.mark.asyncio
    async def test_empty_bearer_401(self) -> None:
        middleware = BearerAuthMiddleware(self._app, "correct-token", frozenset())
        scope = self._scope([(b"authorization", b"Bearer")])
        assert await self._status(middleware, scope) == 401
