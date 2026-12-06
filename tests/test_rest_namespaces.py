"""REST handlers of the structure operator (Phase 10, Step 6): /namespaces CRUD + merge.

The structural handlers are REST, NOT in MCP (§5.7: client models do not manage the structure).
Errors: 404 — the node is not found, 409 — protection/conflict (default, merge into itself,
a root with children, an occupied path), 422 — path/description validation. The previous
REST contracts (/notes, /search, /health) — byte-for-byte (their tests are not touched).
"""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient

from app.config import get_settings
from app.storage.db import (
    DEFAULT_DESCRIPTION_META_KEY,
    DEFAULT_DESCRIPTION_VERSION,
    init_db,
    session,
    transaction,
)

AUTH = "Bearer test-secret-token"  # conftest TEST_ENV


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create_node(client: TestClient, token: str, path: str, description: str) -> dict:
    response = client.post(
        "/namespaces", json={"path": path, "description": description},
        headers=_headers(token),
    )
    assert response.status_code == 201, response.text
    return response.json()


def _seed_note(settings, namespace: str, hint_path=None) -> int:
    with session(settings) as conn, transaction(conn):
        cursor = conn.execute(
            "INSERT INTO notes (text, namespace, hint_path, "
            "vector_status) VALUES (?, ?, ?, 'ok')",
            (f"rest-namespace заметка в {namespace}", namespace, hint_path),
        )
        return int(cursor.lastrowid or 0)


def _seed_trigger_group(settings, domain: str, slug: str, count: int) -> None:
    """Direct INSERTs: default notes with ready markup (input of the aggregation)."""
    with sqlite3.connect(settings.db_path) as conn:
        for i in range(count):
            conn.execute(
                "INSERT INTO notes (text, summary, summary_status, namespace, "
                "hint_path, confidence, classified_at) "
                "VALUES (?, ?, 'ok', 'default', ?, 0.8, "
                "strftime('%Y-%m-%dT%H:%M:%SZ','now'))",
                (f"rest-ns seed {i}", f"суммари {i}", f"{domain}/{slug}"),
            )


class TestAuthAndList:
    def test_namespaces_requires_token(self, client: TestClient) -> None:
        response = client.get("/namespaces")
        assert response.status_code == 401  # Bearer for everything except /health (NFR-2)

    def test_list_returns_nodes_and_candidates(
        self, client: TestClient, token: str
    ) -> None:
        # Only the work root (we do not create the work/subo leaf — otherwise the group
        # would stop being a candidate: the node already exists).
        _create_node(client, token, "work", "Рабочие заметки.")
        # Seeded trigger group → candidates in the output (US-9).
        settings = get_settings()
        _seed_trigger_group(settings, "work", "subo", 15)
        response = client.get("/namespaces", headers=_headers(token))
        assert response.status_code == 200
        data = response.json()
        paths = {node["path"] for node in data["namespaces"]}
        assert {"default", "work"} <= paths
        work = next(node for node in data["namespaces"] if node["path"] == "work")
        assert set(work) == {
            "path", "description", "status", "notes_count",
            "subtree_count", "created_at", "updated_at",
        }
        assert work["status"] == "confirmed"
        assert data["promotion_candidates"] == [
            {"domain": "work", "subdomain": "subo", "count": 15,
             "avg_confidence": 0.8}
        ]


class TestCreate:
    def test_create_confirmed_node(self, client: TestClient, token: str) -> None:
        node = _create_node(client, token, "projects", "Личные проекты.")
        assert node["status"] == "confirmed"
        assert node["path"] == "projects"

    def test_duplicate_and_invalid(self, client: TestClient, token: str) -> None:
        _create_node(client, token, "work", "Рабочие заметки.")
        duplicate = client.post(
            "/namespaces", json={"path": "work", "description": "Ещё раз."},
            headers=_headers(token),
        )
        assert duplicate.status_code == 409  # path is occupied
        # Cyrillic without Latin characters is not normalized into a slug.
        cyrillic = client.post(
            "/namespaces", json={"path": "привет мир", "description": "Не слаг."},
            headers=_headers(token),
        )
        assert cyrillic.status_code == 422
        long_desc = client.post(
            "/namespaces",
            json={"path": "misc", "description": "Первое. Второе. Третье."},
            headers=_headers(token),
        )
        assert long_desc.status_code == 422  # contract ≤2 sentences


class TestPatch:
    def test_description_and_status(self, client: TestClient, token: str) -> None:
        _create_node(client, token, "work", "Рабочие заметки.")
        response = client.patch(
            "/namespaces/work",
            json={"description": "Рабочие заметки. Подпроекты — в листьях.",
                  "status": "provisional"},
            headers=_headers(token),
        )
        assert response.status_code == 200
        node = response.json()
        assert node["description"] == "Рабочие заметки. Подпроекты — в листьях."
        assert node["status"] == "provisional"

    def test_rename_relocates_notes(self, client: TestClient, token: str) -> None:
        settings = get_settings()
        _create_node(client, token, "work", "Рабочие заметки.")
        _create_node(client, token, "work/subo", "СУБО 2020: сервисы HR.")
        note_id = _seed_note(settings, "work/subo")
        response = client.patch(
            "/namespaces/work", json={"path": "biz"}, headers=_headers(token)
        )
        assert response.status_code == 200
        node = response.json()
        assert node["path"] == "biz"
        with session(settings) as conn:
            row = conn.execute(
                "SELECT namespace, vector_status FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
        assert row["namespace"] == "biz/subo"  # the child moved along with the root
        assert row["vector_status"] == "pending"

    def test_default_protected_and_404(self, client: TestClient, token: str) -> None:
        _create_node(client, token, "work", "Рабочие заметки.")
        assert client.patch(
            "/namespaces/default", json={"path": "misc"}, headers=_headers(token)
        ).status_code == 409
        assert client.patch(
            "/namespaces/ghost", json={"description": "Нет узла."},
            headers=_headers(token),
        ).status_code == 404

    def test_operator_update_survives_restart(
        self, client: TestClient, token: str
    ) -> None:
        """Editing the `default` description survives a restart (№34, 3.2.0).

        The migration brings the RU default to EN exactly once and only on an exact
        text match, so a manual operator edit is not overwritten —
        and after a repeated `init_db` (restart) it stays in place. The stamp is
        still set (one-time behavior).
        """
        settings = get_settings()
        edited = "Личные заметки без домена."
        response = client.patch(
            "/namespaces/default",
            json={"description": edited},
            headers=_headers(token),
        )
        assert response.status_code == 200
        assert response.json()["description"] == edited
        # Restart without the stamp (like a DB of the previous version): the migration must
        # run, see the operator's edit and change nothing.
        with session(settings) as conn, transaction(conn):
            conn.execute("DELETE FROM meta WHERE key = ?", (DEFAULT_DESCRIPTION_META_KEY,))
        init_db(settings)
        response = client.get("/namespaces", headers=_headers(token))
        assert response.status_code == 200
        node = next(
            item
            for item in response.json()["namespaces"]
            if item["path"] == "default"
        )
        assert node["description"] == edited
        with session(settings) as conn:
            stamp = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (DEFAULT_DESCRIPTION_META_KEY,)
            ).fetchone()
        assert stamp["value"] == DEFAULT_DESCRIPTION_VERSION


class TestMergeAndDelete:
    def test_merge_moves_notes_and_deletes_node(
        self, client: TestClient, token: str
    ) -> None:
        settings = get_settings()
        _create_node(client, token, "work", "Рабочие заметки.")
        _create_node(client, token, "work/subo", "СУБО 2020: сервисы HR.")
        _create_node(client, token, "work/other", "Другой лист.")
        note_id = _seed_note(settings, "work/subo")
        response = client.post(
            "/namespaces/work/subo/merge", json={"into": "work/other"},
            headers=_headers(token),
        )
        assert response.status_code == 200
        assert response.json() == {
            "path": "work/subo", "into": "work/other", "moved": 1
        }
        paths = {
            node["path"]
            for node in client.get("/namespaces", headers=_headers(token)).json()["namespaces"]
        }
        assert "work/subo" not in paths
        with session(settings) as conn:
            row = conn.execute(
                "SELECT namespace, hint_path FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
        assert row["namespace"] == "work/other"
        assert row["hint_path"] == "work/other"

    def test_merge_conflicts(self, client: TestClient, token: str) -> None:
        _create_node(client, token, "work", "Рабочие заметки.")
        _create_node(client, token, "work/subo", "СУБО 2020.")
        assert client.post(
            "/namespaces/work/subo/merge", json={"into": "work/subo"},
            headers=_headers(token),
        ).status_code == 409  # into itself
        assert client.post(
            "/namespaces/work/merge", json={"into": "misc"},
            headers=_headers(token),
        ).status_code == 409  # a root — leaves only
        assert client.post(
            "/namespaces/ghost/merge", json={"into": "work"},
            headers=_headers(token),
        ).status_code == 404

    def test_delete_leaf_moves_notes_to_root(self, client: TestClient, token: str) -> None:
        settings = get_settings()
        _create_node(client, token, "work", "Рабочие заметки.")
        _create_node(client, token, "work/subo", "СУБО 2020.")
        note_id = _seed_note(settings, "work/subo")
        response = client.delete("/namespaces/work/subo", headers=_headers(token))
        assert response.status_code == 200
        assert response.json() == {"path": "work/subo", "moved": 1}
        with session(settings) as conn:
            row = conn.execute(
                "SELECT namespace, hint_path FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
        assert row["namespace"] == "work"
        assert row["hint_path"] is None

    def test_delete_conflicts(self, client: TestClient, token: str) -> None:
        _create_node(client, token, "work", "Рабочие заметки.")
        _create_node(client, token, "work/subo", "СУБО 2020.")
        assert client.delete("/namespaces/work", headers=_headers(token)).status_code == 409
        assert client.delete("/namespaces/default", headers=_headers(token)).status_code == 409
        assert client.delete("/namespaces/ghost", headers=_headers(token)).status_code == 404
        assert client.delete("/namespaces/work/subo", headers=_headers(token)).status_code == 200