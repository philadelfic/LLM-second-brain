"""The tests of the REST surface of Phase 2 (ARCHITECTURE §3.1): /notes, /search, /health.

REST is the internal surface of the operator: the same services as MCP,
the behaviour is identical (one code of the services). The errors: 404 for the missing
and deleted notes, 422 for the domain validations.
"""

from __future__ import annotations

import sqlite3

from fastapi.testclient import TestClient


def unique(text: str) -> str:
    """A unique text: the dedup of Phase 3 will not take the numbered siblings for duplicates."""
    import uuid

    return f"{text} [{uuid.uuid4().hex[:8]}]"


class TestNotesCrud:
    def _create(self, client: TestClient, token: str, text: str, **kw) -> dict:
        response = client.post(
            "/notes", json={"text": text, **kw}, headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 201, response.text
        return response.json()

    def test_create_returns_contract(self, client: TestClient, token: str) -> None:
        result = self._create(client, token, "Рест: заметка о деплое", title="Рест-деплой")
        # Phase 8: the vectorization is always background — pending is the normal state
        # of a new note, and not a degradation, so there is no warning in the contract.
        # №28: the answer carries `namespace_hint` — the full contract of the service (REST
        # `namespace` is not accepted, the note goes to `default`).
        assert {"id", "stored", "summary_pending"} <= set(result)
        assert result["id"] == 1
        assert result["stored"] is True
        assert result["summary_pending"] is True
        assert "namespace_hint" in result

    def test_create_duplicate_rejected_by_text_fallback(
        self, client: TestClient, token: str
    ) -> None:
        """The dedup of Phase 3 with the degradation of the vectorization: a verbatim duplicate is caught."""
        self._create(client, token, "Рест: дословный дубликат тест", title="Рест-дубль")
        second = self._create(client, token, "Рест: дословный дубликат тест", title="Рест-дубль")
        assert second["duplicated"] is True
        assert second["id"] == 1
        assert second["text"] == "Рест: дословный дубликат тест"
        assert "memory_update" in second["hint"]

    def test_get_single_note_with_full_text(
        self, client: TestClient, token: str
    ) -> None:
        self._create(client, token, "Рест: заметка о деплое", title="Рест-деплой",
                     author="operator")
        response = client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        )
        note = response.json()
        assert note["text"] == "Рест: заметка о деплое"
        assert note["title"] == "Рест-деплой"  # Phase 11 (decision №9): title in the REST output
        assert note["author"] == "operator"
        assert note["summary"] == "Рест: заметка о деплое"  # the fallback truncation

    def test_get_unknown_404(self, client: TestClient, token: str) -> None:
        response = client.get("/notes/999", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 404
        assert "were found" in response.json()["detail"]

    def test_list_without_texts(self, client: TestClient, token: str) -> None:
        self._create(client, token, "Рест: " + "длинный " * 100, title="Рест-длинный")
        response = client.get(
            "/notes", headers={"Authorization": f"Bearer {token}"}
        )
        items = response.json()["items"]
        assert len(items) == 1 and response.json()["total"] == 1
        assert "text" not in items[0]
        assert items[0]["title"] == "Рест-длинный"  # Phase 11 (decision №9)
        assert len(items[0]["summary"]) == 150  # a truncation, not the full text

    def test_list_pagination_params(self, client: TestClient, token: str) -> None:
        for i in range(1, 6):
            self._create(client, token, unique(f"Рест: пагинация {i}"),
                         title=f"Рест-пагинация {i}")
        page = client.get(
            "/notes",
            params={"limit": 2, "offset": 3},
            headers={"Authorization": f"Bearer {token}"},
        ).json()
        assert len(page["items"]) == 2 and page["total"] == 5
        assert page["items"][0]["id"] == 2  # by the freshness (within a second id DESC)
        bad = client.get(
            "/notes", params={"offset": -1},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bad.status_code == 422

    def test_update_and_404(self, client: TestClient, token: str) -> None:
        self._create(client, token, "Рест: до правки", title="Рест-название")
        response = client.put(
            "/notes/1", json={"text": "Рест: после правки"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.json() == {"id": 1, "updated": True, "summary_pending": True}
        note = client.get("/notes/1", headers={"Authorization": f"Bearer {token}"}).json()
        assert note["text"] == "Рест: после правки"
        assert note["title"] == "Рест-название"  # title is not passed — the former one remains
        response = client.put(
            "/notes/999", json={"text": " anywhere"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 404

    def test_delete_is_soft_with_404_repeat(
        self, client: TestClient, token: str
    ) -> None:
        self._create(client, token, "Рест: на удаление", title="Рест-удаление")
        first = client.delete("/notes/1", headers={"Authorization": f"Bearer {token}"})
        assert first.json() == {"id": 1, "deleted": True}
        assert client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 404  # it is hidden from the outputs
        assert client.get(
            "/notes", headers={"Authorization": f"Bearer {token}"}
        ).json()["total"] == 0
        again = client.delete("/notes/1", headers={"Authorization": f"Bearer {token}"})
        assert again.status_code == 404  # a repeated deletion — not found

    def test_domain_validation_422(self, client: TestClient, token: str) -> None:
        """The domain restrictions — from the service (the backstop), they answer 422."""
        empty = client.post(
            "/notes", json={"text": ""}, headers={"Authorization": f"Bearer {token}"}
        )
        assert empty.status_code == 422
        long = client.post(
            "/notes", json={"text": "х" * 35001},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert long.status_code == 422
        put = client.put(
            "/notes/1", json={"text": ""}, headers={"Authorization": f"Bearer {token}"}
        )
        assert put.status_code == 422

    def test_rest_put_comment_presence(self, client: TestClient, token: str) -> None:
        """no24-01: `comment` in PUT — by `model_fields_set` (omitted/null/the limit)."""
        self._create(client, token, "Рест: пометка", title="Рест-пометка")
        headers = {"Authorization": f"Bearer {token}"}
        # the field is omitted → the comment is not touched
        only_text = client.put(
            "/notes/1", json={"text": "Рест: пометка"}, headers=headers
        )
        assert only_text.status_code == 200
        assert client.get("/notes/1", headers=headers).json()["comment"] is None
        # the field is passed (without text — an edit of the comment only) → it is written
        written = client.put(
            "/notes/1", json={"comment": "пригодится к задаче X"}, headers=headers
        )
        assert written.status_code == 200
        assert written.json()["updated"] is True
        note = client.get("/notes/1", headers=headers).json()
        assert note["comment"] == "пригодится к задаче X"
        assert note["text"] == "Рест: пометка"  # the text is not overwritten
        # null → a reset
        cleared = client.put("/notes/1", json={"comment": None}, headers=headers)
        assert cleared.status_code == 200
        assert client.get("/notes/1", headers=headers).json()["comment"] is None
        # >250 → 422; the former comment is intact
        client.put("/notes/1", json={"comment": "пометка"}, headers=headers)
        too_long = client.put(
            "/notes/1", json={"comment": "х" * 251}, headers=headers
        )
        assert too_long.status_code == 422
        assert "250" in too_long.json()["detail"]
        assert client.get("/notes/1", headers=headers).json()["comment"] == "пометка"


class TestTitleRest:
    """Phase 11 (decision №9, follow-up 5b): title in REST — the validation of the passed
    name (422 "set a title ≤5 words"), the overwrite/keeping in PUT, the outputs
    get/list/search. The contract "the new ones always have a title" is the same on both
    surfaces (MCP memory_save and REST /notes): POST without a title — 422,
    the note is NOT created. The legacy sentinel save(text) — the service path
    of the migration/scripts, unreachable through REST.
    """

    def test_create_without_title_422(self, client: TestClient, token: str) -> None:
        """POST without a title → 422 fail+hint "set a title ≤5 words", the note is NOT
        created (the legacy-201 is cancelled by the follow-up 5b: the contract is the same as MCP
        memory_save); an empty title — also invalid → 422."""
        created = client.post(
            "/notes", json={"text": "Рест: без названия"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert created.status_code == 422
        assert created.json()["detail"] == "set a title ≤5 words"
        empty = client.post(
            "/notes", json={"text": "Рест: пустое название", "title": ""},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert empty.status_code == 422
        assert empty.json()["detail"] == "set a title ≤5 words"
        assert client.get(
            "/notes", headers={"Authorization": f"Bearer {token}"}
        ).json()["total"] == 0  # not a single one is created

    def test_create_six_word_title_422(self, client: TestClient, token: str) -> None:
        response = client.post(
            "/notes", json={"text": "Рест: длинное название",
                            "title": "раз два три четыре пять шесть"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 422
        assert "set a title ≤5 words" in response.json()["detail"]

    def test_create_five_word_title_201(self, client: TestClient, token: str) -> None:
        """The boundary TITLE_MAX_WORDS = 5: exactly 5 words — created, title in the output."""
        created = client.post(
            "/notes", json={"text": "Рест: пять слов", "title": "раз два три четыре пять"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert created.status_code == 201
        note = client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()
        assert note["title"] == "раз два три четыре пять"

    def test_update_title_overwrite_and_keep(self, client: TestClient, token: str) -> None:
        client.post(
            "/notes", json={"text": "Рест: правка названия", "title": "Первое название"},
            headers={"Authorization": f"Bearer {token}"},
        )
        put = client.put(
            "/notes/1", json={"text": "Рест: правка с названием", "title": "Второе название"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert put.status_code == 200
        assert client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()["title"] == "Второе название"
        put2 = client.put(
            "/notes/1", json={"text": "Рест: правка без названия"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert put2.status_code == 200
        note = client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()
        assert note["title"] == "Второе название"  # not passed — the former one remains

    def test_update_six_word_title_422_note_untouched(
        self, client: TestClient, token: str
    ) -> None:
        client.post(
            "/notes", json={"text": "Рест: плохой апдейт", "title": "Название"},
            headers={"Authorization": f"Bearer {token}"},
        )
        put = client.put(
            "/notes/1", json={"text": "Рест: не должно записаться",
                            "title": "раз два три четыре пять шесть"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert put.status_code == 422
        note = client.get(
            "/notes/1", headers={"Authorization": f"Bearer {token}"}
        ).json()
        assert note["text"] == "Рест: плохой апдейт"  # the note is not touched
        assert note["title"] == "Название"

    def test_list_items_carry_title(self, client: TestClient, token: str) -> None:
        client.post(
            "/notes", json={"text": "Рест: с названием", "title": "Рест-название"},
            headers={"Authorization": f"Bearer {token}"},
        )
        item = client.get(
            "/notes", headers={"Authorization": f"Bearer {token}"}
        ).json()["items"][0]
        assert item["title"] == "Рест-название"


class TestSearch:
    def test_search_by_substring(self, client: TestClient, token: str) -> None:
        client.post("/notes", json={"text": "Сервис скоринга на 10.0.4.9",
                                   "title": "Сервис скоринга"},
                    headers={"Authorization": f"Bearer {token}"})
        response = client.get(
            "/search", params={"q": "скоринга"},
            headers={"Authorization": f"Bearer {token}"},
        )
        body = response.json()
        (hit,) = body["results"]
        assert hit["snippet"].startswith("Сервис скоринга")
        assert hit["title"] == "Сервис скоринга"  # Phase 11 (decision №9): a real title
        assert "text" not in hit
        assert hit["cosine"] is None

    def test_search_empty_gives_hint(self, client: TestClient, token: str) -> None:
        response = client.get(
            "/search", params={"q": "неттакогословавообще"},
            headers={"Authorization": f"Bearer {token}"},
        )
        body = response.json()
        assert body["results"] == [] and "rephrase" in body["hint"]

    def test_search_params_validated(self, client: TestClient, token: str) -> None:
        missing = client.get("/search", headers={"Authorization": f"Bearer {token}"})
        assert missing.status_code == 422
        bad_top_k = client.get(
            "/search", params={"q": "слово", "top_k": 99},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bad_top_k.status_code == 422
        bad_query = client.get(
            "/search", params={"q": ""}, headers={"Authorization": f"Bearer {token}"}
        )
        assert bad_query.status_code == 422


class TestHealthCounters:
    def test_counters_follow_recovery_data(
        self, client: TestClient, token: str
    ) -> None:
        """NFR-4: notes_count + pending by the active ones; trash is not counted."""
        def health() -> dict:
            return client.get("/health").json()

        assert health()["notes_count"] == 0
        assert health()["pending_vector"] == 0
        client.post("/notes", json={"text": "Первая заметка оператора",
                                   "title": "Первая заметка"},
                    headers={"Authorization": f"Bearer {token}"})
        body = health()
        assert body["status"] == "ok"
        assert body["notes_count"] == 1
        assert body["pending_vector"] == 1  # Phase 2 — all pending
        assert body["pending_summary"] == 1
        assert body["embedding_ok"] is None  # Phase 8: a save does not call the encoder
        assert body["summarizer_ok"] is None
        client.delete("/notes/1", headers={"Authorization": f"Bearer {token}"})
        assert health()["notes_count"] == 0
        assert health()["pending_vector"] == 0  # trash is not in the counters


class TestFreshnessFilter:
    """no29-01: `updated_after` on the REST surface of the operator (GET /notes, /search)."""

    def _create(self, client: TestClient, token: str, text: str, title: str) -> dict:
        response = client.post(
            "/notes", json={"text": text, "title": title},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201, response.text
        return response.json()

    def _set_updated_at(self, db_path: str, note_id: int, stamp: str) -> None:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE notes SET updated_at = ? WHERE id = ?", (stamp, note_id)
            )

    def test_rest_search_and_list_updated_after(
        self, client: TestClient, token: str, test_env: dict[str, str]
    ) -> None:
        first = self._create(
            client, token, "Рест: свежая заметка про TaskFlow деплой", "Рест-свежая"
        )
        second = self._create(
            client, token, "Рест: старая заметка про TaskFlow деплой", "Рест-старая"
        )
        db = test_env["DB_PATH"]
        self._set_updated_at(db, second["id"], "2026-01-01T00:00:00Z")
        self._set_updated_at(db, first["id"], "2026-03-01T00:00:00Z")
        headers = {"Authorization": f"Bearer {token}"}
        boundary = "2026-02-01T00:00:00Z"

        listed = client.get(
            "/notes", params={"updated_after": boundary}, headers=headers
        ).json()
        assert [item["id"] for item in listed["items"]] == [first["id"]]
        assert listed["total"] == 1

        found = client.get(
            "/search",
            params={"q": "TaskFlow деплой", "updated_after": boundary},
            headers=headers,
        ).json()
        assert [r["id"] for r in found["results"]] == [first["id"]]

        bad_list = client.get(
            "/notes", params={"updated_after": "за неделю"}, headers=headers
        )
        assert bad_list.status_code == 422
        assert "updated_after" in bad_list.json()["detail"]
        bad_search = client.get(
            "/search", params={"q": "TaskFlow", "updated_after": "xx"},
            headers=headers,
        )
        assert bad_search.status_code == 422
        assert "updated_after" in bad_search.json()["detail"]

    def test_rest_list_inclusive_boundary(
        self, client: TestClient, token: str, test_env: dict[str, str]
    ) -> None:
        """№29 (FR-2.6/FR-2.7): the `updated_after` boundary is inclusive and on REST as well.

        Why: REST is the same service handle as in MCP, but the acceptance runs it
        separately; a divergence of the boundaries between the surfaces the operator would see as
        "on REST the filter cuts differently". We check both sides of the boundary: the note,
        changed EXACTLY at the second of the boundary, is visible in `GET /notes`, and a deliberately
        older one — is not (neither in `items`, nor in `total`).
        """
        on_boundary = self._create(
            client, token, unique("Рест: ровно на границе"), "Рест-граница"
        )
        stale = self._create(
            client, token, unique("Рест: заведомо старее границы"), "Рест-старее"
        )
        db = test_env["DB_PATH"]
        boundary = "2001-01-01T00:00:00Z"
        self._set_updated_at(db, on_boundary["id"], boundary)
        self._set_updated_at(db, stale["id"], "2000-01-01T00:00:00Z")
        headers = {"Authorization": f"Bearer {token}"}

        listed = client.get(
            "/notes", params={"updated_after": boundary}, headers=headers
        ).json()
        ids = [item["id"] for item in listed["items"]]
        assert on_boundary["id"] in ids
        assert stale["id"] not in ids
        assert listed["total"] == 1

        # the boundary one second later — and the "fresh" one has become deliberately older: no
        later = client.get(
            "/notes", params={"updated_after": "2001-01-01T00:00:01Z"},
            headers=headers,
        ).json()
        assert later["items"] == []
        assert later["total"] == 0


class TestCommentSearchRest:
    """no24-02 (3.2.0): a separate search of the comments on REST — `GET /notes/comments`."""

    def _create(
        self, client: TestClient, token: str, text: str, title: str
    ) -> dict:
        response = client.post(
            "/notes", json={"text": text, "title": title},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201, response.text
        return response.json()

    def test_rest_comment_search_route(self, client: TestClient, token: str) -> None:
        """`GET /notes/comments?q=...` returns the comments; it is declared before /notes/{id}."""
        headers = {"Authorization": f"Bearer {token}"}
        note = self._create(client, token, "Рест: заметка с пометкой", "Рест-пометка")
        client.put(
            f"/notes/{note['id']}", json={"comment": "уникальнаяпометка рест"},
            headers=headers,
        )

        found = client.get(
            "/notes/comments", params={"q": "уникальнаяпометка"}, headers=headers
        )
        assert found.status_code == 200, found.text
        hits = found.json()["results"]
        assert [h["id"] for h in hits] == [note["id"]]
        assert hits[0]["comment"] == "уникальнаяпометка рест"

        # the route is declared EARLIER than /notes/{note_id}: the segment is not "eaten" as an id
        empty = client.get(
            "/notes/comments", params={"q": "неттакогослова"}, headers=headers
        )
        assert empty.json()["results"] == []
        assert client.get("/notes/abc", headers=headers).status_code == 422

        # invalid q and updated_after → 422 (the domain validation)
        assert client.get(
            "/notes/comments", params={"q": ""}, headers=headers
        ).status_code == 422
        bad = client.get(
            "/notes/comments",
            params={"q": "пометка", "updated_after": "за неделю"},
            headers=headers,
        )
        assert bad.status_code == 422
        assert "updated_after" in bad.json()["detail"]