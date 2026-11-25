"""memory_save as an array (LSBN-F-23, p. 3): several notes per operation.

The handler accepts a `notes` array ON TOP of the scalar contract: an agent whose
text does not fit the soft limit (LSBN-S-1) saves 2–3 self-contained
notes in one action; merging (p. 5) writes its parts the same way.
Each note is validated ELEMENT-WISE — an error in one does not sink the others;
the answer carries each note's id and title.

The LLM is not called: save is synchronous and model-free (vectorization is background).
"""

from __future__ import annotations

import pytest
from fakes import HashEmbedder, clear_seeded_skills

from app.config import get_settings
from app.services import Services
from app.services.namespaces import NamespaceService
from app.services.notes import NoteService
from app.storage.db import init_db, session
from app.transport.mcp import SAVE_NOTES_MAX, build_mcp, tool_descriptions


# 3.4.1 (LSBN-T-26): texts with the limit number are assembled by functions of
# the settings — here assembly is from test-environment values (the role of the former
# constants; the number comes from Settings, not a literal).
TOOL_DESCRIPTIONS = tool_descriptions(get_settings().max_note_chars)

# The soft-refusal boundary in batch-save comes from the environment settings (LSBN-T-26).
LONG_TEXT = "x" * (get_settings().max_note_chars + 1)

DIM = 64


def _services(settings) -> Services:
    return Services(
        notes=NoteService(settings, HashEmbedder(DIM)),
        search=None,
        embedding=HashEmbedder(DIM),
        dedup=None,
        summary=None,
        judge=None,
        backup=None,
        namespaces=NamespaceService(settings),
        classifier=None,
        promotion=None,
        user_facts=None,
        terms=None,
        links=None,
        skills=None,
    )


@pytest.fixture
def mcp(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    clear_seeded_skills(settings)
    return build_mcp(settings, _services(settings))


async def _call(mcp, name: str, arguments: dict) -> dict:
    return (await mcp.call_tool(name, arguments)).structured_content




class TestSaveArray:
    @pytest.mark.asyncio
    async def test_array_saves_each_and_returns_ids_titles(self, mcp) -> None:
        """Standard array: each note saved, the answer is id+title per each."""
        body = await _call(
            mcp,
            "memory_save",
            {
                "notes": [
                    {"text": "Встреча 12 сентября в 14:00, переговорная Браво.", "title": "Встреча сентября"},
                    {"text": "Роадстран обновлён до осени 2026.", "title": "Роадстран"},
                ]
            },
        )
        assert body["stored_count"] == 2
        assert [n["title"] for n in body["notes"]] == ["Встреча сентября", "Роадстран"]
        assert all(n["stored"] is True for n in body["notes"])
        with session(get_settings()) as conn:
            rows = conn.execute(
                "SELECT id, title, text FROM notes ORDER BY id"
            ).fetchall()
        assert [r["title"] for r in rows] == ["Встреча сентября", "Роадстран"]
        assert [int(n["id"]) for n in body["notes"]] == [r["id"] for r in rows]

    @pytest.mark.asyncio
    async def test_array_validates_each_note_separately(self, mcp) -> None:
        """An error in one element (no title, text longer than the limit) does not sink
        the others: the answer is element-wise — stored/hint for the problematic ones."""
        body = await _call(
            mcp,
            "memory_save",
            {
                "notes": [
                    {"text": "Заметка без названия не сохранится."},
                    {"text": LONG_TEXT, "title": "Слишком длинно"},
                    {"text": "Эта сохранится.", "title": "Гуд"},
                ]
            },
        )
        assert body["stored_count"] == 1
        assert body["notes"][0]["stored"] is False
        assert "title" in body["notes"][0]["hint"]
        assert body["notes"][1]["stored"] is False
        assert str(get_settings().max_note_chars) in body["notes"][1]["hint"]
        assert body["notes"][2]["stored"] is True

    @pytest.mark.asyncio
    async def test_array_and_text_are_exclusive(self, mcp) -> None:
        """Mixing `notes` and `text` is not allowed — soft refusal with a hint."""
        body = await _call(
            mcp,
            "memory_save",
            {
                "text": "скалярный текст",
                "notes": [{"text": "массивный текст", "title": "Массив"}],
            },
        )
        assert body["stored"] is False
        assert "either" in body["hint"]
        with session(get_settings()) as conn:
            assert conn.execute("SELECT COUNT(*) c FROM notes").fetchone()["c"] == 0

    @pytest.mark.asyncio
    async def test_array_item_must_be_object_with_text(self, mcp) -> None:
        """A non-object inside the array is rejected by the call SCHEMA (ToolError); an object
        without text reaches element-wise validation — refusal with a hint."""
        with pytest.raises(Exception, match="valid dictionary"):
            await _call(
                mcp,
                "memory_save",
                {"notes": ["строка вместо объекта"]},
            )
        body = await _call(
            mcp,
            "memory_save",
            {"notes": [{"title": "Без текста"}]},
        )
        assert body["stored_count"] == 0
        assert body["notes"][0]["stored"] is False
        assert "text" in body["notes"][0]["hint"]

    @pytest.mark.asyncio
    async def test_array_schema_is_capped(self, mcp) -> None:
        """The array ceiling is SAVE_NOTES_MAX (the order of the memory_get id ceiling):
        SAVE_NOTES_MAX+1 elements are rejected by the call schema."""
        assert SAVE_NOTES_MAX == 20
        with pytest.raises(Exception, match="notes"):
            await _call(
                mcp,
                "memory_save",
                {
                    "notes": [
                        {"text": f"заметка {i}", "title": f"Заметка {i}"}
                        for i in range(SAVE_NOTES_MAX + 1)
                    ]
                },
            )

    def test_description_carries_array_rule(self) -> None:
        """P. 8: the handler description carries the rule "does not fit the limit → several
        self-contained notes in one call via notes"."""
        text = TOOL_DESCRIPTIONS["memory_save"]
        assert "`notes`" in text and "SEVERAL" in text
        assert "self-contained" in text
