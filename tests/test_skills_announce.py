"""The tests of the announcement of the skills in the MCP instructions and of the skill-creator seed (lsb-0007-04).

ARCH lsb-0007 §3.5–§3.6, §3.8: the announcement block — the TAIL of the instructions (the manifest,
the rules and the namespace map do not change); the freshness — the ServerMiddleware
(`InstructionsRefresher`), which rebuilds the instructions on every initialize;
the assembly before init_db — a degradation by the pattern of the map (the instructions are valid); the seed
of the skill-creator — idempotent, with a marker in `skills_meta` (a deleted one does not
come back). We verify the texts of the seed with the verbatim literals of the canon §3.8.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from fakes import HashEmbedder

from app.config import get_settings
from app.services import Services
from app.services.namespaces import NamespaceService
from app.services.skills import SkillsService
from app.services.terms import TermsService
from app.services.user_facts import UserFactsService
from app.storage.db import CREATOR_SKILL_SEED_KEY, init_db, session
from app.transport.mcp import (
    server_instructions,
    InstructionsRefresher,
    _logs_section,
    _note_lifetime_section,
    _skills_announce,
    build_instructions,
    build_mcp,
)


# 3.4.1 (LSBN-T-26): the texts with the limit number are composed by the functions from
# the settings — here the composition from the values of the test environment (the role of the previous
# constants; the number comes from Settings, not a literal).
SERVER_INSTRUCTIONS = server_instructions(get_settings().max_note_chars)

DIM = 64

# --- The verbatim canon of the arch doc §3.8 (the skill-creator seed; edit only there) --

CANON_CREATOR = {
    "name": "Create skills",
    "description": "How to add or update a skill in this memory",
    "steps": (
        "1) search for a similar skill; 2) name and description; 3) steps and "
        "text; 4) save; 5) read back and check."
    ),
    "text": (
        "1) Call skills_search with the task wording: a similar skill exists → "
        "update it (skills_save with id), never create a duplicate. 2) name ≤65 "
        "characters (≤5 words recommended); description ≤400 — what the "
        "procedure does. 3) steps ≤1000 — the order (what after what); text "
        "≤7500 — what exactly each step does (result/format/rule); keep the "
        '"how to execute" wording in the global instruction_template, never '
        "duplicate it per skill. 4) Optional class fields (trigger, mode, "
        "preconditions, fallbacks, invariant, exceptions, guardrails, "
        "references, output_contract, behavior_contract) and example (≤2000) — "
        "only when this skill class needs them. 5) skills_save, then skills_get "
        "to check that the procedure reads as a ready-to-execute routine. "
        "6) Self-improvement: when you are sure a skill can be improved, "
        "propose the exact edit (what and why) and ask the user for approval; "
        "apply it only after approval — the server keeps the previous version "
        "as a copy automatically."
    ),
}

ANNOUNCE_HEAD = "Available skills (id — name: description):"
MORE_LINE = "  (+{n} more — skills_list)"
DEGRADED = "loads at startup"


def form(**overrides: object) -> dict[str, object]:
    """A valid skill form; the overrides edit the separate fields."""
    payload: dict[str, object] = {
        "name": "Rotate the keys",
        "description": "How to rotate the keys",
        "steps": "1) run rotate.sh",
        "text": "Run rotate.sh, then verify /health.",
    }
    payload.update(overrides)
    return payload


def _services(settings, embedding, skills: bool = True) -> Services:
    """The in-process assembly: the skills area + a DI embedder (the rest — None)."""
    return Services(
        notes=None,
        search=None,
        embedding=embedding,
        dedup=None,
        summary=None,
        judge=None,
        backup=None,
        namespaces=NamespaceService(settings),
        classifier=None,
        promotion=None,
        skills=SkillsService(settings, embedding=embedding) if skills else None,
        user_facts=UserFactsService(settings, embedding=embedding),
        terms=TermsService(settings, embedding=embedding),
        links=None,
    )


@pytest.fixture
def setup(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """An initialized DB (with the seed) + the services with a deterministic embedder."""
    monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
    get_settings.cache_clear()
    settings = get_settings()
    init_db(settings)
    return settings, _services(settings, HashEmbedder(DIM))


def _creator_rows(settings) -> list:
    """The active `skills` records with the name of the seed (for the idempotency checks)."""
    with session(settings) as conn:
        return conn.execute(
            "SELECT id, name, description, steps, text, extra, vector_status "
            "FROM skills WHERE name = ? AND deleted_at IS NULL",
            (CANON_CREATOR["name"],),
        ).fetchall()


def _seeded(settings) -> bool:
    """The marker of the skill-creator seed in `skills_meta`."""
    with session(settings) as conn:
        return (
            conn.execute(
                "SELECT 1 FROM skills_meta WHERE key = ?",
                (CREATOR_SKILL_SEED_KEY,),
            ).fetchone()
            is not None
        )


async def _initialize(mcp, refresher) -> str:
    """Run the rebuild as on `initialize` and return the instructions of the server."""

    async def call_next(ctx):
        return None

    await refresher(SimpleNamespace(method="initialize"), call_next)
    return mcp.instructions


class TestAnnounceBlock:
    """The announcement block — the tail of the instructions: the composition, the budget, the degradation (§3.5)."""

    def test_block_is_tail_and_base_unchanged(self, setup) -> None:
        settings, services = setup
        tail = _logs_section(services, settings)  # f10-04 §10: the tail of the logs area
        # no46-02: as the VERY last tail — the line about the lifetime of the note.
        lifetime = _note_lifetime_section(services, settings)
        base = build_instructions(_services(settings, HashEmbedder(DIM), skills=False))
        full = build_instructions(services)
        # A regression: the manifest and the map are the same, the block is only appended with a tail; after
        # the announcement goes only the static section of the logs area (f10-04, §10)
        # and the line about the lifetime of the note (no46-02).
        assert base.startswith(SERVER_INSTRUCTIONS)
        assert "Node map (path: description)" in base
        assert ANNOUNCE_HEAD not in base
        core = base[: -len(tail + lifetime)]
        assert full == core + _skills_announce(services) + tail + lifetime
        assert full.startswith(core)

    def test_empty_registry_has_no_block(self, setup) -> None:
        settings, services = setup
        for item in services.skills.announce_items():
            services.skills.delete(item["id"])
        text = build_instructions(services)
        assert ANNOUNCE_HEAD not in text
        assert "Skills are stored procedures" not in text
        assert text.startswith(SERVER_INSTRUCTIONS)

    def test_row_format_and_description_cut(self, setup) -> None:
        settings, services = setup
        assert services.skills.save(**form(description="d" * 200))["created"] is True
        text = build_instructions(services)
        skill_id = next(
            item["id"]
            for item in services.skills.announce_items()
            if item["name"] == "Rotate the keys"
        )
        assert ANNOUNCE_HEAD in text
        assert f"  - {skill_id} — Rotate the keys: {'d' * 120}\n" in text
        assert "d" * 121 not in text

    def test_budget_and_overflow_line(self, setup) -> None:
        settings, services = setup
        # The mass registry — by direct INSERTs: the goal of the test is the budget of the block,
        # and not the path of the record (the antisynonymy rightly cuts the close descriptions).
        with session(settings) as conn:
            for index in range(40):
                conn.execute(
                    "INSERT INTO skills (name, description, steps, text, "
                    "version, vector_status) VALUES (?, ?, '', '', 1, 'pending')",
                    (f"Skill {index:02d}", "d" * 140),
                )
        block = _skills_announce(services)
        tail = _logs_section(services, settings)
        lifetime = _note_lifetime_section(services, settings)
        assert len(block) <= settings.skill_announce_max_chars == 2000
        assert build_instructions(services).endswith(block + tail + lifetime)
        rows = [line for line in block.splitlines() if line.startswith("  - ")]
        more = re.search(r"\(\+(\d+) more — skills_list\)$", block)
        assert more is not None and block.rstrip().endswith("more — skills_list)")
        assert MORE_LINE.format(n=int(more.group(1))) + "\n" in block
        total = len(services.skills.announce_items())
        assert int(more.group(1)) == total - len(rows)
        assert int(more.group(1)) > 0

    def test_build_before_init_db_degrades(self, test_env: dict[str, str],
                                           monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EMBEDDING_DIM", str(DIM))
        get_settings.cache_clear()
        settings = get_settings()  # init_db was not called — the DB is empty
        services = _services(settings, HashEmbedder(DIM))
        text = build_instructions(services)  # without an exception
        assert text.startswith(SERVER_INSTRUCTIONS)
        assert DEGRADED in text
        assert ANNOUNCE_HEAD not in text


class TestInstructionsRefresher:
    """The freshness of the announcement: the ServerMiddleware rebuilds the instructions on initialize."""

    @pytest.mark.asyncio
    async def test_refresh_sees_new_and_deleted_skills(self, setup) -> None:
        settings, services = setup
        mcp = build_mcp(settings, services)
        refresher = next(
            item
            for item in mcp.middleware
            if isinstance(item, InstructionsRefresher)
        )
        # The seed is visible to the first connection.
        first = await _initialize(mcp, refresher)
        assert ANNOUNCE_HEAD in first and CANON_CREATOR["name"] in first
        # A skill created between the initialize — the second handshake returns it.
        services.skills.save(**form())
        second = await _initialize(mcp, refresher)
        assert ANNOUNCE_HEAD in second
        assert "Rotate the keys: How to rotate the keys" in second
        assert first != second
        # The skills are deleted — they disappeared from the announcement (there is no block at all).
        for item in services.skills.announce_items():
            services.skills.delete(item["id"])
        third = await _initialize(mcp, refresher)
        assert ANNOUNCE_HEAD not in third
        assert "Rotate the keys" not in third

    @pytest.mark.asyncio
    async def test_other_methods_do_not_touch_instructions(self, setup) -> None:
        settings, services = setup
        mcp = build_mcp(settings, services)
        refresher = next(
            item
            for item in mcp.middleware
            if isinstance(item, InstructionsRefresher)
        )
        before = mcp.instructions
        services.skills.save(**form())

        async def call_next(ctx):
            return None

        await refresher(SimpleNamespace(method="tools/list"), call_next)
        assert mcp.instructions == before


class TestCreatorSeed:
    """The skill-creator seed: the verbatim canon, the idempotency, the non-return (§3.6)."""

    def test_seed_is_verbatim_and_idempotent(self, setup) -> None:
        settings, services = setup
        init_db(settings)  # a repeated start of the service
        rows = _creator_rows(settings)
        assert len(rows) == 1
        row = rows[0]
        assert row["name"] == CANON_CREATOR["name"]
        assert row["description"] == CANON_CREATOR["description"]
        assert row["steps"] == CANON_CREATOR["steps"]
        assert row["text"] == CANON_CREATOR["text"]
        assert row["extra"] is None
        assert row["vector_status"] == "pending"
        assert _seeded(settings)
        # The announcement sees the seed.
        assert CANON_CREATOR["name"] in _skills_announce(services)

    def test_deleted_seed_is_not_resurrected(self, setup) -> None:
        settings, services = setup
        services.skills.delete(_creator_rows(settings)[0]["id"])
        init_db(settings)
        assert _creator_rows(settings) == []
        assert _seeded(settings)  # the marker survived the deletion of the skill
        assert ANNOUNCE_HEAD not in build_instructions(services)

    def test_existing_active_record_blocks_duplicate(self, setup) -> None:
        settings, _ = setup
        with session(settings) as conn:  # there is no marker, the record with the name of the seed is there
            conn.execute(
                "DELETE FROM skills_meta WHERE key = ?", (CREATOR_SKILL_SEED_KEY,)
            )
        init_db(settings)
        assert len(_creator_rows(settings)) == 1  # no copy appeared
        assert _seeded(settings)  # and a later deletion does not resurrect the seed
