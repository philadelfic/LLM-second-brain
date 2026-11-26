"""The common test environment.

The top-level setdefault is executed at the import of conftest — strictly BEFORE
the import of `app.main` (the module creates the application at the module level for uvicorn
and requires the mandatory env variables).
"""

from __future__ import annotations

import os
import pathlib
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

# A valid environment by default for all the tests.
# Loopback:1 — a surely closed port: the connection to «Ollama» fails
# instantly (ConnectError), without the DNS timeouts. The unit/e2e live by default
# in the mode «the external LLMs are unavailable» (NFR-3) — it is the standard degradation;
# the live Ollama — the integration tests with a separate marker (step 3.6),
# the successful path itself is tested via the deterministic HashEmbedder.
TEST_ENV: dict[str, str] = {
    "EMBEDDING_BASE_URL": "http://127.0.0.1:1",
    "SUMMARY_BASE_URL": "http://127.0.0.1:1",
    "SUMMARY_MODEL": "test-summary-model",
    # The LLM judge of the dedup (Phase 8, Stage 3.1; Phase 11 — the judge_* block):
    # mandatory as for the summarizer.
    "JUDGE_BASE_URL": "http://127.0.0.1:1",
    "JUDGE_MODEL": "test-judge-model",
    "MCP_AUTH_TOKEN": "test-secret-token",
    # The env of the OPERATIONS (release 3.10.0, LSBN-S-21): the mode of the
    # slot layer is ONE (`operation`) — the operations own their env and their
    # addresses, the group does not act. The values repeat the group ones (the
    # group env stays in the environment as a leftover and reaches nothing).
    "SUMMARIZE_BASE_URL": "http://127.0.0.1:1",
    "SUMMARIZE_MODEL": "test-summary-model",
    "TITLE_BASE_URL": "http://127.0.0.1:1",
    "TITLE_MODEL": "test-summary-model",
    "MERGE_BASE_URL": "http://127.0.0.1:1",
    "MERGE_MODEL": "test-summary-model",
    "SPLIT_BASE_URL": "http://127.0.0.1:1",
    "SPLIT_MODEL": "test-summary-model",
    "CLASSIFY_BASE_URL": "http://127.0.0.1:1",
    "CLASSIFY_MODEL": "test-summary-model",
    "DESCRIBE_BASE_URL": "http://127.0.0.1:1",
    "DESCRIBE_MODEL": "test-summary-model",
    "STRUCTURE_JUDGE_BASE_URL": "http://127.0.0.1:1",
    "STRUCTURE_JUDGE_MODEL": "test-judge-model",
    "EMBED_BASE_URL": "http://127.0.0.1:1",
    "EMBED_MODEL": "qwen3-embedding:8b",
}

for _name, _value in TEST_ENV.items():
    os.environ.setdefault(_name, _value)

# The import after the setting of the environment: app.main at the module level calls
# create_app(), which is fatal without the mandatory variables.
from app.config import get_settings
from app.main import create_app
from app.storage.db import init_db
from fakes import clear_seeded_skills


@pytest.fixture(autouse=True)
def test_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[dict[str, str]]:
    """A clean settings cache, a valid environment and a DB in a temporary folder."""
    db_path = tmp_path / "notes.db"
    monkeypatch.setenv("DB_PATH", str(db_path))
    # BACKUP_DIR — into a temporary folder: the default /data/backups is not available to the test process
    # (the root-owned /data) — the backup loop catches a PermissionError on
    # every start of the application (the noise of backup_failed + a rare flake of the observations;
    # phase 2, the approval of pool 7). The tests test_backup.py override it with their
    # monkeypatch.setenv — their value is applied later and wins.
    backup_dir = tmp_path / "backups"
    monkeypatch.setenv("BACKUP_DIR", str(backup_dir))
    env = {**TEST_ENV, "DB_PATH": str(db_path), "BACKUP_DIR": str(backup_dir)}
    get_settings.cache_clear()
    # LSBN-F-22 (M3): reset the process-level union context — the holder survives
    # the tests (the lifespan of the migration tests sets it to their own tmp base), and
    # it is foreign to the neighbouring tests: the search/notes/dedup would go to that base.
    # The import is local: the header of conftest is above the setdefault env (E402 — the canon).
    from app.services.migration import refresh_migration_context

    refresh_migration_context(get_settings())
    yield env
    get_settings.cache_clear()


@pytest.fixture
def client(test_env: dict[str, str]) -> Iterator[TestClient]:
    """A client to the application assembled from the test environment.

    The notifiers (the summarization and the vectorization) are disabled: the REST tests check
    the CRUD contracts and the pending counters deterministically (the worker sleeps on
    the back-off, and is not woken right away on save — otherwise after the save the first
    real attempt of the embedding would be visible and `/health.embedding_ok` would flake;
    the same for `/health.summarizer_ok`).

    Before the start of the application we remove the skill-creator seed (lsb-0007-04):
    a fresh DB carries the pending skill «Create skills», and the areas loop of the worker
    makes an attempt of the encoding right away — in the tests the external LLMs are unavailable, and
    `/health.embedding_ok` would become False non-deterministically (a race with the first
    iteration of the loop). The marker of the seed in `skills_meta` stays, therefore the lifespan
    does not recreate the seed; the tests of the notes/nodes work with an empty registry
    of the skills, and the seed itself is checked by tests/test_skills_announce.py.
    """
    settings = get_settings()
    init_db(settings)  # the schema + the seed + the marker — before the start of the application
    clear_seeded_skills(settings)  # an empty registry, the marker is in place
    with TestClient(create_app()) as test_client:
        test_client.app.state.services.notes.set_summary_notifier(None)
        # The vector notifier — in the same way: the worker is not woken instantly
        # on save and the pending states are read deterministically.
        test_client.app.state.services.notes.set_vector_notifier(None)
        yield test_client


@pytest.fixture
def token(test_env: dict[str, str]) -> str:
    """The test Bearer token."""
    return test_env["MCP_AUTH_TOKEN"]