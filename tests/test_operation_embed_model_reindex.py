"""The reindex compares the OPERATIONAL embedding model (release 3.9.0, LSBN-S-18).

    The I-1 finding of the batch check: in the `operation` mode the reindex
    compared the SLOT value (`EMBEDDING_MODEL`) while the vectorization encoded
    with the OPERATION value (`EMBED_MODEL`) - a switch of the flag silently
    corrupted the vectors (the reindex did not see the change).

    The criteria of the step:
      1. a change of the model is visible - a reindex;
      2. no false reindex: an unchanged configuration - no reindex;
      3. the meta holds the EFFECTIVE value (`EMBED_MODEL`), not the slot one;
      4. the provider of the operation (`EMBED_PROVIDER`) is visible too - a
         provider change under the same model name means incompatible vectors.

    Release 3.10.0 (LSBN-S-21): the mode of the slot layer is gone - the
    comparison is against the model of the `embed` operation only
    (`SlotSpec.for_operation("embed", settings)`), in every case.

    The pilot's ruling (the same root): the meta now holds the effective value,
    so its consumers must compare against the same source:
      6. the backup check (`embedding_mismatch`) compares the meta with the
         EFFECTIVE model - in the `operation` mode a snapshot built with the
         operation model is NOT a mismatch;
      7. the message of the manual reindex shows the model the re-encoding
         really uses - the effective one.
"""

from __future__ import annotations

import logging
import sqlite3

import pytest

from app.config import Settings, get_settings
from app.services.backup import EMBEDDING_MISMATCH, BackupService
from app.storage.db import init_db, session
from scripts.reindex import main as reindex_main


def make_settings(monkeypatch: pytest.MonkeyPatch, tmp_path, **env: str) -> Settings:
    """The settings of a fresh test DB with the given env overrides."""
    monkeypatch.setenv("DB_PATH", str(tmp_path / "notes.db"))
    monkeypatch.setenv("EMBEDDING_DIM", "8")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return get_settings()


def meta_of(settings: Settings) -> dict[str, str]:
    """The meta records of the DB (the whole table as a dict)."""
    with session(settings) as conn:
        return {
            key: value for key, value in conn.execute("SELECT key, value FROM meta")
        }


def reindex_events(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """The `reindex_started` events of the log."""
    return [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "reindex_started"
    ]


def test_the_operation_mode_sees_the_model_change(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Criterion 1: a new `EMBED_MODEL` (the model of the `embed` operation) - a reindex.

                The event carries the EFFECTIVE values (from/to the model of
                the `embed` operation), and the meta is rewritten with them.
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="first-embed-model",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(settings)
    assert meta_of(settings)["embedding_model"] == "first-embed-model"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        monkeypatch.setenv("EMBED_MODEL", "other-embed-model")
        get_settings.cache_clear()
        init_db(get_settings())

    started = reindex_events(caplog)
    assert len(started) == 1
    assert started[0].from_model == "first-embed-model"  # type: ignore[attr-defined]
    assert started[0].to_model == "other-embed-model"  # type: ignore[attr-defined]
    assert meta_of(settings)["embedding_model"] == "other-embed-model"


def test_no_false_reindex_in_the_operation_mode(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Criterion 2: an unchanged configuration - no reindex on the next start.

                The meta holds the effective value, so the next start compares
                it with the same value and stays quiet (a slot value in the
                meta would cause a needless reindex on every start).
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(settings)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        get_settings.cache_clear()
        init_db(get_settings())

    assert not reindex_events(caplog)
    assert meta_of(settings)["embedding_model"] == "op-embed-model"


def test_the_meta_matches_the_operation_model_on_a_copy_of_the_db(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The acceptance criterion of P6: `meta.embedding_model` is compared with the model
    of the `embed` operation — on a match there is NO reindex (a copy of the live DB).

                A test on a copy: a base built with the model of the `embed` operation,
                is opened with the same `EMBED_MODEL` — the vectors are not recalculated
                (there is no `reindex_started` event). A change of `EMBED_MODEL` — a reindex
                (all the vectors are recalculated: a consequence for the rollout).
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="qwen3-embedding:4b",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(settings)
    assert meta_of(settings)["embedding_model"] == "qwen3-embedding:4b"

    # A copy of the live base — the same file, a second start.
    copy_path = tmp_path / "copy.db"
    copy_path.write_bytes((tmp_path / "notes.db").read_bytes())
    monkeypatch.setenv("DB_PATH", str(copy_path))
    get_settings.cache_clear()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        init_db(get_settings())

    # The model of the operation matched the meta table — no reindex.
    assert not reindex_events(caplog)
    assert meta_of(get_settings())["embedding_model"] == "qwen3-embedding:4b"

    # But a change of the operation's model — a reindex (a recalculation of all the vectors).
    caplog.clear()
    monkeypatch.setenv("EMBED_MODEL", "qwen3-embedding:0.6b")
    get_settings.cache_clear()
    with caplog.at_level(logging.INFO, logger="app"):
        init_db(get_settings())
    started = reindex_events(caplog)
    assert len(started) == 1
    assert started[0].from_model == "qwen3-embedding:4b"  # type: ignore[attr-defined]
    assert started[0].to_model == "qwen3-embedding:0.6b"  # type: ignore[attr-defined]


def test_the_meta_holds_the_effective_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4: the meta holds `EMBED_MODEL`, not the slot `EMBEDDING_MODEL`."""
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(settings)

    meta = meta_of(settings)
    assert meta["embedding_model"] == "op-embed-model"
    assert meta["embedding_model"] != "qwen3-embedding:8b"


def test_the_operation_provider_is_visible(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Criterion 5: a change of `EMBED_PROVIDER` - a reindex too.

                A provider change under the same model name means vectors of
                another provider - incompatible ones.
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBED_PROVIDER="ollama",
    )
    init_db(settings)
    assert meta_of(settings)["embedding_provider"] == "ollama"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        monkeypatch.setenv("EMBED_PROVIDER", "openai")
        get_settings.cache_clear()
        init_db(get_settings())

    started = reindex_events(caplog)
    assert len(started) == 1
    assert started[0].from_provider == "ollama"  # type: ignore[attr-defined]
    assert started[0].to_provider == "openai"  # type: ignore[attr-defined]
    assert meta_of(settings)["embedding_provider"] == "openai"


def test_the_missing_provider_key_gets_the_effective_value(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The zero migration of the provider key: the effective value is written
    WITHOUT a reindex (the chunk-key pattern of the pre-Phase-11 databases)."""
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBED_PROVIDER="openai",
    )
    init_db(settings)
    with session(settings) as conn:
        conn.execute("DELETE FROM meta WHERE key = 'embedding_provider'")

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app"):
        get_settings.cache_clear()
        init_db(get_settings())

    assert not reindex_events(caplog)
    assert meta_of(settings)["embedding_provider"] == "openai"




def test_the_backup_check_compares_the_effective_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6: the backup check compares the meta with the EFFECTIVE model.

                In the `operation` mode the meta holds `EMBED_MODEL` - a snapshot
                built with it is NOT a mismatch (the old comparison with the
                slot value reported a mismatch at every check); a snapshot of
                another model IS a mismatch.
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(settings)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    service = BackupService(settings.model_copy(update={"backup_dir": str(backup_dir)}))
    target = service.snapshot()

    result = service.verify(target)
    assert result["ok"] is True
    assert result["checks"][EMBEDDING_MISMATCH] is False

    conn = sqlite3.connect(target)
    try:
        conn.execute(
            "UPDATE meta SET value = 'other-model:1b' WHERE key = 'embedding_model'"
        )
        conn.commit()
    finally:
        conn.close()
    assert service.verify(target)["checks"][EMBEDDING_MISMATCH] is True


def test_the_backup_check_compares_the_operation_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 6: the backup check compares the meta with the OPERATION model.

                The effective model is the one of the `embed` operation - the
                check does not change in 3.10.0 (the mode is gone): a snapshot
                of another model is a mismatch, as before.
    """
    settings = make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBEDDING_MODEL="slot-embed-model",
    )
    init_db(settings)
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    service = BackupService(settings.model_copy(update={"backup_dir": str(backup_dir)}))
    target = service.snapshot()

    assert service.verify(target)["checks"][EMBEDDING_MISMATCH] is False

    conn = sqlite3.connect(target)
    try:
        conn.execute(
            "UPDATE meta SET value = 'other-model:1b' WHERE key = 'embedding_model'"
        )
        conn.commit()
    finally:
        conn.close()
    assert service.verify(target)["checks"][EMBEDDING_MISMATCH] is True


def test_the_reindex_message_shows_the_effective_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Criterion 7: the manual reindex names the model it really uses.

                The script re-encodes with the effective model (the `embed`
                operation in the `operation` mode) - the message names it, not
                the slot value.
    """
    make_settings(
        monkeypatch,
        tmp_path,
        EMBED_MODEL="op-embed-model",
        EMBEDDING_MODEL="qwen3-embedding:8b",
    )
    init_db(get_settings())

    assert reindex_main(["--yes"]) == 0
    out = capsys.readouterr().out
    assert "модель: op-embed-model" in out
    assert "qwen3-embedding:8b" not in out


