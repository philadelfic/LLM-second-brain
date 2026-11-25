"""S-19d9 (LSBN-S-21, 3.10.0) - the five canon gaps closed in this step.

    1. The think chain of the operation `structure_judge` (the canon
       7.1:35,173; 4.2.8:74; 3.3.3-Servicey:12): `STRUCTURE_JUDGE_THINK` ->
       `JUDGE_THINK` -> the client's default (None).
    2. The migration of `worker_jobs.slot` at the start of the contour.
    3. The knob `JUDGE_NO_OUTPUT_LIMITS` - it acts on the operation `judge`.
    4. The registry of the editable prompts - the JSON-contract keys are gone.
    5. The dead code of `summary.py` (`SPLIT_FACTS_MIN`, the branch on
       `CONTRACT_DELIMITER`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import pathlib

import pytest

from app.config import Settings
from app.services import summary as summary_mod
from app.services import worker as worker_mod
from app.services.llm_client import SlotSpec
from app.services.operations import operation_think
from app.services.promotion import StructureJudgeService
from app.services.prompts import EDITABLE_PROMPTS, SEED_VERSION, PromptRegistry
from app.storage.db import session, transaction


def _settings(**overrides: object) -> Settings:
    """The settings of a test contour (the mandatory env of the judge)."""
    base: dict[str, object] = {
        "judge_base_url": "http://127.0.0.1:1",
        "judge_model": "test-judge-model",
        "mcp_auth_token": "test-secret-token",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


# --- 1. the think chain -----------------------------------------------------


def test_the_think_chain_without_the_judge_knob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JUDGE_THINK is not set: the client's default (None - "thinking allowed"),
    as in 3.9.0 operation."""
    monkeypatch.delenv("JUDGE_THINK", raising=False)
    settings = _settings()
    spec, _sources = SlotSpec.for_operation("structure_judge", settings)
    assert spec.think is None
    assert operation_think("structure_judge", settings) is None
    # The judge operation keeps its own code default.
    judge, _ = SlotSpec.for_operation("judge", settings)
    assert judge.think is False


def test_the_think_chain_with_the_judge_knob_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JUDGE_THINK=false: the structure judge inherits the thoughtless verdict."""
    monkeypatch.setenv("JUDGE_THINK", "false")
    settings = _settings()
    spec, _ = SlotSpec.for_operation("structure_judge", settings)
    assert spec.think is False
    judge, _ = SlotSpec.for_operation("judge", settings)
    assert judge.think is False


def test_the_think_chain_with_the_judge_knob_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JUDGE_THINK=true: the structure judge thinks too."""
    monkeypatch.setenv("JUDGE_THINK", "true")
    monkeypatch.setenv("JUDGE_NUM_PREDICT", "4096")
    settings = _settings()
    spec, _ = SlotSpec.for_operation("structure_judge", settings)
    assert spec.think is True
    judge, _ = SlotSpec.for_operation("judge", settings)
    assert judge.think is True


def test_the_own_think_flag_of_the_structure_judge_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STRUCTURE_JUDGE_THINK is its own value - the chain stops there."""
    monkeypatch.delenv("JUDGE_THINK", raising=False)
    monkeypatch.setenv("STRUCTURE_JUDGE_THINK", "true")
    settings = _settings()
    spec, _ = SlotSpec.for_operation("structure_judge", settings)
    assert spec.think is True
    monkeypatch.setenv("STRUCTURE_JUDGE_THINK", "false")
    settings = _settings()
    spec, _ = SlotSpec.for_operation("structure_judge", settings)
    assert spec.think is False


def test_the_think_chain_of_the_structure_judge_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`StructureJudgeService._think` - the service point of the chain.

    The spec is checked above; the live path of the judge is the service -
    the same chain: STRUCTURE_JUDGE_THINK -> JUDGE_THINK -> the client's
    default (None).
    """
    monkeypatch.delenv("JUDGE_THINK", raising=False)
    monkeypatch.delenv("STRUCTURE_JUDGE_THINK", raising=False)
    assert StructureJudgeService(_settings())._think() is None

    monkeypatch.setenv("JUDGE_THINK", "false")
    assert StructureJudgeService(_settings())._think() is False

    monkeypatch.setenv("STRUCTURE_JUDGE_THINK", "true")
    assert StructureJudgeService(_settings())._think() is True


# --- 2. the migration of `worker_jobs.slot` -----------------------------------


def test_the_migration_of_the_legacy_slots_is_idempotent(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The legacy rows move to the operation names; the second run is a no-op."""
    settings = _settings(db_path=str(tmp_path / "notes.db"))
    worker_mod.ensure_worker_jobs_schema(settings)
    with session(settings) as conn, transaction(conn):
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id) VALUES (?, ?, ?)",
            ("summary", "merge", 1),
        )
        conn.execute(
            "INSERT INTO worker_jobs (slot, kind, note_id) VALUES (?, ?, ?)",
            ("nodes", "reclass", 2),
        )
    caplog.set_level(logging.INFO)
    counters = worker_mod.migrate_slots_at_startup(settings)
    assert counters["migrated"] == 2
    with session(settings) as conn:
        slots = [
            row["slot"]
            for row in conn.execute(
                "SELECT slot FROM worker_jobs ORDER BY id"
            ).fetchall()
        ]
    assert slots == ["merge", "classify"]
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == worker_mod.SLOT_MIGRATION_EVENT
    ]
    assert len(events) == 1
    # The second start: nothing moves and no second journal record.
    again = worker_mod.migrate_slots_at_startup(settings)
    assert again["migrated"] == 0
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == worker_mod.SLOT_MIGRATION_EVENT
    ]
    assert len(events) == 1


def test_the_contour_start_calls_the_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The migration runs at the start of the contour (the worker's `run`)."""
    calls: list[Settings] = []
    monkeypatch.setattr(
        worker_mod, "migrate_slots_at_startup", lambda settings: calls.append(settings)
    )
    monkeypatch.setattr(worker_mod, "build_job_specs", lambda *args, **kwargs: ())
    settings = _settings()

    class _Dummy:
        _settings = settings

        async def _startup_attention_reset_async(self) -> None:
            return None

    asyncio.run(worker_mod.BackgroundWorker.run(_Dummy()))  # type: ignore[arg-type]
    assert len(calls) == 1


# --- 3. the knob `JUDGE_NO_OUTPUT_LIMITS` -------------------------------------


def test_the_judge_no_output_limits_knob_is_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The knob acts on the operation `judge` (the slot layer is gone)."""
    monkeypatch.setenv("JUDGE_NO_OUTPUT_LIMITS", "true")
    settings = _settings()
    spec, _ = SlotSpec.for_operation("judge", settings)
    assert spec.no_output_limits is True
    other, _ = SlotSpec.for_operation("summarize", settings)
    assert other.no_output_limits is False


def test_the_judge_no_output_limits_knob_is_off_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JUDGE_NO_OUTPUT_LIMITS", raising=False)
    settings = _settings()
    spec, _ = SlotSpec.for_operation("judge", settings)
    assert spec.no_output_limits is False


# --- 4. the registry of the editable prompts ---------------------------------


def test_the_registry_has_no_json_contract_keys(tmp_path: pathlib.Path) -> None:
    """The legacy JSON-contract prompts are not editable any more."""
    assert "summary_merge_system" not in EDITABLE_PROMPTS
    assert "summary_split_system" not in EDITABLE_PROMPTS
    PromptRegistry(prompts_dir=tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert "summary_merge_system.txt" not in names
    assert "summary_split_system.txt" not in names
    meta = json.loads((tmp_path / "seed_meta.json").read_text(encoding="utf-8"))
    assert meta["seed_version"] == SEED_VERSION == "3.10.0"


def test_the_legacy_file_on_the_live_base_does_not_break_the_start(
    tmp_path: pathlib.Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The file that lies on the live base: the start works, the operator is warned."""
    (tmp_path / "summary_merge_system.txt").write_text(
        '{"legacy": true}', encoding="utf-8"
    )
    caplog.set_level(logging.WARNING)
    registry = PromptRegistry(prompts_dir=tmp_path)
    assert registry.summary_merge_system_delimiter.strip()
    assert any(
        "summary_merge_system.txt" in record.getMessage() for record in caplog.records
    )


# --- 5. the dead code of `summary.py` -----------------------------------------


def test_the_dead_code_of_summary_is_gone() -> None:
    """`SPLIT_FACTS_MIN` and the branch on `CONTRACT_DELIMITER` are gone."""
    source = pathlib.Path(summary_mod.__file__).read_text(encoding="utf-8")
    assert "SPLIT_FACTS_MIN" not in source
    assert "if contract == CONTRACT_DELIMITER" not in source
    assert not hasattr(summary_mod, "SPLIT_FACTS_MIN")
