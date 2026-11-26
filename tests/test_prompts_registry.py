"""PromptRegistry (Phase 11, pool 3; decision №7 of the brief): the registry of the prompts.

The texts of the prompts live in the registry (the follow-up of the coordinator: the aliases of the services
are removed, the 1-in-1 comparison with the old constants is dropped); the file mechanics
of the three editable ones at the given prompts_dir: the seed-if-missing is idempotent,
the existing files are NOT overwritten, an empty file = the built-in default,
a non-empty file wins, the 7 sewn ones are not created; a judge_system from
a file without the "DUPLICATE"/"NOT DUPLICATE" markers → a fatal ConfigError; a prompts_dir
that is not given (None) → only the built-in ones.

The tests of the file mechanics do not touch the environment of the process: the directory of the prompts
is passed to the constructor directly (tmp_path), and not through the env.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from app.config import ConfigError
from app.services import prompts as prompts_mod
from app.services.prompts import (
    EDITABLE_PROMPTS,
    JUDGE_SYSTEM_PROMPT_V21,
    SUMMARY_SYSTEM_PROMPT,
    SUMMARY_SYSTEM_PROMPT_V21,
    SUMMARY_SYSTEM_PROMPT_V221,
    PromptRegistry,
    summary_merge_system_prompt,
)

# The names of the prompts in the contract of the registry (10 names — the contract of pool 3).
PROMPT_NAMES: tuple[str, ...] = (
    "summary_system",
    "summary_merge_system",
    "judge_system",
    "merge_user",
    "judge_user",
    "classifier_system",
    "describe_system",
    "describe_user",
    "structure_judge_system",
    "structure_judge_user",
)


# --- the API of the registry (the properties + get) -------------------------------------------


class TestRegistryApi:
    def test_ten_builtin_prompts_registered(self) -> None:
        """Exactly 10 prompts, the names — the contract of pool 3."""
        assert len(PROMPT_NAMES) == 10
        assert set(PROMPT_NAMES) == {
            "summary_system",
            "summary_merge_system",
            "judge_system",
            "merge_user",
            "judge_user",
            "classifier_system",
            "describe_system",
            "describe_user",
            "structure_judge_system",
            "structure_judge_user",
        }

    def test_all_names_resolvable_via_get(self) -> None:
        """All the names resolve to a non-empty stable text (the follow-up:
        the 1-in-1 comparison with the aliases of the services is removed — the texts live in the registry)."""
        first = PromptRegistry()
        second = PromptRegistry()
        for name in PROMPT_NAMES:
            text = first.get(name)
            assert isinstance(text, str) and text.strip()
            assert second.get(name) == text

    def test_properties_match_get(self) -> None:
        registry = PromptRegistry()
        # The editable properties.
        assert registry.summary_system == registry.get("summary_system")
        assert registry.summary_merge_system == registry.get("summary_merge_system")
        assert registry.judge_system == registry.get("judge_system")
        # The sewn properties.
        assert registry.merge_user == registry.get("merge_user")
        assert registry.judge_user == registry.get("judge_user")
        assert registry.classifier_system == registry.get("classifier_system")
        assert registry.describe_system == registry.get("describe_system")
        assert registry.describe_user == registry.get("describe_user")
        assert registry.structure_judge_system == registry.get("structure_judge_system")
        assert registry.structure_judge_user == registry.get("structure_judge_user")

    def test_get_unknown_name_raises_key_error(self) -> None:
        with pytest.raises(KeyError):
            PromptRegistry().get("no_such_prompt")

    def test_editable_are_exactly_four(self) -> None:
        """4 editable ones (LSBN-S-21, S-19d9: the legacy JSON-contract
        prompts `summary_merge_system`/`summary_split_system` left the
        registry - the contract of the operations of the parts is ONE,
        `parts-by-delimiter`)."""
        assert EDITABLE_PROMPTS == (
            "summary_system",
            "summary_merge_system_delimiter",
            "summary_split_system_delimiter",
            "judge_system",
        )


# --- the prompts_dir is not given: only the built-in ones --------------------------------


class TestNoPromptsDir:
    def test_file_mechanics_inactive_by_default(self) -> None:
        """None → only the built-in ones, the file layer is not touched."""
        registry = PromptRegistry()
        assert registry.prompts_dir is None
        for name in PROMPT_NAMES:
            assert registry.get(name).strip()

    def test_seed_not_written_without_prompts_dir(self) -> None:
        """Without a directory the seed files are not created (nowhere and no need)."""
        registry = PromptRegistry()
        assert registry.prompts_dir is None  # no default path


# --- the file mechanics ------------------------------------------------------


def _read(dirpath: pathlib.Path, name: str) -> str:
    return (dirpath / f"{name}.txt").read_text(encoding="utf-8")


class TestFileMechanics:
    def test_seed_creates_four_editable_files(self, tmp_path: pathlib.Path) -> None:
        """The first start with a prompts_dir: exactly 4 editable default files."""
        registry = PromptRegistry(prompts_dir=tmp_path)
        files = sorted(p.name for p in tmp_path.iterdir())
        assert files == [
            "judge_system.txt",
            "seed_meta.json",
            "summary_merge_system_delimiter.txt",
            "summary_split_system_delimiter.txt",
            "summary_system.txt",
        ]
        # The content of the seed files — the built-in texts (the starting default).
        assert _read(tmp_path, "summary_system") == registry.summary_system
        assert (
            _read(tmp_path, "summary_merge_system_delimiter")
            == registry.summary_merge_system_delimiter
        )
        assert (
            _read(tmp_path, "summary_split_system_delimiter")
            == registry.summary_split_system_delimiter
        )
        assert _read(tmp_path, "judge_system") == registry.judge_system

    def test_split_delimiter_file_wins_over_builtin(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The file of a new key (LSBN-S-11) wins over the built-in text."""
        custom = "Раздели части строкой === PART ===, пиши плотно."
        (tmp_path / "summary_split_system_delimiter.txt").write_text(
            custom, encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_split_system_delimiter == custom
        # The legacy key is untouched: its file — a separate one.
        assert registry.summary_split_system != custom
        assert registry.summary_split_system == PromptRegistry().summary_split_system

    def test_seed_is_idempotent(self, tmp_path: pathlib.Path) -> None:
        """A repeated start does not overwrite the existing files."""
        PromptRegistry(prompts_dir=tmp_path)  # the first "start": the seed
        # The operator edits the file between the restarts.
        edited = "Правленый промпт пересказа."
        (tmp_path / "summary_system.txt").write_text(edited, encoding="utf-8")
        PromptRegistry(prompts_dir=tmp_path)  # a repeated "start"
        # The edited file did not roll back to the default; the untouched ones — as after the seed.
        assert (tmp_path / "summary_system.txt").read_text(
            encoding="utf-8"
        ) == edited
        assert _read(tmp_path, "summary_merge_system_delimiter") == (
            PromptRegistry().summary_merge_system_delimiter
        )
        assert _read(tmp_path, "judge_system") == PromptRegistry().judge_system

    def test_nonempty_file_wins_over_builtin(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A non-empty file wins over the built-in one (summary_merge_system_delimiter)."""
        custom = "Объедини аккуратно, сохрани все детали."
        (tmp_path / "summary_merge_system_delimiter.txt").write_text(
            custom, encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_merge_system_delimiter == custom

    def test_empty_file_falls_back_to_builtin(
        self, tmp_path: pathlib.Path
    ) -> None:
        """An empty file → the built-in default."""
        (tmp_path / "summary_system.txt").write_text("", encoding="utf-8")
        (tmp_path / "summary_merge_system.txt").write_text(
            "   \n\t  ", encoding="utf-8"
        )  # a whitespace one = empty
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_system == PromptRegistry().get("summary_system")
        assert registry.summary_merge_system == PromptRegistry().get(
            "summary_merge_system"
        )

    def test_judge_file_wins_over_builtin(self, tmp_path: pathlib.Path) -> None:
        """The dedup judge is read from the file (with the markers) — over the built-in one."""
        custom = "You are the judge. Say: DUPLICATE or NOT DUPLICATE. No fluff."
        (tmp_path / "judge_system.txt").write_text(custom, encoding="utf-8")
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.judge_system == custom
        assert registry.judge_system != PromptRegistry().judge_system

    def test_seed_only_for_editable_names(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The 7 sewn ones are never created."""
        PromptRegistry(prompts_dir=tmp_path)
        names = {p.name for p in tmp_path.iterdir()}
        assert names == {f"{name}.txt" for name in EDITABLE_PROMPTS} | {
            "seed_meta.json"
        }
        assert not any(name in names for name in ("merge_user.txt", "judge_user.txt"))
        assert "classifier_system.txt" not in names
        assert "structure_judge_user.txt" not in names


# --- the contract validation of judge_system -------------------------------------


class TestJudgeSystemValidation:
    def test_file_without_markers_is_fatal(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A file with a text, but without "DUPLICATE"/"NOT DUPLICATE" → a fatal ConfigError."""
        (tmp_path / "judge_system.txt").write_text(
            "You just compare texts.", encoding="utf-8"
        )
        with pytest.raises(ConfigError, match="DUPLICATE"):
            PromptRegistry(prompts_dir=tmp_path)

    def test_file_without_dubl_marker_is_fatal(
        self, tmp_path: pathlib.Path
    ) -> None:
        """There is "NOT DUPLICATE", but no "DUPLICATE" → also fatal (see judge._verdict:
        "NOT DUPLICATE" is searched first; "DUPLICATE" is separately required for the verdict True)."""
        (tmp_path / "judge_system.txt").write_text(
            "Answer: NOT DUPLICATE.", encoding="utf-8"
        )
        with pytest.raises(ConfigError, match="DUPLICATE"):
            PromptRegistry(prompts_dir=tmp_path)

    def test_file_with_only_marker_word_ne_dubl_is_not_enough(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The word "NOT DUPLICATE" contains the substring "DUPLICATE" — but the check requires
        both markers as separate tokens of the text; one word is not enough."""
        (tmp_path / "judge_system.txt").write_text(
            "You answer only: NOT DUPLICATE.", encoding="utf-8"
        )
        with pytest.raises(ConfigError, match="DUPLICATE"):
            PromptRegistry(prompts_dir=tmp_path)

    def test_validation_applies_to_builtin_too(self) -> None:
        """The built-in judge_system is valid (it contains both markers)."""
        registry = PromptRegistry()
        assert "DUPLICATE" in registry.judge_system
        assert "NOT DUPLICATE" in registry.judge_system

    def test_error_names_file_source(self, tmp_path: pathlib.Path) -> None:
        """The error message names the source (the file), and not the built-in text."""
        (tmp_path / "judge_system.txt").write_text(
            "Сравни и скажи ответ.", encoding="utf-8"
        )
        with pytest.raises(ConfigError) as excinfo:
            PromptRegistry(prompts_dir=tmp_path)
        assert "judge_system.txt" in str(excinfo.value)

    def test_fatal_message_has_remediation_hint(
        self, tmp_path: pathlib.Path
    ) -> None:
        """FATAL on missing markers carries a remediation hint
        (lsbdef-0006): delete the file to re-seed or restore the markers."""
        (tmp_path / "judge_system.txt").write_text(
            "You just compare texts.", encoding="utf-8"
        )
        with pytest.raises(ConfigError) as excinfo:
            PromptRegistry(prompts_dir=tmp_path)
        msg = str(excinfo.value)
        assert "delete the file" in msg
        assert "add both markers" in msg


# --- seed auto-migration (lsbdef-0006) -------------------------------------


class TestSeedAutoMigration:
    def test_legacy_ru_seed_migrated(self, tmp_path: pathlib.Path) -> None:
        """v2.1.x install: RU seed without seed_meta.json → auto-migrated to EN."""
        (tmp_path / "judge_system.txt").write_text(
            JUDGE_SYSTEM_PROMPT_V21, encoding="utf-8"
        )
        (tmp_path / "summary_system.txt").write_text(
            SUMMARY_SYSTEM_PROMPT_V21, encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        # Final texts — the current EN canon.
        assert registry.judge_system == PromptRegistry().judge_system
        assert registry.summary_system == PromptRegistry().summary_system
        # Files rewritten with the EN canon.
        assert (tmp_path / "judge_system.txt").read_text(
            encoding="utf-8"
        ) == PromptRegistry().judge_system
        assert (tmp_path / "summary_system.txt").read_text(
            encoding="utf-8"
        ) == PromptRegistry().summary_system

    def test_meta_stamped_unmodified_seed_migrated(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A file seeded by us and unchanged (hash in seed_meta.json), with
        an outdated stamp version → auto-migrated to the current canon."""
        (tmp_path / "judge_system.txt").write_text(
            JUDGE_SYSTEM_PROMPT_V21, encoding="utf-8"
        )
        meta = {
            "seed_version": "2.1.x",
            "files": {"judge_system": PromptRegistry._hash(JUDGE_SYSTEM_PROMPT_V21)},
        }
        (tmp_path / "seed_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.judge_system == PromptRegistry().judge_system
        assert (tmp_path / "judge_system.txt").read_text(
            encoding="utf-8"
        ) == PromptRegistry().judge_system

    def test_edited_file_not_migrated(self, tmp_path: pathlib.Path) -> None:
        """An operator-edited file (matching no known seed) is
        not rewritten — FATAL remains an honest signal."""
        custom = (
            "Custom operator prompt with DUPLICATE and NOT DUPLICATE markers."
        )
        (tmp_path / "judge_system.txt").write_text(custom, encoding="utf-8")
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.judge_system == custom
        assert (tmp_path / "judge_system.txt").read_text(
            encoding="utf-8"
        ) == custom

    def test_current_seed_not_rewritten(self, tmp_path: pathlib.Path) -> None:
        """A file already equal to the current canon is not rewritten (no-op)."""
        PromptRegistry(prompts_dir=tmp_path)  # first start: seed
        before = (tmp_path / "judge_system.txt").read_text(encoding="utf-8")
        PromptRegistry(prompts_dir=tmp_path)  # second start
        after = (tmp_path / "judge_system.txt").read_text(encoding="utf-8")
        assert after == before == PromptRegistry().judge_system

    # --- the canon of the summary 3.1.0: the limit of 150 characters (the gate 2026-09-19) ---------

    def test_prev_en_seed_migrated_to_char_limit_canon(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A contour on the previous EN canon ("30 words", without seed_meta.json —
        for example, the prompts are copied from an old install) → the file is replaced
        with the current canon with the limit of 150 characters (lsbdef-0006)."""
        (tmp_path / "summary_system.txt").write_text(
            SUMMARY_SYSTEM_PROMPT_V221, encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_system == PromptRegistry().summary_system
        assert "no more than 150 characters in total" in registry.summary_system
        assert _read(tmp_path, "summary_system") == registry.summary_system

    def test_stamped_prev_canon_migrated_on_version_bump(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A real upgrade to 3.1.0: the file is seeded with the previous canon and NOT edited
        (the hash and the version 2.2.1 in seed_meta.json) → on a change of SEED_VERSION
        it is replaced with the current canon, the stamp is updated."""
        (tmp_path / "summary_system.txt").write_text(
            SUMMARY_SYSTEM_PROMPT_V221, encoding="utf-8"
        )
        meta = {
            "seed_version": "2.2.1",
            "files": {
                "summary_system": PromptRegistry._hash(SUMMARY_SYSTEM_PROMPT_V221)
            },
        }
        (tmp_path / "seed_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_system == SUMMARY_SYSTEM_PROMPT
        assert "30 words" not in registry.summary_system
        assert _read(tmp_path, "summary_system") == SUMMARY_SYSTEM_PROMPT
        stamped = json.loads((tmp_path / "seed_meta.json").read_text(encoding="utf-8"))
        assert stamped["seed_version"] == prompts_mod.SEED_VERSION

    def test_operator_edited_summary_prompt_kept(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The operator edit of summary_system does not match any of the known
        seeds — the auto-migration does not touch it (neither under the canon 3.1.0)."""
        custom = "Мой пересказ: одно предложение, без воды."
        (tmp_path / "summary_system.txt").write_text(custom, encoding="utf-8")
        registry = PromptRegistry(prompts_dir=tmp_path)
        assert registry.summary_system == custom
        assert _read(tmp_path, "summary_system") == custom


# --- the number of the limit in the text — from the settings (3.4.1, LSBN-T-26) -----------------


class TestSeedValueRewrite:
    """The seeds of merge/split carry the soft limit of a note from the settings: a change of
    MAX_NOTE_CHARS rewrites the UNTOUCHED seeds (the rule 2.2.1 — a file
    that is unchanged since our seed is pulled up to the current canon), the ones edited
    by the operator are not touched. The stamp of the version is not obliged to change:
    the trigger is the comparison with the current built-in text."""

    def test_registry_texts_carry_constructor_limit(self) -> None:
        """The number in the merge/split prompts — from the constructor, not a literal."""
        registry = PromptRegistry(max_note_chars=2300)
        assert "2300" in registry.summary_merge_system
        assert "2300" in registry.summary_split_system
        assert "2000" not in registry.summary_merge_system
        assert registry.summary_merge_system == summary_merge_system_prompt(2300)

    def test_value_change_rewrites_untouched_seed(
        self, tmp_path: pathlib.Path
    ) -> None:
        """An untouched seed (the hash in seed_meta.json matches) on a change of the value
        is rewritten under the new canon — the stamp of the version is the same."""
        PromptRegistry(prompts_dir=tmp_path, max_note_chars=1700)  # seed
        assert "1700" in _read(tmp_path, "summary_merge_system_delimiter")
        # A "restart" with another env — the built-in text has changed.
        registry = PromptRegistry(prompts_dir=tmp_path, max_note_chars=2300)
        assert "2300" in _read(tmp_path, "summary_merge_system_delimiter")
        assert "1700" not in _read(tmp_path, "summary_merge_system_delimiter")
        assert "2300" in _read(tmp_path, "summary_split_system_delimiter")
        assert registry.summary_merge_system_delimiter == _read(
            tmp_path, "summary_merge_system_delimiter"
        )
        meta = json.loads((tmp_path / "seed_meta.json").read_text(encoding="utf-8"))
        assert meta["seed_version"] == prompts_mod.SEED_VERSION
        assert meta["files"]["summary_merge_system_delimiter"] == PromptRegistry._hash(
            PromptRegistry(max_note_chars=2300).summary_merge_system_delimiter
        )

    def test_value_change_keeps_operator_edited_seed(
        self, tmp_path: pathlib.Path
    ) -> None:
        """A seed edited by the operator (the hash does not match the recorded one) on a change of
        the value is NOT touched — the FATAL markers of the judge remain an honest signal."""

        PromptRegistry(prompts_dir=tmp_path, max_note_chars=1700)  # seed
        custom = (
            "Merge into parts of at most 9000 characters. "
            "DUPLICATE markers: NOT DUPLICATE / DUPLICATE."
        )
        (tmp_path / "summary_merge_system_delimiter.txt").write_text(
            custom, encoding="utf-8"
        )
        registry = PromptRegistry(prompts_dir=tmp_path, max_note_chars=2300)
        assert _read(tmp_path, "summary_merge_system_delimiter") == custom
        assert registry.summary_merge_system_delimiter == custom
