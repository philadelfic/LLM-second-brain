"""Tests for the env parser — every variable of REQUIREMENTS §8.

Covered: the completeness of the §8 table, the required variables
(a missing and an empty value are both fatal), the defaults,
the type coercion (int/float/bool) and the refusal of garbage values.

LSBN-S-21 (3.10.0): the GROUP-slot variables are gone from the configuration
(`EMBEDDING_*`, `SUMMARY_*`, `NAMESPACE_JUDGE_THINK` are cut out) — they are
not read at all, so the contour now rests on the operation names `<OP>_*`.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, get_settings, load_settings

# Required variables (REQUIREMENTS §8 — "required", no default).
# Release 3.10.0 (LSBN-S-21): there is no slot mode — there is only one
# (`operation`), and the group layer is out of the chain: the GROUP variables
# are cut out of the configuration.
# `JUDGE_*` (the env name of the `judge` operation) and `MCP_AUTH_TOKEN`
# stay required.
REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "lfm2.5:latest",
    "MCP_AUTH_TOKEN": "test-secret-token",
}

# GROUP-slot variables cut out of the configuration (LSBN-S-21): they are
# neither required nor read — the value is simply ignored.
GROUP_ENV: dict[str, str] = {
    "EMBEDDING_BASE_URL": "http://localhost:11434",
    "EMBEDDING_MODEL": "qwen3-embedding:8b",
    "EMBEDDING_PROVIDER": "ollama",
    "EMBEDDING_API_KEY": "emb-key",
    "SUMMARY_BASE_URL": "http://localhost:11434",
    "SUMMARY_MODEL": "lfm2.5:latest",
    "SUMMARY_PROVIDER": "ollama",
    "SUMMARY_API_KEY": "sum-key",
    "SUMMARY_THINK": "true",
    "SUMMARY_MODEL_TYPE": "generation",
    "SUMMARY_NUM_PREDICT": "128",
    "SUMMARY_TIMEOUT_SEC": "900",
    "SUMMARY_CONTEXT_TOKENS": "0",
    "SUMMARY_NO_OUTPUT_LIMITS": "false",
    "NAMESPACE_JUDGE_THINK": "true",
}

# Every optional variable of §8: env name -> (field name, default).
# A dedicated test checks the completeness of this dict against Settings.
OPTIONAL_ENV: dict[str, tuple[str, object]] = {
    "EMBEDDING_DIM": ("embedding_dim", 4096),
    # Phase 11: per-slot providers (ollama is the default | openai).
    "JUDGE_PROVIDER": ("judge_provider", "ollama"),
    # Phase 11: per-slot API keys (optional, default "").
    "JUDGE_API_KEY": ("judge_api_key", ""),
    # Phase 11: directory of editable prompts (optional).
    "PROMPTS_DIR": ("prompts_dir", None),
    # Phase 7: chunked indexing (bundle §4 brief — in compose as §8).
    "TEXT_SPLITTER": ("text_splitter", "tiktoken"),
    "CHUNK_SIZE": ("chunk_size", 1024),
    "CHUNK_OVERLAP": ("chunk_overlap", 180),
    "CHUNK_MIN_TARGET": ("chunk_min_target", 200),
    "EMBEDDING_BATCH_SIZE": ("embedding_batch_size", 32),
    "EMBEDDING_CONCURRENT_REQUESTS": ("embedding_concurrent_requests", 3),
    "MAX_SUMMARY_CHARS": ("max_summary_chars", 150),
    # LSBN-T-37 (3.6.3): a short note is a digest of its own text, without a
    # model (0 — the rule is off, everything goes the model way).
    "SUMMARY_SHORT_TEXT_CHARS": ("summary_short_text_chars", 400),
    "SNIPPET_CHARS": ("snippet_chars", 120),
    "MAX_GET_BATCH": ("max_get_batch", 20),
    "MERGE_NUM_PREDICT": ("merge_num_predict", 0),
    "SLOT_PROMPT_RESERVE_TOKENS": ("slot_prompt_reserve_tokens", 512),
    "SLOT_MAX_OUTPUT_TOKENS": ("slot_max_output_tokens", 32768),
    "SLOT_REASONING_MIN_OUTPUT_TOKENS": ("slot_reasoning_min_output_tokens", 4096),
    "SLOT_MIN_TIMEOUT_SEC": ("slot_min_timeout_sec", 300),
    # Release 3.10.0 (LSBN-E-2, P-01): the budget knobs of the eight generative
    # operations (`<OP>_BUDGET_MODE`, `<OP>_MAX_ROUNDS`, `<OP>_WATCHDOG_SEC`).
    "SUMMARIZE_BUDGET_MODE": ("summarize_budget_mode", None),
    "SUMMARIZE_MAX_ROUNDS": ("summarize_max_rounds", None),
    "SUMMARIZE_WATCHDOG_SEC": ("summarize_watchdog_sec", None),
    "TITLE_BUDGET_MODE": ("title_budget_mode", None),
    "TITLE_MAX_ROUNDS": ("title_max_rounds", None),
    "TITLE_WATCHDOG_SEC": ("title_watchdog_sec", None),
    "MERGE_BUDGET_MODE": ("merge_budget_mode", None),
    "MERGE_MAX_ROUNDS": ("merge_max_rounds", None),
    "MERGE_WATCHDOG_SEC": ("merge_watchdog_sec", None),
    "SPLIT_BUDGET_MODE": ("split_budget_mode", None),
    "SPLIT_MAX_ROUNDS": ("split_max_rounds", None),
    "SPLIT_WATCHDOG_SEC": ("split_watchdog_sec", None),
    "CLASSIFY_BUDGET_MODE": ("classify_budget_mode", None),
    "CLASSIFY_MAX_ROUNDS": ("classify_max_rounds", None),
    "CLASSIFY_WATCHDOG_SEC": ("classify_watchdog_sec", None),
    "DESCRIBE_BUDGET_MODE": ("describe_budget_mode", None),
    "DESCRIBE_MAX_ROUNDS": ("describe_max_rounds", None),
    "DESCRIBE_WATCHDOG_SEC": ("describe_watchdog_sec", None),
    "JUDGE_BUDGET_MODE": ("judge_budget_mode", None),
    "JUDGE_MAX_ROUNDS": ("judge_max_rounds", None),
    "JUDGE_WATCHDOG_SEC": ("judge_watchdog_sec", None),
    "STRUCTURE_JUDGE_BUDGET_MODE": ("structure_judge_budget_mode", None),
    "STRUCTURE_JUDGE_MAX_ROUNDS": ("structure_judge_max_rounds", None),
    "STRUCTURE_JUDGE_WATCHDOG_SEC": ("structure_judge_watchdog_sec", None),
    # LSBN-F-12 (3.2.0): the decision slot (off by default).
    "DECISION_ENABLED": ("decision_enabled", False),
    "DECISION_BASE_URL": ("decision_base_url", ""),
    "DECISION_MODEL": ("decision_model", ""),
    "DECISION_API_KEY": ("decision_api_key", ""),
    "DECISION_TIMEOUT_SEC": ("decision_timeout_sec", 300),
    "DECISION_THRESHOLD": ("decision_threshold", 0.5),
    "DECISION_UNCERTAINTY_ZONE": ("decision_uncertainty_zone", 0.05),
    # LSBN-F-37: the choice threshold by confidence (not by the bare label
    # probability) and the note length in the state of the markup question.
    "DECISION_CHOICE_THRESHOLD": ("decision_choice_threshold", 0.6),
    "DECISION_NOTE_CHARS": ("decision_note_chars", 800),
    "DECISION_FALLBACK": ("decision_fallback", True),
    "DECISION_MAX_QUESTIONS": ("decision_max_questions", 64),
    "DECISION_MAX_LABELS": ("decision_max_labels", 40),
    # №45 (3.2.0): the fresh-release hint — source/period/limit (off by default).
    "UPDATE_CHECK_ENABLED": ("update_check_enabled", False),
    "UPDATE_SOURCE_FILE": ("update_source_file", ""),
    "UPDATE_CHECK_URL": ("update_check_url", ""),
    "UPDATE_CHECK_INTERVAL_SEC": ("update_check_interval_sec", 21600),
    "UPDATE_HINT_EVERY_SEC": ("update_hint_every_sec", 86400),
    "UPDATE_HINT_MAX_CHARS": ("update_hint_max_chars", 240),
    "PORT": ("port", 8080),
    "MCP_PATH": ("mcp_path", "/mcp"),
    "DB_PATH": ("db_path", "/data/notes.db"),
    "DEFAULT_TOP_K": ("default_top_k", 5),
    "DEFAULT_LIST_LIMIT": ("default_list_limit", 20),
    # lsb-0013 (3.1.0): listing ceilings per surface.
    "LIST_MAX_LIMIT_MCP": ("list_max_limit_mcp", 20),
    "LIST_MAX_LIMIT_REST": ("list_max_limit_rest", 50),
    "WARNINGS_MAX_LIMIT_MCP": ("warnings_max_limit_mcp", 20),
    "WARNINGS_MAX_LIMIT_REST": ("warnings_max_limit_rest", 50),
    "SCORE_THRESHOLD": ("score_threshold", 0.50),
    # lsb-0010 (3.1.0): note links, level 0 ("lazy graph").
    "LINK_TOP": ("link_top", 3),
    "LINK_LAZY_THRESHOLD": ("link_lazy_threshold", 0.50),
    "LINK_POOL": ("link_pool", 20),
    # lsb-0010 (3.1.0, spec 7): level 1 links — calculation thresholds.
    "LINK_COSINE_THRESHOLD": ("link_cosine_threshold", 0.70),
    "LINK_ENTITIES_MIN_COMMON": ("link_entities_min_common", 2),
    "LINK_ENTITIES_MIN_WORD_CHARS": ("link_entities_min_word_chars", 5),
    # lsb-0010-03 (3.1.0): the link calculation job on the lsb-0014 frame (FR-1.2).
    "JOB_LINKS_ENABLED": ("job_links_enabled", True),
    "JOB_LINKS_INTERVAL_SEC": ("job_links_interval_sec", 300),
    "JOB_LINKS_BATCH": ("job_links_batch", 100),
    # lsb-0011-01/02 (3.1.0): the "order in nodes" job — a default traversal (FR-1.1/FR-1.2).
    "JOB_NODES_ENABLED": ("job_nodes_enabled", True),
    "JOB_NODES_INTERVAL_SEC": ("job_nodes_interval_sec", 3600),
    "JOB_NODES_BATCH": ("job_nodes_batch", 20),
    "JOB_NODES_CLASSIFIER_BUDGET": ("job_nodes_classifier_budget", 10),
    # Release 3.2.0, warnings job №12 (spec no12-01): the schedule,
    # the classifier call budget and the thresholds of the "out of place" flag.
    "JOB_WARNINGS_ENABLED": ("job_warnings_enabled", True),
    "JOB_WARNINGS_INTERVAL_SEC": ("job_warnings_interval_sec", 3600),
    "JOB_WARNINGS_BATCH": ("job_warnings_batch", 20),
    "JOB_WARNINGS_CLASSIFIER_BUDGET": ("job_warnings_classifier_budget", 10),
    "WARNINGS_MIN_CONFIDENCE": ("warnings_min_confidence", 0.80),
    "WARNINGS_LEVEL_STRICT": ("warnings_level_strict", False),
    # Release 3.2.0, term context normalisation job №32 (spec
    # no32-01): interval/batch, the clustering threshold and the excess threshold.
    "JOB_TERMS_ENABLED": ("job_terms_enabled", True),
    "JOB_TERMS_INTERVAL_SEC": ("job_terms_interval_sec", 1800),
    "JOB_TERMS_BATCH": ("job_terms_batch", 50),
    "JOB_TERMS_CLUSTER_SIMILARITY": ("job_terms_cluster_similarity", 0.75),
    "JOB_TERMS_CONTEXTS_EXCESS": ("job_terms_contexts_excess", 5),
    "DEDUP_SIMILARITY": ("dedup_similarity", 0.92),
    # LSBN-D-14 (3.6.2): the operator brake of the background dedup (false — the job does not start).
    "DEDUP_ENABLED": ("dedup_enabled", True),
    # Phase 8 (Stage 2.1): background dedup — cosine candidates.
    "DEDUP_CANDIDATE_TOP_N": ("dedup_candidate_top_n", 3),
    "DEDUP_CANDIDATE_SIMILARITY": ("dedup_candidate_similarity", 0.80),
    # LSBN-F-31 (3.10.0): the dedup judge mode and the daily quota of the auto-actions.
    "DEDUP_ACTION_MODE": ("dedup_action_mode", "binary"),
    "DEDUP_ACTION_DAILY_LIMIT": ("dedup_action_daily_limit", 20),
    # Phase 8 (Stage 3.1): the dedup LLM judge lfm2.5:latest (think:false).
    "JUDGE_THINK": ("judge_think", False),
    "JUDGE_MODEL_TYPE": ("judge_model_type", "generation"),  # №49
    "JUDGE_NUM_PREDICT": ("judge_num_predict", 0),  # №49: 0 = auto
    "JUDGE_TIMEOUT_SEC": ("judge_timeout_sec", 900),
    "JUDGE_CONTEXT_TOKENS": ("judge_context_tokens", 0),
    "JUDGE_NO_OUTPUT_LIMITS": ("judge_no_output_limits", False),  # №49: 0 — unknown
    "RRF_K": ("rrf_k", 60),
    "MAX_NOTE_CHARS": ("max_note_chars", 2000),  # 3.4.1 (LSBN-T-26): 1500 -> 2000, the number lives in the config
    "MAX_QUERY_CHARS": ("max_query_chars", 512),
    "COMMENT_MAX_CHARS": ("comment_max_chars", 250),  # no24-01 (3.2.0)
    "PENDING_RETRY_SEC": ("pending_retry_sec", 30),
    # LSBN-D-16 (3.6.4): the upper bound of the SIGTERM handling, seconds (1..30) —
    # the tasks are cancelled and awaited within the budget, then a grace period
    # for the executor threads, then a forced exit (shutdown_forced, code 0).
    "SHUTDOWN_TIMEOUT_SEC": ("shutdown_timeout_sec", 30),
    # 3.4.1 (LSBN-T-27): the split slot has its own migration job settings
    # (not embedding_batch_size/pending_retry_sec).
    "MIGRATION_BATCH": ("migration_batch", 5),
    "MIGRATION_PAUSE_SEC": ("migration_pause_sec", 600),
    # 3.7.0: split verification by the judge in segments — one source segment
    # per call (overlap ≤ 1/4 of a segment).
    "SPLIT_VERIFY_SEGMENT_CHARS": ("split_verify_segment_chars", 6000),
    "LOG_LEVEL": ("log_level", "INFO"),
    "LOG_FILE": ("log_file", ""),
    "LOG_MAX_BYTES": ("log_max_bytes", 50_000_000),
    "LOG_BACKUPS": ("log_backups", 5),
    "AUTHOR_DEFAULT": ("author_default", "unknown"),
    "BACKUP_DIR": ("backup_dir", "/data/backups"),
    "BACKUP_INTERVAL_SEC": ("backup_interval_sec", 86400),
    "BACKUP_KEEP": ("backup_keep", 7),
    # №14 (3.2.0): verify the restore of every N-th snapshot (0 — manual).
    "BACKUP_VERIFY_EVERY": ("backup_verify_every", 1),
    # №14 (3.2.0): shipping the verified copy off the server (command/timeout).
    "BACKUP_SHIP_CMD": ("backup_ship_cmd", ""),
    "BACKUP_SHIP_TIMEOUT_SEC": ("backup_ship_timeout_sec", 300),
    # Phase 10: hierarchical namespaces (§5.7).
    "NAMESPACE_AUTO_MOVE_MIN_CONFIDENCE": ("namespace_auto_move_min_confidence", 0.80),
    "NAMESPACE_PROMOTION_THRESHOLD": ("namespace_promotion_threshold", 15),
    "NAMESPACE_PROMOTION_MIN_CONFIDENCE": ("namespace_promotion_min_confidence", 0.60),
    "NAMESPACE_SYNONYM_SIMILARITY": ("namespace_synonym_similarity", 0.85),
    "NAMESPACE_AUTO_MAX_PER_DAY": ("namespace_auto_max_per_day", 3),
    "NAMESPACE_MAX_LEAVES_PER_DOMAIN": ("namespace_max_leaves_per_domain", 12),
    "NAMESPACE_GROOM_MIN_NOTES": ("namespace_groom_min_notes", 2),
    # №28 (3.2.0): the node hint on save without a namespace (MEMORY_NODE_HINT_*).
    "MEMORY_NODE_HINT_ENABLED": ("memory_node_hint_enabled", True),
    "MEMORY_NODE_HINT_MIN_SCORE": ("memory_node_hint_min_score", 2.0),
    "MEMORY_NODE_HINT_MAX_NODES": ("memory_node_hint_max_nodes", 2),
    "MEMORY_NODE_HINT_TEXT_CHARS": ("memory_node_hint_text_chars", 200),
    # №30 (3.2.0): the "similar" hint on save (MEMORY_SIMILAR_*).
    "MEMORY_SIMILAR_ENABLED": ("memory_similar_enabled", True),
    "MEMORY_SIMILAR_LIMIT": ("memory_similar_limit", 2),
    "MEMORY_SIMILAR_POOL": ("memory_similar_pool", 5),
    "MEMORY_SIMILAR_THRESHOLD": ("memory_similar_threshold", 0.74),
    "MEMORY_SIMILAR_TEXT_CHARS": ("memory_similar_text_chars", 500),
    # Release 3.0.0, the area substrate (spec 00): form limits and similarity
    # thresholds of skills/terms/user — from the contracts of features lsb-0007/0008/0009.
    # The skill form limits were raised by O.'s decision on 12.10.2026 (canon §6); `name` is the same.
    "SKILL_NAME_MAX_CHARS": ("skill_name_max_chars", 65),
    "SKILL_DESCRIPTION_MAX_CHARS": ("skill_description_max_chars", 400),
    "SKILL_STEPS_MAX_CHARS": ("skill_steps_max_chars", 1000),
    "SKILL_TEXT_MAX_CHARS": ("skill_text_max_chars", 7500),
    "SKILL_EXAMPLE_MAX_CHARS": ("skill_example_max_chars", 2000),
    "SKILL_EXTRA_FIELD_MAX_CHARS": ("skill_extra_field_max_chars", 1000),
    "SKILL_EXTRA_TOTAL_MAX_CHARS": ("skill_extra_total_max_chars", 4000),
    "INSTRUCTION_TEMPLATE_MAX_CHARS": ("instruction_template_max_chars", 2000),
    "SKILL_ANNOUNCE_MAX_CHARS": ("skill_announce_max_chars", 2000),
    "SKILL_ANNOUNCE_DESCRIPTION_CHARS": ("skill_announce_description_chars", 120),
    "SKILL_SYNONYM_SIMILARITY": ("skill_synonym_similarity", 0.90),
    "TERM_MAX_CHARS": ("term_max_chars", 100),
    "TERM_CONTEXT_MAX_CHARS": ("term_context_max_chars", 40),
    "TERM_DEFINITION_MAX_CHARS": ("term_definition_max_chars", 350),
    "TERM_CONTEXT_SIMILARITY": ("term_context_similarity", 0.75),
    "TERM_CONTEXTS_HINT_LIMIT": ("term_contexts_hint_limit", 30),
    "USER_NAME_MAX_WORDS": ("user_name_max_words", 5),
    "USER_BODY_MAX_CHARS": ("user_body_max_chars", 1200),
    "USER_SIMILAR_STRONG": ("user_similar_strong", 0.85),
    "USER_SIMILAR_WEAK": ("user_similar_weak", 0.55),
    "USER_SEARCH_EXCERPT_CHARS": ("user_search_excerpt_chars", 300),
    # Release 3.2.0, version history №41 (spec no41-01): the coverage/retention
    # policy and the line-delta threshold (§8 of the substrate architecture).
    "HISTORY_ENABLED": ("history_enabled", True),
    "HISTORY_MAX_VERSIONS": ("history_max_versions", 0),
    "HISTORY_RETENTION_DAYS": ("history_retention_days", 0),
    "HISTORY_DELTA_INLINE_MAX": ("history_delta_inline_max", 2048),
    # Release 3.10.0 (LSBN-F-29): the trash retention — the days a user-deleted
    # note stays in the trash before the cleanup job purges it (0 — forever).
    "TRASH_RETENTION_DAYS": ("trash_retention_days", 30),
    # Release 3.2.0, the area flags №40 (spec no40-01): the operator
    # area switches, default "enabled" (FR-1.1/FR-1.2).
    "AREA_SKILLS_ENABLED": ("area_skills_enabled", True),
    "AREA_TERMS_ENABLED": ("area_terms_enabled", True),
    "AREA_USER_FACTS_ENABLED": ("area_user_facts_enabled", True),
    # Release 3.2.0, the logs area LSBN-F-10 (spec f10-01): the area flag and
    # the limits of the record form + trimming of action in the output (§9).
    "AREA_LOGS_ENABLED": ("area_logs_enabled", True),
    "LOGS_ACTION_MAX_CHARS": ("logs_action_max_chars", 500),
    "LOGS_REASON_MAX_CHARS": ("logs_reason_max_chars", 500),
    "LOGS_ENTITY_REF_MAX_CHARS": ("logs_entity_ref_max_chars", 200),
    "LOGS_OUTCOME_MAX_CHARS": ("logs_outcome_max_chars", 500),
    "LOGS_VERIFIED_MAX_CHARS": ("logs_verified_max_chars", 200),
    "LOGS_SEARCH_EXCERPT_CHARS": ("logs_search_excerpt_chars", 300),
    # Release 3.2.0, slot outcomes and the pause №39 (spec no39-01): the slot
    # pause cap, the gap opening threshold and the human hint period.
    "SLOT_PAUSE_SEC": ("slot_pause_sec", 900),
    "SLOT_PAUSE_AFTER": ("slot_pause_after", 3),
    "SLOT_HINT_EVERY_SEC": ("slot_hint_every_sec", 900),
    "SLOT_MAX_ATTEMPTS": ("slot_max_attempts", 8),
    "SLOT_ATTENTION_RESET_ON_START": ("slot_attention_reset_on_start", True),
    # Release 3.4.0, ranking boosts LSBN-F-14 (the row was added along the way:
    # the field appeared in Settings in F-14, but did not make it into the completeness table).
    "RANKING_BOOSTS_ENABLED": ("ranking_boosts_enabled", True),
    # Release 3.4.0, operations over slots LSBN-F-34: flat env
    # `<OPERATION>_<FIELD>` (registry app/services/operations.py) —
    # an override of one process over the slot group; the default None =
    # "not set" (inherited from the slot). MERGE_NUM_PREDICT is a historical field
    # (0 = auto) and was already in the table above.
    # Release 3.5.0, separate reasoning budget LSBN-T-33: the slot level and
    # the judge operation (its name coincides with the slot group, hence a separate
    # field; the remaining operations are generated by the loop below).
    "SLOT_REASONING_NUM_PREDICT": ("slot_reasoning_num_predict", 0),
    "JUDGE_REASONING_NUM_PREDICT": ("judge_reasoning_num_predict", None),
}

for _prefix in (
    "summarize",
    "title",
    "merge",
    "split",
    "classify",
    "describe",
    "structure_judge",
    "embed",
):
    for _field, _default in (
        ("MODEL", None),
        ("PROVIDER", None),
        ("BASE_URL", None),
        ("API_KEY", None),
        ("THINK", None),
        ("NUM_PREDICT", None),
        ("REASONING_NUM_PREDICT", None),
        ("TIMEOUT_SEC", None),
        ("CONTEXT_TOKENS", None),
        ("MODEL_TYPE", None),
    ):
        if f"{_prefix.upper()}_{_field}" in OPTIONAL_ENV:  # merge_num_predict
            continue
        OPTIONAL_ENV[f"{_prefix.upper()}_{_field}"] = (
            f"{_prefix}_{_field.lower()}",
            _default,
        )

# Release 3.9.0, LSBN-S-5: operation thresholds — "base + override"
# (O.'s decision on 15.11.2026): the default None = "not set" -> the global
# base SLOT_PAUSE_AFTER/SLOT_PAUSE_SEC applies. The decision operation has one
# switch — the historical DECISION_ENABLED field (slot reserve F-12, already in the table).
for _operation in (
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
):
    for _control in ("PAUSE_AFTER", "PAUSE_SEC", "ENABLED"):
        if _operation == "decision" and _control == "ENABLED":
            continue
        OPTIONAL_ENV[f"{_operation.upper()}_{_control}"] = (
            f"{_operation}_{_control.lower()}",
            None,
        )


def load_env(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    """Set the environment (required + overrides) and parse it."""
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in GROUP_ENV.items()})
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    return load_settings()


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clean environment for every test: no cache and no required variables."""
    get_settings.cache_clear()
    for name in {**REQUIRED_ENV, **GROUP_ENV}:
        monkeypatch.delenv(name, raising=False)
    # The env of the OPERATIONS (release 3.10.0, LSBN-S-21): the general test
    # environment sets them — this module tests the parser alone, so the
    # operation names must be clean too (otherwise their values are read as
    # the settings of the operations instead of the defaults).
    from tests.conftest import TEST_ENV

    for name in set(TEST_ENV) - set(REQUIRED_ENV) - set(GROUP_ENV):
        monkeypatch.delenv(name, raising=False)
    # The shared tests/conftest fixture sets DB_PATH and BACKUP_DIR into tmp; this
    # module tests the env parser itself — it needs "no DB_PATH/BACKUP_DIR"
    # (the defaults of §8).
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("BACKUP_DIR", raising=False)


class TestCompleteness:
    def test_settings_covers_full_requirements_table(self) -> None:
        """Settings holds exactly the full §8 set: the required variables and
        the variables with defaults.

        LSBN-S-21 (3.10.0): the GROUP-slot variables are not in the set — they
        are cut out of the configuration (`EMBEDDING_*`, `SUMMARY_*`,
        `NAMESPACE_JUDGE_THINK`); the contour rests on the operation names `<OP>_*`.
        """
        expected = {field for field, _ in OPTIONAL_ENV.values()}
        expected |= {name.lower() for name in REQUIRED_ENV}
        assert set(Settings.model_fields) == expected

    def test_no_group_field_is_left_in_the_settings(self) -> None:
        """Guard: not a single GROUP-slot env field in the configuration (LSBN-S-21)."""
        fields = set(Settings.model_fields)
        for name in GROUP_ENV:
            assert name.lower() not in fields

    def test_unknown_env_vars_are_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch, UNRELATED_VARIABLE="42")
        assert settings.mcp_auth_token == "test-secret-token"


class TestRequired:
    @pytest.mark.parametrize("missing", sorted(REQUIRED_ENV))
    def test_missing_required_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, missing: str
    ) -> None:
        for name, value in REQUIRED_ENV.items():
            if name != missing:
                monkeypatch.setenv(name, value)
        with pytest.raises(ConfigError):
            load_settings()

    @pytest.mark.parametrize("empty", sorted(REQUIRED_ENV))
    def test_empty_required_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, empty: str
    ) -> None:
        for name, value in REQUIRED_ENV.items():
            monkeypatch.setenv(name, "" if name == empty else value)
        with pytest.raises(ConfigError):
            load_settings()

    def test_whitespace_mcp_auth_token_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty MCP_AUTH_TOKEN at startup is fatal (Phase 1 brief, item 4)."""
        env = dict(REQUIRED_ENV, MCP_AUTH_TOKEN="   ")
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(ConfigError):
            load_settings()

    def test_error_message_names_offending_variables(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name, value in REQUIRED_ENV.items():
            monkeypatch.setenv(name, "" if name == "MCP_AUTH_TOKEN" else value)
        with pytest.raises(ConfigError, match="mcp_auth_token"):
            load_settings()


class TestDefaults:
    def test_defaults_match_requirements(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch)
        for field, default in OPTIONAL_ENV.values():
            assert getattr(settings, field) == default, f"неверное умолчание: {field}"

    def test_required_values_passed_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch)
        assert settings.judge_base_url == "http://localhost:11434"
        assert settings.judge_model == "lfm2.5:latest"
        assert settings.mcp_auth_token == "test-secret-token"


class TestOverrides:
    def test_int_and_float_coercion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(
            monkeypatch,
            PORT="9001",
            EMBEDDING_DIM="2048",
            RRF_K="80",
            SCORE_THRESHOLD="0.5",
            DEDUP_SIMILARITY="0.9",
        )
        assert settings.port == 9001
        assert settings.embedding_dim == 2048
        assert settings.rrf_k == 80
        assert settings.score_threshold == 0.5
        assert settings.dedup_similarity == 0.9
        assert settings.score_threshold == pytest.approx(0.5)

    def test_bool_coercion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for value in ("false", "0", "off"):
            assert load_env(monkeypatch, SUMMARIZE_THINK=value).summarize_think is False
            assert load_env(
                monkeypatch, JUDGE_THINK=value
            ).judge_think is False
        for value in ("true", "1", "on"):
            assert load_env(monkeypatch, SUMMARIZE_THINK=value).summarize_think is True
            assert load_env(
                monkeypatch, JUDGE_THINK=value, JUDGE_NUM_PREDICT="4096"
            ).judge_think is True

    def test_string_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch, MCP_PATH="/memory", LOG_LEVEL="DEBUG")
        assert settings.mcp_path == "/memory"
        assert settings.log_level == "DEBUG"

    def test_invalid_port_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError):
            load_env(monkeypatch, PORT="not-a-port")

    def test_invalid_bool_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError):
            load_env(monkeypatch, SUMMARIZE_THINK="maybe")


class TestProvidersAndKeys:
    """Provider ∈ {ollama, openai}, the keys are optional.

    LSBN-S-21 (3.10.0): the group has no provider any more — the provider of an
    operation is set by its env (`<OP>_PROVIDER`), for the `judge` operation by
    `JUDGE_PROVIDER`.
    """

    @pytest.mark.parametrize(
        "env_name",
        ["JUDGE_PROVIDER", "SUMMARIZE_PROVIDER", "EMBED_PROVIDER"],
    )
    def test_provider_outside_ollama_openai_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str
    ) -> None:
        with pytest.raises(ConfigError, match="провайдер"):
            load_env(monkeypatch, **{env_name: "anthropic"})

    def test_provider_defaults_to_ollama(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch)
        assert settings.judge_provider == "ollama"
        # the operation has no provider set — that is "not set" (None), not a default:
        # the value of an operation comes from its env.
        assert settings.summarize_provider is None

    def test_provider_openai_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(
            monkeypatch,
            JUDGE_PROVIDER="openai",
            SUMMARIZE_PROVIDER="openai",
            EMBED_PROVIDER="openai",
        )
        assert settings.judge_provider == "openai"
        assert settings.summarize_provider == "openai"
        assert settings.embed_provider == "openai"

    def test_api_keys_optional_empty_ok(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The keys are optional: empty/missing is a valid configuration."""
        settings = load_env(monkeypatch)
        assert settings.judge_api_key == ""
        assert settings.summarize_api_key is None

    def test_api_keys_passed_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(
            monkeypatch,
            JUDGE_API_KEY="judge-key",
            SUMMARIZE_API_KEY="sum-key",
            EMBED_API_KEY="emb-key",
        )
        assert settings.judge_api_key == "judge-key"
        assert settings.summarize_api_key == "sum-key"
        assert settings.embed_api_key == "emb-key"

    def test_prompts_dir_default_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert load_env(monkeypatch).prompts_dir is None
        settings = load_env(monkeypatch, PROMPTS_DIR="/app/prompts")
        assert settings.prompts_dir == "/app/prompts"

    def test_base_url_must_be_http(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """BASE_URL is http(s) only (Phase 11, contract).

        Release 3.10.0 (LSBN-S-21): the addresses of the OPERATIONS (`<OP>_BASE_URL`)
        and the address of the `judge` operation (`JUDGE_BASE_URL`) are validated;
        the GROUP-slot addresses are not read at all (a leftover value has no
        effect — startup does not crash).
        """
        with pytest.raises(ConfigError, match="embed_base_url"):
            load_env(monkeypatch, EMBED_BASE_URL="localhost:11434")
        with pytest.raises(ConfigError, match="summarize_base_url"):
            load_env(monkeypatch, SUMMARIZE_BASE_URL="localhost:11434")
        with pytest.raises(ConfigError, match="judge_base_url"):
            load_env(monkeypatch, JUDGE_BASE_URL="localhost:11434")

    def test_the_group_names_are_not_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Leftover group names have no effect: startup does not crash and the
        values do not reach the configuration (LSBN-S-21)."""
        settings = load_env(
            monkeypatch,
            EMBEDDING_BASE_URL="localhost:11434",
            SUMMARY_BASE_URL="localhost:11434",
            SUMMARY_MODEL="legacy-model",
        )
        for field in ("embedding_base_url", "summary_base_url", "summary_model"):
            assert field not in type(settings).model_fields
            assert not hasattr(settings, field)

    def test_title_max_words_constant(self) -> None:
        """TITLE_MAX_WORDS = 5 — a hard-coded module constant (decision №9)."""
        from app.config import TITLE_MAX_WORDS

        assert TITLE_MAX_WORDS == 5


class TestGetSettings:
    def test_cached_per_process(self, monkeypatch: pytest.MonkeyPatch) -> None:
        load_env(monkeypatch)  # set up the environment
        first = get_settings()
        second = get_settings()
        assert first is second

    def test_settings_are_immutable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch)
        with pytest.raises(Exception, match="frozen|Instance is frozen"):
            settings.port = 1234