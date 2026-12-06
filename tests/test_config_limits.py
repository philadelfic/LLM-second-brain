"""The validation of the limits at the start (Phase 5, NFR-6).

"All the env-overridable restrictions are validated": a wrong value of any
field is a fatal configuration error with a clear message (instead of the surprises
in the runtime). We check: the ranges of every limit, the normalization of LOG_LEVEL,
the URL schemes of the external Ollama, the mandatory paths, the hard caps of the contracts
(top_k ≤ 20, limit ≤ 50), the collection of ALL the violations into one report.
"""

from __future__ import annotations

import pytest

from app.config import ConfigError, Settings, load_settings

REQUIRED_ENV: dict[str, str] = {
    "JUDGE_BASE_URL": "http://localhost:11434",
    "JUDGE_MODEL": "lfm2.5:latest",
    "MCP_AUTH_TOKEN": "test-secret-token",
}


def load_env(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    env = {name.lower(): value for name, value in REQUIRED_ENV.items()}
    env.update({name.lower(): value for name, value in overrides.items()})
    for name, value in env.items():
        monkeypatch.setenv(name.upper(), value)
    return load_settings()


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DB_PATH", raising=False)  # the default §8, as in test_config


class TestIntLimits:
    """The lower bounds — zero/negative values are not allowed."""

    @pytest.mark.parametrize(
        ("env_name", "bad_value"),
        [
            ("MAX_NOTE_CHARS", "0"),
            ("MAX_NOTE_CHARS", "-5"),
            ("MAX_QUERY_CHARS", "0"),
            ("MAX_SUMMARY_CHARS", "0"),
            ("SNIPPET_CHARS", "0"),
            ("MAX_GET_BATCH", "0"),
            ("RRF_K", "0"),
            ("EMBEDDING_DIM", "0"),
            ("SUMMARIZE_TIMEOUT_SEC", "0"),
            ("JUDGE_TIMEOUT_SEC", "-30"),
            ("DEDUP_CANDIDATE_TOP_N", "0"),
            ("BACKUP_INTERVAL_SEC", "0"),
            ("BACKUP_KEEP", "0"),
        ],
    )
    def test_zero_or_negative_limit_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError):
            load_env(monkeypatch, **{env_name: bad_value})


class TestRangeLimits:
    """The hard caps of the contracts NFR-6 and the other finite ranges."""

    def test_default_top_k_above_hard_cap_20_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="default_top_k"):
            load_env(monkeypatch, DEFAULT_TOP_K="21")

    def test_default_top_k_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert load_env(monkeypatch, DEFAULT_TOP_K="20").default_top_k == 20

    def test_default_list_limit_above_hard_cap_50_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="default_list_limit"):
            load_env(monkeypatch, DEFAULT_LIST_LIMIT="51")

    def test_default_list_limit_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # lsb-0013: the default is bounded by the MCP ceiling; 50 is valid
        # once the MCP surface is raised to 50 (order default ≤ MCP ≤ REST).
        assert load_env(monkeypatch, DEFAULT_LIST_LIMIT="20").default_list_limit == 20
        assert (
            load_env(
                monkeypatch, DEFAULT_LIST_LIMIT="50", LIST_MAX_LIMIT_MCP="50"
            ).default_list_limit
            == 50
        )

    def test_listing_ceiling_order_is_validated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """lsb-0013: default ≤ MCP ≤ REST, otherwise startup is fatal."""
        with pytest.raises(ConfigError, match="default_list_limit"):
            load_env(monkeypatch, DEFAULT_LIST_LIMIT="30")  # above MCP 20
        with pytest.raises(ConfigError, match="list_max_limit_mcp"):
            load_env(monkeypatch, LIST_MAX_LIMIT_MCP="60")  # above REST 50
        with pytest.raises(ConfigError, match="list_max_limit_rest"):
            load_env(monkeypatch, LIST_MAX_LIMIT_REST="0")
        with pytest.raises(ConfigError, match="list_max_limit_mcp"):
            load_env(monkeypatch, LIST_MAX_LIMIT_MCP="0")

    def test_port_out_of_range_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError, match="port"):
            load_env(monkeypatch, PORT="70000")

    def test_thresholds_above_one_are_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="score_threshold"):
            load_env(monkeypatch, SCORE_THRESHOLD="1.5")
        with pytest.raises(ConfigError, match="dedup_similarity"):
            load_env(monkeypatch, DEDUP_SIMILARITY="-0.1")

    def test_node_hint_invalid_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """№28: the cap of the nodes 1..2 (FR-1.1) and the text for the comparison ≥1 — both
        violations are collected into one report (NFR-6)."""
        with pytest.raises(ConfigError) as exc:
            load_env(
                monkeypatch,
                MEMORY_NODE_HINT_MAX_NODES="5",
                MEMORY_NODE_HINT_TEXT_CHARS="0",
            )
        message = str(exc.value)
        assert "memory_node_hint_max_nodes" in message
        assert "memory_node_hint_text_chars" in message
        with pytest.raises(ConfigError, match="memory_node_hint_min_score"):
            load_env(monkeypatch, MEMORY_NODE_HINT_MIN_SCORE="-0.1")

    def test_similar_params_invalid_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """№30: a pool smaller than the limit and a threshold > 1 — both violations in one report
        (NFR-6); the cap of the hints 1..3."""
        with pytest.raises(ConfigError) as exc:
            load_env(
                monkeypatch,
                MEMORY_SIMILAR_POOL="1",
                MEMORY_SIMILAR_LIMIT="2",
                MEMORY_SIMILAR_THRESHOLD="1.5",
            )
        message = str(exc.value)
        assert "memory_similar_pool" in message
        assert "memory_similar_threshold" in message
        with pytest.raises(ConfigError, match="memory_similar_limit"):
            load_env(monkeypatch, MEMORY_SIMILAR_LIMIT="4")

    def test_comment_max_chars_invalid_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """no24-01: COMMENT_MAX_CHARS — the domain limit of a comment; 0 is fatal."""
        with pytest.raises(ConfigError, match="comment_max_chars"):
            load_env(monkeypatch, COMMENT_MAX_CHARS="0")
        with pytest.raises(ConfigError, match="comment_max_chars"):
            load_env(monkeypatch, COMMENT_MAX_CHARS="-5")
        assert load_env(monkeypatch, COMMENT_MAX_CHARS="250").comment_max_chars == 250

    def test_dedup_candidate_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DEDUP_CANDIDATE_SIMILARITY — in 0..1 (NFR-6, Phase 8 stage 2.1)."""
        with pytest.raises(ConfigError, match="dedup_candidate_similarity"):
            load_env(monkeypatch, DEDUP_CANDIDATE_SIMILARITY="1.5")
        with pytest.raises(ConfigError, match="dedup_candidate_similarity"):
            load_env(monkeypatch, DEDUP_CANDIDATE_SIMILARITY="-0.1")

    def test_dedup_candidate_top_n_ceiling_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The top-N candidates has a cap — the protection of a brute-force KNN (NFR-5)."""
        with pytest.raises(ConfigError, match="dedup_candidate_top_n"):
            load_env(monkeypatch, DEDUP_CANDIDATE_TOP_N="51")
        assert load_env(
            monkeypatch, DEDUP_CANDIDATE_TOP_N="50"
        ).dedup_candidate_top_n == 50

    def test_candidate_similarity_above_dedup_similarity_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A relational check: the candidate threshold ≤ the "duplicate" threshold.

        Otherwise a contradictory configuration: the candidates are found, but not one
        of them can be recognized as a duplicate (the candidate threshold is above the duplicate threshold).
        """
        with pytest.raises(ConfigError, match="dedup_candidate_similarity"):
            load_env(monkeypatch, DEDUP_CANDIDATE_SIMILARITY="0.95")
        # The equality of the thresholds is allowed: a candidate = a duplicate without the judge.
        settings = load_env(monkeypatch, DEDUP_CANDIDATE_SIMILARITY="0.92")
        assert settings.dedup_candidate_similarity == settings.dedup_similarity


class TestStringValidation:
    def test_log_level_is_normalized_and_case_insensitive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert load_env(monkeypatch, LOG_LEVEL="debug").log_level == "DEBUG"
        assert load_env(monkeypatch, LOG_LEVEL="warning").log_level == "WARNING"

    def test_unknown_log_level_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError, match="LOG_LEVEL"):
            load_env(monkeypatch, LOG_LEVEL="TRASH")

    def test_url_without_scheme_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The addresses of the OPERATIONS — only http(s) (one mode, 3.10.0)."""
        with pytest.raises(ConfigError, match="embed_base_url"):
            load_env(monkeypatch, EMBED_BASE_URL="localhost:11434")
        with pytest.raises(ConfigError, match="summarize_base_url"):
            load_env(monkeypatch, SUMMARIZE_BASE_URL="localhost:11434")
        with pytest.raises(ConfigError, match="judge_base_url"):
            load_env(monkeypatch, JUDGE_BASE_URL="localhost:11434")

    def test_mcp_path_must_start_with_slash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="mcp_path"):
            load_env(monkeypatch, MCP_PATH="mcp")
        assert load_env(monkeypatch, MCP_PATH="/memory").mcp_path == "/memory"

    def test_empty_paths_and_author_are_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="backup_dir"):
            load_env(monkeypatch, BACKUP_DIR="   ")
        with pytest.raises(ConfigError, match="db_path"):
            load_env(monkeypatch, DB_PATH="")
        with pytest.raises(ConfigError, match="author_default"):
            load_env(monkeypatch, AUTHOR_DEFAULT="")


class TestChunkingParams:
    """The chunked indexing (Phase 7): the defaults of brief §4 and the relational bounds."""

    def test_brief_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(monkeypatch)
        assert settings.text_splitter == "tiktoken"
        assert settings.chunk_size == 1024
        assert settings.chunk_overlap == 180
        assert settings.chunk_min_target == 200
        assert settings.embedding_batch_size == 32
        assert settings.embedding_concurrent_requests == 3

    def test_unknown_splitter_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError, match="text_splitter"):
            load_env(monkeypatch, TEXT_SPLITTER="markdown")

    def test_chunk_overlap_must_stay_below_chunk_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="chunk_overlap"):
            load_env(monkeypatch, CHUNK_OVERLAP="1024", CHUNK_SIZE="1024")
        assert load_env(monkeypatch, CHUNK_OVERLAP="0").chunk_overlap == 0

    def test_chunk_min_target_vs_chunk_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(ConfigError, match="chunk_min_target"):
            load_env(monkeypatch, CHUNK_MIN_TARGET="1025", CHUNK_SIZE="1024")
        assert load_env(
            monkeypatch, CHUNK_MIN_TARGET="1024", CHUNK_SIZE="1024"
        ).chunk_min_target == 1024

    @pytest.mark.parametrize(
        ("env_name", "bad_value"),
        [("CHUNK_SIZE", "63"), ("CHUNK_SIZE", "16385"), ("EMBEDDING_BATCH_SIZE", "0"),
         ("EMBEDDING_CONCURRENT_REQUESTS", "0")],
    )
    def test_chunk_worker_bounds_are_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match=env_name.lower()):
            load_env(monkeypatch, **{env_name: bad_value})

    def test_worker_param_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = load_env(
            monkeypatch,
            CHUNK_SIZE="64",
            CHUNK_OVERLAP="10",
            CHUNK_MIN_TARGET="50",
            EMBEDDING_BATCH_SIZE="1",
            EMBEDDING_CONCURRENT_REQUESTS="1",
        )
        assert settings.chunk_size == 64
        assert settings.embedding_batch_size == 1
        assert settings.embedding_concurrent_requests == 1


class TestAreaLimits:
    """The limits and the thresholds of the areas (the substratum 3.0.0, statement 00).

    The values — from the contract of the statement: env-configurable, validated at
    the start; the relational checks — by the pattern of the dedup thresholds.
    """

    DEFAULT_FIELDS = [
        # The limits of the skill form — the decision of O. 12.10.2026 (canon §6); `name` is not touched.
        ("skill_name_max_chars", 65),
        ("skill_description_max_chars", 400),
        ("skill_steps_max_chars", 1000),
        ("skill_text_max_chars", 7500),
        ("skill_example_max_chars", 2000),
        ("skill_extra_field_max_chars", 1000),
        ("skill_extra_total_max_chars", 4000),
        ("instruction_template_max_chars", 2000),
        ("skill_announce_max_chars", 2000),
        ("skill_announce_description_chars", 120),
        ("skill_synonym_similarity", 0.90),
        ("term_max_chars", 100),
        ("term_context_max_chars", 40),
        ("term_definition_max_chars", 350),
        ("term_context_similarity", 0.75),
        ("term_contexts_hint_limit", 30),
        ("user_name_max_words", 5),
        ("user_body_max_chars", 1200),
        ("user_similar_strong", 0.85),
        ("user_similar_weak", 0.55),
        ("user_search_excerpt_chars", 300),
    ]

    def test_contract_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """All the new fields are there and equal the values of the contract of statement 00."""
        settings = load_env(monkeypatch)
        for field, default in self.DEFAULT_FIELDS:
            assert getattr(settings, field) == default, field

    @pytest.mark.parametrize(
        ("env_name", "bad_value"),
        [
            ("SKILL_NAME_MAX_CHARS", "0"),
            ("SKILL_DESCRIPTION_MAX_CHARS", "-1"),
            ("SKILL_STEPS_MAX_CHARS", "0"),
            ("SKILL_TEXT_MAX_CHARS", "0"),
            ("SKILL_EXAMPLE_MAX_CHARS", "0"),
            ("INSTRUCTION_TEMPLATE_MAX_CHARS", "0"),
            ("SKILL_ANNOUNCE_MAX_CHARS", "0"),
            ("TERM_MAX_CHARS", "0"),
            ("TERM_CONTEXT_MAX_CHARS", "-5"),
            ("TERM_DEFINITION_MAX_CHARS", "0"),
            ("TERM_CONTEXTS_HINT_LIMIT", "0"),
            ("USER_NAME_MAX_WORDS", "0"),
            ("USER_BODY_MAX_CHARS", "0"),
            ("USER_SEARCH_EXCERPT_CHARS", "0"),
        ],
    )
    def test_zero_or_negative_area_limit_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match=env_name.lower()):
            load_env(monkeypatch, **{env_name: bad_value})

    @pytest.mark.parametrize(
        ("env_name", "bad_value"),
        [
            ("SKILL_SYNONYM_SIMILARITY", "1.5"),
            ("SKILL_SYNONYM_SIMILARITY", "-0.1"),
            ("TERM_CONTEXT_SIMILARITY", "1.5"),
            ("USER_SIMILAR_STRONG", "1.1"),
            ("USER_SIMILAR_WEAK", "-0.1"),
        ],
    )
    def test_similarity_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match=env_name.lower()):
            load_env(monkeypatch, **{env_name: bad_value})

    def test_relational_checks_are_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The relational bounds: extra, the announcement budget, the zones of the user dedup."""
        with pytest.raises(ConfigError, match="skill_extra_field_max_chars"):
            load_env(
                monkeypatch,
                SKILL_EXTRA_FIELD_MAX_CHARS="3000",
                SKILL_EXTRA_TOTAL_MAX_CHARS="2000",
            )
        with pytest.raises(ConfigError, match="skill_announce_description_chars"):
            load_env(
                monkeypatch,
                SKILL_ANNOUNCE_DESCRIPTION_CHARS="2500",
                SKILL_ANNOUNCE_MAX_CHARS="2000",
            )
        with pytest.raises(ConfigError, match="user_similar_weak"):
            load_env(
                monkeypatch,
                USER_SIMILAR_WEAK="0.90",
                USER_SIMILAR_STRONG="0.85",
            )

    def test_boundaries_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The boundaries and the equality of the thresholds — a valid configuration."""
        settings = load_env(
            monkeypatch,
            SKILL_NAME_MAX_CHARS="1",
            TERM_CONTEXT_MAX_CHARS="1",
            USER_NAME_MAX_WORDS="1",
            SKILL_SYNONYM_SIMILARITY="1",
            TERM_CONTEXT_SIMILARITY="0",
            USER_SIMILAR_STRONG="0.55",
            USER_SIMILAR_WEAK="0.55",
            SKILL_EXTRA_FIELD_MAX_CHARS="2000",
            SKILL_EXTRA_TOTAL_MAX_CHARS="2000",
        )
        assert settings.skill_name_max_chars == 1
        assert settings.skill_synonym_similarity == 1.0
        assert settings.term_context_similarity == 0.0
        assert settings.user_similar_weak == settings.user_similar_strong == 0.55

    def test_all_offenders_reported_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wrong fields of the areas are collected into the common report NFR-6."""
        with pytest.raises(ConfigError) as exc_info:
            load_env(
                monkeypatch,
                TERM_MAX_CHARS="0",
                USER_BODY_MAX_CHARS="0",
                SKILL_SYNONYM_SIMILARITY="2",
            )
        message = str(exc_info.value)
        assert "term_max_chars" in message
        assert "user_body_max_chars" in message
        assert "skill_synonym_similarity" in message


class TestBoundaryAcceptance:
    """The standard overrides pass (0 for PENDING_RETRY_SEC — the test mode)."""

    def test_tolerance_values_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = load_env(
            monkeypatch,
            PENDING_RETRY_SEC="0",
            SCORE_THRESHOLD="0",
            DEDUP_SIMILARITY="1",
            BACKUP_KEEP="1",
        )
        assert settings.pending_retry_sec == 0
        assert settings.score_threshold == 0.0
        assert settings.dedup_similarity == 1.0
        assert settings.backup_keep == 1


class TestErrorReport:
    def test_all_offenders_reported_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The wrong fields are collected into one report — we fix the environment in 1 restart."""
        with pytest.raises(ConfigError) as exc_info:
            load_env(
                monkeypatch,
                DEFAULT_TOP_K="0",
                BACKUP_KEEP="0",
                PORT="99999",
            )
        message = str(exc_info.value)
        assert "default_top_k" in message
        assert "backup_keep" in message
        assert "port" in message


class TestLinkLimits:
    """The note links (lsb-0010): the cap/the pool ≥ 1, the thresholds 0..1 (level 0),
    the thresholds and the rules of level 1 (lsb-0010-02)."""

    @pytest.mark.parametrize("bad_value", ["0", "-1"])
    def test_link_top_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match="link_top"):
            load_env(monkeypatch, LINK_TOP=bad_value)

    @pytest.mark.parametrize("bad_value", ["0", "-1"])
    def test_link_pool_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match="link_pool"):
            load_env(monkeypatch, LINK_POOL=bad_value)

    @pytest.mark.parametrize("bad_value", ["1.5", "-0.1"])
    def test_link_lazy_threshold_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: str
    ) -> None:
        with pytest.raises(ConfigError, match="link_lazy_threshold"):
            load_env(monkeypatch, LINK_LAZY_THRESHOLD=bad_value)

    def test_link_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The defaults §3.1: the cap 3, the threshold = SCORE_THRESHOLD (0.50), the pool 20."""
        settings = load_env(monkeypatch)
        assert settings.link_top == 3
        assert settings.link_lazy_threshold == 0.50
        assert settings.link_lazy_threshold == settings.score_threshold
        assert settings.link_pool == 20

    @pytest.mark.parametrize("bad_value", ["1.5", "-0.1"])
    def test_link_cosine_threshold_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad_value: str
    ) -> None:
        """Level 1 (lsb-0010-02): the cosine threshold — a share of 0..1."""
        with pytest.raises(ConfigError, match="link_cosine_threshold"):
            load_env(monkeypatch, LINK_COSINE_THRESHOLD=bad_value)

    @pytest.mark.parametrize(
        ("env_name", "bad_value"),
        [("LINK_ENTITIES_MIN_COMMON", "0"), ("LINK_ENTITIES_MIN_WORD_CHARS", "0")],
    )
    def test_link_entities_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, env_name: str, bad_value: str
    ) -> None:
        """The rule `entities`: the number of the common words and the length of a meaningful word ≥ 1."""
        with pytest.raises(ConfigError, match=env_name.lower()):
            load_env(monkeypatch, **{env_name: bad_value})

    def test_lazy_above_cosine_is_fatal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The lazy threshold is not above the link threshold: otherwise the fallback is stricter than the core."""
        with pytest.raises(ConfigError, match="link_lazy_threshold"):
            load_env(
                monkeypatch, LINK_LAZY_THRESHOLD="0.80", LINK_COSINE_THRESHOLD="0.60"
            )

    def test_level1_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The defaults of level 1 (FR-2.3, arch §3.3): the threshold 0.70, the words 2 and 5."""
        settings = load_env(monkeypatch)
        assert settings.link_cosine_threshold == 0.70
        assert settings.link_cosine_threshold > settings.link_lazy_threshold
        assert settings.link_entities_min_common == 2
        assert settings.link_entities_min_word_chars == 5


class TestJobLimits:
    """The background jobs of the harness (lsb-0014): the schedule from the environment (FR-1.2).

    The links calculation job `links` (lsb-0010-03, FR-2.2): the interval ≥ 30,
    the batch ≥ 1 (a zero batch would never parse the backfill).
    """

    def test_links_interval_below_thirty_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="job_links_interval_sec"):
            load_env(monkeypatch, JOB_LINKS_INTERVAL_SEC="29")

    def test_links_batch_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="job_links_batch"):
            load_env(monkeypatch, JOB_LINKS_BATCH="0")

    def test_links_job_defaults_and_overrides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The defaults §3.6: enabled, 300 s, the batch 100; the values are overridable."""
        defaults = load_env(monkeypatch)
        assert defaults.job_links_enabled is True
        assert defaults.job_links_interval_sec == 300
        assert defaults.job_links_batch == 100
        custom = load_env(
            monkeypatch,
            JOB_LINKS_ENABLED="false",
            JOB_LINKS_INTERVAL_SEC="45",
            JOB_LINKS_BATCH="7",
        )
        assert custom.job_links_enabled is False
        assert custom.job_links_interval_sec == 45
        assert custom.job_links_batch == 7


class TestNodesJobLimits:
    """The walk job of the `default` `nodes` (lsb-0011): the interval ≥ 30, the batch ≥ 1,
    the budget of the classifier ≥ 1 and not above the batch."""

    def test_nodes_interval_below_thirty_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="job_nodes_interval_sec"):
            load_env(monkeypatch, JOB_NODES_INTERVAL_SEC="29")

    def test_nodes_batch_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ConfigError, match="job_nodes_batch"):
            load_env(monkeypatch, JOB_NODES_BATCH="0")

    def test_nodes_classifier_budget_below_one_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """lsb-0011-02: the budget of the classifier calls ≥ 1."""
        with pytest.raises(ConfigError, match="job_nodes_classifier_budget"):
            load_env(monkeypatch, JOB_NODES_CLASSIFIER_BUDGET="0")

    def test_nodes_classifier_budget_above_batch_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model budget is not above the common budget of the processing per run."""
        with pytest.raises(ConfigError, match="job_nodes_classifier_budget"):
            load_env(
                monkeypatch,
                JOB_NODES_BATCH="5",
                JOB_NODES_CLASSIFIER_BUDGET="6",
            )

    def test_nodes_job_defaults_and_overrides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The defaults §3.2: enabled, 3600 s, the batch 20, the budget 10; overridable."""
        defaults = load_env(monkeypatch)
        assert defaults.job_nodes_enabled is True
        assert defaults.job_nodes_interval_sec == 3600
        assert defaults.job_nodes_batch == 20
        assert defaults.job_nodes_classifier_budget == 10
        custom = load_env(
            monkeypatch,
            JOB_NODES_ENABLED="false",
            JOB_NODES_INTERVAL_SEC="45",
            JOB_NODES_BATCH="7",
            JOB_NODES_CLASSIFIER_BUDGET="5",
        )
        assert custom.job_nodes_enabled is False
        assert custom.job_nodes_interval_sec == 45
        assert custom.job_nodes_batch == 7
        assert custom.job_nodes_classifier_budget == 5


# --- 3.4.1 (LSBN-T-26/LSBN-T-27): the ranges of the new/moved settings ------


class TestNoteLimitRange:
    """MAX_NOTE_CHARS is validated by the range 500..20000 (the Ruling 28.10.2026):
    the config must not break the contract of the merge parts."""

    @pytest.mark.parametrize("bad", ["499", "20001", "0", "-5"])
    def test_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        with pytest.raises(ConfigError, match="max_note_chars"):
            load_env(monkeypatch, MAX_NOTE_CHARS=bad)

    @pytest.mark.parametrize("good", ["500", "1500", "2000", "20000"])
    def test_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch, good: str
    ) -> None:
        settings = load_env(monkeypatch, MAX_NOTE_CHARS=good)
        assert settings.max_note_chars == int(good)


class TestMigrationSlotBreakerRanges:
    """The slicing-slot breaker (LSBN-T-27): the batch 1..100, the pause 0..86400."""

    @pytest.mark.parametrize("bad", ["0", "101", "-1", "1000"])
    def test_migration_batch_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        with pytest.raises(ConfigError, match="migration_batch"):
            load_env(monkeypatch, MIGRATION_BATCH=bad)

    @pytest.mark.parametrize("good", ["1", "5", "100"])
    def test_migration_batch_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch, good: str
    ) -> None:
        settings = load_env(monkeypatch, MIGRATION_BATCH=good)
        assert settings.migration_batch == int(good)

    @pytest.mark.parametrize("bad", ["-1", "86401"])
    def test_migration_pause_out_of_range_is_fatal(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        with pytest.raises(ConfigError, match="migration_pause_sec"):
            load_env(monkeypatch, MIGRATION_PAUSE_SEC=bad)

    @pytest.mark.parametrize("good", ["0", "60", "600", "86400"])
    def test_migration_pause_bounds_are_valid(
        self, monkeypatch: pytest.MonkeyPatch, good: str
    ) -> None:
        settings = load_env(monkeypatch, MIGRATION_PAUSE_SEC=good)
        assert settings.migration_pause_sec == int(good)


# --- LSBN-D-14 (3.6.2): the operator's brake of the background dedup -----------------


class TestDedupBrake:
    """DEDUP_ENABLED: the default — enabled; false — the judge job does not start."""

    def test_default_and_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The default is true; DEDUP_ENABLED=false is read as False."""
        assert load_env(monkeypatch).dedup_enabled is True
        custom = load_env(monkeypatch, DEDUP_ENABLED="false")
        assert custom.dedup_enabled is False
        # The brake does not touch the dedup thresholds: 0.92/0.80 remain as they were.
        assert custom.dedup_similarity == 0.92
        assert custom.dedup_candidate_similarity == 0.80
