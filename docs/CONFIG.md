# Configuration

All configuration is environment variables, set in `docker-compose.yml`
(block `environment`). There is no `.env` file. The canonical defaults are
listed below; the actual values are overridden in compose.

## LLM slots (v2.1)

The service makes external LLM calls in **three slots**, each configured
independently:

| Slot | Provider | Base URL | API key | Model | Notes |
|---|---|---|---|---|---|
| **embedding** | `EMBEDDING_PROVIDER` (`ollama`, default) | `EMBEDDING_BASE_URL` (required) | `EMBEDDING_API_KEY` (optional) | `EMBEDDING_MODEL` (default `qwen3-embedding:8b`) | `EMBEDDING_DIM`, chunk params, batch/concurrent — unchanged |
| **summary** | `SUMMARY_PROVIDER` (`ollama`, default) | `SUMMARY_BASE_URL` (required) | `SUMMARY_API_KEY` (optional) | `SUMMARY_MODEL` (required) | `SUMMARY_THINK`, `SUMMARY_NUM_PREDICT`, `MERGE_NUM_PREDICT`, `SUMMARY_TIMEOUT_SEC`; think — ollama only |
| **judge** | `JUDGE_PROVIDER` (`ollama`, default) | `JUDGE_BASE_URL` (required) | `JUDGE_API_KEY` (optional) | `JUDGE_MODEL` (required) | `JUDGE_THINK`, `JUDGE_NUM_PREDICT`, `JUDGE_TIMEOUT_SEC`, `NAMESPACE_JUDGE_THINK`; think — ollama only |

- **Provider** is `ollama` (native API) or `openai` (OpenAI-compatible API
  with Bearer). Validation: `*_PROVIDER` ∈ {`ollama`, `openai`};
  `*_BASE_URL` must be `http(s)`.
- The slot names above are the old GROUP names: since v3.9 every operation has
  its own env (`<OP>_*`) — see «Migration of the env names» below.
- **API keys** are optional for both providers. Ollama without a key is fine;
  a cloud provider without a key will not work (you get a `401/403` hint on the
  first call). An `openai` provider with an empty key logs a WARN at startup
  (local OpenAI-compatible servers legitimately need no key); on a call,
  `401/403` produces an error with a hint to set `{SLOT}_API_KEY`.
- **`think` flags** (`SUMMARY_THINK`, `JUDGE_THINK`, `NAMESPACE_JUDGE_THINK`)
  only affect the `ollama` provider. OpenAI reasoning models reason on their
  own; any `reasoning_content` in the response is discarded — the client reads
  only `content`.

### Endpoints used

| Ollama (native) | OpenAI-compatible |
|---|---|
| `POST {base}/api/chat` | `POST {base}/v1/chat/completions` |
| `POST {base}/api/embed` | `POST {base}/v1/embeddings` |
| liveness: `GET {base}/api/tags` | liveness: `GET {base}/v1/models` |

`keep_alive` is **not** sent to any provider (see the note below).

## Operations: per-process overrides (v3.4)

Each slot serves several distinct processes. Since v3.4 every process is an
**operation** with its own flat env override — change the model of one
process without touching the rest of the slot group:

| Operation | Slot group | Flat env prefix |
|---|---|---|
| `summarize` | summary | `SUMMARIZE_*` |
| `title` (title backfill) | summary | `TITLE_*` |
| `merge` (dedup merge) | summary | `MERGE_*` |
| `split` (registered ahead of use) | summary | `SPLIT_*` |
| `classify` (node grooming) | summary | `CLASSIFY_*` |
| `describe` (node description) | summary | `DESCRIBE_*` |
| `judge` (dedup verdict) | judge | `JUDGE_*` (= the slot env) |
| `structure_judge` (namespace gate) | judge | `STRUCTURE_JUDGE_*` |
| `embed` (vectorization) | embedding | `EMBED_*` |

Override fields (append to the prefix): `_MODEL`, `_PROVIDER`, `_BASE_URL`,
`_API_KEY`, `_THINK`, `_NUM_PREDICT`, `_REASONING_NUM_PREDICT`, `_TIMEOUT_SEC`,
`_CONTEXT_TOKENS`, `_MODEL_TYPE`. Resolution chain per field: **operation env →
slot env → default**. Unset fields (`None`) inherit the slot, so a partial
override (e.g. only `MERGE_MODEL`) is the normal case; operations without
overrides behave exactly as before. `MERGE_NUM_PREDICT` is historical — it
already was the merge operation's env (0 = auto).

- **Reserve first (F-12):** overrides apply to the primary (generative)
  path only. When the judge/classifier switch to the decision slot, the
  `DECISION_*` configuration (with its model) is used as-is.
- **`/health.operations`** shows `{model, provider, source}` per operation,
  where `source` is where the model came from (`op` / `slot` / `default`).
  Since v3.5 the same block carries the split budgets (`answer_budget`,
  `reasoning_budget`, `sent_budget` + their sources) — the configured
  ceiling of the operation with an empty prompt.
  Base URLs and keys are never exposed there — the address lives in the
  `slot_call` journal and in the job error event.
- Changing an operation env (model/think/timeout/budget/reasoning
  budget/context) releases the «requires attention» state on restart, same
  as slot env changes (config fingerprint); `*_API_KEY` is not part of the
  fingerprint.
- A typo in the prefix (e.g. `MERG_MODEL`) is ignored by the parser and
  produces an `unknown_operation_warning` at startup — the service starts.
  Since 3.8.1 the scanner compares env names with the `Settings` fields
  first: a name that IS a setting never warns, whatever the
  `<PREFIX>_<FIELD>` mask splits off it. That is why the global knobs
  `BACKUP_SHIP_TIMEOUT_SEC`, `SHUTDOWN_TIMEOUT_SEC`,
  `SLOT_MIN_TIMEOUT_SEC` (and every other `Settings` field ending in an
  operation field name) no longer produce a false warning — they are
  configuration, not operations.
- Example (T-23): give the merge process its own cheap model on another
  host, leaving summarize/title on the slot default:

  ```yaml
  MERGE_MODEL: "lfm2.5:latest"
  MERGE_BASE_URL: "http://192.168.1.47:11434"
  MERGE_NUM_PREDICT: "16384"
  MERGE_TIMEOUT_SEC: "600"
  ```

### Migration of the env names (v3.9)

Since v3.9 every operation has its own flat env name — `<OP>_*`, the
operation names of the registry in upper case (`SUMMARIZE_MODEL`,
`TITLE_MODEL`, `MERGE_MODEL`, `SPLIT_MODEL`, `CLASSIFY_MODEL`,
`DESCRIBE_MODEL`, `JUDGE_MODEL`, `STRUCTURE_JUDGE_MODEL`, `EMBED_MODEL`,
`DECISION_MODEL`).

The names of the slot **groups** (`SUMMARY_*`, `EMBEDDING_*`) are the old
ones. In the `legacy` mode (the default) they still act exactly as before;
in the `operation` mode (`SLOT_MODEL=operation`) the slot layer is out of the
chain, so they **do not act** — the startup warns about every such name and
names the equivalent operation env names. The warning is not fatal: the
service starts.

`JUDGE_*` and `DECISION_*` are **not** old group names: they are the env
names of the `judge` and `decision` operations, so they act in the
`operation` mode too (the judge operation's own model and address).

| Old group env | The operation env names that replace it |
|---|---|
| `SUMMARY_<FIELD>` | `SUMMARIZE_<FIELD>`, `TITLE_<FIELD>`, `MERGE_<FIELD>`, `SPLIT_<FIELD>`, `CLASSIFY_<FIELD>`, `DESCRIBE_<FIELD>` |
| `EMBEDDING_<FIELD>` | `EMBED_<FIELD>` |
| `JUDGE_<FIELD>` | `JUDGE_<FIELD>` (the `judge` operation — the name is unchanged) and `STRUCTURE_JUDGE_<FIELD>` (the structure judge) |
| `DECISION_<FIELD>` | `DECISION_<FIELD>` — unchanged (the `decision` operation is the reserve slot) |

`<FIELD>` is one of `PROVIDER`, `BASE_URL`, `API_KEY`, `MODEL`, `MODEL_TYPE`,
`THINK`, `NUM_PREDICT`, `TIMEOUT_SEC`, `CONTEXT_TOKENS` — the LLM
configuration of a slot. The other settings of a group (`EMBEDDING_DIM`,
`EMBEDDING_BATCH_SIZE`, `SUMMARY_SHORT_TEXT_CHARS`, `MAX_SUMMARY_CHARS`, ...)
are global settings: they act in every mode and never warn.

- Example: `SUMMARY_MODEL` → `SUMMARIZE_MODEL` / `TITLE_MODEL` /
  `MERGE_MODEL` / `SPLIT_MODEL` / `CLASSIFY_MODEL` / `DESCRIBE_MODEL`.
- **The old group names do not act in the `operation` mode** (since v3.9.0);
  in the `legacy` mode they stay in force until the flag is switched. The
  release that removes them entirely is a separate one.
- The required values of the `summary` and `embedding` groups
  (`SUMMARY_MODEL`, `SUMMARY_BASE_URL`, `EMBEDDING_BASE_URL`) are required by
  the validator in the `legacy` mode. Since v3.10.0 they are **not required**
  in the `operation` mode: the layer is out of the chain there, so a contour
  that stands entirely on the operation names starts without them (they do
  not act).
- `JUDGE_MODEL` and `JUDGE_BASE_URL` are required in **every** mode: `JUDGE_*`
  is the env name of the `judge` operation, and a judge without a model would
  be silently dead (the dedup would quietly stop working).
- `SUMMARY_NO_OUTPUT_LIMITS` and `JUDGE_NO_OUTPUT_LIMITS` are flags of the
  slot layer: in the `operation` mode they **do not act** and there is no
  per-operation equivalent — the startup warns about every such flag.
- The global `SLOT_*` knobs (`SLOT_PAUSE_AFTER`, `SLOT_PAUSE_SEC`,
  `SLOT_PROMPT_RESERVE_TOKENS`, `SLOT_MAX_OUTPUT_TOKENS`, ...) are **not**
  old names: they are the safeguards and the base of the per-operation
  thresholds — they act in every mode and are never warned about.
- `JUDGE_*` and `DECISION_*` are never warned about: they are the env names
  of the `judge` and `decision` operations (the `decision` prefix stays as it
  is — the owner's decision Q2).

### Answer vs reasoning budget (v3.5, LSBN-T-33)

The transport (`num_predict` at ollama, `max_tokens` at openai) caps the
**sum** of thinking + content: reasoning that never reaches the note eats
the answer budget (defect class `lsbdef-0008`, the `flint` merge case).
Since v3.5 a call carries two independent budgets and LSB enforces the split
itself:

- `answer_budget` — how many tokens the useful answer is guaranteed to get
  (the note/operation limit; resolved exactly as `*_NUM_PREDICT` before);
- `reasoning_budget` — how much the model may think; by default «as much as
  fits» in the context window **without taking from the answer**;
- what goes on the wire is `num_predict = answer_budget + reasoning_budget`,
  clamped by the context window and the defensive cap. With `THINK=false`
  only the answer budget is sent.

| Variable | Default | Meaning |
|---|---|---|
| `SLOT_REASONING_NUM_PREDICT` | `0` | slot-level reasoning budget (`0` = unset → «as much as fits» in the window) |
| `<OP>_REASONING_NUM_PREDICT` | unset | per-operation reasoning budget; `0` = unset |

A reasoning budget of `0` means «not set» — the window remainder after the
answer, not «no thinking». Without a declared `*_CONTEXT_TOKENS` the split
degrades to the v3.4.1 behavior (reasoning budget 0, only the answer cap is
sent) — set the context to enable it.

Failure handling: if the answer comes back **empty while thinking was
present** (`message.thinking` / `reasoning_content`), the client raises a
distinct error («бюджет ответа съеден рассуждением») and retries **once**
with a doubled send budget, capped by the context window — this is a
request-shaping retry, not a slot failure (back-off and the slot breaker are
not involved). If the window is already exhausted or the context is unknown,
the error goes up: the job waits for attention with a readable cause
(`last_outcome=truncated` + `last_had_thinking=true` in `/health.slots`,
plus the split budgets of the last call).

Caveat: for an always-reasoning model without a thinking switch, a small
reasoning budget on tight-budget operations (judge 256, classify 768) means
those calls may still end empty — that is a model-choice limitation, not a
code defect; give such operations a larger budget or a generation model.

## Full variable reference

### Required

| Variable | Meaning |
|---|---|
| `EMBEDDING_BASE_URL` | API address of the embedding slot |
| `SUMMARY_BASE_URL` | API address of the summary slot |
| `SUMMARY_MODEL` | generative model for summarization |
| `JUDGE_BASE_URL` | API address of the judge slot |
| `JUDGE_MODEL` | dedup judge model |
| `MCP_AUTH_TOKEN` | Bearer token for all endpoints except `/health` |

`MCP_AUTH_TOKEN` and `JUDGE_BASE_URL` / `JUDGE_MODEL` are required in every
mode. The three slot values of the `summary` and `embedding` groups above are
required in the `legacy` mode; since v3.10.0 they are **not required** in the
`operation` mode — there they do not act either, and the operation env names
(`SUMMARIZE_MODEL`, ...) take their place («Migration of the env names»
above).

### Providers & keys

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_PROVIDER` | `ollama` | provider of the embedding slot |
| `SUMMARY_PROVIDER` | `ollama` | provider of the summary slot |
| `JUDGE_PROVIDER` | `ollama` | provider of the judge slot |
| `EMBEDDING_API_KEY` | `""` | optional API key (embedding) |
| `SUMMARY_API_KEY` | `""` | optional API key (summary) |
| `JUDGE_API_KEY` | `""` | optional API key (judge) |
| `PROMPTS_DIR` | unset | directory of editable prompt files (see Prompts) |

### Vectorization & chunking

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_MODEL` | `qwen3-embedding:8b` | embedding model; change → full reindex on startup |
| `EMBEDDING_DIM` | `4096` | vector dimension (fixed in DB); change → reindex |
| `TEXT_SPLITTER` | `tiktoken` | token splitter (encoding `cl100k_base`) |
| `CHUNK_SIZE` | `1024` | chunk window, tokens; change → re-chunk all notes |
| `CHUNK_OVERLAP` | `180` | overlap between windows (< `CHUNK_SIZE`) |
| `CHUNK_MIN_TARGET` | `200` | tail chunk smaller → merge with previous |
| `EMBEDDING_BATCH_SIZE` | `32` | chunks per embed request |
| `EMBEDDING_CONCURRENT_REQUESTS` | `3` | parallel embed requests (prod — `1`) |

### Summarization

| Variable | Default | Meaning |
|---|---|---|
| `MAX_SUMMARY_CHARS` | `150` | summary length limit: model summary is capped at a word boundary, the pending-note fallback is the first N characters (gate 3.1.0, 2026-09-19) |
| `SUMMARY_SHORT_TEXT_CHARS` | `400` | a note not longer than N characters is summarized by its own text — the model is not called at all; the result is cut by the same `MAX_SUMMARY_CHARS` cap (`0` — the rule is off, every note takes the model path; LSBN-T-37, 3.6.3) |
| `SUMMARY_THINK` | `true` | allow summarizer reasoning (ollama only) |
| `SUMMARY_NUM_PREDICT` | `35000` | generation cap for the summary |
| `MERGE_NUM_PREDICT` | `35000` | generation cap for dedup merge |
| `SUMMARY_TIMEOUT_SEC` | `60` | client read timeout (prod — `750`) |

### Judge

| Variable | Default | Meaning |
|---|---|---|
| `JUDGE_THINK` | `false` | thinking judge (ollama only; prod — `true`) |
| `JUDGE_NUM_PREDICT` | `256` | verdict generation budget (prod — `1024`) |
| `JUDGE_TIMEOUT_SEC` | `30` | client read timeout (prod — `300`) |
| `NAMESPACE_JUDGE_THINK` | unset (inherits `JUDGE_THINK`) | structure judge think flag (senior to `STRUCTURE_JUDGE_THINK`) |

### Per-operation overrides (v3.4)

Flat `<OPERATION>_<FIELD>` variables (see «Operations: per-process
overrides» above). All default to unset (= inherit the slot); ranges match
the slot rules: `_TIMEOUT_SEC` ≥ 1, `_NUM_PREDICT` ≥ 0 (0 = auto),
`_REASONING_NUM_PREDICT` ≥ 0 (0/unset = «as much as fits», see the
«Answer vs reasoning budget» section), `_CONTEXT_TOKENS` ≥ 0 (0 = unknown),
`_PROVIDER` ∈ {`ollama`, `openai`}, `_MODEL_TYPE` ∈ {`reasoning`,
`generation`}. Code defaults: `describe` budget 512, `think=false`
(override with `DESCRIBE_NUM_PREDICT` / `DESCRIBE_THINK`); `embed` read
timeout 720 s (override with `EMBED_TIMEOUT_SEC`).

### HTTP / MCP / storage

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | HTTP port |
| `MCP_PATH` | `/mcp` | MCP server path |
| `DB_PATH` | `/data/notes.db` | SQLite path |
| `MAX_NOTE_CHARS` | `35000` | note length limit |
| `MAX_QUERY_CHARS` | `512` | search query length limit |

### Search & dedup

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_TOP_K` | `5` | default `top_k` in `memory_search` |
| `DEFAULT_LIST_LIMIT` | `20` | default `limit` in `memory_list` |
| `SCORE_THRESHOLD` | `0.50` | cosine cutoff for search |
| `DEDUP_ENABLED` | `true` | background dedup switch (false — the job does not start) |
| `DEDUP_SIMILARITY` | `0.92` | "duplicate" cosine threshold |
| `DEDUP_CANDIDATE_TOP_N` | `3` | cosine candidates for the judge |
| `DEDUP_CANDIDATE_SIMILARITY` | `0.80` | candidate lower threshold |
| `RRF_K` | `60` | RRF merge constant |
| `SNIPPET_CHARS` | `120` | snippet length in search output |
| `MAX_GET_BATCH` | `20` | max ids in one `memory_get` |

### Listings (v3.1)

The MCP listings (`memory_list`, `skills_list`) cap a page at the MCP ceiling;
the REST listings of notes and skills use the REST ceiling. The default page
size must not exceed the MCP ceiling, and the MCP ceiling must not exceed the
REST one (validated at startup).

| Variable | Default | Meaning |
|---|---|---|
| `LIST_MAX_LIMIT_MCP` | `20` | page ceiling on the MCP surface |
| `LIST_MAX_LIMIT_REST` | `50` | page ceiling on the REST surface |

### Related notes (v3.1)

Note links are computed without LLM calls: level 0 is a lazy graph over note
vectors, level 1 uses a stronger cosine cut plus a shared-entities rule.
Reading a note returns its `links`; the `links` job below keeps them up to
date.

| Variable | Default | Meaning |
|---|---|---|
| `LINK_TOP` | `3` | related-notes ceiling per note |
| `LINK_LAZY_THRESHOLD` | `0.50` | lazy-graph cosine cutoff (level 0) |
| `LINK_POOL` | `20` | KNN candidate pool for related notes |
| `LINK_COSINE_THRESHOLD` | `0.70` | level-1 cosine link cutoff (must be ≥ `LINK_LAZY_THRESHOLD`) |
| `LINK_ENTITIES_MIN_COMMON` | `2` | shared significant words for an entities link |
| `LINK_ENTITIES_MIN_WORD_CHARS` | `5` | minimal length of a significant word |

### Background jobs (v3.1)

The `links` job recomputes related notes for notes not yet processed or stale;
the `nodes` job sweeps the accumulated `default` namespace and reclassifies
notes after a merge. A disabled job does not start, but its queue stays
visible in `/health`.

| Variable | Default | Meaning |
|---|---|---|
| `JOB_LINKS_ENABLED` | `true` | recompute related notes (queue stays visible when off) |
| `JOB_LINKS_INTERVAL_SEC` | `300` | start pause between runs, seconds (≥ 30) |
| `JOB_LINKS_BATCH` | `100` | notes recomputed per run (≥ 1) |
| `JOB_NODES_ENABLED` | `true` | sweep the `default` namespace (queue stays visible when off) |
| `JOB_NODES_INTERVAL_SEC` | `3600` | start pause between runs, seconds (≥ 30) |
| `JOB_NODES_BATCH` | `20` | default notes processed per run (≥ 1) |
| `JOB_NODES_CLASSIFIER_BUDGET` | `10` | classifier calls per run (≥ 1 and ≤ `JOB_NODES_BATCH`) |

### Background / observability / backup

| Variable | Default | Meaning |
|---|---|---|
| `PENDING_RETRY_SEC` | `30` | initial worker poll interval (×2 → 15 min) |
| `SHUTDOWN_TIMEOUT_SEC` | `30` | the SIGTERM bound, seconds (1..30): cancelled background tasks get this budget, then a short grace for the worker threads, then a forced exit (exit code 0, the `shutdown_forced` journal event) — a stuck LLM call must not leave a "container Up, HTTP dead" half-stop (LSBN-D-16) |
| `LOG_LEVEL` | `INFO` | log level |
| `AUTHOR_DEFAULT` | `unknown` | author if the harness sent none |
| `BACKUP_DIR` | `/data/backups` | backup snapshot directory |
| `BACKUP_INTERVAL_SEC` | `86400` | snapshot interval (daily) |
| `BACKUP_KEEP` | `7` | snapshots kept (rotation) |
| `BACKUP_VERIFY_EVERY` | `1` | verify the restore of every Nth snapshot; `0` = manual only (`POST /backups/verify`) |
| `BACKUP_SHIP_CMD` | *(empty)* | operator command that ships a verified snapshot off the box; gets `LSB_BACKUP_FILE`/`LSB_BACKUP_NAME` in env and must print `size=<N>` — destination and credentials live OUTSIDE this repository |
| `BACKUP_SHIP_TIMEOUT_SEC` | `300` | timeout of the ship command, seconds |

`/health` (no token) also reports `version` and `queues`: for each background
queue — `pending` (jobs the loop can take right now), `waiting` (deferred by a
broken slot or a missing dependency), `attention` (a subset of `waiting` that
needs a human) and `oldest_pending_sec` — the age of the oldest job **still
waiting for execution** (`pending` or `waiting`); it is `null` only when both
categories are empty, so the wait stays visible while a slot is down
(release 3.3.1).

### Namespaces (Phase 10)

| Variable | Default | Meaning |
|---|---|---|
| `NAMESPACE_AUTO_MOVE_MIN_CONFIDENCE` | `0.80` | auto-move confidence threshold |
| `NAMESPACE_PROMOTION_THRESHOLD` | `15` | default-notes counter for a new leaf |
| `NAMESPACE_PROMOTION_MIN_CONFIDENCE` | `0.60` | min classification confidence for the trigger |
| `NAMESPACE_SYNONYM_SIMILARITY` | `0.85` | anti-synonymy cosine (merge instead of create) |
| `NAMESPACE_AUTO_MAX_PER_DAY` | `3` | auto-created nodes per day (storm guard) |
| `NAMESPACE_MAX_LEAVES_PER_DOMAIN` | `12` | leaf cap per root |
| `NAMESPACE_GROOM_MIN_NOTES` | `2` | grooming: node below this → merge candidate |

### Knowledge areas (v3.0)

Since v3.0 the store has three knowledge areas next to notes — `skills`,
`terms` and `user_facts`. They live in the same SQLite database but in their
own tables, full-text and vector indexes, isolated from notes in both
directions (a note search never returns an area record and vice versa).
All limits and thresholds below are validated at startup, like every other
limit.

**Skills** — stored procedures:

| Variable | Default | Meaning |
|---|---|---|
| `SKILL_NAME_MAX_CHARS` | `65` | skill name (≤ 5 words recommended) |
| `SKILL_DESCRIPTION_MAX_CHARS` | `400` | what the skill does |
| `SKILL_STEPS_MAX_CHARS` | `1000` | the order of the steps |
| `SKILL_TEXT_MAX_CHARS` | `7500` | what exactly each step does |
| `SKILL_EXAMPLE_MAX_CHARS` | `2000` | optional example |
| `SKILL_EXTRA_FIELD_MAX_CHARS` | `1000` | one optional class field inside `extra` |
| `SKILL_EXTRA_TOTAL_MAX_CHARS` | `4000` | all class fields together |
| `INSTRUCTION_TEMPLATE_MAX_CHARS` | `2000` | global "how to execute steps" template |
| `SKILL_ANNOUNCE_MAX_CHARS` | `2000` | budget of the skills announce block in MCP instructions |
| `SKILL_ANNOUNCE_DESCRIPTION_CHARS` | `120` | description cut inside the announce |
| `SKILL_SYNONYM_SIMILARITY` | `0.90` | cosine above which a new skill is "too similar" to an existing one |

**Terms** — terminology keyed by (term + context):

| Variable | Default | Meaning |
|---|---|---|
| `TERM_MAX_CHARS` | `100` | term limit |
| `TERM_CONTEXT_MAX_CHARS` | `40` | context limit (the context is mandatory) |
| `TERM_DEFINITION_MAX_CHARS` | `350` | definition limit |
| `TERM_CONTEXT_SIMILARITY` | `0.75` | similarity above which a new context is "too close" to a used one |
| `TERM_CONTEXTS_HINT_LIMIT` | `30` | how many used contexts are returned as write hints |

**User facts** — atomic facts about the user:

| Variable | Default | Meaning |
|---|---|---|
| `USER_NAME_MAX_WORDS` | `5` | fact name, words (same contract as a note title) |
| `USER_BODY_MAX_CHARS` | `1200` | fact body |
| `USER_SIMILAR_STRONG` | `0.85` | similarity above which a new fact is refused as a duplicate |
| `USER_SIMILAR_WEAK` | `0.55` | above which a new fact is saved with a "possibly related" hint |
| `USER_SEARCH_EXCERPT_CHARS` | `300` | excerpt length in user-area search results |

## Prompts

Three system prompts are **editable** (Phase 11, decision №7). When
`PROMPTS_DIR` is set, the service creates them on first start if they are
missing (seeded with the built-in default as the starting text); existing
files are **never** overwritten unless they are an unmodified seed of an older
version (auto-migrated to the current canon on upgrade, lsbdef-0006); an
**empty** file falls back to the built-in default; a non-empty file wins:

- `summary_system` — note summarization;
- `summary_merge_system` — dedup merge (system);
- `judge_system` — dedup verdict.

The `judge_system` file **must** contain the markers `DUPLICATE` and
`NOT DUPLICATE` (the dedup verdicts are parsed by them). If they are missing,
the service refuses to start with a clear message that also tells you how to
recover (delete the file to re-seed, or add both markers). The other seven
prompts are hard-coded and never created as files.

The seed version is stamped in a sidecar `seed_meta.json` in the same
directory; it is used to detect unmodified seeds of older versions and migrate
them automatically. Do not edit it by hand.

In compose, mount the directory and point `PROMPTS_DIR` at it:

```yaml
volumes:
  - ./prompts:/app/prompts
environment:
  PROMPTS_DIR: "/app/prompts"
```

## Notes

- **`OLLAMA_KEEP_ALIVE`** — since v2.1 the client does **not** send
  `keep_alive`; model residency is managed by the server. On the Ollama side
  set `OLLAMA_KEEP_ALIVE` (e.g. `OLLAMA_KEEP_ALIVE=30m`) if you want models to
  stay loaded. With the server default (5 min) models are unloaded more often,
  and a cold start (~22.6 GB for the summarizer) returns to latency.
- **Reindex**: changing `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` /
  `EMBEDDING_DIM` triggers an automatic full reindex on startup (all notes →
  `pending`, the worker re-encodes); the knowledge-area indexes are rebuilt
  the same way (their records return to `pending`). Search/dedup thresholds
  are calibrated for `qwen3-embedding:8b` — recalibrate after a model change.
- **Validation**: all limits are validated at startup; an out-of-range or
  malformed value is a fatal configuration error listing every violation at
  once. Changing `MAX_NOTE_CHARS` over an existing DB is forbidden (the limit
  is baked into the CHECK schema).
