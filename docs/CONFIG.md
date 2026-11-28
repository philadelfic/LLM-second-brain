# Configuration

All configuration is environment variables, set in `docker-compose.yml`
(block `environment`). There is no `.env` file. The canonical defaults are
listed below; the actual values are overridden in compose.

**One mode (release 3.10.0, LSBN-S-21).** Every LLM call of the service belongs
to an **operation**, and every operation has its own flat env (`<OP>_*`). The
slot *groups* of 3.9.0 (`SUMMARY_*`, `EMBEDDING_*`) are gone: their names are
not read any more, and there is no flag that switches a mode.

## Operations

| Operation | What it does | Env prefix |
|---|---|---|
| `summarize` | the summary of a note | `SUMMARIZE_*` |
| `title` | the title of a note | `TITLE_*` |
| `merge` | the merge of a pair of notes | `MERGE_*` |
| `split` | the split of a note into parts | `SPLIT_*` |
| `classify` | the classification of a note (namespace grooming) | `CLASSIFY_*` |
| `describe` | the description of a node | `DESCRIBE_*` |
| `judge` | the dedup verdict | `JUDGE_*` |
| `structure_judge` | the structural gate of a namespace | `STRUCTURE_JUDGE_*` |
| `embed` | the vectorization | `EMBED_*` |
| `decision` | the reserve slot of the pair verdicts (off by default) | `DECISION_*` |

Fields of an operation (append to the prefix): `_PROVIDER`, `_BASE_URL`,
`_API_KEY`, `_MODEL`, `_MODEL_TYPE`, `_THINK`, `_NUM_PREDICT`,
`_REASONING_NUM_PREDICT`, `_TIMEOUT_SEC`, `_CONTEXT_TOKENS`, `_BUDGET_MODE`,
`_MAX_ROUNDS`, `_WATCHDOG_SEC`, `_ENABLED`, `_PAUSE_SEC`, `_PAUSE_AFTER`.
The last three before `_ENABLED` belong to the eight generative operations
only (`embed` and `decision` keep their requests as they are) — see
Rounds, budgets and the soft watchdog below. Every field has its own default; there is no
inherited group value any more. The only chain left is between two
OPERATIONS (`STRUCTURE_JUDGE_THINK` -> `JUDGE_THINK`) — it is written in the
Judge table below.

- **Provider** is `ollama` (native API) or `openai` (OpenAI-compatible API
  with Bearer). Validation: `*_PROVIDER` ∈ {`ollama`, `openai`};
  `*_BASE_URL` must be `http(s)`.
- **API keys** are optional for both providers. Ollama without a key is fine;
  a cloud provider without a key will not work (you get a `401/403` hint on the
  first call). An `openai` provider with an empty key logs a WARN at startup.
- **`think` flags** (`SUMMARIZE_THINK`, `JUDGE_THINK`,
  `STRUCTURE_JUDGE_THINK`) only affect the `ollama` provider. OpenAI reasoning
  models reason on their own; any `reasoning_content` in the response is
  discarded — the client reads only `content`.
- **`/health.operations`** shows `{model, provider, source}` per operation,
  where `source` is where the model came from (`op` / `default`). The same
  block carries the split budgets (`answer_budget`, `reasoning_budget`,
  `sent_budget` + their sources). Base URLs and keys are never exposed there.
- A typo in the prefix (e.g. `MERG_MODEL`) is ignored by the parser and
  produces an `unknown_operation_warning` at startup — the service starts.
  The scanner compares env names with the `Settings` fields first: a name that
  IS a setting never warns (that is why `BACKUP_SHIP_TIMEOUT_SEC`,
  `SHUTDOWN_TIMEOUT_SEC`, `SLOT_MIN_TIMEOUT_SEC` and every other setting that
  ends in an operation field name are configuration, not operations).
- Example: give the merge operation its own cheap model on another host:

  ```yaml
  MERGE_MODEL: "lfm2.5:latest"
  MERGE_BASE_URL: "http://192.168.1.47:11434"
  MERGE_NUM_PREDICT: "16384"
  MERGE_TIMEOUT_SEC: "600"
  ```

### Endpoints used

| Ollama (native) | OpenAI-compatible |
|---|---|
| `POST {base}/api/chat` | `POST {base}/v1/chat/completions` |
| `POST {base}/api/embed` | `POST {base}/v1/embeddings` |
| liveness: `GET {base}/api/tags` | liveness: `GET {base}/v1/models` |

`keep_alive` is **not** sent to any provider.

## The transition of the env names (3.9.0 → 3.10.0)

**What 3.9.0 had.** The slot layer had two modes, chosen by the flag
`SLOT_MODEL`: `legacy` (the default) — the slot *groups* owned the env chain,
so the env that acted for an operation was the env of its group
(`SUMMARY_MODEL` for `summarize`, `EMBEDDING_MODEL` for `embed`); `operation` —
every operation owned its own env (`SUMMARIZE_MODEL`), and the group env did
not act at all (the startup warned about every group name).

**What 3.10.0 has.** One mode: the operation's own env. The groups are gone,
the flag is gone, and a contour that still carries `SLOT_MODEL` with a value
other than `operation` is refused at startup (a loud refusal, exit code 2).

| Old group env (3.9.0) | The operation env names of 3.10.0 |
|---|---|
| `SUMMARY_<FIELD>` | `SUMMARIZE_<FIELD>`, `TITLE_<FIELD>`, `MERGE_<FIELD>`, `SPLIT_<FIELD>`, `CLASSIFY_<FIELD>`, `DESCRIBE_<FIELD>` |
| `EMBEDDING_<FIELD>` | `EMBED_<FIELD>` |
| `JUDGE_<FIELD>` | `JUDGE_<FIELD>` (the `judge` operation — the name did not change) and `STRUCTURE_JUDGE_<FIELD>` (the structure judge) |
| `DECISION_<FIELD>` | `DECISION_<FIELD>` — unchanged (the `decision` operation is the reserve slot) |

`<FIELD>` is one of `PROVIDER`, `BASE_URL`, `API_KEY`, `MODEL`, `MODEL_TYPE`,
`THINK`, `NUM_PREDICT`, `TIMEOUT_SEC`, `CONTEXT_TOKENS`.

**What is gone.** The `legacy` mode, the flag `SLOT_MODEL`, the env names of
the groups (`SUMMARY_*`, `EMBEDDING_*` — except the global settings below) and
the chain "operation env → group env → default".

**What is NOT an old name.** `JUDGE_*` and `DECISION_*` are the env names of
their own operations. The global `SLOT_*` knobs (`SLOT_PAUSE_AFTER`,
`SLOT_PAUSE_SEC`, `SLOT_PROMPT_RESERVE_TOKENS`, `SLOT_MAX_OUTPUT_TOKENS`, ...)
are the safeguards and the base of the per-operation thresholds. The global
settings `EMBEDDING_DIM`, `EMBEDDING_BATCH_SIZE`,
`EMBEDDING_CONCURRENT_REQUESTS`, `SUMMARY_SHORT_TEXT_CHARS` and
`MAX_SUMMARY_CHARS` act as they always did.

**How to translate a contour.** 1) Drop the flag `SLOT_MODEL` from the
compose — a contour that keeps it (with another value) does not start. 2) For
every group env of the contour, write the operation env: `SUMMARY_MODEL` →
`SUMMARIZE_MODEL` (and the same value in `TITLE_MODEL`, `MERGE_MODEL`,
`SPLIT_MODEL`, `CLASSIFY_MODEL`, `DESCRIBE_MODEL` if the group served them
all); `EMBEDDING_MODEL` → `EMBED_MODEL`; `EMBEDDING_BASE_URL` →
`EMBED_BASE_URL`; `EMBEDDING_PROVIDER` → `EMBED_PROVIDER`; `EMBEDDING_API_KEY`
→ `EMBED_API_KEY`. 3) Keep the global settings (`EMBEDDING_DIM`,
`EMBEDDING_BATCH_SIZE`, `SUMMARY_SHORT_TEXT_CHARS`, `MAX_SUMMARY_CHARS`) as
they are. 4) Restart: the startup warns about every name that no operation
claims — the old group names are exactly such names.

## Full variable reference

### Required

| Variable | Meaning |
|---|---|
| `JUDGE_BASE_URL` | API address of the judge operation |
| `JUDGE_MODEL` | dedup judge model |
| `MCP_AUTH_TOKEN` | Bearer token for all endpoints except `/health` |

`JUDGE_*` is required in every contour: a judge without a model would be
silently dead (the dedup would quietly stop working). The rest of the
operations have their own defaults — a contour that stands entirely on the
operation names starts without them.

### Providers & keys (per operation)

| Variable | Default | Meaning |
|---|---|---|
| `<OP>_PROVIDER` | `ollama` | provider of the operation (`ollama` / `openai`) |
| `<OP>_BASE_URL` | unset | API address of the operation |
| `<OP>_API_KEY` | `""` | optional API key of the operation |
| `<OP>_MODEL` | per operation | the model of the operation |
| `PROMPTS_DIR` | unset | directory of editable prompt files (see Prompts) |

### Vectorization & chunking

| Variable | Default | Meaning |
|---|---|---|
| `EMBED_MODEL` | `qwen3-embedding:8b` | embedding model; change → full reindex on startup |
| `EMBED_DIM` (via `EMBEDDING_DIM`) | `4096` | vector dimension (fixed in DB); change → reindex |
| `TEXT_SPLITTER` | `tiktoken` | token splitter (encoding `cl100k_base`) |
| `CHUNK_SIZE` | `1024` | chunk window, tokens; change → re-chunk all notes |
| `CHUNK_OVERLAP` | `180` | overlap between adjacent windows (< `CHUNK_SIZE`) |
| `CHUNK_MIN_TARGET` | `200` | tail chunk shorter — merge with the previous one |
| `EMBEDDING_BATCH_SIZE` | `32` | chunks per embed request |
| `EMBEDDING_CONCURRENT_REQUESTS` | `3` | parallel embed requests (prod — `1`) |

### Summarization

| Variable | Default | Meaning |
|---|---|---|
| `MAX_SUMMARY_CHARS` | `150` | summary length limit: the model summary is capped at a word boundary, the pending-note fallback is the first N characters |
| `SUMMARY_SHORT_TEXT_CHARS` | `400` | a note not longer than N characters is summarized by its own text — the model is not called at all (`0` — the rule is off) |
| `SUMMARIZE_THINK` | `true` | allow reasoning of the summarizer (ollama only) |
| `SUMMARIZE_NUM_PREDICT` | `0` | generation cap of the summary (`0` = as much as fits) |
| `MERGE_NUM_PREDICT` | `0` | generation cap of the merge (`0` = as much as fits) |
| `SUMMARIZE_TIMEOUT_SEC` | `750` | client read timeout of the summarizer |
| `SUMMARIZE_CONTEXT_TOKENS` | `0` | the context window of the model (`0` = unknown) |

### Judge

| Variable | Default | Meaning |
|---|---|---|
| `JUDGE_THINK` | `false` | thinking judge (ollama only; prod — `true`) |
| `JUDGE_NUM_PREDICT` | `256` | verdict generation budget (prod — `4096`) |
| `JUDGE_TIMEOUT_SEC` | `30` | client read timeout (prod — `900`) |
| `JUDGE_CONTEXT_TOKENS` | `0` | the context window of the judge model (`0` = unknown) |
| `JUDGE_NO_OUTPUT_LIMITS` | `false` | the judge answers without the output limits (the release 3.10.0 made the flag act on the `judge` operation itself) |
| `STRUCTURE_JUDGE_*` | — | the fields of the structural gate (its own env; `STRUCTURE_JUDGE_THINK` wins, an explicitly set `JUDGE_THINK` is the fallback — the chain of the OPERATIONS, not of a group) |

### Answer vs reasoning budget (3.5, LSBN-T-33)

The transport cap (`num_predict` at ollama, `max_tokens` at openai) covers the
**sum** of thinking + content. LSB splits it itself:

- `answer_budget` — the tokens the useful answer is guaranteed to get (the
  operation limit; resolved exactly as `*_NUM_PREDICT` before);
- `reasoning_budget` — what the model may think; by default «as much as fits»
  in the context window **without taking from the answer**;
- on the wire: `num_predict = answer_budget + reasoning_budget`, clamped by the
  context window and the defensive cap. With `THINK=false` only the answer
  budget is sent.

| Variable | Default | Meaning |
|---|---|---|
| `SLOT_REASONING_NUM_PREDICT` | `0` | slot-level reasoning budget (`0` = unset → «as much as fits» in the window) |
| `<OP>_REASONING_NUM_PREDICT` | unset | per-operation reasoning budget; `0` = unset |

A reasoning budget of `0` means «not set» — the window remainder after the
answer, not «no thinking». Failure handling: if the answer comes back empty
while thinking was present, the client raises a distinct error and retries
**once** with a doubled send budget — a request-shaping retry, not a slot
failure (the back-off and the slot breaker are not involved).

### Rounds, budgets and the soft watchdog (3.10.0, LSBN-E-2)

Every generative operation (the eight of the table above, `embed` and
`decision` excluded) owns three more knobs: the rounds of the repair cycle,
the generation cap and the base of the soft deadline. An unset env means the
code default; there is no group value. The knobs are validated at startup:
`_BUDGET_MODE` ∉ {`unlimited`, `capped`} or `_MAX_ROUNDS` outside 1..10 is a
fatal configuration error listing every violation.

| Variable | Default | Meaning |
|---|---|---|
| `<OP>_BUDGET_MODE` | `unlimited` | `unlimited` — the call carries no generation cap; `capped` — the cap (the answer budget, `num_predict`/`max_tokens`) is sent on every call |
| `<OP>_MAX_ROUNDS` | `3` | rounds of the repair cycle (integer 1..10; anything else refuses to start) |
| `<OP>_WATCHDOG_SEC` | `0` | the base of the soft deadline, seconds; `0` — by the median of the operation |

- **`capped`** keeps the request-shaping retry of the reasoning budget
  working: an empty answer while thinking was present retries once with a
  doubled send budget. In `unlimited` there is no limit to double — a runaway
  is classified by the watchdog surface instead.
- **Auto-degradation**: a provider that rejects a request without a limit
  (HTTP 400) gets one immediate retry of the same call in `capped`, and the
  operation stays `capped` for the lifetime of the process
  (`provider_rejected_unlimited`); the operation breaker is not touched. A
  restart returns the configured mode.
- **The soft watchdog**: the hard deadline is `<OP>_TIMEOUT_SEC`; the soft
  deadline is `min(hard, max(base × 3, 30))`, where the base is
  `<OP>_WATCHDOG_SEC` when set, otherwise the median of the last 20 successful
  (`stop`) calls of the operation. Fewer than 3 successful calls and no
  explicit base — the wall is inactive. When the soft deadline is not below
  the hard one, the hard one acts. A fired wall is visible in the journal
  record (`soft_wall`; `length_unlimited` for an unlimited answer) and the
  window of every operation is in `/health`.
- **`<OP>_MAX_ROUNDS=1`** disables the repair: one call, no follow-up rounds.

**Rolling back without code changes.** Three dials cover the failure modes:

1. A provider that cannot take an unlimited request → `<OP>_BUDGET_MODE=capped`
   (the state the auto-degradation lands in, but explicit).
2. A wall that fires too eagerly, or an unpredictable median → set
   `<OP>_WATCHDOG_SEC` explicitly; any base with `max(base × 3, 30)` at or
   above `<OP>_TIMEOUT_SEC` makes the wall unable to fire before the hard
   timeout.
3. A suspect repair loop → `<OP>_MAX_ROUNDS=1` (one call, no repair).

**The transitional two rounds.** There is no separate transitional env: merge
and split are driven by their own `<OP>_MAX_ROUNDS` knobs like every other
operation (default `3`). Until the polygon (T-45) produces the three-round
numbers for the parts operations, the contour keeps the 3.9.0 behaviour by
setting the per-operation values through the operational env:

```yaml
MERGE_MAX_ROUNDS: "2"
SPLIT_MAX_ROUNDS: "2"
```

To return to the default three rounds, drop both lines (or set them to `"3"`)
and restart — an env edit, no code change.

Supporting knobs the mechanisms above read (validated at startup):

| Variable | Default | Meaning |
|---|---|---|
| `SLOT_PROMPT_RESERVE_TOKENS` | `512` | prompt reserve of the auto budget (must stay below a declared context) |
| `SLOT_MAX_OUTPUT_TOKENS` | `32768` | defensive cap of the sent budget |
| `SLOT_MAX_ATTEMPTS` | `8` | attempts of a job before "requires attention" |
| `SLOT_ATTENTION_RESET_ON_START` | `true` | the startup fingerprint check that clears attention after a config change |
| `<OP>_TIMEOUT_SEC` / `<OP>_CONTEXT_TOKENS` / `<OP>_NUM_PREDICT` | per operation | the hard deadline, the declared window and the answer budget — the inputs of the mechanisms above |

### The quarantine carriers (3.10.0)

The operations without task rows of their own — `summarize`, `title` and the
`classify` sweep — freeze a failure on a NOTE-carrying row of `worker_jobs`
(`slot = kind = operation`, `note_id`). A frozen note is not taken by any
loop and is not counted in `pending`: the work waits for a human.

What the operator sees in the attention lists (`/health` and
`GET /jobs/attention`): the row carries `attempts` at `SLOT_MAX_ATTEMPTS`,
`attention_at`, a masked `last_error` (≤ 160 characters) and a `payload`
with the cause: `reason` (why the operation stopped without a result),
`kind` / `need` / `got` (the violation's numbers), `rounds` (how many rounds
ran) and `note_text_fp` (a short fingerprint of the text the model failed
on). Model answers are not written to the database.

A released carrier row is CLOSED (`status = 'done'` — nobody processes it),
and the purge removes closed rows after the retention window:

| Release | When |
|---|---|
| startup | the slot-config fingerprint changed — the attention of the operation is cleared |
| edit | the note text changed since the freeze — compared by the stored fingerprint at the beginning of every summarize run; the released note is taken by the same run at once |
| trash | the note went to the trash — the carriers' hygiene closes its rows in the purge |
| operator | a manual release of the row |

### The rounds journal (3.10.0)

The journal of the repair rounds is the channel `app.rounds` — one JSON
record per round, next to the main log but never in it. With `LOG_FILE` set,
the records go to a rotating file next to it (`app.log` → `app.rounds.log`)
with the same rotation (`LOG_MAX_BYTES`, `LOG_BACKUPS` — up to 250 MB per
channel at the defaults). Without `LOG_FILE` the channel goes to stdout
(`docker logs`).

**The channel carries sensitive texts.** The full source text and the full
answer of every round are written there on purpose (the repair needs the
originals); the secrets are masked (every `<OP>_API_KEY` and the
`MCP_AUTH_TOKEN`, 4 characters + `***`), the note content is not. Without
`LOG_FILE` these texts reach `docker logs` — treat the container log
accordingly. The journal lives only in the log files: the database receives
nothing.

### HTTP / MCP / storage

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | HTTP port |
| `MCP_PATH` | `/mcp` | MCP server path |
| `DB_PATH` | `/data/notes.db` | SQLite path |
| `TRASH_RETENTION_DAYS` | `30` | how long a USER-deleted note stays in the trash before the cleanup job purges it (0 — keep it forever; the merge-absorbed notes are never purged) |
| `MAX_NOTE_CHARS` | `35000` | note length limit |
| `MAX_QUERY_CHARS` | `512` | search query length limit |

### Search & dedup

| Variable | Default | Meaning |
|---|---|---|
| `DEFAULT_TOP_K` | `5` | default `top_k` in `memory_search` |
| `DEFAULT_LIST_LIMIT` | `20` | default `limit` in `memory_list` |
| `SCORE_THRESHOLD` | `0.50` | cosine cutoff for search |
| `DEDUP_ENABLED` | `true` | background dedup switch |
| `DEDUP_SIMILARITY` | `0.92` | "duplicate" cosine threshold |
| `DEDUP_CANDIDATE_TOP_N` | `3` | cosine candidates for the dedup judge |
| `DEDUP_CANDIDATE_SIMILARITY` | `0.80` | candidate lower threshold |
| `DEDUP_ACTION_MODE` | `binary` | the dedup judge mode: `binary` (one `is_text_duplicate` question, merge/nothing — the behavior of 3.9) or `multilabel` (LSBN-F-31: four questions of the `judge_actions` group, the action merge/link/nothing derived by the code rules) |
| `DEDUP_ACTION_DAILY_LIMIT` | `20` | the day quota of the AUTO-actions (`merge` + `link`) per calendar UTC day; above it the pair is journaled `dedup_deferred` and NO data changes (the remaining candidates of the note are not judged) |
| `RRF_K` | `60` | RRF merge constant |
| `SNIPPET_CHARS` | `120` | snippet length in search output |
| `MAX_GET_BATCH` | `20` | max ids in one `memory_get` |
| `RANKING_BOOSTS_ENABLED` | `true` | the boosts of the ranking (title / freshness / links) |

### The dedup judge modes (3.10.0, LSBN-F-31)

`DEDUP_ACTION_MODE` switches the dedup judge; the flip is env + restart, the
default stays `binary` until the release gate (the owner's word).

- `binary` — the 3.9 behavior bit-in-bit: one `is_text_duplicate` question on
  the decision slot, the `dedup_judge` journal event, the action is
  `merge` (a duplicate) or `nothing`; the generative fallback per the #39
  contract.
- `multilabel` — the four questions of the `judge_actions` group
  (`same_entity`, `facts_match`, `contradicts`, `complements`, all in the
  `log` threshold mode — no gate, the probabilities are journaled only) in
  ONE decision call; the action is derived by the code rules:
  - `merge` — same entity, matching facts, no contradiction (the only merge
    branch; the existing `summary/merge` job, the 1500-note limit is spent);
  - `link` — the same entity with different facts: `kind='conflict'` when
    the texts contradict (the conflict priority over the duplicate: a
    "duplicate by subject + contradiction" pair is NEVER merged), else
    `kind='related'` ("complements" is a case of `related`); the texts of
    both notes stay untouched;
  - `nothing` — everything else; an inconsistent answer set (`same_entity`
    false while `facts_match`/`contradicts` true) is journaled
    `dedup_uncertain` and changes NO data.

The quota (`DEDUP_ACTION_DAILY_LIMIT`) caps the auto-actions (`merge` +
`link`) per UTC day; the rank of a pair only orders, it never gates — the
cosine floor (`DEDUP_CANDIDATE_SIMILARITY`, 0.80) stays the only pre-judge
threshold, and no numeric threshold on a probability exists. A spent quota
journals `dedup_deferred`, the pair closes as processed, and the remaining
candidates of the note are not judged (an answer that cannot apply is not
paid for). The counter is in-process: a restart resets it (the journal keeps
the history). The candidate walk stops at the first non-`nothing` action.

Observability: every judged pair gets one journal record — `dedup_action`
(the four answers with their probabilities, the action, the kind, the rank,
the mode, the `fallback` sign, the quota remainder) EXCEPT the conflict pair
(LSBN-F-28, OQ-6): its single record is `dedup_conflict` (the pair, the
cosine, the class, the same four answers, the P(contradicts) convenience
field, the rank, the initiator, the answer source). An unapplied action
(a spent quota) is not silent: `dedup_deferred` names the `action` and the
`link_kind` that did not apply. `/health.operations.decision`
carries `actions` (`merge`/`conflict`/`related`/`nothing`/`uncertain`/
`deferred`), `daily_limit` and `used_today` next to the D-33 fields.

Rollback: set `DEDUP_ACTION_MODE=binary` and restart. The written
`conflict`/`related` links stay — they are data, not a cache; the links
survive the background recompute (the sticky kinds, the F-28 contract).

### Listings (3.1)

The MCP listings cap a page at the MCP ceiling; the REST listings of notes and
skills use the REST ceiling. The default page size must not exceed the MCP
ceiling, and the MCP ceiling must not exceed the REST one (validated at
startup).

| Variable | Default | Meaning |
|---|---|---|
| `LIST_MAX_LIMIT_MCP` | `20` | page ceiling on the MCP surface |
| `LIST_MAX_LIMIT_REST` | `50` | page ceiling on the REST surface |

### Related notes (3.1)

Note links are computed without LLM calls: level 0 is a lazy graph over note
vectors, level 1 uses a stronger cosine cut plus a shared-entities rule.

| Variable | Default | Meaning |
|---|---|---|
| `LINK_TOP` | `3` | related-notes ceiling per note |
| `LINK_LAZY_THRESHOLD` | `0.50` | lazy-graph cosine cutoff |
| `LINK_POOL` | `20` | KNN candidate pool for related notes |
| `LINK_COSINE_THRESHOLD` | `0.70` | level-1 cosine link cutoff |
| `LINK_ENTITIES_MIN_COMMON` | `2` | shared significant words for an entities link |
| `LINK_ENTITIES_MIN_WORD_CHARS` | `5` | minimal significant word length |

### Background jobs (3.1)

The `links` job recomputes related notes; the `nodes` job sweeps the
accumulated `default` namespace; the `warnings` job checks the placed notes;
the `terms` job normalizes the terminology. A disabled job does not start, but
its queue stays visible in `/health`.

| Variable | Default | Meaning |
|---|---|---|
| `JOB_LINKS_ENABLED` | `true` | recompute related notes (queue stays visible when off) |
| `JOB_LINKS_INTERVAL_SEC` | `300` | start pause between runs (≥ 30) |
| `JOB_LINKS_BATCH` | `100` | notes per run (≥ 1) |
| `JOB_NODES_ENABLED` | `true` | sweep the `default` namespace |
| `JOB_NODES_INTERVAL_SEC` | `3600` | start pause between runs (≥ 30) |
| `JOB_NODES_BATCH` | `20` | default notes processed per run (≥ 1) |
| `JOB_NODES_CLASSIFIER_BUDGET` | `10` | classifier calls per run (≥ 1, ≤ `JOB_NODES_BATCH`) |
| `JOB_WARNINGS_ENABLED` | `true` | misplaced-note warnings job |
| `JOB_WARNINGS_INTERVAL_SEC` | `3600` | start pause between runs (≥ 30) |
| `JOB_WARNINGS_BATCH` | `20` | placed notes checked per run (≥ 1) |
| `JOB_WARNINGS_CLASSIFIER_BUDGET` | `10` | classifier calls per run (≥ 1, ≤ `JOB_WARNINGS_BATCH`) |
| `WARNINGS_MIN_CONFIDENCE` | `0.80` | confidence threshold for "note is misplaced" (0..1) |
| `WARNINGS_LEVEL_STRICT` | `false` | treat a parent/child node mismatch as a warning too |
| `JOB_TERMS_ENABLED` | `true` | terminology normalization job |
| `JOB_TERMS_INTERVAL_SEC` | `1800` | start pause between runs (≥ 30) |
| `JOB_TERMS_BATCH` | `50` | term groups processed per run (≥ 1) |
| `JOB_TERMS_CLUSTER_SIMILARITY` | `0.75` | context clustering threshold (0..1) |
| `JOB_TERMS_CONTEXTS_EXCESS` | `5` | contexts-per-term excess warning threshold (≥ 2) |

### Background / observability / backup

| Variable | Default | Meaning |
|---|---|---|
| `PENDING_RETRY_SEC` | `30` | initial worker poll interval (×2 → 15 min) |
| `SHUTDOWN_TIMEOUT_SEC` | `30` | the SIGTERM bound, seconds (1..30) |
| `LOG_LEVEL` | `INFO` | log level |
| `LOG_FILE` | *(empty)* | a rotating JSON log next to stdout; empty — stdout only. The rounds journal writes `app.rounds.log` next to it (see The rounds journal) |
| `LOG_MAX_BYTES` | `50000000` | rotation size of each log file, bytes (50 MB) |
| `LOG_BACKUPS` | `5` | rotated backups kept (up to 250 MB per channel at the defaults) |
| `AUTHOR_DEFAULT` | `unknown` | author if the harness sent none |
| `BACKUP_DIR` | `/data/backups` | backup snapshot directory |
| `BACKUP_INTERVAL_SEC` | `86400` | start pause between snapshot runs |
| `BACKUP_KEEP` | `7` | snapshots kept (rotation) |
| `BACKUP_VERIFY_EVERY` | `1` | verify the restore of every Nth snapshot |
| `BACKUP_SHIP_CMD` | *(empty)* | operator command that ships a verified snapshot off the box |
| `BACKUP_SHIP_TIMEOUT_SEC` | `300` | timeout of the ship command, seconds |
| `UPDATE_CHECK_ENABLED` | `false` | the background version check |

`/health` (no token) also reports `version` and `queues`: for each background
queue — `pending` (jobs the loop can take right now), `waiting` (deferred by a
broken slot or a missing dependency), `attention` (a subset of `waiting` that
needs a human) and `oldest_pending_sec` — the age of the oldest job **still
waiting for execution**.

### Namespaces (Phase 10)

| Variable | Default | Meaning |
|---|---|---|
| `NAMESPACE_AUTO_MOVE_MIN_CONFIDENCE` | `0.80` | auto-move confidence threshold |
| `NAMESPACE_PROMOTION_THRESHOLD` | `15` | default-notes counter for a new leaf |
| `NAMESPACE_PROMOTION_MIN_CONFIDENCE` | `0.60` | min confidence for the trigger |
| `NAMESPACE_SYNONYM_SIMILARITY` | `0.85` | anti-synonymy cosine (merge instead of create) |
| `NAMESPACE_AUTO_MAX_PER_DAY` | `3` | auto-created nodes per day (storm guard) |
| `NAMESPACE_MAX_LEAVES_PER_DOMAIN` | `12` | leaf cap per root |
| `NAMESPACE_GROOM_MIN_NOTES` | `2` | grooming: node below this → merge candidate |

### Knowledge areas (3.0)

Since v3.0 the store has three knowledge areas next to notes — `skills`,
`terms` and `user_facts`. They live in the same SQLite database but in their
own tables, full-text and vector indexes, isolated from notes in both
directions. All limits are validated at startup.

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
| `SKILL_ANNOUNCE_MAX_CHARS` | `2000` | budget of the skills announce block |
| `SKILL_ANNOUNCE_DESCRIPTION_CHARS` | `120` | description cut inside the announce |
| `SKILL_SYNONYM_SIMILARITY` | `0.90` | cosine above which a new skill is "too similar" |

**Terms** — terminology keyed by (term + context):

| Variable | Default | Meaning |
|---|---|---|
| `TERM_MAX_CHARS` | `100` | term limit |
| `TERM_CONTEXT_MAX_CHARS` | `40` | the context (mandatory) |
| `TERM_DEFINITION_MAX_CHARS` | `350` | definition limit |
| `TERM_CONTEXT_SIMILARITY` | `0.75` | similarity above which a new context is "too close" to a used one |
| `TERM_CONTEXTS_HINT_LIMIT` | `30` | how many used contexts are returned as write hints |

**User facts** — atomic facts about the user:

| Variable | Default | Meaning |
|---|---|---|
| `USER_NAME_MAX_WORDS` | `5` | fact name, words |
| `USER_BODY_MAX_CHARS` | `1200` | fact body |
| `USER_SIMILAR_STRONG` | `0.85` | similarity above which a new fact is refused as a duplicate |
| `USER_SIMILAR_WEAK` | `0.55` | above which a new fact is saved with a "possibly related" hint |
| `USER_SEARCH_EXCERPT_CHARS` | `300` | excerpt length in user-area search results |

## Prompts

Three system prompts are **editable** (Phase 11, decision №7). When
`PROMPTS_DIR` is set, the service creates them on first start if they are
missing (seeded with the built-in default); existing files are **never**
overwritten unless they are an unmodified seed of an older version
(auto-migrated to the current canon, lsbdef-0006); an **empty** file falls
back to the built-in default; a non-empty file wins:

- `summary_system` — note summarization;
- `summary_merge_system` — dedup merge (system);
- `judge_system` — dedup verdict.

The `judge_system` file **must** contain the markers `DUPLICATE` and
`NOT DUPLICATE` (the dedup verdicts are parsed by them). If they are missing,
the service refuses to start with a clear message that also tells you how to
recover (delete the file to re-seed, or add both markers).

In compose, mount the directory and point `PROMPTS_DIR` at it:

```yaml
volumes:
  - ./prompts:/app/prompts
environment:
  PROMPTS_DIR: "/app/prompts"
```

## Code constants (not env)

The numbers of the rounds/watchdog wave are pinned in code — an operator
cannot move them by env (a change is a release):

| Constant | Value | Meaning (home) |
|---|---|---|
| `DEFAULT_CONTEXT_TOKENS` | `32768` | the effective window of an operation that declared none (`app/services/slot_budget.py`) |
| `WATCHDOG_FACTOR` / `WATCHDOG_MIN_SEC` | `3` / `30` | the soft-deadline formula `min(hard, max(base × 3, 30))` (`app/services/llm_client.py`) |
| `WATCHDOG_WINDOW` / `WATCHDOG_MIN_SAMPLES` | `20` / `3` | the median window and its activity guard (`app/services/llm_client.py`) |
| `LANG_MIN_LETTERS` / `LANG_MIN_SHARE` | `20` / `0.5` | the language validator of texts (`app/services/validators.py`) |
| `MERGE_COVERAGE_MIN` | `1.0` | the merge coverage floor (`app/services/parts_contract.py`) |
| `SPLIT_FACTS_FLOOR` / `SPLIT_PARTS_SLACK` | `0.3` / `2` | the split acceptance numbers (`app/services/parts_contract.py`) |
| `SPLIT_PART_MIN_CHARS` | `100` | the part length floor (`app/services/prompts.py`) |
| `TITLE_MAX_WORDS` | `5` | the note title word cap (`app/config.py`) |

The rounds of the merge/split loops are not a constant any more: the loop is
driven by `<OP>_MAX_ROUNDS` (the env above; the transitional values in
Rounds, budgets and the soft watchdog). The historical constant
`MERGE_MAX_ROUNDS` survives only in the diagnostics of `MergeIncompleteError`
(`app/services/summary.py`).

## Notes

- **`OLLAMA_KEEP_ALIVE`** — since v2.1 the client does **not** send
  `keep_alive`; model residency is managed by the server. On the Ollama side
  set `OLLAMA_KEEP_ALIVE` (e.g. `OLLAMA_KEEP_ALIVE=30m`) if you want models to
  stay loaded.
- **Reindex**: changing `EMBED_PROVIDER` / `EMBED_MODEL` / `EMBEDDING_DIM`
  triggers an automatic full reindex at startup (all notes → `pending`, the
  worker re-encodes). Search/dedup thresholds are calibrated for
  `qwen3-embedding:8b` — recalibrate after a model change.
- **Validation**: all limits are validated at startup; an out-of-range or
  malformed value is a fatal configuration error listing every violation at
  once. Changing `MAX_NOTE_CHARS` over an existing DB is forbidden (the limit
  is baked into the CHECK schema).
