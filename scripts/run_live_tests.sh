#!/usr/bin/env bash
# Live tier runner: the integration tests of tests/test_integration_live.py
# against real model hosts (audit 29.10.2026, release 3.4.1).
#
# Why this exists: the live tier used to default to http://localhost:11434
# (REQUIREMENTS §4 — the deploy host), so on a workstation all 13 tests skipped
# on every run and the tier was dead weight: it caught nothing and was never
# run on purpose. This script is the runner; the hosts come from the
# environment or from an OPTIONAL local env file next to this script
# (run_live_tests.env, gitignored) — host addresses never enter the repository.
# Defaults below are the honest localhost ones; see docker-compose.test.yml of
# the test contour for the wiring it mirrors.
#
# Usage:
#   scripts/run_live_tests.sh                     # the whole live tier
#   scripts/run_live_tests.sh -k summary          # pass pytest args through
#   LIVE_EMBEDDING_URL=... scripts/run_live_tests.sh   # override a host
#
# Release 3.10.0 (LSBN-S-21): the mode of the slot layer is ONE — the env of
# the `embed` operation acts (`EMBED_MODEL`, `EMBED_BASE_URL`). The runner
# exports the values of that operation.
#
# Requirements: the dev venv (.venv) with the project installed; reachability
# of the model hosts (unreachable hosts keep their honest SKIP, not a failure).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Optional local overrides (gitignored): model hosts, model names, dimension.
ENV_FILE="$(dirname "$0")/run_live_tests.env"
[ -f "$ENV_FILE" ] && . "$ENV_FILE"

# Embedding host + model served there (keep EMBEDDING_DIM and the tier's
# LIVE_EMBEDDING_DIM assertion in sync — the dimension is model-specific).
export LIVE_EMBED_URL="${LIVE_EMBED_URL:-http://localhost:11434}"
export EMBEDDING_DIM="${EMBEDDING_DIM:-2560}"
export LIVE_EMBED_DIM="${LIVE_EMBED_DIM:-2560}"
# Generation host + model for the summarize/judge live fixtures.
export LIVE_SUMMARIZE_URL="${LIVE_SUMMARIZE_URL:-http://localhost:11434}"
export LIVE_SUMMARIZE_MODEL="${LIVE_SUMMARIZE_MODEL:-flint:latest}"

# The MODEL of the embed operation: the env of THAT operation acts (release
# 3.10.0 — the slot groups are gone, their env names are not read any more).
export EMBED_MODEL="${EMBED_MODEL:-qwen3-embedding:4b}"

echo "live tier: embed=${LIVE_EMBED_URL} summarize=${LIVE_SUMMARIZE_URL} model=${LIVE_SUMMARIZE_MODEL}"

cd "$ROOT"
exec .venv/bin/python -m pytest tests/test_integration_live.py "$@"
