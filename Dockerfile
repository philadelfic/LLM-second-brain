# LLM Second Brain — self-hosted MCP server for LLM long-term memory (NFR-1).
# One container, non-root, persistent data — /data (bind mount from compose).

FROM python:3.12-slim

# OCI labels (techdebt-0036, FR-4.1): the acceptance image carries the git
# revision (and the app version) it was built from, so "what exactly was
# checked" is provable — `docker inspect --format '{{index .Config.Labels
# "org.opencontainers.image.revision"}}' llm-second-brain:test`. Pass the
# commit at build time: `--build-arg GIT_COMMIT=$(git rev-parse HEAD)`
# (see scripts/build_image.sh). Defaults are honest about being unknown.
ARG GIT_COMMIT=unknown
ARG APP_VERSION=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT \
      org.opencontainers.image.version=$APP_VERSION \
      org.opencontainers.image.title="llm-second-brain"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Unprivileged user: uid/gid 1000 — the typical first host user; simplifies
# permissions on the ./data bind mount.
RUN groupadd -g 1000 app \
    && useradd -u 1000 -g app -m -s /usr/sbin/nologin app

WORKDIR /srv

# Application and dependencies (fastapi, uvicorn, mcp, httpx; tiktoken for
# the chunk token splitter).
COPY pyproject.toml ./
COPY app ./app
# Тест-зависимости (`[dev]`: pytest/pytest-asyncio) — только для ПРИЁМОЧНОГО
# образа: сценарий 6 приёмки гоняет юнит-регрессию изнутри раннера
# (`python -m pytest -q` в дереве /w), а продуктовому образу pytest не нужен.
# Пусто (по умолчанию) — прежняя установка; `--build-arg INSTALL_DEV=dev`
# (см. scripts/build_image.sh) добавляет extra из pyproject.
ARG INSTALL_DEV=""
# Optional mirror for offline-safe builds: a non-empty PIP_INDEX_URL build-arg
# lands in /etc/pip.conf for the build only (unset = the upstream index).
ARG PIP_INDEX_URL=""
RUN if [ -n "$PIP_INDEX_URL" ]; then \
        printf '[global]\nindex-url = %s\n' "$PIP_INDEX_URL" > /etc/pip.conf; \
    fi \
    && pip install --no-cache-dir ".${INSTALL_DEV:+[${INSTALL_DEV}]}"

# Prebuild the tiktoken BPE dictionary (cl100k_base) into the image layer:
# without a cache the first get_encoding call at runtime downloads the
# dictionary from the network — a cold container in an isolated network
# would fail on the first split. TIKTOKEN_CACHE_DIR is set globally so the
# runtime user (app) reads the same (read-only) cache.
ENV TIKTOKEN_CACHE_DIR=/srv/tiktoken-cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chown -R app:app /srv/tiktoken-cache

# Data directory for mounting (owned by the unprivileged app user).
RUN mkdir -p /data && chown app:app /data

USER app

# PORT from env, default 8080.
EXPOSE 8080

# uvicorn on 0.0.0.0:PORT; empty MCP_AUTH_TOKEN is fatal at startup.
CMD ["python", "-m", "app"]