# syntax=docker/dockerfile:1
#
# Fraud Detection API image (docs/techstack.md §6).
#
# - Dependencies come from uv.lock only (`uv sync --locked`); pip is never used.
# - The uv version is pinned and MUST equal UV_VERSION in .github/workflows/ci-cd.yml (§8).
# - The virtual environment lives at /app/.venv; the container runs as a non-root user.
# - No secrets are baked in: every credential arrives through FRAUD_* environment variables.
# - One uvicorn worker per container: the Prometheus registry is per process (Task 19), so scale
#   by running more containers/pods, not more workers.

# ---------------------------------------------------------------- uv binary (pinned)
FROM ghcr.io/astral-sh/uv:0.13.17 AS uv

# ---------------------------------------------------------------- build stage
FROM python:3.12-slim AS build
COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# 1. Third-party dependencies only, from the lockfile: this layer is cached until uv.lock changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# 2. The project itself, installed as a regular (non-editable) package into the same venv.
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---------------------------------------------------------------- runtime stage
FROM python:3.12-slim AS runtime

# LightGBM needs the OpenMP runtime, which the slim image does not ship (review.md, Low).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Fixed, non-root uid/gid so a shared model volume has predictable ownership.
RUN groupadd --gid 10001 fraud \
    && useradd --uid 10001 --gid fraud --home-dir /app --no-create-home \
       --shell /usr/sbin/nologin fraud

WORKDIR /app
COPY --from=build --chown=root:root /app/.venv /app/.venv
# Migrations and the starting rules ship with the image (`alembic upgrade head`,
# `fraud rules load config/rules.default.yaml`). Source code lives only in the venv.
COPY --chown=root:root alembic.ini ./
COPY --chown=root:root migrations ./migrations
COPY --chown=root:root config ./config

# Model artefacts: a volume shared by the API (read-only) and the admin CLI (read-write).
RUN mkdir -p /models && chown fraud:fraud /models

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FRAUD_MODEL_DIR=/models

USER 10001:10001
EXPOSE 8000

# Liveness only (the process answers). Readiness (/health/ready) also needs the database and an
# active model, so it is for the load balancer, not for restarting the container.
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=2)"]

# uvicorn's own access log is off: the app writes one structured access line per request
# (request id, route template, status, latency; IDs only) through fraud.access.
CMD ["uvicorn", "fraud.api.app:asgi", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
