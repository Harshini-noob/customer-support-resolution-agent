# syntax=docker/dockerfile:1.7
# ResolveAI backend: FastAPI + LangGraph on Python 3.13 (multi-stage, non-root).

FROM python:3.13-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.lock /tmp/requirements.lock
# Pinned runtime lock (no pytest/ruff); binary wheels only, no compilers needed.
RUN pip install --only-binary=:all: -r /tmp/requirements.lock

FROM python:3.13-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    APP_ENV=production \
    DEBUG=false \
    LOG_FORMAT=json \
    WORKFLOW_CHECKPOINT_BACKEND=postgres \
    WORKFLOW_CHECKPOINT_AUTO_SETUP=false \
    UVICORN_WORKERS=1 \
    PORT=8000
RUN groupadd --system --gid 10001 resolveai \
 && useradd --system --uid 10001 --gid resolveai --home-dir /app --shell /usr/sbin/nologin resolveai
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=resolveai:resolveai alembic.ini ./
COPY --chown=resolveai:resolveai alembic ./alembic
COPY --chown=resolveai:resolveai app ./app
COPY --chown=resolveai:resolveai scripts ./scripts
COPY --chown=resolveai:resolveai data/policies ./data/policies
USER resolveai
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import os,sys,urllib.request; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health/live', timeout=4).status == 200 else 1)"]
# Migrations are NOT run here; run `python -m scripts.migrate` once per release
# (docker compose run --rm migrate). exec form => uvicorn is PID 1 and receives SIGTERM.
# --proxy-headers trusts X-Forwarded-For/Proto from the reverse proxy for client IPs.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT}\" --workers \"${UVICORN_WORKERS}\" --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-*}\" --timeout-graceful-shutdown 30 --no-server-header"]
