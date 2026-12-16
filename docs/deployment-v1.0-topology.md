# ResolveAI v1.0 Deployment Topology & Guardrails

## Supported v1.0 Topology

ResolveAI v1.0 is supported **only** as a controlled, **single-instance, single-worker** deployment:

- **API server:** Single Uvicorn process with `workers=1`:
  ```powershell
  .\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
  ```
- **Database:** PostgreSQL 16 with `pgvector` (authoritative store for domain records, `ApprovalRequest`, `EscalationCase`, `WorkflowReference`, and immutable `AuditEvent` history).
- **Workflow checkpointing:** Local SQLite file via LangGraph `AsyncSqliteSaver` (`WORKFLOW_CHECKPOINT_DB_PATH`, default `data/workflows/checkpoints.db`). Opened and closed per request by `open_sqlite_checkpointer()`.
- **External integrations:** Mock payment and shipping gateways only. Real payment and shipping integrations are explicitly deferred to **v1.1**; no real funds movement or carrier shipment occurs in v1.0.

## Unsupported Deployment Modes

- Multi-worker Uvicorn (`--workers > 1`, `UVICORN_WORKERS > 1`, `WEB_CONCURRENCY > 1`).
- Multi-worker Gunicorn (`-w > 1`, `--workers > 1`, `GUNICORN_WORKERS > 1`).
- Multiple independent containers, replicas, pods, or hosts sharing or splitting local SQLite checkpoint files.

## Runtime Guardrails Enforced at Startup

`app/main.py` executes `validate_runtime_deployment(settings)` inside FastAPI `lifespan` before serving traffic (`app/core/deployment.py`):

1. **Single-worker check (all environments):** Fails startup with `DeploymentGuardrailError` if `WEB_CONCURRENCY`, `UVICORN_WORKERS`, or `GUNICORN_WORKERS` is `> 1` (or invalid/`<= 0`), or if `uvicorn`/`gunicorn` CLI flags specify `--workers > 1` (or `-w > 1` for Gunicorn). Worker count is never silently rewritten.
2. **Production config checks (`APP_ENV=production` or `prod`):**
   - `DEBUG` must be `false` (note `Settings.DEBUG` defaults to `True` for local development).
   - `AUTH_JWT_SECRET` must be set, valid per `app/auth/tokens.py`, at least 32 UTF-8 bytes, and not a placeholder or weak default.
   - `DATABASE_URL` or `POSTGRES_PASSWORD` must be set and must not contain the `.env.example` placeholder password.
   - `WORKFLOW_CHECKPOINT_DB_PATH` must be a non-empty persistent file path (not `:memory:`).
3. **Secret safety:** Startup errors never print secret values or full database URLs.

## Readiness and Health Check Monitoring

- The deployment platform **must** monitor `/health` as the readiness/health check before routing traffic to the application.
- **Do not rely exclusively on the Uvicorn multiprocess supervisor exit code.** A worker process can fail startup due to `DeploymentGuardrailError` (for example, under `WEB_CONCURRENCY > 1`) while the parent supervisor exits with code `0`.
- The application **must not** receive traffic until its single worker has successfully started and `/health` reports healthy.

## Honest Detection Scope & Scaling Limitations

- **What startup cannot detect:** Multiple independent OS processes, containers, Kubernetes pods, or hosts running behind a load balancer cannot be reliably detected from inside a single Python process. Operators must enforce `replicas=1` / single-instance deployment externally (one instance and one Uvicorn worker only).
- **SQLite checkpoint contention:** `AsyncSqliteSaver` is not safe for concurrent multi-process writes on a shared file or split-brain state across instances.
- **Linear workflow listing:** `SupportWorkflowService.list_workflows_for_customer()` scans checkpoints via `checkpointer.alist(None)`, which scales linearly with checkpoint count.

## Prerequisite for Multi-Worker / Horizontal Scaling

Before enabling `workers > 1` or multi-instance deployment, migrate LangGraph workflow checkpoint persistence from `AsyncSqliteSaver` to a PostgreSQL-backed checkpointer and replace linear checkpoint listing with an indexed PostgreSQL query.

## v1.0 Integration Scope

- Payment and shipping providers in v1.0 are **mocks only**.
- Real payment and shipping integrations are explicitly **deferred to v1.1**.
- No real funds movement or carrier shipment occurs in v1.0.
