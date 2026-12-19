from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from fastapi.concurrency import run_in_threadpool

from app.core.config import settings
from app.db.session import check_database_connection
from app.workflows.checkpointer import check_app_checkpointer_connection

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check() -> JSONResponse:
    """Return application health and PostgreSQL connectivity status."""
    db_healthy = check_database_connection()
    payload = {
        "status": "ok" if db_healthy else "degraded",
        "application": "ok",
        "database": "ok" if db_healthy else "unavailable",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
    }
    status_code = (
        status.HTTP_200_OK if db_healthy else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=status_code, content=payload)


@router.get("/health/live")
def liveness_check() -> dict[str, str]:
    """Liveness probe: the process is serving requests (no dependency checks)."""
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness_check() -> JSONResponse:
    """Readiness probe: PostgreSQL and the workflow checkpointer pool are reachable."""
    db_healthy = await run_in_threadpool(check_database_connection)
    checkpointer = await check_app_checkpointer_connection()
    expects_pool = settings.WORKFLOW_CHECKPOINT_BACKEND == "postgres"
    checkpointer_ok = checkpointer == "ok" or (
        not expects_pool and checkpointer == "not_configured"
    )
    ready = db_healthy and checkpointer_ok
    payload = {
        "status": "ready" if ready else "not_ready",
        "database": "ok" if db_healthy else "unavailable",
        "checkpointer": checkpointer,
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )
