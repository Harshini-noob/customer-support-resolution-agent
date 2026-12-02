from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.db.session import check_database_connection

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
