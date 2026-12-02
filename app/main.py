from fastapi import FastAPI

from app.api.routes.health import router as health_router
from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered customer support resolution system.",
    debug=settings.DEBUG,
)

app.include_router(health_router)


@app.get("/", tags=["root"])
def read_root() -> dict[str, str]:
    """Return a basic welcome response."""
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "environment": settings.APP_ENV,
    }
