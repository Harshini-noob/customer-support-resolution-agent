import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Response

from app.api.routes.auth import router as auth_router
from app.api.routes.customer import router as customer_router
from app.api.routes.health import router as health_router
from app.api.routes.reviewer import router as reviewer_router
from app.core.config import settings
from app.core.security import SecurityHeadersMiddleware, metrics_request_authorized
from app.core.deployment import (
    detect_configured_worker_count,
    get_checkpoint_backend_type,
    get_deployment_topology,
    validate_runtime_deployment,
)
from app.workflows.checkpointer import (
    close_app_checkpointer,
    init_app_checkpointer,
)
from app.observability import (
    configure_logging,
    configure_tracing,
    correlation_scope,
    generate_metrics_exposition,
    generate_trace_id,
    get_metrics,
    validate_trace_id,
)

configure_logging(settings.LOG_LEVEL)
configure_tracing()
_logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Enforce deployment guardrails and manage the shared PostgreSQL checkpointer pool."""
    validate_runtime_deployment(settings)
    worker_count, _source = detect_configured_worker_count()
    await init_app_checkpointer(settings)
    _logger.info(
        "ResolveAI runtime initialized (env=%s, topology=%s, checkpoint_backend=%s, workers=%s).",
        settings.APP_ENV,
        get_deployment_topology(settings),
        get_checkpoint_backend_type(settings),
        worker_count,
    )
    try:
        yield
    finally:
        await close_app_checkpointer()


app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered customer support resolution system.",
    debug=settings.DEBUG,
    lifespan=lifespan,
    max_body_size=settings.MAX_REQUEST_BODY_BYTES,
)
if settings.SECURITY_HEADERS_ENABLED:
    app.add_middleware(SecurityHeadersMiddleware)


@app.middleware("http")
async def correlation_context_middleware(request: Request, call_next) -> Response:
    """Bind a validated or newly generated trace_id for the request lifecycle."""
    incoming = request.headers.get("X-Correlation-ID") or request.headers.get("X-Trace-ID")
    trace_id = validate_trace_id(incoming) or generate_trace_id()
    start = perf_counter()
    with correlation_scope(trace_id=trace_id):
        response = await call_next(request)
    response.headers["X-Correlation-ID"] = trace_id
    get_metrics().record_http_request(
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_seconds=perf_counter() - start,
    )
    return response


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request) -> Response:
    """Expose Prometheus runtime metrics when enabled (optionally bearer-protected)."""
    if not get_metrics().enabled:
        raise HTTPException(status_code=404, detail="Metrics are disabled.")
    if not metrics_request_authorized(request.headers.get("authorization")):
        raise HTTPException(
            status_code=401,
            detail="Metrics authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload, content_type = generate_metrics_exposition()
    return Response(content=payload, media_type=content_type)


app.include_router(health_router)
app.include_router(auth_router)
app.include_router(customer_router)
app.include_router(reviewer_router)


@app.get("/", tags=["root"])
def read_root() -> dict[str, str]:
    """Return a basic welcome response."""
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "environment": settings.APP_ENV,
    }
