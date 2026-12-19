from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_read_root() -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "environment" in data
    assert "ResolveAI" in data["message"]


def test_health_check_healthy() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["application"] == "ok"
    assert data["database"] == "ok"
    assert "app_name" in data
    assert "environment" in data
    assert "LLM_API_KEY" not in data
    assert "DATABASE_URL" not in data


def test_health_check_database_unavailable(monkeypatch) -> None:
    monkeypatch.setattr("app.api.routes.health.check_database_connection", lambda: False)
    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert data["status"] == "degraded"
    assert data["application"] == "ok"
    assert data["database"] == "unavailable"
    assert "LLM_API_KEY" not in data
    assert "DATABASE_URL" not in data


def test_liveness_has_no_dependencies() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    resp = TestClient(app).get("/health/live")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_readiness_checks_database_and_checkpointer_pool() -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:  # runs lifespan -> opens the checkpointer pool
        resp = client.get("/health/ready")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ready", "database": "ok", "checkpointer": "ok"}

    # Outside the lifespan the pool is closed: readiness must fail closed, not raise.
    resp = TestClient(app).get("/health/ready")
    assert resp.status_code == 503
    assert resp.json()["checkpointer"] == "not_configured"
