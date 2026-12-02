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
