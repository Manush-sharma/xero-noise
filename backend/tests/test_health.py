from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {
        "status": "ok",
        "environment": settings.app_env,
    }


def test_health_check_rejects_post():
    response = client.post("/api/v1/health")
    assert response.status_code == 405
