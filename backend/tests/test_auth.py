from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)


def _make_token(sub: str, exp_delta: timedelta, email: str = "test@example.com") -> str:
    payload = {
        "sub": sub,
        "email": email,
        "aud": "authenticated",
        "exp": datetime.now(timezone.utc) + exp_delta,
    }
    return jwt.encode(payload, settings.supabase_jwt_secret, algorithm="HS256")


def test_me_requires_token():
    response = client.get("/api/v1/me")
    assert response.status_code == 401


def test_me_rejects_invalid_token():
    response = client.get(
        "/api/v1/me",
        headers={"Authorization": "Bearer invalid"},
    )
    assert response.status_code == 401


def test_me_rejects_expired_token():
    token = _make_token(str(uuid4()), timedelta(minutes=-5))
    response = client.get(
        "/api/v1/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_me_accepts_valid_token():
    user_id = uuid4()
    token = _make_token(str(user_id), timedelta(minutes=5))
    response = client.get(
        "/api/v1/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["id"] == str(user_id)
    assert response.json()["email"] == "test@example.com"


def test_me_rejects_unsupported_alg():
    token = jwt.encode(
        {
            "sub": str(uuid4()),
            "aud": "authenticated",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        },
        None,
        algorithm="none",
    )
    response = client.get(
        "/api/v1/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401
