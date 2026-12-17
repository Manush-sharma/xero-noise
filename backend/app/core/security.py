from functools import lru_cache
from uuid import UUID

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient, PyJWTError
from pydantic import BaseModel

from app.core.config import settings


class CurrentUser(BaseModel):
    """Authenticated user extracted from a verified Supabase JWT."""

    id: UUID
    email: str | None = None


# auto_error=False lets us return 401 Unauthorized (instead of FastAPI's default 403)
# when the Authorization header is missing.
bearer_scheme = HTTPBearer(auto_error=False)

_ASYMMETRIC_ALGS = {"ES256", "RS256"}


@lru_cache(maxsize=1)
def _get_jwk_client() -> PyJWKClient:
    """Return a cached JWKS client for verifying Supabase asymmetric JWTs."""
    jwks_url = f"{settings.supabase_url.rstrip('/')}/auth/v1/.well-known/jwks.json"
    return PyJWKClient(jwks_url, cache_keys=True)


def _decode_supabase_jwt(token: str) -> dict:
    """Decode and verify a Supabase JWT using either JWKS (ES256/RS256) or HS256."""
    header = jwt.get_unverified_header(token)
    alg = header.get("alg")

    if alg in _ASYMMETRIC_ALGS:
        signing_key = _get_jwk_client().get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=[alg],
            audience="authenticated",
        )

    if alg == "HS256":
        return jwt.decode(
            token,
            settings.supabase_jwt_secret,
            algorithms=["HS256"],
            audience="authenticated",
        )

    raise jwt.InvalidTokenError(f"Unsupported JWT algorithm: {alg}")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> CurrentUser:
    """Validate the Bearer JWT and return the authenticated user."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
        )

    try:
        payload = _decode_supabase_jwt(credentials.credentials)
        sub = payload.get("sub")
        if not sub:
            raise ValueError("Missing subject claim")
        user_id = UUID(sub)
    except (PyJWTError, TypeError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    return CurrentUser(id=user_id, email=payload.get("email"))
