from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials
from supabase import Client, ClientOptions, create_client

from app.core.config import settings
from app.core.security import bearer_scheme


def get_supabase_client(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> Client:
    """Create a per-request Supabase client scoped to the caller's JWT so RLS applies."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
        )

    options = ClientOptions(
        headers={"Authorization": f"Bearer {credentials.credentials}"},
        auto_refresh_token=False,
        persist_session=False,
    )
    return create_client(settings.supabase_url, settings.supabase_anon_key, options=options)
