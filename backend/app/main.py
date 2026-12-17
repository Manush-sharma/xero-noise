from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.api.projects import router as projects_router
from app.core.config import settings

app = FastAPI(title=settings.app_name)
app.include_router(auth_router)
app.include_router(projects_router)


@app.get("/api/v1/health")
def health_check():
    return {
        "status": "ok",
        "environment": settings.app_env,
    }
