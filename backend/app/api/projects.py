from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from supabase import Client

from app.core.database import get_supabase_client
from app.core.security import CurrentUser, get_current_user
from app.schemas.projects import ProjectCreate, ProjectResponse, ProjectUpdate
from app.services import projects as project_service

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ProjectResponse)
def create_project_endpoint(
    payload: ProjectCreate,
    current_user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_supabase_client),
) -> dict:
    """Create a new project in the authenticated user's workspace."""
    return project_service.create_project(db, current_user.id, payload)


@router.get("", response_model=list[ProjectResponse])
def list_projects_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_supabase_client),
) -> list[dict]:
    """List projects belonging to the authenticated user."""
    _ = current_user
    return project_service.list_projects(db, limit=limit, offset=offset)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project_endpoint(
    project_id: UUID,
    current_user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_supabase_client),
) -> dict:
    """Fetch a single authorized project by ID."""
    _ = current_user
    project = project_service.get_project_by_id(db, project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )
    return project


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project_endpoint(
    project_id: UUID,
    payload: ProjectUpdate,
    current_user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_supabase_client),
) -> dict:
    """Update fields on an authorized project."""
    _ = current_user
    project = project_service.update_project(db, project_id, payload)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project_endpoint(
    project_id: UUID,
    current_user: CurrentUser = Depends(get_current_user),
    db: Client = Depends(get_supabase_client),
) -> Response:
    """Delete an authorized project."""
    _ = current_user
    deleted = project_service.delete_project(db, project_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
