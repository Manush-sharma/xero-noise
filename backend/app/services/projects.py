from datetime import datetime, timezone
from uuid import UUID

from supabase import Client

from app.schemas.projects import ProjectCreate, ProjectUpdate


def get_or_create_default_workspace(db: Client, user_id: UUID) -> UUID:
    """Return the user's first workspace, creating a default one if none exists."""
    existing = (
        db.table("workspaces")
        .select("id")
        .eq("owner_user_id", str(user_id))
        .order("created_at")
        .limit(1)
        .execute()
    )
    if existing.data:
        return UUID(existing.data[0]["id"])

    created = (
        db.table("workspaces")
        .insert({"owner_user_id": str(user_id), "name": "Personal Workspace"})
        .execute()
    )
    return UUID(created.data[0]["id"])


def create_project(db: Client, user_id: UUID, data: ProjectCreate) -> dict:
    """Create a project inside the user's default workspace."""
    workspace_id = get_or_create_default_workspace(db, user_id)
    res = (
        db.table("projects")
        .insert(
            {
                "workspace_id": str(workspace_id),
                "name": data.name,
                "description": data.description,
            }
        )
        .execute()
    )
    return res.data[0]


def list_projects(db: Client, limit: int = 20, offset: int = 0) -> list[dict]:
    """List projects visible to the authenticated user, newest first."""
    res = (
        db.table("projects")
        .select("*")
        .order("created_at", desc=True)
        .range(offset, offset + limit - 1)
        .execute()
    )
    return res.data


def get_project_by_id(db: Client, project_id: UUID) -> dict | None:
    """Fetch a single project by ID, or None if missing or inaccessible."""
    res = (
        db.table("projects")
        .select("*")
        .eq("id", str(project_id))
        .limit(1)
        .execute()
    )
    return res.data[0] if res.data else None


def update_project(db: Client, project_id: UUID, data: ProjectUpdate) -> dict | None:
    """Partially update a project, preserving any omitted fields."""
    updates = data.model_dump(exclude_unset=True)
    if not updates:
        return get_project_by_id(db, project_id)

    updates["updated_at"] = datetime.now(timezone.utc).isoformat()
    res = (
        db.table("projects")
        .update(updates)
        .eq("id", str(project_id))
        .execute()
    )
    return res.data[0] if res.data else None


def delete_project(db: Client, project_id: UUID) -> bool:
    """Delete a project by ID and return whether a row was removed."""
    res = db.table("projects").delete().eq("id", str(project_id)).execute()
    return bool(res.data)
