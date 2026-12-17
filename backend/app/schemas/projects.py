from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProjectCreate(BaseModel):
    """Payload for creating a new project."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(..., min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class ProjectUpdate(BaseModel):
    """Partial update payload for an existing project."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)

    @field_validator("name")
    @classmethod
    def name_cannot_be_null(cls, value: str | None) -> str | None:
        """Reject explicit null for name because projects.name is NOT NULL."""
        if value is None:
            raise ValueError("Project name cannot be null")
        return value


class ProjectResponse(BaseModel):
    """Serialized project returned by the API."""

    id: UUID
    workspace_id: UUID
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime
