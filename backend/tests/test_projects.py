from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.database import get_supabase_client
from app.core.security import CurrentUser, get_current_user
from app.main import app


@dataclass
class FakeResponse:
    """Minimal response wrapper matching supabase-py execute().data."""

    data: list[dict]


class FakeTableQuery:
    """In-memory query builder simulating workspaces/projects tables and RLS."""

    def __init__(self, store: dict[str, list[dict]], table: str, user_id: UUID):
        self._store = store
        self._table = table
        self._user_id = str(user_id)
        self._op = "select"
        self._payload: dict | None = None
        self._filters: list[tuple[str, str]] = []
        self._order_col: str | None = None
        self._order_desc = False
        self._range: tuple[int, int] | None = None
        self._limit: int | None = None

    def select(self, *_args) -> "FakeTableQuery":
        self._op = "select"
        return self

    def insert(self, payload: dict) -> "FakeTableQuery":
        self._op = "insert"
        self._payload = payload
        return self

    def update(self, payload: dict) -> "FakeTableQuery":
        self._op = "update"
        self._payload = payload
        return self

    def delete(self) -> "FakeTableQuery":
        self._op = "delete"
        return self

    def eq(self, column: str, value: str) -> "FakeTableQuery":
        self._filters.append((column, value))
        return self

    def order(self, column: str, desc: bool = False) -> "FakeTableQuery":
        self._order_col = column
        self._order_desc = desc
        return self

    def range(self, start: int, end: int) -> "FakeTableQuery":
        self._range = (start, end)
        return self

    def limit(self, count: int) -> "FakeTableQuery":
        self._limit = count
        return self

    def _owned_workspace_ids(self) -> set[str]:
        return {
            w["id"]
            for w in self._store["workspaces"]
            if w["owner_user_id"] == self._user_id
        }

    def _is_visible(self, row: dict) -> bool:
        if self._table == "workspaces":
            return row["owner_user_id"] == self._user_id
        if self._table == "projects":
            return row["workspace_id"] in self._owned_workspace_ids()
        return False

    def _matches(self, row: dict) -> bool:
        return self._is_visible(row) and all(
            str(row.get(col)) == str(val) for col, val in self._filters
        )

    def execute(self) -> FakeResponse:
        now = datetime.now(timezone.utc).isoformat()
        rows = self._store[self._table]

        if self._op == "insert":
            assert self._payload is not None
            new_row = {
                "id": str(uuid4()),
                "created_at": now,
                **self._payload,
            }
            if self._table == "projects":
                new_row["updated_at"] = now
            rows.append(new_row)
            return FakeResponse(data=[dict(new_row)])

        matched = [r for r in rows if self._matches(r)]

        if self._op == "update":
            assert self._payload is not None
            updated = []
            for row in matched:
                row.update(self._payload)
                updated.append(dict(row))
            return FakeResponse(data=updated)

        if self._op == "delete":
            deleted = [dict(r) for r in matched]
            matched_ids = {r["id"] for r in matched}
            self._store[self._table] = [r for r in rows if r["id"] not in matched_ids]
            return FakeResponse(data=deleted)

        if self._order_col:
            matched.sort(key=lambda r: r[self._order_col], reverse=self._order_desc)
        if self._range is not None:
            start, end = self._range
            matched = matched[start : end + 1]
        if self._limit is not None:
            matched = matched[: self._limit]
        return FakeResponse(data=[dict(r) for r in matched])


class FakeSupabaseClient:
    """Fake Supabase client routing table queries to an in-memory RLS store."""

    def __init__(self, store: dict[str, list[dict]], user_id: UUID):
        self._store = store
        self._user_id = user_id

    def table(self, name: str) -> FakeTableQuery:
        return FakeTableQuery(self._store, name, self._user_id)


@pytest.fixture()
def project_env():
    """Provide an isolated in-memory store and helper to switch active user."""
    store: dict[str, list[dict]] = {"workspaces": [], "projects": []}
    active_user = {"user": CurrentUser(id=uuid4(), email="a@example.com")}

    def _override_user() -> CurrentUser:
        return active_user["user"]

    def _override_db() -> FakeSupabaseClient:
        return FakeSupabaseClient(store, active_user["user"].id)

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_supabase_client] = _override_db
    try:
        yield TestClient(app), active_user, store
    finally:
        app.dependency_overrides.clear()


def test_projects_requires_auth():
    client = TestClient(app)
    assert client.get("/api/v1/projects").status_code == 401
    assert client.post("/api/v1/projects", json={"name": "Demo"}).status_code == 401


def test_project_crud_lifecycle(project_env):
    client, _active_user, store = project_env

    # Create
    create_res = client.post(
        "/api/v1/projects",
        json={"name": "Churn Analysis", "description": "Baseline Q4 model"},
    )
    assert create_res.status_code == 201
    created = create_res.json()
    project_id = created["id"]
    assert created["name"] == "Churn Analysis"
    assert created["description"] == "Baseline Q4 model"
    assert len(store["workspaces"]) == 1

    # List
    list_res = client.get("/api/v1/projects")
    assert list_res.status_code == 200
    assert [p["id"] for p in list_res.json()] == [project_id]

    # Get by ID
    get_res = client.get(f"/api/v1/projects/{project_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == project_id

    # Partial update preserves omitted description
    patch_res = client.patch(
        f"/api/v1/projects/{project_id}",
        json={"name": "Churn Analysis v2"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["name"] == "Churn Analysis v2"
    assert patch_res.json()["description"] == "Baseline Q4 model"

    # Delete
    del_res = client.delete(f"/api/v1/projects/{project_id}")
    assert del_res.status_code == 204
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404


def test_cross_user_isolation(project_env):
    client, active_user, _store = project_env
    user_a = active_user["user"]
    user_b = CurrentUser(id=uuid4(), email="b@example.com")

    created = client.post("/api/v1/projects", json={"name": "Private Project"}).json()
    project_id = created["id"]

    # Switch to User B
    active_user["user"] = user_b

    assert client.get("/api/v1/projects").json() == []
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert (
        client.patch(
            f"/api/v1/projects/{project_id}",
            json={"name": "Hijacked"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/projects/{project_id}").status_code == 404

    # Switch back to User A and verify project is intact
    active_user["user"] = user_a
    get_res = client.get(f"/api/v1/projects/{project_id}")
    assert get_res.status_code == 200
    assert get_res.json()["name"] == "Private Project"


def test_project_validation_rejects_empty_name(project_env):
    client, _active_user, _store = project_env

    assert client.post("/api/v1/projects", json={"name": ""}).status_code == 422
    assert client.post("/api/v1/projects", json={"name": "   "}).status_code == 422
    assert client.get("/api/v1/projects?limit=0").status_code == 422
