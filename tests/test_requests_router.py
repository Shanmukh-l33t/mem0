"""Tests for the requests router.

GET /requests returns at most 200 rows (the API cap), so the dashboard cards
computed from that slice capped "Total Requests" at 200 and ignored failures
older than the slice. The stats endpoint must aggregate every API-key row.
"""

import os
import sys
import uuid

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

# server/ modules use bare imports (from auth import ...), so the server
# directory itself must be importable, mirroring how it runs in Docker.
_SERVER_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from auth import require_admin  # noqa: E402
from db import get_db  # noqa: E402
from models import RequestLog, User  # noqa: E402
from routers import requests as requests_router  # noqa: E402


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    RequestLog.__table__.create(engine)

    rows = []
    for i in range(509):
        if i < 11:
            status_code = 401
        elif i < 21:
            status_code = 500
        else:
            status_code = 200
        rows.append(
            RequestLog(
                id=uuid.uuid4(),
                method="GET",
                path=f"/memories?user_id=alice&i={i}",
                status_code=status_code,
                latency_ms=375.0,
                auth_type="api_key" if i % 2 == 0 else "admin_api_key",
            )
        )
    # Dashboard JWT traffic is excluded from /requests and must stay excluded.
    for i in range(7):
        rows.append(
            RequestLog(
                id=uuid.uuid4(),
                method="GET",
                path=f"/dashboard/{i}",
                status_code=500,
                latency_ms=999.0,
                auth_type="bearer",
            )
        )
    with Session(engine) as session:
        session.add_all(rows)
        session.commit()

    app = FastAPI()
    app.include_router(requests_router.router)

    fake_user = User(id=uuid.uuid4(), name="t", email="t@e.com", password_hash="x", role="admin")
    app.dependency_overrides[require_admin] = lambda: fake_user

    def override_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_db

    return TestClient(app, raise_server_exceptions=False)


def test_list_requests_still_caps_at_200(client):
    resp = client.get("/requests", params={"limit": 200})
    assert resp.status_code == 200
    assert len(resp.json()) == 200
    assert client.get("/requests", params={"limit": 201}).status_code == 422


def test_stats_counts_every_api_key_row(client):
    resp = client.get("/requests/stats")
    assert resp.status_code == 200
    assert resp.json() == {
        "total_requests": 509,
        "successful_requests": 488,
        "average_latency_ms": 375.0,
    }
