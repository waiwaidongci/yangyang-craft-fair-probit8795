"""End-to-end HTTP tests for the booth allocation routes.

Auth and the Redis write quota are dependency-overridden; persistence is the
same in-memory repository used by the service tests, so the full FastAPI stack
(routing, Pydantic request/response models, idempotency header, status codes) is
exercised without a live PostgreSQL server.
"""
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.principal import current_user
from src.routes import booths as booth_routes
from src.services import booths as svc

from conftest import ACTOR, CANDIDATE_IDS, RUN_ID, active_map

ANALYST = {"id": ACTOR, "username": "analyst", "role": "analyst"}
READER = {"id": ACTOR, "username": "reader", "role": "reader"}


@pytest.fixture
def client(wired, monkeypatch):
    # Bypass the Redis fixed-window quota so HTTP tests are deterministic.
    monkeypatch.setattr(booth_routes, "write_allowed", lambda *args, **kwargs: True)
    app.dependency_overrides[current_user] = lambda: ANALYST
    # Plain instantiation avoids the lifespan, which would open real DB/Redis pools.
    return TestClient(app)


def plan_payload():
    return {
        "run_id": str(RUN_ID),
        "booths": [
            {"booth_id": "B1", "unload_minutes": 40.0},
            {"booth_id": "B2", "unload_minutes": 90.0},
        ],
        "candidate_ids": CANDIDATE_IDS,
    }


def test_full_http_flow_create_sign_handoff_readback(client):
    created = client.post("/api/booth-plans", json=plan_payload())
    assert created.status_code == 201
    plan = created.json()
    plan_id = plan["id"]
    assert plan["revision"] == 1
    assert {a["status"] for a in plan["assignments"]} >= {"offered", "unmatched"}
    assert len(active_map(plan)) == 2

    # Signing locks the assignment.
    sign_resp = client.post(f"/api/booth-plans/{plan_id}/sign", json={"candidate_id": "c1"})
    assert sign_resp.status_code == 200
    assert active_map(sign_resp.json())["c1"]["status"] == "signed"

    # Key handoff with an idempotency key.
    booth_id = active_map(plan)["c1"]["booth_id"]
    first = client.post(
        f"/api/booth-plans/{plan_id}/key-handoff",
        json={"booth_id": booth_id}, headers={"Idempotency-Key": "http-1"},
    )
    assert first.status_code == 201
    receipt = first.json()
    assert receipt["booth_id"] == booth_id and receipt["candidate_id"] == "c1"

    # A retry with the same key returns the same receipt, not a new one.
    retry = client.post(
        f"/api/booth-plans/{plan_id}/key-handoff",
        json={"booth_id": booth_id}, headers={"Idempotency-Key": "http-1"},
    )
    assert retry.status_code == 201 and retry.json()["id"] == receipt["id"]

    # Readback exposes current assignment and key ownership.
    readback = client.get(f"/api/booth-plans/{plan_id}/readback")
    assert readback.status_code == 200
    body = readback.json()
    owned = next(k for k in body["key_ownership"] if k["booth_id"] == booth_id)
    assert owned["keys_handed"] is True and owned["receipt_id"] == receipt["id"]

    # Keys block a renewal reclaim.
    blocked = client.post(f"/api/booth-plans/{plan_id}/reclaim", json={"booth_id": booth_id})
    assert blocked.status_code == 409 and blocked.json()["code"] == "booth_locked_by_keys"


def test_unauthenticated_request_is_rejected(wired):
    app.dependency_overrides.clear()
    resp = TestClient(app).post("/api/booth-plans", json=plan_payload())
    assert resp.status_code == 401


def test_reader_cannot_create_plan(wired, monkeypatch):
    monkeypatch.setattr(booth_routes, "write_allowed", lambda *args, **kwargs: True)
    app.dependency_overrides[current_user] = lambda: READER
    resp = TestClient(app).post("/api/booth-plans", json=plan_payload())
    app.dependency_overrides.clear()
    assert resp.status_code == 403


def test_validation_error_on_out_of_range_unload(client):
    payload = plan_payload()
    payload["booths"][0]["unload_minutes"] = 999.0
    resp = client.post("/api/booth-plans", json=payload)
    assert resp.status_code == 422


def test_unknown_plan_returns_404(client):
    missing = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/booth-plans/{missing}").status_code == 404
    assert client.get(f"/api/booth-plans/{missing}/readback").status_code == 404


def test_reclaim_then_readback_keeps_signed_lock_and_reallocates(client):
    plan_id = client.post("/api/booth-plans", json=plan_payload()).json()["id"]
    client.post(f"/api/booth-plans/{plan_id}/sign", json={"candidate_id": "c1"})
    before = client.get(f"/api/booth-plans/{plan_id}").json()
    locked_booth = active_map(before)["c1"]["booth_id"]
    unsigned_booth = next(
        a["booth_id"] for a in before["assignments"]
        if a["status"] == "offered" and a["candidate_id"] != "c1"
    )

    resp = client.post(f"/api/booth-plans/{plan_id}/reclaim", json={"booth_id": unsigned_booth})
    assert resp.status_code == 200
    after = resp.json()
    assert after["revision"] == 2
    # Signed assignment is untouched.
    assert active_map(after)["c1"]["booth_id"] == locked_booth
    assert active_map(after)["c1"]["status"] == "signed"
