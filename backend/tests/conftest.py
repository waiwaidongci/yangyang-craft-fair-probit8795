"""Shared test doubles.

The environment has no PostgreSQL server, so service and HTTP tests run against
an in-memory repository that enforces the same uniqueness invariants as
migration 003. The allocation/probability math underneath is the real domain code.
"""
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

# Set before any module imports src.config, so a stray lifespan validation passes.
os.environ.setdefault("JWT_SECRET", "test-secret-test-secret-test-secret-0123456789")

from src.domain.algorithm import COLUMNS  # noqa: E402
from src.schemas.booths import BoothInput, PlanInput  # noqa: E402
from src.services import booths as svc  # noqa: E402

ACTOR = uuid4()
RUN_ID = uuid4()

SCALER = {"columns": list(COLUMNS), "mean": [10.0, 0.5, 50.0], "scale": [5.0, 0.2, 25.0]}
COEFF = {"intercept": -0.2, "confirmation_age_days": 0.3,
         "past_occupancy": 0.8, "unload_minutes": -0.4}

CANDIDATE_ROWS = {
    "c1": {"confirmation_age_days": 12.0, "past_occupancy": 0.6, "unload_minutes": 55.0},
    "c2": {"confirmation_age_days": 20.0, "past_occupancy": 0.7, "unload_minutes": 30.0},
    "c3": {"confirmation_age_days": 8.0, "past_occupancy": 0.4, "unload_minutes": 70.0},
}
CANDIDATE_IDS = ["c1", "c2", "c3"]
BOOTHS = [BoothInput(booth_id="B1", unload_minutes=40.0),
          BoothInput(booth_id="B2", unload_minutes=90.0)]


def now():
    return datetime.now(timezone.utc)


class FakeBoothRepo:
    """Mirrors the partial unique indexes and CHECK constraints in migration 003."""

    def __init__(self):
        self.plans = {}
        self.assignments = []
        self.receipts = []

    # ----- plans -----
    def create_plan(self, conn, run_id, actor_id, booth_ids, candidates, matrix, total):
        plan_id = uuid4()
        self.plans[plan_id] = {
            "id": plan_id, "run_id": run_id, "created_by": actor_id, "booth_ids": list(booth_ids),
            "candidates": candidates, "probability_matrix": matrix, "total_probability": total,
            "revision": 1, "created_at": now(),
        }
        return self.plans[plan_id]

    def retrieve_plan(self, conn, plan_id, lock=False):
        return self.plans.get(plan_id)

    def bump_revision(self, conn, plan_id):
        self.plans[plan_id]["revision"] += 1
        return self.plans[plan_id]["revision"]

    # ----- assignments -----
    def _active(self, plan_id):
        return [a for a in self.assignments
                if a["plan_id"] == plan_id and a["status"] in ("offered", "signed")]

    def list_assignments(self, conn, plan_id, lock=False):
        return sorted(
            (a for a in self.assignments if a["plan_id"] == plan_id),
            key=lambda a: (a["candidate_id"], a["created_at"]),
        )

    def active_assignment_for_booth(self, conn, plan_id, booth_id, lock=False):
        return next((a for a in self._active(plan_id) if a["booth_id"] == booth_id), None)

    def active_assignment_for_candidate(self, conn, plan_id, candidate_id):
        return next((a for a in self._active(plan_id) if a["candidate_id"] == candidate_id), None)

    def unmatched_assignment_for_candidate(self, conn, plan_id, candidate_id):
        return next((a for a in self.assignments
                     if a["plan_id"] == plan_id and a["candidate_id"] == candidate_id
                     and a["status"] == "unmatched"), None)

    def delete_assignment(self, conn, assignment_id):
        before = len(self.assignments)
        self.assignments = [a for a in self.assignments if a["id"] != assignment_id]
        assert len(self.assignments) == before - 1
        return {"id": assignment_id}

    def insert_assignment(self, conn, plan_id, candidate_id, booth_id, probability, status, revised_in):
        if status in ("offered", "signed"):
            assert not any(a["candidate_id"] == candidate_id for a in self._active(plan_id)), \
                "active candidate uniqueness violated"
            assert not any(a["booth_id"] == booth_id for a in self._active(plan_id)), \
                "active booth uniqueness violated"
        if status == "unmatched":
            assert not any(a["candidate_id"] == candidate_id and a["status"] == "unmatched"
                           for a in self.assignments if a["plan_id"] == plan_id), \
                "duplicate unmatched row"
        row = {"id": uuid4(), "plan_id": plan_id, "candidate_id": candidate_id, "booth_id": booth_id,
               "fill_probability": probability, "status": status, "keys_handed": False,
               "receipt_id": None, "revised_in": revised_in, "created_at": now(), "updated_at": now()}
        self.assignments.append(row)
        return row

    def mark_released(self, conn, assignment_id):
        row = next(a for a in self.assignments if a["id"] == assignment_id)
        row.update(status="released", booth_id=None, keys_handed=False, receipt_id=None, updated_at=now())
        return row

    def mark_signed(self, conn, assignment_id):
        row = next(a for a in self.assignments if a["id"] == assignment_id)
        row["status"] = "signed"
        row["updated_at"] = now()
        return row

    def replace_assignment(self, conn, assignment_id, booth_id, probability, revised_in):
        row = next(a for a in self.assignments if a["id"] == assignment_id)
        row.update(booth_id=booth_id, fill_probability=probability, status="offered",
                   keys_handed=False, receipt_id=None, revised_in=revised_in, updated_at=now())
        return row

    # ----- receipts -----
    def find_receipt_by_key(self, conn, plan_id, key):
        return next((r for r in self.receipts
                     if r["plan_id"] == plan_id and r["idempotency_key"] == key), None)

    def receipt_for_booth(self, conn, plan_id, booth_id):
        return next((r for r in self.receipts if r["plan_id"] == plan_id and r["booth_id"] == booth_id), None)

    def list_receipts(self, conn, plan_id):
        return [r for r in self.receipts if r["plan_id"] == plan_id]

    def create_receipt(self, conn, plan_id, assignment_id, booth_id, candidate_id, key, actor_id):
        assert self.receipt_for_booth(conn, plan_id, booth_id) is None, "duplicate receipt for booth"
        if key is not None:
            assert self.find_receipt_by_key(conn, plan_id, key) is None, "duplicate idempotency key"
        receipt = {"id": uuid4(), "plan_id": plan_id, "assignment_id": assignment_id,
                   "booth_id": booth_id, "candidate_id": candidate_id, "idempotency_key": key,
                   "created_by": actor_id, "created_at": now()}
        self.receipts.append(receipt)
        row = next(a for a in self.assignments if a["id"] == assignment_id)
        row["keys_handed"] = True
        row["receipt_id"] = receipt["id"]
        return receipt


class FakePool:
    @contextmanager
    def connection(self):
        yield object()


@pytest.fixture
def wired(monkeypatch):
    repo = FakeBoothRepo()
    state = {"verdict": "approve", "include_scaler": True}
    events = []

    fake_runs = SimpleNamespace(retrieve=lambda conn, run_id: {
        "id": run_id, "dataset_id": uuid4(),
        "report": {"diagnostics": {
            "standardized_coefficients": COEFF,
            "feature_scaler": SCALER if state["include_scaler"] else None,
        }},
    })
    fake_reviews = SimpleNamespace(
        retrieve=lambda conn, run_id: {"verdict": state["verdict"]} if state["verdict"] else None)
    fake_datasets = SimpleNamespace(
        retrieve=lambda conn, dataset_id: {"id": dataset_id, "rows": [
            {"id": cid, **features} for cid, features in CANDIDATE_ROWS.items()]})
    fake_audit = SimpleNamespace(
        record=lambda conn, actor, action, resource, details: events.append(
            {"action": action, "resource": str(resource), "details": details}))

    monkeypatch.setattr(svc, "pool", FakePool())
    monkeypatch.setattr(svc, "booth_model", repo)
    monkeypatch.setattr(svc, "runs", fake_runs)
    monkeypatch.setattr(svc, "reviews", fake_reviews)
    monkeypatch.setattr(svc, "datasets", fake_datasets)
    monkeypatch.setattr(svc, "audit", fake_audit)
    return SimpleNamespace(repo=repo, state=state, events=events)


def make_plan():
    return PlanInput(run_id=RUN_ID, booths=BOOTHS, candidate_ids=CANDIDATE_IDS)


def make_plan_with_spare_booth():
    booths_with_spare = BOOTHS + [
        BoothInput(booth_id="B3", unload_minutes=120.0),
        BoothInput(booth_id="B4", unload_minutes=10.0),
    ]
    return PlanInput(run_id=RUN_ID, booths=booths_with_spare, candidate_ids=CANDIDATE_IDS)


def active_map(detail):
    return {a["candidate_id"]: a for a in detail["assignments"]
            if a["status"] in ("offered", "signed")}
