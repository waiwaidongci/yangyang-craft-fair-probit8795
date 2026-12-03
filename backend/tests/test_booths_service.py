"""Service-orchestration tests over the constraint-mirroring in-memory repository."""
from uuid import uuid4

import pytest

from src.errors import Problem
from src.schemas.booths import KeyHandoffInput, PlanInput, ReclaimInput, SignInput
from src.services import booths as svc

from conftest import ACTOR, active_map, make_plan, make_plan_with_spare_booth


def test_create_plan_matches_one_booth_per_candidate_and_leaves_surplus_unmatched(wired):
    detail = svc.create_plan(make_plan(), ACTOR)
    active = active_map(detail)
    assert len(active) == 2                                    # one occupant per booth
    assert len({a["booth_id"] for a in active.values()}) == 2
    unmatched = [a for a in detail["assignments"] if a["status"] == "unmatched"]
    assert len(unmatched) == 1                                # 3 candidates, 2 booths
    assert detail["total_probability"] == pytest.approx(
        round(sum(a["fill_probability"] for a in active.values()), 6))
    assert any(e["action"] == "booth_plan.created" for e in wired.events)


def test_create_plan_requires_approved_run(wired):
    wired.state["verdict"] = "reject"
    with pytest.raises(Problem) as exc:
        svc.create_plan(make_plan(), ACTOR)
    assert exc.value.code == "run_not_approved"


def test_create_plan_requires_scaler_in_report(wired):
    wired.state["include_scaler"] = False
    with pytest.raises(Problem) as exc:
        svc.create_plan(make_plan(), ACTOR)
    assert exc.value.code == "model_scaler_unavailable"


def test_create_plan_rejects_unknown_candidate(wired):
    bad = PlanInput(run_id=uuid4(), booths=make_plan().booths, candidate_ids=["c1", "ghost"])
    with pytest.raises(Problem) as exc:
        svc.create_plan(bad, ACTOR)
    assert exc.value.code == "candidate_unknown"


def test_create_plan_rejects_duplicate_booth_and_candidate(wired):
    from src.schemas.booths import BoothInput
    dup_booths = [BoothInput(booth_id="B1", unload_minutes=10.0),
                  BoothInput(booth_id="B1", unload_minutes=20.0)]
    with pytest.raises(Problem) as exc:
        svc.create_plan(PlanInput(run_id=uuid4(), booths=dup_booths, candidate_ids=["c1", "c2"]), ACTOR)
    assert exc.value.code == "booth_duplicate"


def test_signing_locks_an_assignment_and_is_idempotent(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    signed = svc.sign(plan_id, SignInput(candidate_id="c1"), ACTOR)
    row = active_map(signed)["c1"]
    assert row["status"] == "signed"
    again = svc.sign(plan_id, SignInput(candidate_id="c1"), ACTOR)
    c1_rows = [a for a in again["assignments"] if a["candidate_id"] == "c1"]
    assert len(c1_rows) == 1 and c1_rows[0]["status"] == "signed"
    assert c1_rows[0]["booth_id"] == row["booth_id"]


def test_signing_unknown_candidate_is_rejected(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    with pytest.raises(Problem) as exc:
        svc.sign(plan_id, SignInput(candidate_id="ghost"), ACTOR)
    assert exc.value.code == "assignment_missing"


def test_reclaim_reallocates_displaced_and_unsigned_but_keeps_signed_locked(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    before = svc.read_plan(plan_id)
    initial = active_map(before)

    svc.sign(plan_id, SignInput(candidate_id="c1"), ACTOR)
    locked_booth = initial["c1"]["booth_id"]
    unsigned = next(cid for cid in ("c2", "c3") if cid in initial and initial[cid]["status"] == "offered")
    reclaimed_booth = initial[unsigned]["booth_id"]
    assert reclaimed_booth != locked_booth

    after = svc.reclaim_booth(plan_id, ReclaimInput(booth_id=reclaimed_booth), ACTOR)
    assert after["revision"] == before["revision"] + 1

    active = active_map(after)
    assert active["c1"]["status"] == "signed" and active["c1"]["booth_id"] == locked_booth
    new_occupant = next(a for a in active.values() if a["booth_id"] == reclaimed_booth)
    assert new_occupant["status"] == "offered"
    assert len(active) == 2
    assert len({a["booth_id"] for a in active.values()}) == 2
    assert sum(a["status"] == "unmatched" for a in after["assignments"]) == 1
    assert any(e["action"] == "booth.reclaimed" for e in wired.events)


def test_keys_block_reclaim_and_duplicate_handoff(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    booth_id = active_map(svc.read_plan(plan_id))["c1"]["booth_id"]
    svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=booth_id), ACTOR, None)

    with pytest.raises(Problem) as exc:
        svc.reclaim_booth(plan_id, ReclaimInput(booth_id=booth_id), ACTOR)
    assert exc.value.code == "booth_locked_by_keys"

    with pytest.raises(Problem) as exc:
        svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=booth_id), ACTOR, None)
    assert exc.value.code == "keys_already_handed"


def test_key_handoff_retry_returns_same_receipt(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    booth_id = active_map(svc.read_plan(plan_id))["c1"]["booth_id"]
    first = svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=booth_id), ACTOR, "idem-77")
    second = svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=booth_id), ACTOR, "idem-77")
    assert first["id"] == second["id"]
    assert len(wired.repo.list_receipts(object(), plan_id)) == 1
    other_booth = next(b for b in ("B1", "B2") if b != booth_id)
    reused = svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=other_booth), ACTOR, "idem-77")
    assert reused["id"] == first["id"]
    assert len(wired.repo.list_receipts(object(), plan_id)) == 1


def test_first_completed_operation_wins_the_booth(wired):
    # Ordering 1: handoff commits first, so renewal (reclaim) loses the booth.
    plan_a = svc.create_plan(make_plan(), ACTOR)["id"]
    booth_a = active_map(svc.read_plan(plan_a))["c1"]["booth_id"]
    svc.handoff_keys(plan_a, KeyHandoffInput(booth_id=booth_a), ACTOR, "k-a")
    with pytest.raises(Problem) as exc:
        svc.reclaim_booth(plan_a, ReclaimInput(booth_id=booth_a), ACTOR)
    assert exc.value.code == "booth_locked_by_keys"

    # Ordering 2: renewal (reclaim) commits first on an unsigned booth.
    plan_b = svc.create_plan(make_plan(), ACTOR)["id"]
    read_before = svc.read_plan(plan_b)
    booth_b = active_map(read_before)["c1"]["booth_id"]
    after = svc.reclaim_booth(plan_b, ReclaimInput(booth_id=booth_b), ACTOR)
    assert after["revision"] == read_before["revision"] + 1
    assert booth_b in after["booth_ids"]
    ownership = {k["booth_id"]: k for k in svc.readback(plan_b)["key_ownership"]}
    assert ownership[booth_b]["keys_handed"] is False
    assert all(not r["booth_id"] == booth_b for r in svc.readback(plan_b)["receipts"])


def test_readback_reports_current_assignment_and_key_ownership(wired):
    plan_id = svc.create_plan(make_plan(), ACTOR)["id"]
    booth_id = active_map(svc.read_plan(plan_id))["c1"]["booth_id"]
    receipt = svc.handoff_keys(plan_id, KeyHandoffInput(booth_id=booth_id), ACTOR, "rb-1")

    state = svc.readback(plan_id)
    assert len(state["key_ownership"]) == 2
    owned = next(k for k in state["key_ownership"] if k["booth_id"] == booth_id)
    assert owned["keys_handed"] is True and owned["candidate_id"] == "c1"
    assert owned["receipt_id"] == receipt["id"]
    free = next(k for k in state["key_ownership"] if k["booth_id"] != booth_id)
    assert free["keys_handed"] is False and free["receipt_id"] is None
    assert any(r["id"] == receipt["id"] for r in state["receipts"])


def test_handoff_without_active_occupant_is_rejected(wired):
    detail = svc.create_plan(make_plan_with_spare_booth(), ACTOR)
    occupied = {a["booth_id"] for a in active_map(detail).values()}
    empty_booth = next(b for b in detail["booth_ids"] if b not in occupied)
    with pytest.raises(Problem) as exc:
        svc.handoff_keys(detail["id"], KeyHandoffInput(booth_id=empty_booth), ACTOR, "orphan")
    assert exc.value.code == "booth_not_assigned"
