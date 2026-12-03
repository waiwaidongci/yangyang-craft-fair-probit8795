"""Booth backfill allocation workflow.

Concurrency model: every state-changing operation takes a row lock on the plan
(``SELECT ... FOR UPDATE``) inside one transaction, so renewal and key handoff
are serialized. Whichever transaction commits first wins a given booth; the
losing operation gets a conflict. Signed assignments are never moved when a
reclaimed booth triggers a re-allocation.
"""
from src.database import pool
from src.domain import booths
from src.domain.algorithm import COLUMNS
from src.domain.numeric import number
from src.enums import Verdict
from src.errors import Problem
from src.models import audit, booths as booth_model, datasets, reviews, runs


def _approved_model(conn, run_id):
    run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "run_not_approved", "Allocation requires an approved model run.")
    report = run["report"]
    scaler = report["diagnostics"].get("feature_scaler")
    if not scaler or scaler.get("columns") != list(COLUMNS):
        raise Problem(
            409, "model_scaler_unavailable",
            "The approved run predates booth allocation. Re-run the model and approve it again.",
        )
    coefficients = [
        report["diagnostics"]["standardized_coefficients"]["intercept"],
        *[report["diagnostics"]["standardized_coefficients"][column] for column in COLUMNS],
    ]
    return run, scaler, coefficients


def _candidate_features(dataset_rows, candidate_ids):
    by_id = {row["id"]: row for row in dataset_rows}
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in by_id]
    if missing:
        raise Problem(422, "candidate_unknown", f"Candidate not found in observation batch: {missing[0]}")
    return [
        {"id": candidate_id,
         "features": [by_id[candidate_id][column] for column in COLUMNS]}
        for candidate_id in candidate_ids
    ]


def create_plan(data, actor_id):
    booth_ids = [booth.booth_id for booth in data.booths]
    if len(set(booth_ids)) != len(booth_ids):
        raise Problem(422, "booth_duplicate", "Booth IDs must be unique within a plan.")
    candidate_ids = data.candidate_ids
    if len(set(candidate_ids)) != len(candidate_ids):
        raise Problem(422, "candidate_duplicate", "Candidate IDs must be unique within a plan.")

    with pool.connection() as conn:
        run, scaler, coefficients = _approved_model(conn, data.run_id)
        dataset = _dataset_for_run(conn, run)
        candidates = _candidate_features(dataset["rows"], candidate_ids)
        booth_inputs = [{"id": booth.booth_id, "unload_minutes": booth.unload_minutes} for booth in data.booths]
        matrix = booths.probability_matrix(candidates, booth_inputs, scaler, coefficients)
        pairs, total = booths.best_matching(matrix)

        plan = booth_model.create_plan(
            conn, data.run_id, actor_id, booth_ids,
            [{"id": item["id"]} for item in candidates], matrix, total,
        )
        matched_candidates = {candidate_ids[row] for row, _col, _p in pairs}
        for row, col, probability in pairs:
            booth_model.insert_assignment(
                conn, plan["id"], candidate_ids[row], booth_ids[col], probability, "offered", 1,
            )
        for candidate_id in candidate_ids:
            if candidate_id not in matched_candidates:
                booth_model.insert_assignment(conn, plan["id"], candidate_id, None, 0, "unmatched", 1)
        audit.record(conn, actor_id, "booth_plan.created", plan["id"],
                     {"run_id": str(data.run_id), "booths": len(booth_ids),
                      "candidates": len(candidate_ids), "total_probability": total})
        plan_id = plan["id"]
    return read_plan(plan_id)


def _dataset_for_run(conn, run):
    dataset = datasets.retrieve(conn, run["dataset_id"])
    if dataset is None:
        raise Problem(404, "dataset_missing", "Observation batch was not found.")
    return dataset


def _load_plan_locked(conn, plan_id):
    plan = booth_model.retrieve_plan(conn, plan_id, lock=True)
    if plan is None:
        raise Problem(404, "plan_missing", "Booth plan was not found.")
    return plan


def sign(plan_id, data, actor_id):
    with pool.connection() as conn:
        _load_plan_locked(conn, plan_id)
        assignment = booth_model.active_assignment_for_candidate(conn, plan_id, data.candidate_id)
        if assignment is None:
            raise Problem(404, "assignment_missing", "Candidate has no active booth assignment to sign.")
        if assignment["status"] != "signed":
            booth_model.mark_signed(conn, assignment["id"])
            audit.record(conn, actor_id, "booth_assignment.signed", plan_id,
                         {"candidate_id": data.candidate_id, "booth_id": assignment["booth_id"]})
    return read_plan(plan_id)


def handoff_keys(plan_id, data, actor_id, idempotency_key):
    with pool.connection() as conn:
        _load_plan_locked(conn, plan_id)
        # Idempotent retry: return the original receipt, never a second one.
        if idempotency_key is not None:
            existing = booth_model.find_receipt_by_key(conn, plan_id, idempotency_key)
            if existing is not None:
                return existing
        existing_booth_receipt = booth_model.receipt_for_booth(conn, plan_id, data.booth_id)
        if existing_booth_receipt is not None:
            if idempotency_key is not None and existing_booth_receipt["idempotency_key"] == idempotency_key:
                return existing_booth_receipt
            raise Problem(409, "keys_already_handed", "This booth's keys have already been handed over.")
        assignment = booth_model.active_assignment_for_booth(conn, plan_id, data.booth_id)
        if assignment is None:
            raise Problem(409, "booth_not_assigned", "The booth has no active candidate to receive keys.")
        receipt = booth_model.create_receipt(
            conn, plan_id, assignment["id"], data.booth_id,
            assignment["candidate_id"], idempotency_key, actor_id,
        )
        audit.record(conn, actor_id, "booth_keys.handed", plan_id,
                     {"booth_id": data.booth_id, "candidate_id": assignment["candidate_id"],
                      "receipt_id": str(receipt["id"])})
        return receipt


def reclaim_booth(plan_id, data, actor_id):
    with pool.connection() as conn:
        plan = _load_plan_locked(conn, plan_id)
        assignment = booth_model.active_assignment_for_booth(conn, plan_id, data.booth_id, lock=True)
        if assignment is None:
            raise Problem(404, "booth_not_assigned", "The booth has no active occupant to reclaim from.")
        # Keys already handed: the original vendor cannot take this booth back.
        if assignment["keys_handed"]:
            raise Problem(409, "booth_locked_by_keys", "Keys were handed over; the booth cannot be reclaimed.")

        run, scaler, coefficients = _approved_model(conn, plan["run_id"])
        matrix = plan["probability_matrix"]
        candidate_ids = [item["id"] for item in plan["candidates"]]
        booth_ids = list(plan["booth_ids"])

        # Locked = signed assignments that stay put.
        all_assignments = booth_model.list_assignments(conn, plan_id, lock=True)
        locked = {
            row["candidate_id"]: row["booth_id"]
            for row in all_assignments
            if row["status"] == "signed" and row["booth_id"] is not None
        }
        # The reclaimed booth's occupant is displaced and must be re-allocated.
        locked.pop(assignment["candidate_id"], None)

        booth_model.mark_released(conn, assignment["id"])
        revision = booth_model.bump_revision(conn, plan_id)
        reallocation = booths.reallocate(matrix, candidate_ids, booth_ids, locked)

        for candidate_id, outcome in reallocation.items():
            current = booth_model.active_assignment_for_candidate(conn, plan_id, candidate_id)
            if outcome is None:
                # No free booth: an unsigned offer is released to unmatched; an existing
                # unmatched row simply stays as-is.
                if current is not None and current["status"] == "offered":
                    booth_model.mark_released(conn, current["id"])
                    booth_model.insert_assignment(conn, plan_id, candidate_id, None, 0, "unmatched", revision)
                continue
            new_booth_id, probability = outcome
            if current is None:
                # Previously unmatched candidate now wins a booth.
                stale = booth_model.unmatched_assignment_for_candidate(conn, plan_id, candidate_id)
                if stale is not None:
                    booth_model.delete_assignment(conn, stale["id"])
                booth_model.insert_assignment(
                    conn, plan_id, candidate_id, new_booth_id, number(probability), "offered", revision,
                )
            elif current["booth_id"] != new_booth_id:
                booth_model.replace_assignment(conn, current["id"], new_booth_id, number(probability), revision)

        audit.record(conn, actor_id, "booth.reclaimed", plan_id,
                     {"booth_id": data.booth_id, "displaced_candidate": assignment["candidate_id"],
                      "revision": revision})
    return read_plan(plan_id)


def read_plan(plan_id):
    with pool.connection() as conn:
        plan = booth_model.retrieve_plan(conn, plan_id)
        if plan is None:
            raise Problem(404, "plan_missing", "Booth plan was not found.")
        assignments = booth_model.list_assignments(conn, plan_id)
    return {
        "id": plan["id"], "run_id": plan["run_id"], "booth_ids": plan["booth_ids"],
        "total_probability": plan["total_probability"], "revision": plan["revision"],
        "created_at": plan["created_at"], "assignments": assignments,
    }


def readback(plan_id):
    with pool.connection() as conn:
        plan = booth_model.retrieve_plan(conn, plan_id)
        if plan is None:
            raise Problem(404, "plan_missing", "Booth plan was not found.")
        assignments = booth_model.list_assignments(conn, plan_id)
        receipts = booth_model.list_receipts(conn, plan_id)

    active = [row for row in assignments if row["status"] in ("offered", "signed")]
    key_ownership = []
    for booth_id in plan["booth_ids"]:
        occupant = next((row for row in active if row["booth_id"] == booth_id), None)
        if occupant is None:
            key_ownership.append({"booth_id": booth_id, "candidate_id": None,
                                  "keys_handed": False, "receipt_id": None})
        else:
            key_ownership.append({
                "booth_id": booth_id, "candidate_id": occupant["candidate_id"],
                "keys_handed": occupant["keys_handed"], "receipt_id": occupant["receipt_id"],
            })
    return {
        "plan_id": plan["id"], "revision": plan["revision"],
        "total_probability": plan["total_probability"],
        "assignments": assignments, "key_ownership": key_ownership, "receipts": receipts,
    }
