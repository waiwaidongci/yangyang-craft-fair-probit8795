"""Persistence for booth plans, assignments, and key receipts."""
from uuid import uuid4

from psycopg.types.json import Jsonb

ACTIVE_STATUSES = ("offered", "signed")


def create_plan(conn, run_id, actor_id, booth_ids, candidates, matrix, total_probability):
    plan_id = uuid4()
    return conn.execute(
        """INSERT INTO booth_plans
        (id, run_id, created_by, booth_ids, candidates, probability_matrix, total_probability)
        VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
        (plan_id, run_id, actor_id, booth_ids, Jsonb(candidates), Jsonb(matrix), total_probability),
    ).fetchone()


def retrieve_plan(conn, plan_id, lock=False):
    statement = "SELECT * FROM booth_plans WHERE id=%s FOR UPDATE" if lock else "SELECT * FROM booth_plans WHERE id=%s"
    return conn.execute(statement, (plan_id,)).fetchone()


def list_assignments(conn, plan_id, lock=False):
    clause = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM booth_assignments WHERE plan_id=%s ORDER BY candidate_id, created_at{clause}",
        (plan_id,),
    ).fetchall()


def active_assignment_for_booth(conn, plan_id, booth_id, lock=False):
    clause = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"""SELECT * FROM booth_assignments WHERE plan_id=%s AND booth_id=%s
        AND status IN ('offered','signed'){clause}""",
        (plan_id, booth_id),
    ).fetchone()


def active_assignment_for_candidate(conn, plan_id, candidate_id):
    return conn.execute(
        """SELECT * FROM booth_assignments WHERE plan_id=%s AND candidate_id=%s
        AND status IN ('offered','signed')""",
        (plan_id, candidate_id),
    ).fetchone()


def unmatched_assignment_for_candidate(conn, plan_id, candidate_id):
    return conn.execute(
        "SELECT * FROM booth_assignments WHERE plan_id=%s AND candidate_id=%s AND status='unmatched'",
        (plan_id, candidate_id),
    ).fetchone()


def delete_assignment(conn, assignment_id):
    return conn.execute("DELETE FROM booth_assignments WHERE id=%s RETURNING id", (assignment_id,)).fetchone()


def insert_assignment(conn, plan_id, candidate_id, booth_id, probability, status, revised_in):
    return conn.execute(
        """INSERT INTO booth_assignments
        (id, plan_id, candidate_id, booth_id, fill_probability, status, revised_in)
        VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), plan_id, candidate_id, booth_id, probability, status, revised_in),
    ).fetchone()


def mark_released(conn, assignment_id):
    return conn.execute(
        """UPDATE booth_assignments SET status='released', keys_handed=false, receipt_id=NULL,
        booth_id=NULL, updated_at=now() WHERE id=%s RETURNING *""",
        (assignment_id,),
    ).fetchone()


def mark_signed(conn, assignment_id):
    return conn.execute(
        "UPDATE booth_assignments SET status='signed', updated_at=now() WHERE id=%s RETURNING *",
        (assignment_id,),
    ).fetchone()


def replace_assignment(conn, assignment_id, booth_id, probability, revised_in):
    return conn.execute(
        """UPDATE booth_assignments SET booth_id=%s, fill_probability=%s, status='offered',
        keys_handed=false, receipt_id=NULL, revised_in=%s, updated_at=now() WHERE id=%s RETURNING *""",
        (booth_id, probability, revised_in, assignment_id),
    ).fetchone()


def bump_revision(conn, plan_id):
    return conn.execute(
        "UPDATE booth_plans SET revision=revision+1 WHERE id=%s RETURNING revision", (plan_id,),
    ).fetchone()["revision"]


def find_receipt_by_key(conn, plan_id, idempotency_key):
    return conn.execute(
        "SELECT * FROM booth_key_receipts WHERE plan_id=%s AND idempotency_key=%s",
        (plan_id, idempotency_key),
    ).fetchone()


def receipt_for_booth(conn, plan_id, booth_id):
    return conn.execute(
        "SELECT * FROM booth_key_receipts WHERE plan_id=%s AND booth_id=%s",
        (plan_id, booth_id),
    ).fetchone()


def list_receipts(conn, plan_id):
    return conn.execute(
        "SELECT * FROM booth_key_receipts WHERE plan_id=%s ORDER BY created_at, id", (plan_id,),
    ).fetchall()


def create_receipt(conn, plan_id, assignment_id, booth_id, candidate_id, idempotency_key, actor_id):
    receipt_id = uuid4()
    conn.execute(
        """INSERT INTO booth_key_receipts
        (id, plan_id, assignment_id, booth_id, candidate_id, idempotency_key, created_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s)""",
        (receipt_id, plan_id, assignment_id, booth_id, candidate_id, idempotency_key, actor_id),
    )
    conn.execute(
        "UPDATE booth_assignments SET keys_handed=true, receipt_id=%s, updated_at=now() WHERE id=%s",
        (receipt_id, assignment_id),
    )
    return conn.execute("SELECT * FROM booth_key_receipts WHERE id=%s", (receipt_id,)).fetchone()
