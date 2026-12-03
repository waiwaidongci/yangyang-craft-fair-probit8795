-- Booth backfill allocation: plans, assignments, and key-handoff receipts.
-- A plan is derived from one approved Probit run. Each candidate holds at most
-- one active (offered/signed) booth in a plan; each booth has at most one active
-- occupant. Signed assignments are locked and never moved by re-allocation.

CREATE TABLE booth_plans (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES runs(id),
    created_by uuid NOT NULL REFERENCES users(id),
    booth_ids text[] NOT NULL,
    candidates jsonb NOT NULL CHECK (jsonb_typeof(candidates) = 'array'),
    probability_matrix jsonb NOT NULL CHECK (jsonb_typeof(probability_matrix) = 'array'),
    total_probability numeric(12, 8) NOT NULL,
    revision integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE booth_assignments (
    id uuid PRIMARY KEY,
    plan_id uuid NOT NULL REFERENCES booth_plans(id) ON DELETE CASCADE,
    candidate_id text NOT NULL,
    booth_id text,
    fill_probability numeric(12, 8) NOT NULL DEFAULT 0,
    status text NOT NULL CHECK (status IN ('offered', 'signed', 'released', 'unmatched')),
    keys_handed boolean NOT NULL DEFAULT false,
    receipt_id uuid,
    revised_in integer NOT NULL DEFAULT 1,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    -- Active offers/holds require a booth; released and unmatched rows do not.
    CHECK (CASE WHEN status IN ('offered', 'signed') THEN booth_id IS NOT NULL
                ELSE booth_id IS NULL END)
);

-- One active (offered/signed) row per candidate and per booth; released history stays.
CREATE UNIQUE INDEX booth_assignment_active_candidate
    ON booth_assignments (plan_id, candidate_id) WHERE status IN ('offered', 'signed');
CREATE UNIQUE INDEX booth_assignment_active_booth
    ON booth_assignments (plan_id, booth_id) WHERE status IN ('offered', 'signed');
-- At most one unmatched row per candidate (it carries no booth).
CREATE UNIQUE INDEX booth_assignment_unmatched_candidate
    ON booth_assignments (plan_id, candidate_id) WHERE status = 'unmatched';

-- Key handoff receipts. A retry with the same idempotency key returns the same
-- receipt instead of producing a second one.
CREATE TABLE booth_key_receipts (
    id uuid PRIMARY KEY,
    plan_id uuid NOT NULL REFERENCES booth_plans(id) ON DELETE CASCADE,
    assignment_id uuid NOT NULL REFERENCES booth_assignments(id),
    booth_id text NOT NULL,
    candidate_id text NOT NULL,
    idempotency_key text,
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX booth_key_receipt_idempotency
    ON booth_key_receipts (plan_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
-- A booth's keys are handed at most once.
CREATE UNIQUE INDEX booth_key_receipt_booth
    ON booth_key_receipts (plan_id, booth_id);

CREATE INDEX booth_plan_run ON booth_plans (run_id, created_at DESC);
CREATE INDEX booth_assignment_plan ON booth_assignments (plan_id, status);
CREATE INDEX booth_assignment_receipt ON booth_assignments (plan_id, receipt_id) WHERE receipt_id IS NOT NULL;
CREATE INDEX booth_receipt_plan ON booth_key_receipts (plan_id, created_at DESC);
