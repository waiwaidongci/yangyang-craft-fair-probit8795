from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.principal import current_user, require
from src.schemas.booths import (
    KeyHandoffInput,
    PlanDetail,
    PlanInput,
    PlanReadback,
    ReceiptItem,
    ReclaimInput,
    SignInput,
)
from src.services import booths

router = APIRouter(prefix="/booth-plans", tags=["Booth backfill allocation"])


@router.post("", response_model=PlanDetail, status_code=201)
def create_plan(data: PlanInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"booth_plan:{user['id']}", 20):
        raise Problem(429, "booth_plan_limited", "Allocation quota reached.")
    return booths.create_plan(data, user["id"])


@router.get("/{plan_id}", response_model=PlanDetail)
def read_plan(plan_id: UUID, _user=Depends(current_user)):
    return booths.read_plan(plan_id)


@router.get("/{plan_id}/readback", response_model=PlanReadback)
def readback(plan_id: UUID, _user=Depends(current_user)):
    """Current assignments and key ownership for every booth."""
    return booths.readback(plan_id)


@router.post("/{plan_id}/sign", response_model=PlanDetail)
def sign(plan_id: UUID, data: SignInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"booth_sign:{user['id']}", 40):
        raise Problem(429, "booth_sign_limited", "Signing quota reached.")
    return booths.sign(plan_id, data, user["id"])


@router.post("/{plan_id}/key-handoff", response_model=ReceiptItem, status_code=201)
def handoff_keys(
    plan_id: UUID,
    data: KeyHandoffInput,
    user=Depends(require(Role.ANALYST)),
    key: Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)] = None,
):
    """Hand over a booth's keys. A retried key returns the same receipt."""
    if not write_allowed(f"booth_keys:{user['id']}", 40):
        raise Problem(429, "booth_keys_limited", "Key handoff quota reached.")
    return booths.handoff_keys(plan_id, data, user["id"], key)


@router.post("/{plan_id}/reclaim", response_model=PlanDetail)
def reclaim(plan_id: UUID, data: ReclaimInput, user=Depends(require(Role.ANALYST))):
    """Original vendor reclaims a booth whose keys were never handed over."""
    if not write_allowed(f"booth_reclaim:{user['id']}", 20):
        raise Problem(429, "booth_reclaim_limited", "Reclaim quota reached.")
    return booths.reclaim_booth(plan_id, data, user["id"])
