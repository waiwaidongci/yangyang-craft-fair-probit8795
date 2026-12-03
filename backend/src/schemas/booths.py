"""HTTP contracts for booth backfill allocation."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

AssignmentStatus = Literal["offered", "signed", "released", "unmatched"]


class BoothInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    booth_id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    unload_minutes: float = Field(ge=0, le=150)


class PlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: UUID
    booths: list[BoothInput] = Field(min_length=1, max_length=200)
    candidate_ids: list[str] = Field(
        min_length=1, max_length=500,
        description="Observation IDs from the approved run's batch to treat as standby candidates.",
    )


class AssignmentItem(BaseModel):
    id: UUID
    candidate_id: str
    booth_id: str | None
    fill_probability: float
    status: AssignmentStatus
    keys_handed: bool
    receipt_id: UUID | None
    revised_in: int
    updated_at: datetime


class PlanDetail(BaseModel):
    id: UUID
    run_id: UUID
    booth_ids: list[str]
    total_probability: float
    revision: int
    created_at: datetime
    assignments: list[AssignmentItem]


class SignInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str = Field(min_length=1, max_length=48)


class KeyHandoffInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    booth_id: str = Field(min_length=1, max_length=48)


class ReclaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    booth_id: str = Field(min_length=1, max_length=48)


class ReceiptItem(BaseModel):
    id: UUID
    plan_id: UUID
    assignment_id: UUID
    booth_id: str
    candidate_id: str
    idempotency_key: str | None
    created_at: datetime


class KeyOwnership(BaseModel):
    booth_id: str
    candidate_id: str | None
    keys_handed: bool
    receipt_id: UUID | None


class PlanReadback(BaseModel):
    plan_id: UUID
    revision: int
    total_probability: float
    assignments: list[AssignmentItem]
    key_ownership: list[KeyOwnership]
    receipts: list[ReceiptItem]
