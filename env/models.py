"""
models.py — Pydantic data models for Email Triage OpenEnv

Reward.score uses Field(gt=0.0, lt=1.0) — strictly exclusive bounds.
Both graders.py and environment.py clamp before calling Reward(),
so this validation should never raise in practice.
"""

from pydantic import BaseModel, Field, validator
from typing import Dict, Optional


class Email(BaseModel):
    id: str
    subject: str
    body: str


class Observation(BaseModel):
    email: Email
    step_count: int = Field(ge=0)


class Action(BaseModel):
    category: str
    priority: str
    extracted_entities: Dict
    response: str


class Reward(BaseModel):
    score: float = Field(gt=0.0, lt=1.0)  # strictly between 0 and 1
    feedback: Optional[str] = None

    @validator("score")
    def score_must_be_strictly_between_0_and_1(cls, v):
        """Extra runtime guard — raises clearly if score is out of range."""
        if v <= 0.0 or v >= 1.0:
            raise ValueError(
                f"Reward score {v!r} is not strictly within (0, 1). "
                "Check graders.py _clamp_strict()."
            )
        return v
