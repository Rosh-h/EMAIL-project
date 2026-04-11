from pydantic import BaseModel, Field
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
