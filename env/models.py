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
    score: float = Field(ge=0.0, le=1.0)
    feedback: Optional[str] = None
