"""
server.py — FastAPI server exposing OpenEnv REST endpoints.

The hackathon validator calls:
  POST /reset  → returns observation JSON (200)
  POST /step   → returns step result with reward score strictly in (0, 1)
  GET  /state  → returns current task state

Runs on port 8000 alongside Streamlit (port 7860).
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from typing import Dict, Any

from env.environment import EmailTriageEnv
from env.models import Action
from env.graders import _clamp_strict

app = FastAPI(title="Email Triage OpenEnv", version="1.0")

# One shared env instance; pre-initialised so /state never crashes before /reset
_env = EmailTriageEnv()
_env.reset()


def _obs_to_dict(obs) -> dict:
    return {
        "email": {
            "id": obs.email.id,
            "subject": obs.email.subject,
            "body": obs.email.body,
        },
        "step_count": obs.step_count,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/reset")
def reset():
    obs = _env.reset()
    return JSONResponse(content=_obs_to_dict(obs))


class StepRequest(BaseModel):
    category: str = "feature"
    priority: str = "medium"
    extracted_entities: Dict[str, Any] = {"keywords": []}
    response: str = "Thank you for contacting us. Our team will review your request and respond within 24 hours with a detailed update."


@app.post("/step")
def step(req: StepRequest):
    action = Action(
        category=req.category,
        priority=req.priority,
        extracted_entities=req.extracted_entities,
        response=req.response,
    )
    try:
        obs, reward, done, info = _env.step(action)
        # Triple-check score is in (0,1) before serialising to JSON
        safe_score = _clamp_strict(reward.score)
        return JSONResponse(content={
            "observation": _obs_to_dict(obs),
            "reward": {"score": safe_score, "feedback": reward.feedback},
            "done": done,
            "info": info,
        })
    except ValidationError as e:
        # Should never happen after clamping, but handle gracefully just in case
        return JSONResponse(
            status_code=200,  # return 200 with a safe fallback score
            content={
                "observation": _obs_to_dict(_env.reset()),
                "reward": {"score": 0.05, "feedback": f"Grading error: {str(e)[:120]}"},
                "done": True,
                "info": {"error": "validation_error"},
            },
        )


@app.get("/state")
def state():
    return JSONResponse(content=_env.state())


@app.get("/health")
def health():
    return {"status": "ok"}
