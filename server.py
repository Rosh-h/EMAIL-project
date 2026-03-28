"""
FastAPI server exposing OpenEnv REST endpoints.
The hackathon validator does:  POST /reset  →  must return 200 with observation JSON
Also checks:                   POST /step   and  GET /state
Runs on port 8000 alongside Streamlit (port 7860).
"""

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Dict, Any

from env.environment import EmailTriageEnv
from env.models import Action

app = FastAPI(title="Email Triage OpenEnv", version="1.0")

# One shared env instance for the REST API
_env = EmailTriageEnv()
# Initialise so /state never crashes before /reset is called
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


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/reset")
def reset():
    obs = _env.reset()
    return JSONResponse(content=_obs_to_dict(obs))


class StepRequest(BaseModel):
    category: str = "feature"
    priority: str = "medium"
    extracted_entities: Dict[str, Any] = {"keywords": []}
    response: str = ""


@app.post("/step")
def step(req: StepRequest):
    action = Action(
        category=req.category,
        priority=req.priority,
        extracted_entities=req.extracted_entities,
        response=req.response,
    )
    obs, reward, done, info = _env.step(action)
    return JSONResponse(content={
        "observation": _obs_to_dict(obs),
        "reward": {"score": reward.score, "feedback": reward.feedback},
        "done": done,
        "info": info,
    })


@app.get("/state")
def state():
    return JSONResponse(content=_env.state())


@app.get("/health")
def health():
    return {"status": "ok"}
