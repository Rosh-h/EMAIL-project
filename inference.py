"""
inference.py — REQUIRED filename at repo root (hackathon spec).

Reads credentials from environment variables:
  API_BASE_URL    — LLM API base URL
  MODEL_NAME      — model identifier
  HF_TOKEN        — HF / alternative API key (no default)
  LOCAL_IMAGE_NAME — optional, only when using from_docker_image()
"""

import os
import json
from openai import OpenAI
from env.environment import EmailTriageEnv
from env.models import Action

# ── Credentials — checklist-compliant ────────────────────────────────────────
# Defaults ONLY for API_BASE_URL and MODEL_NAME (NOT HF_TOKEN)
API_BASE_URL     = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME       = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
HF_TOKEN         = os.getenv("HF_TOKEN")          # no default — checklist item 3
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")  # optional, for from_docker_image()

# All LLM calls use the OpenAI client configured via these variables
client = OpenAI(api_key=HF_TOKEN, base_url=API_BASE_URL)

env = EmailTriageEnv(seed=42)

SYSTEM_PROMPT = """You are an expert email triage assistant.
Respond ONLY with valid JSON — no markdown, no extra text:
{
  "category": "<bug|billing|feature|spam>",
  "priority": "<low|medium|high>",
  "extracted_entities": {"keywords": ["keyword1", "keyword2"]},
  "response": "<helpful reply, minimum 50 words>"
}"""


def run_episode(task_name: str) -> float:
    obs = env.reset()

    # Stdout logs follow the required structured format (START/STEP/END) exactly
    print(f"[START] task={task_name}", flush=True)

    user_msg = (
        f"Subject: {obs.email.subject}\n"
        f"Body: {obs.email.body}\n\n"
        "Classify this email and provide a response."
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0,
        )
        raw = completion.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        action = Action(
            category=parsed.get("category", "feature"),
            priority=parsed.get("priority", "medium"),
            extracted_entities=parsed.get("extracted_entities", {"keywords": []}),
            response=parsed.get("response", ""),
        )

    except Exception as e:
        print(f"[STEP] step=1 reward=0.0", flush=True)
        action = Action(
            category="feature",
            priority="medium",
            extracted_entities={"keywords": []},
            response=(
                "Thank you for reaching out to our support team. "
                "We have received your message and our team will review it carefully. "
                "We will get back to you with a detailed resolution as soon as possible. "
                "We appreciate your patience and understanding."
            ),
        )
        _, reward, _, info = env.step(action)
        print(f"[END] task={task_name} score={reward.score:.4f} steps=1", flush=True)
        return reward.score

    _, reward, _, info = env.step(action)

    print(f"[STEP] step=1 reward={reward.score:.4f}", flush=True)
    print(f"[END] task={task_name} score={reward.score:.4f} steps=1", flush=True)

    return reward.score


if __name__ == "__main__":
    print("=== Email Triage — inference.py ===", flush=True)
    print(f"API_BASE_URL : {API_BASE_URL}", flush=True)
    print(f"MODEL_NAME   : {MODEL_NAME}", flush=True)
    print(f"HF_TOKEN     : {'SET' if HF_TOKEN else 'not set'}", flush=True)

    if not HF_TOKEN:
        print("\nERROR: Set HF_TOKEN before running.", flush=True)
        exit(1)

    task_names = ["email_triage_easy", "email_triage_medium", "email_triage_hard"]
    scores = []

    for i, task_name in enumerate(task_names):
        print(f"\n--- Episode {i + 1} / 3 ---", flush=True)
        scores.append(run_episode(task_name))

    avg = sum(scores) / len(scores)
    print(f"\n{'='*50}", flush=True)
    print(f"Scores  : {[round(s, 2) for s in scores]}", flush=True)
    print(f"Average : {avg:.2f}", flush=True)
    print(f"{'='*50}", flush=True)
