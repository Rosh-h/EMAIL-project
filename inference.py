"""
inference.py — REQUIRED filename at repo root (hackathon spec).

Reads credentials from environment variables:
  OPENAI_API_KEY  — OpenAI API key (functional requirements spec)
  API_BASE_URL    — LLM API base URL (pre-submission checklist spec)
  MODEL_NAME      — model identifier
  HF_TOKEN        — HF / alternative API key

Priority: OPENAI_API_KEY > HF_TOKEN
"""

import os
import json
from openai import OpenAI
from env.environment import EmailTriageEnv
from env.models import Action

# ── Credentials — support both specs ─────────────────────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
HF_TOKEN       = os.environ.get("HF_TOKEN", "")
API_BASE_URL   = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME     = os.environ.get("MODEL_NAME", "gpt-3.5-turbo")

# OPENAI_API_KEY takes priority, fall back to HF_TOKEN
API_KEY = OPENAI_API_KEY or HF_TOKEN

client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

env = EmailTriageEnv(seed=42)

SYSTEM_PROMPT = """You are an expert email triage assistant.
Respond ONLY with valid JSON — no markdown, no extra text:
{
  "category": "<bug|billing|feature|spam>",
  "priority": "<low|medium|high>",
  "extracted_entities": {"keywords": ["keyword1", "keyword2"]},
  "response": "<helpful reply, minimum 50 words>"
}"""


def run_episode(task_name: str, episode_num: int) -> float:
    obs = env.reset()

    # ── Required structured output: START block ───────────────────────────────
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
        # Strip accidental markdown code fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        action = Action(
            category=parsed.get("category", "feature"),
            priority=parsed.get("priority", "medium"),
            extracted_entities=parsed.get("extracted_entities", {"keywords": []}),
            response=parsed.get("response", ""),
        )

    except Exception as e:
        print(f"[STEP] step=1 reward=0.0 info=api_error", flush=True)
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

    # ── Required structured output: STEP block ────────────────────────────────
    print(
        f"[STEP] step=1 reward={reward.score:.4f} "
        f"category={action.category} priority={action.priority}",
        flush=True,
    )

    # ── Required structured output: END block ─────────────────────────────────
    print(f"[END] task={task_name} score={reward.score:.4f} steps=1", flush=True)

    return reward.score


if __name__ == "__main__":
    print("=== Email Triage — inference.py ===", flush=True)
    print(f"API_BASE_URL   : {API_BASE_URL}", flush=True)
    print(f"MODEL_NAME     : {MODEL_NAME}", flush=True)
    print(f"OPENAI_API_KEY : {'SET' if OPENAI_API_KEY else 'not set'}", flush=True)
    print(f"HF_TOKEN       : {'SET' if HF_TOKEN else 'not set'}", flush=True)
    print(f"Using key from : {'OPENAI_API_KEY' if OPENAI_API_KEY else 'HF_TOKEN'}", flush=True)

    if not API_KEY:
        print("\nERROR: Set OPENAI_API_KEY or HF_TOKEN before running.", flush=True)
        exit(1)

    task_names = ["email_triage_easy", "email_triage_medium", "email_triage_hard"]
    scores = []

    for i in range(3):
        task_name = task_names[i]
        print(f"\n--- Episode {i + 1} / 3 ---", flush=True)
        score = run_episode(task_name, i + 1)
        scores.append(score)

    avg = sum(scores) / len(scores)
    print(f"\n{'='*50}", flush=True)
    print(f"Scores  : {[round(s, 2) for s in scores]}", flush=True)
    print(f"Average : {avg:.2f}", flush=True)
    print(f"{'='*50}", flush=True)