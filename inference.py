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


def run_episode() -> float:
    obs = env.reset()

    print(f"\n{'='*50}")
    print(f"Subject : {obs.email.subject}")
    print(f"Body    : {obs.email.body}")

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
        print(f"API/parse error: {e} — using fallback")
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

    print(f"Category : {action.category}  |  Priority : {action.priority}")
    print(f"Keywords : {action.extracted_entities.get('keywords', [])}")
    print(f"Response : {action.response[:80]}...")
    print(f"Score    : {reward.score:.2f}")
    print(f"Feedback : {reward.feedback or 'Perfect!'}")

    return reward.score


if __name__ == "__main__":
    print("=== Email Triage — inference.py ===")
    print(f"API_BASE_URL   : {API_BASE_URL}")
    print(f"MODEL_NAME     : {MODEL_NAME}")
    print(f"OPENAI_API_KEY : {'SET' if OPENAI_API_KEY else 'not set'}")
    print(f"HF_TOKEN       : {'SET' if HF_TOKEN else 'not set'}")
    print(f"Using key from : {'OPENAI_API_KEY' if OPENAI_API_KEY else 'HF_TOKEN'}")

    if not API_KEY:
        print("\nERROR: Set OPENAI_API_KEY or HF_TOKEN before running.")
        exit(1)

    scores = []
    for i in range(3):
        print(f"\n--- Episode {i + 1} / 3 ---")
        scores.append(run_episode())

    avg = sum(scores) / len(scores)
    print(f"\n{'='*50}")
    print(f"Scores  : {[round(s, 2) for s in scores]}")
    print(f"Average : {avg:.2f}")
    print(f"{'='*50}")