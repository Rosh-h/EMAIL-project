"""
Baseline inference script for Email Triage OpenEnv.
Uses OpenAI API to run a model against the environment.
Reads API credentials from OPENAI_API_KEY environment variable.

NOTE: The canonical hackathon inference script is inference.py (repo root).
      This file is kept for backwards compatibility.
"""

import os
from openai import OpenAI
from env.environment import EmailTriageEnv
from env.models import Action

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

env = EmailTriageEnv(seed=42)

SYSTEM_PROMPT = """You are an expert email triage assistant. 
Given an email, you must respond in this exact JSON format with no extra text:
{
  "category": "<bug|billing|feature|spam>",
  "priority": "<low|medium|high>",
  "extracted_entities": {"keywords": ["keyword1", "keyword2"]},
  "response": "<a helpful reply to the email of at least 50 words>"
}"""

def run_episode(task_index: int = None) -> float:
    obs = env.reset()

    print(f"\n{'='*50}")
    print(f"EMAIL Subject: {obs.email.subject}")
    print(f"EMAIL Body:    {obs.email.body}")

    user_message = f"""Subject: {obs.email.subject}
Body: {obs.email.body}

Classify this email and provide a response."""

    try:
        completion = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=0
        )

        import json
        raw = completion.choices[0].message.content.strip()
        parsed = json.loads(raw)

        action = Action(
            category=parsed.get("category", "feature"),
            priority=parsed.get("priority", "medium"),
            extracted_entities=parsed.get("extracted_entities", {"keywords": []}),
            response=parsed.get("response", "")
        )

    except Exception as e:
        print(f"OpenAI/parse error: {e} — using fallback")
        action = Action(
            category="feature",
            priority="medium",
            extracted_entities={"keywords": []},
            response="Thank you for reaching out. We have received your message and will respond shortly."
        )

    _, reward, _, info = env.step(action)

    print(f"Category:  {action.category}  | Priority: {action.priority}")
    print(f"Keywords:  {action.extracted_entities.get('keywords', [])}")
    print(f"Response:  {action.response[:80]}...")
    print(f"Score:     {reward.score:.2f}")
    print(f"Feedback:  {reward.feedback or 'Perfect!'}")

    return reward.score


if __name__ == "__main__":
    print("Running OpenAI baseline on all 3 tasks...\n")

    scores = []
    for i in range(3):
        print(f"\n--- Episode {i+1} (Task: easy/medium/hard) ---")
        score = run_episode()
        scores.append(score)

    avg = sum(scores) / len(scores)

    print(f"\n{'='*50}")
    print(f"Individual Scores: {[round(s, 2) for s in scores]}")
    print(f"Average Score:     {avg:.2f}")
    print(f"{'='*50}")
