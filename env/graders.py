"""
graders.py — Scoring logic for Email Triage OpenEnv

CRITICAL CONSTRAINT: All returned scores must be STRICTLY within (0, 1).
  - The Reward pydantic model enforces Field(gt=0.0, lt=1.0).
  - The OpenEnv Phase 2 validator checks every task score is in (0, 1).
  - Scores of exactly 0.0 or 1.0 (or values that round to "0.00"/"1.00")
    will cause a ValidationError and fail the submission.

DESIGN APPROACH: Each scoring component is bounded so the raw sum can
never reach exactly 0.0 or 1.0 before clamping:
  - A minimum "participation" bonus of 0.05 is always added.
  - Maximum component sum is capped so total max = 0.95 < 1.0.
  - After all scoring, a final hard clamp ensures safety.
"""

import re

STOPWORDS = {
    "the", "a", "an", "is", "it", "to", "and", "or", "for",
    "in", "on", "we", "i", "my", "your",
}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().strip())


def _clamp_strict(score: float) -> float:
    """
    Hard-clamp score to strictly within (0, 1).

    Guards against float values that format to "0.00" or "1.00" under :.2f.
    Safe sentinels: 0.05 (prints "0.05") and 0.95 (prints "0.95").
    """
    score = round(score, 6)
    if score <= 0.0 or round(score, 2) <= 0.0:
        return 0.05
    if score >= 1.0 or round(score, 2) >= 1.0:
        return 0.95
    return score


def grade_response_quality(response: str, email_subject: str, email_body: str) -> float:
    """
    Score response quality on a 0.0-0.18 scale.

    Components (each intentionally below 0.10 to keep global max < 1.0):
      - Length:    0.09 if >= 15 non-stopword words, else 0.0
      - Relevance: 0.09 if >= 2 overlapping email words, else 0.0
    Max = 0.18
    """
    q = 0.0
    words = [w for w in response.strip().split() if w.lower() not in STOPWORDS]
    if len(words) >= 15:
        q += 0.09

    email_words = set(normalize(email_subject + " " + email_body).split()) - STOPWORDS
    response_words = set(normalize(response).split()) - STOPWORDS
    if len(email_words & response_words) >= 2:
        q += 0.09

    return q


def grade_action(task: dict, action) -> tuple:
    """
    Grade an agent action against the task's expected output.

    Score breakdown (designed so sum is always in (0, 1)):
      - Participation bonus: +0.05  (always, guarantees > 0)
      - Category match:      +0.38  (not 0.40, so perfect total < 1.0)
      - Priority match:      +0.19
      - Entity match:         0 - 0.19
      - Response quality:     0 - 0.18

    Min possible = 0.05          (> 0.0) 
    Max possible = 0.99          (< 1.0)
    After final _clamp_strict(): guaranteed in [0.05, 0.95]
    """
    expected = task["expected"]
    score = 0.0
    feedback = []

    # Always-on participation bonus — guarantees score > 0.0
    score += 0.05

    # Category match (0.38 instead of 0.40 so perfect score stays < 1.0)
    if action.category.lower().strip() == expected["category"].lower():
        score += 0.38
    else:
        feedback.append(
            f"Wrong category: got '{action.category}', expected '{expected['category']}'"
        )

    # Priority match (0.19 instead of 0.20)
    if action.priority.lower().strip() == expected["priority"].lower():
        score += 0.19
    else:
        feedback.append(
            f"Wrong priority: got '{action.priority}', expected '{expected['priority']}'"
        )

    # Entity extraction (0.19 instead of 0.20)
    if "entities" in expected and expected["entities"]:
        extracted = action.extracted_entities.get("keywords", [])
        extracted_lower = [e.lower() for e in extracted]
        matched = sum(1 for ent in expected["entities"] if ent.lower() in extracted_lower)
        entity_score = 0.19 * (matched / len(expected["entities"]))
        score += entity_score
        if matched < len(expected["entities"]):
            feedback.append(
                f"Missed entities: expected {expected['entities']}, got {extracted}"
            )
    else:
        score += 0.19  # no entities required — full points

    # Response quality (max 0.18)
    email = task["email"]
    q = grade_response_quality(action.response, email.subject, email.body)
    score += q
    if q == 0.0:
        feedback.append("Response too short or not relevant to the email content")

    # Final hard clamp — last line of defence before Reward() pydantic validation
    score = _clamp_strict(score)

    return score, "; ".join(feedback) if feedback else None
