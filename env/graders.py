import re

STOPWORDS = {"the", "a", "an", "is", "it", "to", "and", "or", "for", "in", "on", "we", "i", "my", "your"}

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower().strip())

def keyword_overlap(response: str, expected_keywords: list) -> float:
    """Check how many expected keywords appear in the response."""
    if not expected_keywords:
        return 1.0
    resp_lower = response.lower()
    matches = sum(1 for kw in expected_keywords if kw.lower() in resp_lower)
    return matches / len(expected_keywords)

def grade_response_quality(response: str, email_subject: str, email_body: str) -> tuple:
    """
    Deterministic response quality grader (20% of score).
    Checks: length, relevance, professionalism.
    """
    score = 0.0
    feedback = []

    words = [w for w in response.strip().split() if w.lower() not in STOPWORDS]

    # Length check — must be at least 15 meaningful words
    if len(words) >= 15:
        score += 0.1
    else:
        feedback.append("Response too short (need 15+ meaningful words)")

    # Relevance — response must reference at least one word from subject/body
    email_words = set(normalize(email_subject + " " + email_body).split()) - STOPWORDS
    response_words = set(normalize(response).split()) - STOPWORDS
    overlap = len(email_words & response_words)
    if overlap >= 2:
        score += 0.1
    else:
        feedback.append("Response not relevant to the email content")

    return score, feedback


def grade_action(task, action) -> tuple:
    expected = task["expected"]
    score = 0.0
    feedback = []

    # --- Category (40%) ---
    if action.category.lower().strip() == expected["category"].lower():
        score += 0.4
    else:
        feedback.append(f"Wrong category: got '{action.category}', expected '{expected['category']}'")

    # --- Priority (20%) ---
    if action.priority.lower().strip() == expected["priority"].lower():
        score += 0.2
    else:
        feedback.append(f"Wrong priority: got '{action.priority}', expected '{expected['priority']}'")

    # --- Entity extraction (20%) ---
    if "entities" in expected and expected["entities"]:
        extracted = action.extracted_entities.get("keywords", [])
        extracted_lower = [e.lower() for e in extracted]
        matched = sum(1 for ent in expected["entities"] if ent.lower() in extracted_lower)
        entity_score = 0.2 * (matched / len(expected["entities"]))
        score += entity_score
        if entity_score < 0.2:
            feedback.append(f"Missed entities: expected {expected['entities']}, got {extracted}")
    else:
        # No entities required — give full marks
        score += 0.2

    # --- Response quality (20%) ---
    email = task["email"]
    q_score, q_feedback = grade_response_quality(
        action.response,
        email.subject,
        email.body
    )
    score += q_score
    feedback.extend(q_feedback)

    # --- Clamp strictly within (0, 1) ---
    # IMPORTANT: must use values that are ALSO safe after :.2f formatting
    # 0.9999 formats to "1.00" which parses back to 1.0 and FAILS validation
    # 0.0001 formats to "0.00" which parses back to 0.0 and FAILS validation
    # So we use 0.95 and 0.05 which format safely to "0.95" and "0.05"
    score = round(score, 4)
    if score <= 0.0:
        score = 0.05
    elif score >= 1.0:
        score = 0.95

    return score, "; ".join(feedback) if feedback else None
