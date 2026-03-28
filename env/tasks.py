from env.models import Email

TASKS = [
    {
        "id": "easy_1",
        "email": Email(
            id="1",
            subject="App crashing on login",
            body="The app crashes every time I try to log in."
        ),
        "expected": {
            "category": "bug",
            "priority": "high"
        }
    },
    {
        "id": "medium_1",
        "email": Email(
            id="2",
            subject="Refund request",
            body="I was charged twice for my subscription. Please refund."
        ),
        "expected": {
            "category": "billing",
            "priority": "high",
            "entities": ["refund"]
        }
    },
    {
        "id": "hard_1",
        "email": Email(
            id="3",
            subject="Feature suggestion",
            body="Would love dark mode and better dashboard analytics."
        ),
        "expected": {
            "category": "feature",
            "priority": "medium",
            "entities": ["dark mode", "analytics"]
        }
    }
]
