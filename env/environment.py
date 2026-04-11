import random
from env.models import Observation, Action, Reward
from env.tasks import TASKS
from env.graders import grade_action

class EmailTriageEnv:

    def __init__(self, seed: int = 42):
        random.seed(seed)
        self.current_task = None
        self.step_count = 0

    def reset(self):
        self.current_task = random.choice(TASKS)
        self.step_count = 0
        return Observation(
            email=self.current_task["email"],
            step_count=self.step_count
        )

    def step(self, action: Action):
        self.step_count += 1
        score, feedback = grade_action(self.current_task, action)

        # Extra safety: ensure score is strictly within (0, 1) before
        # passing to Reward which now enforces gt=0.0, lt=1.0
        if score <= 0.0:
            score = 0.05
        elif score >= 1.0:
            score = 0.95

        done = True
        return (
            Observation(
                email=self.current_task["email"],
                step_count=self.step_count
            ),
            Reward(score=score, feedback=feedback),
            done,
            {"task_id": self.current_task["id"]}
        )

    def state(self):
        return {
            "task_id": self.current_task["id"],
            "step_count": self.step_count
        }
