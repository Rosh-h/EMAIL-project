"""
environment.py — EmailTriageEnv OpenEnv environment

The step() method double-clamps the score to ensure Reward(score=...) always
receives a value strictly within (0, 1), as required by pydantic Field(gt=0.0, lt=1.0).
"""

import random
from env.models import Observation, Action, Reward
from env.tasks import TASKS
from env.graders import grade_action, _clamp_strict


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
            step_count=self.step_count,
        )

    def step(self, action: Action):
        self.step_count += 1

        # grade_action already clamps, but we clamp again defensively
        score, feedback = grade_action(self.current_task, action)
        score = _clamp_strict(score)  # second clamp — belt and suspenders

        done = True
        return (
            Observation(
                email=self.current_task["email"],
                step_count=self.step_count,
            ),
            Reward(score=score, feedback=feedback),
            done,
            {"task_id": self.current_task["id"]},
        )

    def state(self):
        return {
            "task_id": self.current_task["id"],
            "step_count": self.step_count,
        }
