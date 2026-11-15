"""Visual-progress-guarded MPC with sustained-collapse recovery."""

from collections import deque
from pathlib import Path

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent


class RecoveryGoalPlanningAgent(GoalPlanningAgent):
    def __init__(
        self,
        *args,
        critic_path="experiments/visual_critic/adapted/single.pt",
        confirmation_blocks=10,
        goals_per_stage=4,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        from experiments.visual_critic.train_temporal import (
            StabilityCritic,
        )

        checkpoint = torch.load(
            critic_path,
            map_location="cpu",
            weights_only=True,
        )

        self.critic = StabilityCritic(192).to(self.device)
        self.critic.load_state_dict(checkpoint["state_dict"])
        self.critic.eval()

        self.critic_mean = checkpoint[
            "feature_mean"
        ].to(self.device)

        self.critic_std = checkpoint[
            "feature_std"
        ].to(self.device)

        self.confirmation_blocks = confirmation_blocks
        self.goals_per_stage = goals_per_stage

        self.prediction_history = deque(
            maxlen=confirmation_blocks
        )

        self.confirmed_count = 0
        self.best_confirmed_count = 0
        self.collapse_events = []
        self.block_number = 0

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(
            goal_frames=goal_frames,
            init_frame=init_frame,
            seed=seed,
        )

        self.prediction_history = deque(
            maxlen=getattr(self, "confirmation_blocks", 10)
        )
        self.confirmed_count = 0
        self.best_confirmed_count = 0
        self.collapse_events = []
        self.block_number = 0

    @torch.no_grad()
    def _visual_count(self, z):
        x = (
            (z[None] - self.critic_mean)
            / self.critic_std
        )

        logits, presence, _, _ = self.critic(x)

        probability = float(
            torch.sigmoid(presence)[0]
        )

        if probability < 0.5:
            return 0

        # Only predict positive counts when presence is supported.
        return int(logits[0, 1:].argmax()) + 1

    @torch.no_grad()
    def goal_index(self, z):
        count = self._visual_count(z)
        self.prediction_history.append(count)
        self.block_number += 1

        if len(self.prediction_history) == self.confirmation_blocks:
            values = np.asarray(self.prediction_history)
            low = int(np.quantile(values, 0.25))
            high = int(np.quantile(values, 0.75))

            # Confirm an increase only when most observations agree.
            if low > self.confirmed_count:
                self.confirmed_count = low
                self.best_confirmed_count = max(
                    self.best_confirmed_count,
                    low,
                )

            # Confirm a decrease only after sustained evidence.
            elif high < self.confirmed_count:
                previous = self.confirmed_count
                self.confirmed_count = high

                target = min(
                    len(self.goals) - 1,
                    self.goals_per_stage * high,
                )

                if target < self.index:
                    self.collapse_events.append({
                        "block": self.block_number,
                        "previous_count": previous,
                        "new_count": high,
                        "previous_goal": self.index,
                        "new_goal": target,
                    })

                    print(
                        "[RECOVERY] "
                        f"block={self.block_number} "
                        f"count={previous}->{high} "
                        f"goal={self.index}->{target}",
                        flush=True,
                    )

                    self.index = target

        # Allow the next placement's subgoals, but do not advance
        # indefinitely without evidence of corresponding progress.
        ceiling = min(
            len(self.goals) - 1,
            self.goals_per_stage * (
                self.confirmed_count + 1
            ),
        )

        while (
            self.index < ceiling
            and self.index < len(self.goals) - 1
            and (
                (z - self.goals[self.index])
                .square()
                .sum()
                < self.tau * self.gap[self.index]
            )
        ):
            self.index += 1

        return self.index
