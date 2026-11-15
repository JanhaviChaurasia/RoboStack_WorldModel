"""Progress-aware, bounded visual-subgoal recovery.

Keeps the pretrained policy, world model, candidate generation,
prediction, and execution exactly as in GoalPlanningAgent.

Only changes the reference target during a bounded recovery period.
No privileged simulator state is used.
"""

from collections import deque

from assignment.training.planning.agent import GoalPlanningAgent


class ProgressAwareGoalPlanningAgent(GoalPlanningAgent):

    def __init__(
        self,
        *args,
        progress_window=40,
        min_progress=0.03,
        threshold_margin=1.25,
        recovery_blocks=10,
        recovery_cooldown=30,
        recovery_attempts=2,
        verbose=False,
        **kwargs,
    ):
        self.progress_window = int(progress_window)
        self.min_progress = float(min_progress)
        self.threshold_margin = float(threshold_margin)
        self.recovery_blocks = int(recovery_blocks)
        self.recovery_cooldown = int(recovery_cooldown)
        self.recovery_attempts = int(recovery_attempts)
        self.verbose = bool(verbose)

        if self.progress_window < 4 or self.progress_window % 2:
            raise ValueError("progress_window must be even and >=4")
        if self.recovery_blocks < 1:
            raise ValueError("recovery_blocks must be positive")

        super().__init__(*args, **kwargs)

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)

        self._decision = 0
        self._tracked_goal = None
        self._distances = deque(maxlen=self.progress_window)
        self._recovery_target = None
        self._recovery_left = 0
        self._cooldown_until = 0
        self._attempts = {}

        self.recovery_events = []

    def _log(self, event, **fields):
        item = {
            "decision": self._decision,
            "event": event,
            **fields,
        }
        self.recovery_events.append(item)

        if self.verbose:
            print(f"[PROGRESS_RECOVERY] {item}", flush=True)

    def goal_index(self, z):
        # Original goal advancement rule remains unchanged.
        index = super().goal_index(z)
        self._decision += 1

        if self._tracked_goal != index:
            if self._tracked_goal is not None:
                self._log(
                    "goal_advanced",
                    previous=int(self._tracked_goal),
                    current=int(index),
                )

            self._tracked_goal = index
            self._distances.clear()
            self._recovery_target = None
            self._recovery_left = 0

        # If recovery is active, temporarily use the next goal.
        # The underlying canonical index is NOT modified.
        if self._recovery_left > 0:
            target = self._recovery_target
            self._recovery_left -= 1

            if self._recovery_left == 0:
                self._log(
                    "recovery_completed",
                    original_goal=int(index),
                    alternate_goal=int(target),
                )
                self._recovery_target = None
                self._distances.clear()
                self._cooldown_until = (
                    self._decision + self.recovery_cooldown
                )

            return target

        distance = float(
            (z - self.goals[index]).square().sum().item()
        )

        threshold = float(
            (self.tau * self.gap[index]).item()
        )

        self._distances.append(distance)

        # Need a full observation window to diagnose stagnation.
        if len(self._distances) < self.progress_window:
            return index

        # Do not trigger during cooldown or at the last goal.
        if self._decision < self._cooldown_until:
            return index

        if index >= len(self.goals) - 1:
            return index

        if self._attempts.get(index, 0) >= self.recovery_attempts:
            return index

        distances = list(self._distances)
        half = len(distances) // 2

        earlier_best = min(distances[:half])
        recent_best = min(distances[half:])

        progress = (
            (earlier_best - recent_best)
            / max(earlier_best, 1e-8)
        )

        far_from_goal = (
            distance > self.threshold_margin * max(threshold, 1e-8)
        )

        stagnant = progress < self.min_progress

        if not (stagnant and far_from_goal):
            return index

        # Bounded forward lookahead, not permanent goal skipping.
        target = index + 1

        self._attempts[index] = self._attempts.get(index, 0) + 1
        self._recovery_target = target
        self._recovery_left = self.recovery_blocks - 1

        self._log(
            "recovery_started",
            original_goal=int(index),
            alternate_goal=int(target),
            distance=distance,
            threshold=threshold,
            window_progress=progress,
            attempt=self._attempts[index],
        )

        # A one-block recovery completes immediately.
        if self._recovery_left == 0:
            self._log(
                "recovery_completed",
                original_goal=int(index),
                alternate_goal=int(target),
            )
            self._recovery_target = None
            self._distances.clear()
            self._cooldown_until = (
                self._decision + self.recovery_cooldown
            )

        return target
