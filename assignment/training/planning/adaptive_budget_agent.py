"""Stagnation-triggered candidate budgeting for frozen visual MPC."""

from assignment.training.planning.agent import GoalPlanningAgent


class AdaptiveBudgetGoalPlanningAgent(GoalPlanningAgent):
    def __init__(
        self,
        *args,
        base_candidates=16,
        recovery_candidates=32,
        stall_blocks=12,
        **kwargs,
    ):
        kwargs.pop("candidates", None)
        super().__init__(
            *args,
            candidates=base_candidates,
            **kwargs,
        )

        self.base_candidates = int(base_candidates)
        self.recovery_candidates = int(recovery_candidates)
        self.stall_blocks = int(stall_blocks)

        if self.stall_blocks < 1:
            raise ValueError("stall_blocks must be >= 1")

        self._reset_budget()

    def _reset_budget(self):
        self.candidates = getattr(self, "base_candidates", 16)
        self._last_goal = None
        self._stagnant_blocks = 0
        self._decision = 0
        self._expanded = False
        self.budget_events = []

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self._reset_budget()

    def goal_index(self, z):
        previous = self.index
        goal = super().goal_index(z)

        self._decision += 1

        if self._last_goal is None or goal != self._last_goal:
            self._stagnant_blocks = 0
        else:
            self._stagnant_blocks += 1

        self._last_goal = goal

        should_expand = (
            self._stagnant_blocks >= self.stall_blocks
            and goal < len(self.goals) - 1
        )

        self.candidates = (
            self.recovery_candidates
            if should_expand
            else self.base_candidates
        )

        if should_expand != self._expanded:
            event = {
                "decision": self._decision,
                "goal": int(goal),
                "stagnant_blocks": self._stagnant_blocks,
                "candidates": self.candidates,
            }
            self.budget_events.append(event)

            print(
                f"[ADAPTIVE_BUDGET] "
                f"decision={self._decision} "
                f"goal={goal} "
                f"candidates={self.candidates} "
                f"stagnant={self._stagnant_blocks}",
                flush=True,
            )

        self._expanded = should_expand
        return goal
