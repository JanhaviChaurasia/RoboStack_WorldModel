"""Goal MPC using independent and flow-refined diffusion proposals."""

import torch

from assignment.training.planning.agent import GoalPlanningAgent
from experiments.candidate_audit.flow_refinement import refine_actions


class FlowRefinedGoalPlanningAgent(GoalPlanningAgent):
    def __init__(
        self,
        *args,
        refinement_noise=0.35,
        refinement_steps=10,
        **kwargs,
    ):
        if "candidates" in kwargs and kwargs["candidates"] != 32:
            raise ValueError(
                "Flow-refined planner requires candidates=32"
            )

        kwargs["candidates"] = 32
        super().__init__(*args, **kwargs)

        self.refinement_noise = float(refinement_noise)
        self.refinement_steps = int(refinement_steps)

    @torch.no_grad()
    def step(self, frame):
        policy = self.policy
        original_sample = policy.sample

        def sample_with_refinement(
            context,
            steps=None,
            n_steps=10,
            lag=0,
            generator=None,
        ):
            if len(context) != 32:
                raise ValueError(
                    f"Expected 32 candidate contexts, got {len(context)}"
                )

            # Original 16 trajectories, generated with the
            # standard frozen diffusion sampler.
            initial = original_sample(
                context[:16],
                steps=steps,
                n_steps=n_steps,
                lag=lag,
                generator=generator,
            )

            # Another 16 proposals derived from the same
            # conditional policy via partial re-noising.
            refined = refine_actions(
                policy=policy,
                context=context[:16],
                initial_actions=initial,
                noise_level=self.refinement_noise,
                n_steps=self.refinement_steps,
                generator=generator,
            )

            return torch.cat([initial, refined], dim=0)

        # Reuse the entire baseline GoalPlanningAgent.step
        # implementation, changing only candidate generation.
        policy.sample = sample_with_refinement

        try:
            return super().step(frame)
        finally:
            policy.sample = original_sample
