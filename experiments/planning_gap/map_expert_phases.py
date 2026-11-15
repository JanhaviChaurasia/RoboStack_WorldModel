"""Map successful expert phases onto JEPA reference-goal indices.

Replay controller.action() at EVERY simulator step.
Use recorded actions for physics and verify deterministic agreement.
"""

from collections import defaultdict

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.scripted import ScriptedStackPolicy
from assignment.training.planning.evaluate import scene_goal_frames
from experiments.candidate_audit.two_phase import GOALS, create_agent
from experiments.planning_gap.diagnose import collect, encode


SCENES = [100035, 100164, 100175]


@torch.no_grad()
def goal_indices(agent, frames, scene):
    z = encode(agent, frames)

    goal_frames, initial = scene_goal_frames(GOALS, scene)

    goals = encode(agent, np.asarray(goal_frames))
    z0 = encode(agent, np.asarray(initial)[None])[0]

    previous = torch.cat([z0[None], goals[:-1]])
    gap = (goals - previous).square().sum(-1)

    indices = []
    index = 0

    for current in z:
        while (
            index < len(goals) - 1
            and (current - goals[index]).square().sum()
            < 0.25 * gap[index]
        ):
            index += 1

        indices.append(index)

    return indices, len(goals)


def map_scene(agent, scene):
    frames, recorded_actions, counts = collect(scene)

    indices, n_goals = goal_indices(agent, frames, scene)

    env = VariedBoxEnv(
        seed=scene,
        resolution=128,
        time_limit=180.,
    )

    policy = ScriptedStackPolicy(
        env,
        mode="nominal",
        seed=scene,
        recovery=False,
    )

    labels = []
    max_action_error = 0.0

    try:
        for block in recorded_actions:
            for recorded_action in block:
                # CRITICAL: advance policy state at every control step.
                predicted_action, label = policy.action(
                    env, env.elapsed_steps
                )

                if predicted_action is None:
                    raise RuntimeError(
                        f"Policy stopped unexpectedly at "
                        f"step {env.elapsed_steps}"
                    )

                error = float(np.max(np.abs(
                    np.asarray(predicted_action)
                    - recorded_action
                )))

                max_action_error = max(
                    max_action_error, error
                )

                labels.append(label)

                # Replay the actual saved successful action.
                env.step(recorded_action)

        print(f"\n===== SCENE {scene} =====")
        print("Reference goals:", n_goals)
        print("Replayed control steps:", len(labels))
        print("Maximum action replay error:",
              f"{max_action_error:.8f}")

        if max_action_error > 1e-4:
            raise RuntimeError(
                "Controller replay disagrees with recorded "
                "actions. Phase labels cannot be trusted."
            )

        last_label = None
        phase_goals = defaultdict(list)

        for step, label in enumerate(labels):
            block = step // 5
            goal = indices[block]
            count = int(counts[block])

            phase = label.rsplit("/", 1)[-1]
            phase_goals[phase].append(goal)

            if label != last_label:
                print(
                    f"step={step:4d} "
                    f"phase={label:28s} "
                    f"goal={goal:2d} "
                    f"stable_boxes={count}"
                )
                last_label = label

        print("\nReference-goal ranges by phase:")

        for phase, values in phase_goals.items():
            print(
                f"  {phase:14s} "
                f"{min(values):2d}..{max(values):2d}"
            )

    finally:
        env.close()


def main():
    torch.set_num_threads(1)

    agent = create_agent()
    agent.encoder.eval()

    for scene in SCENES:
        map_scene(agent, scene)


if __name__ == "__main__":
    main()
