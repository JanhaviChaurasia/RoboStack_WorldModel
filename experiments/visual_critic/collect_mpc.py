"""Collect RGB and task labels from the original frozen MPC planner."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import scene_goal_frames


POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WM = "checkpoints/jepa/smwm-c3/model.pt"
GOALS = "dataset/goals/scripted-val300-every80/goals.npz"
BASELINE = Path("experiments/overnight_baseline_300")

HELD_OUT_AUDIT = {100035, 100060, 100085}


def baseline_scenes():
    for path in BASELINE.glob("*.json"):
        d = json.loads(path.read_text())
        if d.get("sample_seed") == 0:
            return sorted(e["scene_seed"] for e in d["episodes"])
    raise RuntimeError("Baseline seed-0 report missing")


def collect(agent, scene, out, horizon):
    path = out / f"scene{scene}.npz"

    if path.exists():
        print(f"[SKIP] {scene}: already saved", flush=True)
        return

    goal_frames, init_frame = scene_goal_frames(GOALS, scene)
    agent.reset(goal_frames, init_frame, scene)

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=horizon,
            terminate_on_ground=False,
        ),
        scene,
    )
    env.reset(("init", scene))
    env.env.resolution = 128

    frames = []
    heights = []
    counts = []
    steps = []
    goal_indices = []

    peak = 0
    info = {}

    try:
        for step in range(horizon):
            if step % STRIDE == 0:
                sim = env.env

                rgb = np.stack(
                    list(sim.render()), axis=0
                )
                assert rgb.shape == (2, 128, 128, 3)

                score = sim.score(window=31)

                # Store observations before choosing the next action.
                frames.append(rgb)
                heights.append(float(score["height_m"]))
                counts.append(int(score["object_count"]))
                steps.append(step)

                tiled = np.concatenate(
                    [rgb[0], rgb[1]], axis=1
                )
                block = agent.step(tiled)

                goal_indices.append(int(agent.index))

            _, _, terminated, truncated, info = env.step(
                block[step % STRIDE]
            )

            peak = max(peak, int(info["placed"]))

            if terminated or truncated:
                break

        np.savez_compressed(
            path,
            rgb=np.stack(frames).astype(np.uint8),
            height=np.asarray(heights, np.float32),
            count=np.asarray(counts, np.int64),
            steps=np.asarray(steps, np.int32),
            goal_index=np.asarray(goal_indices, np.int16),
            scene=np.asarray(scene, np.int32),
        )

        print(
            f"[SAVED] scene={scene} "
            f"frames={len(frames)} "
            f"peak={peak} "
            f"final={info.get('count', -1)} "
            f"stable_nonzero={np.mean(np.asarray(heights)>0):.3f} "
            f"max_height={max(heights):.3f}",
            flush=True,
        )

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=1795)
    parser.add_argument(
        "--out", type=Path,
        default=Path(
            "experiments/visual_critic/onpolicy"
        ),
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    # Development scenes only. Exclude the counterfactual audit scenes.
    candidates = [
        s for s in baseline_scenes()[:50]
        if s not in HELD_OUT_AUDIT
    ]

    selected = candidates[:args.n]
    assert len(selected) == args.n

    print("Selected scenes:", selected, flush=True)

    agent = GoalPlanningAgent(
        POLICY,
        device="cuda",
        world_model=WM,
        candidates=16,
        generate=16,
        execute=1,
        tau=0.25,
    )

    for scene in selected:
        collect(agent, scene, args.out, args.horizon)


if __name__ == "__main__":
    main()
