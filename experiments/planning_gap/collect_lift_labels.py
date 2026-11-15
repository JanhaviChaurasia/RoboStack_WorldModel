"""Replay frozen RGB-MPC and save physical labels for offline analysis.

Privileged measurements are NEVER passed to the planner.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.signals import row_lifted
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import scene_goal_frames
from experiments.visual_critic.collect_mpc import POLICY, WM, GOALS

OUT = Path("experiments/planning_gap/onpolicy_physics")
RGB_ROOT = Path("experiments/visual_critic/onpolicy")


def replay(agent, scene):
    with np.load(RGB_ROOT / f"scene{scene}.npz") as d:
        saved_rgb = d["rgb"].copy()
        saved_goals = d["goal_index"].copy()
        saved_steps = d["steps"].copy()

    goals, initial = scene_goal_frames(GOALS, scene)
    agent.reset(goals, initial, scene)

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=1795,
            terminate_on_ground=False,
        ),
        scene,
    )
    env.reset(("init", scene))
    env.env.resolution = 128

    records = []
    image_mismatches = 0
    goal_mismatches = 0
    observations = 0
    replay_rgb = []
    mismatch_details = []

    try:
        for step in range(1795):
            sim = env.env

            if step % STRIDE == 0:
                block_index = step // STRIDE

                rgb = np.stack(list(sim.render()), axis=0)
                replay_rgb.append(rgb.copy())
                tiled = np.concatenate([rgb[0], rgb[1]], axis=1)

                block = agent.step(tiled)

                if block_index < len(saved_rgb):
                    if not np.array_equal(
                        rgb, saved_rgb[block_index]
                    ):
                        image_mismatches += 1
                        delta = np.abs(
                            rgb.astype(np.int16)
                            - saved_rgb[block_index].astype(np.int16)
                        )
                        mismatch_details.append({
                            "step": step,
                            "changed_fraction": float(np.mean(delta > 0)),
                            "mean_abs_pixel_error": float(delta.mean()),
                            "max_abs_pixel_error": int(delta.max()),
                        })

                    if int(agent.index) != int(
                        saved_goals[block_index]
                    ):
                        goal_mismatches += 1

                    assert step == int(
                        saved_steps[block_index]
                    )

                observations += 1

            _, _, terminated, truncated, info = env.step(
                block[step % STRIDE]
            )

            truth = sim.privileged()
            pose = np.asarray(truth["object_pose"])
            hand = np.asarray(
                truth["object_hand_contacts"]
            )
            table = np.asarray(
                truth["object_table_contacts"]
            )
            ground = np.asarray(
                truth["object_ground_contacts"]
            )

            lifted = np.asarray(
                row_lifted(sim.history[-1])
            )

            records.append({
                "step": step + 1,
                "object_z": pose[:, 2].copy(),
                "object_xy": pose[:, :2].copy(),
                "hand_contacts": hand.copy(),
                "table_contacts": table.copy(),
                "ground_contacts": ground.copy(),
                "lifted": lifted.astype(np.int8).copy(),
                "stable_count": int(
                    sim.score(window=31)["object_count"]
                ),
            })

            if terminated or truncated:
                break

    finally:
        env.close()

    path = OUT / f"scene{scene}.npz"

    np.savez_compressed(
        path,
        **{
            key: np.stack([r[key] for r in records])
            for key in records[0]
        },
        rgb=np.stack(replay_rgb).astype(np.uint8),
        rgb_steps=np.arange(len(replay_rgb), dtype=np.int32) * STRIDE,
    )

    z = np.stack([r["object_z"] for r in records])
    contacts = np.stack([
        r["hand_contacts"] for r in records
    ])
    lifts = np.stack([r["lifted"] for r in records])

    initial_z = z[0]
    displacement = z - initial_z

    summary = {
        "scene": scene,
        "control_steps": len(records),
        "saved_rgb_frames": len(saved_rgb),
        "replayed_rgb_frames": observations,
        "image_mismatches": image_mismatches,
        "goal_mismatches": goal_mismatches,
        "first_rgb_mismatch": (
            mismatch_details[0] if mismatch_details else None
        ),
        "last_rgb_mismatch": (
            mismatch_details[-1] if mismatch_details else None
        ),
        "worst_mean_pixel_error": max(
            (m["mean_abs_pixel_error"] for m in mismatch_details),
            default=0.0,
        ),
        "max_lift_displacement_m":
            displacement.max(axis=0).tolist(),
        "hand_contact_steps":
            (contacts > 0).sum(axis=0).tolist(),
        "lifted_steps":
            lifts.sum(axis=0).tolist(),
        "peak_stable_count": max(
            r["stable_count"] for r in records
        ),
    }

    (OUT / f"scene{scene}.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(
        f"[REPLAY] scene={scene} "
        f"RGB_mismatch={image_mismatches}/{min(observations, len(saved_rgb))} "
        f"goal_mismatch={goal_mismatches} "
        f"peak={summary['peak_stable_count']}",
        flush=True,
    )

    print(
        "[PHYSICS]",
        json.dumps({
            "max_lift_displacement_m":
                summary["max_lift_displacement_m"],
            "hand_contact_steps":
                summary["hand_contact_steps"],
            "lifted_steps":
                summary["lifted_steps"],
        }),
        flush=True,
    )

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenes", nargs="+", type=int,
        default=[100164, 100175]
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    agent = GoalPlanningAgent(
        POLICY,
        device="cuda",
        world_model=WM,
        candidates=16,
        generate=16,
        execute=1,
        tau=0.25,
    )

    summaries = [
        replay(agent, scene)
        for scene in args.scenes
    ]

    if any(
        s["image_mismatches"] or s["goal_mismatches"]
        or s["replayed_rgb_frames"] != s["saved_rgb_frames"]
        for s in summaries
    ):
        print(
            "\nWARNING: Replay disagrees with saved observations. "
            "Do not pair these physical labels with saved RGB "
            "until the mismatch is resolved."
        )
    else:
        print(
            "\nPASSED: Replay matches saved RGB and goal sequences."
        )


if __name__ == "__main__":
    main()
