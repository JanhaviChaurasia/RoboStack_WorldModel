"""Visual-feedback transport from saved second-pickup state.

Frozen JEPA/diffusion checkpoints are unchanged.
Online decisions: RGB, wrist proprioception, goal XY,
                    and fixed grasp calibration.
Physics truth: offline evaluation only.
"""

from pathlib import Path
import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS
from assignment.training.data.signals import (
    row_hand_parts, row_lifted
)
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

ROOT = Path("experiments/object_recovery")
PATH = ROOT / "second_pickup_snapshot.pt"

TARGET = 1
MOVE_M = 0.01
STEPS_PER_MOVE = 5
MAX_ITERATIONS = 24
TARGET_TOLERANCE = 0.010

rec = torch.load(
    PATH, map_location="cpu", weights_only=False
)

sim = VariedBoxEnv(
    config=rec["config"], resolution=128
)

def locate_blue(prior=None):
    frames = sim.render()
    detections = []

    for cam in range(2):
        ds = components(
            color_masks(frames[cam])["blue"]
        )
        detections.append([
            d for d in ds
            if 15 <= d["area"] <= 300
        ])

    candidates = []

    for a in detections[0]:
        for b in detections[1]:
            rays = [
                camera_ray(
                    sim, CAMERAS[0],
                    np.array([a["cx"], a["cy"]])
                )[:2],
                camera_ray(
                    sim, CAMERAS[1],
                    np.array([b["cx"], b["cy"]])
                )[:2],
            ]

            try:
                xyz, residuals = triangulate(rays)
            except (
                RuntimeError, np.linalg.LinAlgError
            ):
                continue

            residual = max(residuals)

            # Held-object height and stereo consistency.
            if not 0.09 <= xyz[2] <= 0.35:
                continue
            if residual > 0.012:
                continue

            wrist = sim.proprio()[:3].astype(float)
            grasp_prior = wrist + rec["grasp_offset"]

            grasp_distance = np.linalg.norm(
                xyz - grasp_prior
            )

            if grasp_distance > 0.10:
                continue

            if prior is not None:
                motion_distance = np.linalg.norm(
                    xyz - prior
                )
                if motion_distance > 0.055:
                    continue
                score = (
                    motion_distance
                    + 2 * residual
                    + 0.1 * grasp_distance
                )
            else:
                score = grasp_distance + 2 * residual

            candidates.append((score, xyz, residual))

    candidates.sort(key=lambda x: x[0])

    if not candidates:
        return None, None

    return candidates[0][1], candidates[0][2]


def command_wrist(desired):
    target = sim.targets.copy()
    target[:3] = desired
    target[3:] = rec["closed_fingers"]

    limits = np.r_[
        [.002, .002, .002],
        np.full(len(rec["closed_fingers"]), np.inf)
    ]

    delta = np.clip(
        target - sim.targets, -limits, limits
    )

    action = np.clip(
        delta / sim.action_scale,
        -1, 1
    ).astype(np.float32)

    sim.step(action)


def offline_status():
    row = sim.history[-1]
    pose = np.asarray(
        sim.privileged()["object_pose"]
    )[TARGET, :3].copy()

    return {
        "xyz": pose,
        "contact": bool(
            (np.asarray(
                row_hand_parts(row)[0]
            )[TARGET] >= 2).any()
        ),
        "lifted": bool(
            np.asarray(
                row_lifted(row)
            )[TARGET]
        ),
    }


try:
    restore(sim, rec["sim"])

    goal = np.array([
        sim.config.goal_x,
        sim.config.goal_y
    ], dtype=float)

    wrist = sim.proprio()[:3].astype(float)
    current, residual = locate_blue()

    if current is None:
        raise RuntimeError(
            "Could not localize held box at snapshot"
        )

    print("========== INITIAL STATE ==========")
    print("Simulation step:", sim.elapsed_steps)
    print("RGB object XYZ:", current.round(5))
    print("Wrist XYZ:", wrist.round(5))
    print("Placement XY:", goal)
    print("Initial stereo residual (mm):",
          round(residual * 1000, 2))

    # Track relative vertical displacement.
    reference_relative_z = current[2] - wrist[2]

    reason = "iteration_limit"

    for iteration in range(MAX_ITERATIONS):
        wrist_before = sim.proprio()[:3].astype(float)

        error = goal - current[:2]
        distance = np.linalg.norm(error)

        print(
            f"[ITER {iteration:02d}] "
            f"step={sim.elapsed_steps} "
            f"visual_xy={current[:2].round(4)} "
            f"goal_error_cm={100*distance:.2f}"
        )

        if distance < TARGET_TOLERANCE:
            reason = "visual_goal_reached"
            break

        displacement = (
            error / distance * min(MOVE_M, distance)
        )

        desired = wrist_before.copy()
        desired[:2] += displacement

        for _ in range(STEPS_PER_MOVE):
            command_wrist(desired)

        wrist_after = sim.proprio()[:3].astype(float)

        # Predict object motion from actual wrist motion.
        prior = current + (
            wrist_after - wrist_before
        )

        updated, residual = locate_blue(prior)

        if updated is None:
            reason = "tracking_lost"
            print("[STOP] RGB association lost")
            break

        relative_z = updated[2] - wrist_after[2]
        slip_cm = 100 * (
            reference_relative_z - relative_z
        )

        print(
            f"    new_xyz={updated.round(4)} "
            f"residual_mm={1000*residual:.2f} "
            f"relative_Z_drop_cm={slip_cm:.2f}"
        )

        current = updated

        # Conservative experimental slip warning.
        # Not yet a validated failure classifier.
        if slip_cm > 1.5:
            reason = "possible_slip"
            print("[STOP] Possible downward slip")
            break

    print("\n========== FINAL EVALUATION ==========")
    print("Stop reason:", reason)

    final = offline_status()

    print("RGB object XYZ:", current.round(5))
    print("OFFLINE object XYZ:", final["xyz"].round(5))
    print("OFFLINE contact:", final["contact"])
    print("OFFLINE lifted:", final["lifted"])

    actual_error = np.linalg.norm(
        final["xyz"][:2] - goal
    )

    print(
        "OFFLINE placement XY error (cm):",
        round(100 * actual_error, 3)
    )
    print(
        "Simulation step:",
        sim.elapsed_steps
    )


    if reason == "visual_goal_reached":
        from experiments.candidate_audit.two_phase import snapshot

        output = ROOT / "aligned_held_snapshot.pt"
        torch.save({
            "config": rec["config"],
            "sim": snapshot(sim),
            "target_object": TARGET,
            "visual_object_xyz": current.copy(),
            "goal_xy": goal.copy(),
            "grasp_offset": rec["grasp_offset"].copy(),
            "open_fingers": rec["open_fingers"].copy(),
            "closed_fingers": rec["closed_fingers"].copy(),
            "rgb_pickup_xyz": rec["rgb_pickup_xyz"].copy(),
        }, output)

        print("[SAVED] Aligned held-object snapshot:", output)

finally:
    sim.close()
