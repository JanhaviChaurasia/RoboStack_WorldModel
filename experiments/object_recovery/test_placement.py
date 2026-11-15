"""Visual lowering and release of an RGB-recovered box.

Online control:
  RGB stereo, wrist proprioception, fixed calibration,
  actuator targets, placement goal.

Privileged object measurements:
  offline evaluation only.
"""

from pathlib import Path
import json

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.track_rgb import color_masks, components
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

ROOT = Path("experiments/object_recovery")
rec = torch.load(
    ROOT / "aligned_held_snapshot.pt",
    map_location="cpu",
    weights_only=False,
)

sim = VariedBoxEnv(config=rec["config"], resolution=128)

TARGET = int(rec["target_object"])
GOAL = np.asarray(rec["goal_xy"], dtype=float)
OPEN = np.asarray(rec["open_fingers"], dtype=float)
CLOSED = np.asarray(rec["closed_fingers"], dtype=float)

# Estimated box center when resting on the table.
REST_Z = float(rec["rgb_pickup_xyz"][2])
RELEASE_Z = REST_Z + 0.007

def locate_blue(prior):
    frames = sim.render()
    detections = []

    for cam in range(2):
        ds = components(color_masks(frames[cam])["blue"])
        detections.append([
            d for d in ds if 15 <= d["area"] <= 300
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
            except (RuntimeError, np.linalg.LinAlgError):
                continue

            residual = max(residuals)
            distance = np.linalg.norm(xyz - prior)

            if residual > 0.012 or distance > 0.045:
                continue

            if not 0.01 <= xyz[2] <= 0.30:
                continue

            score = distance + 3.0 * residual
            candidates.append((score, xyz, residual))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def command(wrist, fingers):
    target = np.r_[wrist, fingers]

    limits = np.r_[
        [.0015, .0015, .002],
        np.full(len(fingers), np.inf),
    ]

    delta = np.clip(
        target - sim.targets, -limits, limits
    )

    action = np.clip(
        delta / sim.action_scale, -1, 1
    ).astype(np.float32)

    sim.step(action)


try:
    restore(sim, rec["sim"])

    wrist = sim.proprio()[:3].astype(float)
    estimate = np.asarray(
        rec["visual_object_xyz"], dtype=float
    )

    print("========== PLACEMENT ==========")
    print("Start step:", sim.elapsed_steps)
    print("RGB object XYZ:", estimate.round(5))
    print("Goal XY:", GOAL)
    print("Resting center Z estimate:", round(REST_Z, 5))
    print("Release center Z target:", round(RELEASE_Z, 5))

    reached = False
    reason = "lowering_limit"

    # Phase 1: lower in small increments.
    for i in range(50):
        if estimate[2] <= RELEASE_Z:
            reached = True
            reason = "release_height_reached"
            break

        wrist_before = sim.proprio()[:3].astype(float)
        desired = wrist_before.copy()
        desired[2] -= min(
            0.006, max(0.001, estimate[2] - RELEASE_Z)
        )

        for _ in range(5):
            command(desired, CLOSED)

        wrist_after = sim.proprio()[:3].astype(float)
        prior = estimate + (wrist_after - wrist_before)
        observed = locate_blue(prior)

        if observed is None:
            reason = "visual_tracking_lost"
            print("[STOP] Box localization lost while lowering")
            break

        estimate = observed

        error_xy = float(np.linalg.norm(estimate[:2] - GOAL))

        print(
            f"[LOWER {i:02d}] step={sim.elapsed_steps} "
            f"xyz={estimate.round(4)} "
            f"xy_error_cm={100*error_xy:.2f}"
        )

        if error_xy > 0.035:
            reason = "alignment_lost"
            print("[STOP] Box left placement region")
            break

        if sim.status != "running":
            reason = "episode_ended"
            break

    print("\nLowering result:", reason)

    # No intentional release when localization or
    # alignment is unreliable.
    if reached and sim.status == "running":
        print("\n[PHASE] RELEASE")

        wrist = sim.proprio()[:3].astype(float)

        for k in range(30):
            fraction = min(1.0, (k + 1) / 25.0)
            fingers = CLOSED + fraction * (OPEN - CLOSED)
            command(wrist, fingers)

        print("[PHASE] SETTLE")

        for _ in range(31):
            command(wrist, OPEN)

    # Offline physical measurements, never fed to the controller.
    physical = sim.privileged()
    actual = np.asarray(
        physical["object_pose"]
    )[TARGET, :3]

    print("\n========== PRE-FINALIZATION ==========")
    print("Actual object XYZ (offline):", actual.round(5))
    print(
        "Actual XY error (cm):",
        round(100*np.linalg.norm(actual[:2] - GOAL), 3)
    )
    print("Release attempted:", reached)

    if sim.status == "running":
        sim.stop("agent_stop")

    while sim.status == "finalizing":
        sim.finalize_step()

    outcome = sim.outcome()

    print("\n========== OFFICIAL OUTCOME ==========")
    print("Final status:", sim.status)
    print("Stop reason:", sim.stop_reason)
    print("Final stable height (m):",
          outcome.get("final_stable_height_m"))
    print("Outcome:", outcome)

    result = {
        "scene": 100164,
        "target": TARGET,
        "release_attempted": bool(reached),
        "lowering_reason": reason,
        "final_stable_height_m": outcome.get(
            "final_stable_height_m"
        ),
        "outcome": outcome,
    }

    output = ROOT / "placement_result.json"
    output.write_text(json.dumps(result, indent=2, default=str))
    print("[SAVED]", output)

finally:
    sim.close()
