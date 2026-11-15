"""Small bounded wrist movement toward RGB-triangulated box."""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore

ROOT = Path("experiments/object_recovery")
SNAPSHOT = ROOT / "regrasp_audit/snapshots/scene100164_step150.pt"

# Use previously triangulated RGB position.
result = json.loads(
    (ROOT / "triangulation_result.json").read_text()
)
box_xyz = np.asarray(result["estimated_xyz"], dtype=float)

rec = torch.load(SNAPSHOT, map_location="cpu", weights_only=False)
sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])

    # Permitted candidate observation: robot proprioception.
    initial_proprio = sim.proprio()
    initial_wrist = initial_proprio[:3].astype(float)

    # Move 1 cm toward the detected box in the XY plane.
    error_xy = box_xyz[:2] - initial_wrist[:2]
    distance = np.linalg.norm(error_xy)

    displacement = (
        error_xy / distance * min(0.01, distance)
        if distance > 1e-9
        else np.zeros(2)
    )

    desired = initial_wrist.copy()
    desired[:2] += displacement

    print("[RGB TARGET]", box_xyz.round(5))
    print("[WRIST START]", initial_wrist.round(5))
    print("[WRIST DESIRED]", desired.round(5))

    # Hold all finger actuator targets and wrist height.
    for step in range(20):
        wrist = sim.proprio()[:3].astype(float)

        desired_targets = sim.targets.copy()
        desired_targets[:3] = desired

        delta = desired_targets - sim.targets
        delta[:2] = np.clip(delta[:2], -0.005, 0.005)
        delta[2] = 0.0
        delta[3:] = 0.0

        action = np.clip(
            delta / sim.action_scale,
            -1.0,
            1.0,
        ).astype(np.float32)

        sim.step(action)

        if step in (0, 4, 9, 19):
            actual = sim.proprio()[:3]
            print(
                f"[STEP {step + 1:02d}] "
                f"wrist={actual.round(5)} "
                f"remaining_xy_error="
                f"{np.linalg.norm(desired[:2] - actual[:2])*100:.3f}cm"
            )

    final_wrist = sim.proprio()[:3].astype(float)

    print("\n========== RESULT ==========")
    print(
        "Commanded XY movement (cm):",
        (100 * displacement).round(3),
    )
    print(
        "Actual XY movement (cm):",
        (100 * (final_wrist[:2] - initial_wrist[:2])).round(3),
    )
    print(
        "Z movement (cm):",
        round(100 * (final_wrist[2] - initial_wrist[2]), 3),
    )

finally:
    sim.close()
