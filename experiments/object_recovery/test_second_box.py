"""Second-box pickup from a stable first-layer snapshot.

RGB stereo determines source location.
Scene metadata identifies the grasp-calibration profile.
Privileged measurements are printed only for evaluation.
"""

from pathlib import Path
import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS
from assignment.training.data.signals import (
    row_hand_parts, row_lifted
)
from experiments.candidate_audit.two_phase import (
    restore, snapshot
)
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)
from experiments.object_recovery.run_integrated import (
    RecoveryController
)

ROOT = Path("experiments/object_recovery")
rec = torch.load(
    ROOT / "first_layer_running_snapshot.pt",
    map_location="cpu",
    weights_only=False
)

sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])
    assert sim.status == "running"

    print("========== SECOND BOX: PURPLE ==========")
    print("Start step:", sim.elapsed_steps)

    frames = sim.render()
    detections = []

    for cam in range(2):
        detections.append([
            d for d in components(
                color_masks(frames[cam])["purple"]
            )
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

            xyz, residuals = triangulate(rays)
            residual = float(max(residuals))
            xyz = np.asarray(xyz, dtype=float)

            if not .015 <= xyz[2] <= .065:
                continue
            if residual > .008:
                continue

            candidates.append((residual, xyz))

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one purple stereo candidate, "
            f"found {len(candidates)}"
        )

    residual, target_xyz = candidates[0]

    # Associate RGB identity with the static scene
    # specifications to choose a grasp profile.
    # Nominal scene XY is NOT the commanded pickup pose.
    matches = []

    for idx, spec in enumerate(sim.config.objects):
        if spec.material != "purple":
            continue

        nominal_xy = np.asarray(spec.xy, dtype=float)
        distance = float(np.linalg.norm(
            nominal_xy - target_xyz[:2]
        ))
        if distance < .04:
            matches.append((distance, idx))

    if len(matches) != 1:
        raise RuntimeError(
            f"Ambiguous purple calibration identity: {matches}"
        )

    target_id = matches[0][1]

    print("RGB source XYZ:", target_xyz.round(5))
    print("Stereo residual mm:", round(1000*residual, 3))
    print("Calibration identity:", target_id)

    controller = RecoveryController(
        sim, target=target_id, color="purple"
    )

    succeeded = controller.pickup(target_xyz)

    # Evaluation only: never used by the control policy.
    row = sim.history[-1]
    contact = bool(
        (np.asarray(
            row_hand_parts(row)[0]
        )[target_id] >= 2).any()
    )
    lifted = bool(
        np.asarray(row_lifted(row))[target_id]
    )

    actual_xyz = np.asarray(
        sim.privileged()["object_pose"]
    )[target_id, :3].copy()

    print("\n========== SECOND PICKUP RESULT ==========")
    print("RGB controller success:", succeeded)
    print("OFFLINE contact:", contact)
    print("OFFLINE lifted:", lifted)
    print("OFFLINE object XYZ:", actual_xyz.round(5))
    print("Control steps:", controller.steps)

    # Keep the first-layer result protected.
    # This is an independent experimental snapshot.
    if succeeded:
        output = ROOT / "second_box_held_snapshot.pt"
        torch.save({
            "config": sim.config,
            "sim": snapshot(sim),
            "target_object": target_id,
            "color": "purple",
            "rgb_source_xyz": target_xyz,
            "grasp_offset": controller.offset,
            "open_fingers": controller.opened,
            "closed_fingers": controller.closed,
            "goal_xy": controller.goal,
        }, output)
        print("[SAVED]", output)

finally:
    sim.close()
