"""Inspect RGB-visible ground boxes after first-layer placement.

No privileged object poses are used for candidate selection.
This diagnostic does not advance the simulation.
"""

from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS

from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

path = Path(
    "experiments/object_recovery/first_layer_running_snapshot.pt"
)

rec = torch.load(path, map_location="cpu", weights_only=False)

sim = VariedBoxEnv(
    config=rec["config"], resolution=128
)

try:
    restore(sim, rec["sim"])

    frames = sim.render()
    goal = np.asarray(rec["goal_xy"])

    print("========== FIRST LAYER ==========")
    print("Status:", sim.status)
    print("Step:", sim.elapsed_steps)
    print("Goal XY:", goal)
    print("Stable height (offline):",
          rec["stable_height_offline"])

    detections = []

    for cam in range(2):
        masks = color_masks(frames[cam])
        found = {}

        print(f"\n========== CAMERA {cam} ==========")

        for color, mask in masks.items():
            found[color] = [
                d for d in components(mask)
                if 15 <= d["area"] <= 300
            ]

            for d in found[color]:
                print(
                    f"{color:8s} "
                    f"pixel=({d['cx']:.1f}, {d['cy']:.1f}) "
                    f"area={d['area']}"
                )

        detections.append(found)

    print("\n========== STEREO GROUND CANDIDATES ==========")

    candidates = []

    for color in sorted(
        set(detections[0]) & set(detections[1])
    ):
        for a in detections[0][color]:
            for b in detections[1][color]:
                try:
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

                except (
                    RuntimeError, ValueError,
                    np.linalg.LinAlgError
                ):
                    continue

                xyz = np.asarray(xyz, dtype=float)
                residual = float(max(residuals))

                # Broad ground-object constraints.
                if not .015 <= xyz[2] <= .065:
                    continue

                if residual > .008:
                    continue

                # Exclude the existing tower region.
                if np.linalg.norm(
                    xyz[:2] - goal
                ) < .09:
                    continue

                candidates.append((
                    residual, color, xyz,
                    a["area"], b["area"]
                ))

    candidates.sort(key=lambda x: x[0])

    for i, (residual, color, xyz, area0, area1) in enumerate(
        candidates[:20]
    ):
        print(
            f"[{i:02d}] {color:8s} "
            f"xyz={xyz.round(5)} "
            f"ray_mm={1000*residual:.2f} "
            f"areas=({area0},{area1})"
        )

    print("\nTotal candidates:", len(candidates))

finally:
    sim.close()
