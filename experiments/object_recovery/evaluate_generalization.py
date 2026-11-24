"""Cross-scene stereo RGB localization diagnostic.

No manipulation, no policy actions.
Privileged object poses used only for offline evaluation.

This tests perception generalization, NOT full planner success.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.sharpa import CAMERAS
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

OUT = Path("experiments/object_recovery/generalization")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = list(range(100201, 100211))
COLORS = ("blue", "orange", "purple")
ROWS = []


def detect_stereo(sim):
    """Generate all geometrically plausible RGB candidates."""
    frames = sim.render()
    detections = []

    for cam in range(2):
        masks = color_masks(frames[cam])
        found = {}

        for color in COLORS:
            found[color] = [
                d for d in components(masks[color])
                if 15 <= d["area"] <= 400
            ]

        detections.append(found)

    candidates = []

    for color in COLORS:
        for a in detections[0][color]:
            for b in detections[1][color]:
                pixels = [
                    [a["cx"], a["cy"]],
                    [b["cx"], b["cy"]],
                ]

                try:
                    rays = [
                        camera_ray(
                            sim,
                            CAMERAS[c],
                            np.asarray(pixels[c], dtype=float)
                        )[:2]
                        for c in range(2)
                    ]

                    xyz, residuals = triangulate(rays)

                except (
                    ValueError,
                    RuntimeError,
                    np.linalg.LinAlgError,
                ):
                    continue

                xyz = np.asarray(xyz, dtype=float)
                residual = float(max(residuals))

                if not np.all(np.isfinite(xyz)):
                    continue

                if residual > .008:
                    continue

                if not .015 <= xyz[2] <= .10:
                    continue

                candidates.append({
                    "color": color,
                    "xyz": xyz,
                    "residual": residual,
                    "pixels": pixels,
                })

    return candidates


def evaluate_scene(seed):
    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=1800,
            terminate_on_ground=False,
        ),
        seed,
    )

    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        candidates = detect_stereo(sim)

        # Offline ground truth: evaluation only.
        true_xyz = np.asarray(
            sim.privileged()["object_pose"],
            dtype=float
        )[:, :3]

        used = set()
        matches = {}

        # One-to-one matching for EVALUATION, not online control.
        # Greedy nearest-distance diagnostic; not an identity
        # tracker and not a globally optimal assignment.
        pairs = []

        for obj_id, spec in enumerate(sim.config.objects):
            for candidate_id, candidate in enumerate(candidates):
                if candidate["color"] != spec.material:
                    continue

                error = float(np.linalg.norm(
                    candidate["xyz"] - true_xyz[obj_id]
                ))

                pairs.append((
                    error, obj_id, candidate_id
                ))

        pairs.sort()

        for error, obj_id, candidate_id in pairs:
            if obj_id in matches or candidate_id in used:
                continue

            matches[obj_id] = (error, candidate_id)
            used.add(candidate_id)

        for obj_id, spec in enumerate(sim.config.objects):
            match = matches.get(obj_id)

            if match is None:
                error_cm = None
                residual_mm = None
                detected = False
            else:
                error, candidate_id = match

                error_cm = 100 * error
                residual_mm = (
                    1000 * candidates[candidate_id]["residual"]
                )

                # Evaluation correctness threshold.
                detected = bool(error <= .025)

            ROWS.append({
                "seed": seed,
                "object_id": obj_id,
                "material": spec.material,
                "object_height_m": float(spec.size[2]),
                "localized_within_2_5cm": int(detected),
                "error_cm": error_cm,
                "ray_residual_mm": residual_mm,
                "candidate_count": len(candidates),
            })

        correct = sum(
            r["localized_within_2_5cm"]
            for r in ROWS
            if r["seed"] == seed
        )

        print(
            f"[SCENE {seed}] "
            f"correct={correct}/4 "
            f"stereo_candidates={len(candidates)}",
            flush=True
        )

    finally:
        env.close()


for seed in SEEDS:
    try:
        evaluate_scene(seed)
    except Exception as exc:
        print(
            f"[SCENE {seed}] ERROR: "
            f"{type(exc).__name__}: {exc}",
            flush=True
        )

        for obj_id in range(4):
            ROWS.append({
                "seed": seed,
                "object_id": obj_id,
                "material": "unknown",
                "object_height_m": None,
                "localized_within_2_5cm": 0,
                "error_cm": None,
                "ray_residual_mm": None,
                "candidate_count": None,
            })


output = OUT / "rgb_stereo_10scenes.csv"

with output.open("w", newline="") as handle:
    writer = csv.DictWriter(
        handle, fieldnames=list(ROWS[0].keys())
    )
    writer.writeheader()
    writer.writerows(ROWS)

errors = [
    r["error_cm"] for r in ROWS
    if r["localized_within_2_5cm"]
    and r["error_cm"] is not None
]

correct = sum(
    r["localized_within_2_5cm"]
    for r in ROWS
)

print("\n========== GENERALIZATION SUMMARY ==========")
print("Scenes:", len(SEEDS))
print("Objects evaluated:", len(ROWS))
print(
    "Localized within 2.5 cm:",
    f"{correct}/{len(ROWS)}"
)
print(
    "Correct-localization rate:",
    f"{100*correct/max(len(ROWS),1):.1f}%"
)

if errors:
    print(
        "Mean error on correct matches (cm):",
        round(float(np.mean(errors)), 3)
    )
    print(
        "95th percentile error on correct matches (cm):",
        round(float(np.percentile(errors, 95)), 3)
    )

print("\n========== BY MATERIAL ==========")

by_material = defaultdict(list)

for row in ROWS:
    by_material[row["material"]].append(
        row["localized_within_2_5cm"]
    )

for material, values in sorted(by_material.items()):
    print(
        material,
        f"{sum(values)}/{len(values)}",
        f"({100*np.mean(values):.1f}%)"
    )

print("[SAVED]", output)
