"""Validate calibrated stereo localization on existing phase records.

Fixed camera calibration comes from an existing saved snapshot.
Object pose ground truth is used ONLY for offline evaluation.

No simulator stepping, controller changes, or learned-model training.
"""

import json
from collections import defaultdict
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
    triangulate
)


ROOTS = [
    Path("experiments/phase_world_model/physical_training_scenes"),
    Path("experiments/phase_world_model/physical_label_validation/on"),
]

OUT = Path(
    "experiments/phase_world_model/learning_data/stereo_audit.json"
)

CALIBRATION_SOURCE = Path(
    "experiments/world_model_transfer/scenes/"
    "100221/base_running.pt"
)

MAX_RESIDUAL = .012
MAX_CANDIDATES_PER_VIEW = 12


def load_calibration():
    rec = torch.load(
        CALIBRATION_SOURCE,
        map_location="cpu",
        weights_only=False,
    )

    sim = VariedBoxEnv(
        config=rec["config"],
        resolution=128,
    )

    try:
        restore(sim, rec["sim"])

        calibration = {}

        for name in CAMERAS[:2]:
            cam_id = sim.model.camera(name).id

            calibration[name] = {
                "origin": np.asarray(
                    sim.data.cam_xpos[cam_id],
                    dtype=float,
                ).copy(),
                "rotation": np.asarray(
                    sim.data.cam_xmat[cam_id],
                    dtype=float,
                ).reshape(3, 3).copy(),
                "fovy": float(
                    sim.model.cam_fovy[cam_id]
                ),
            }

        return calibration

    finally:
        sim.close()


def ray_from_calibration(camera, pixel):
    """World ray using the existing MuJoCo camera convention."""
    resolution = 128

    f = (
        .5 * resolution
        / np.tan(np.deg2rad(camera["fovy"]) / 2)
    )

    u, v = pixel

    direction_camera = np.array([
        (u - (resolution - 1) / 2) / f,
        -(v - (resolution - 1) / 2) / f,
        -1.0,
    ])

    direction = (
        camera["rotation"] @ direction_camera
    )

    direction /= np.linalg.norm(direction)

    return camera["origin"], direction


def detect_stereo(rgb, color, calibration):
    """Produce candidate 3D points without using object GT."""
    rgb = np.asarray(rgb, dtype=np.uint8)

    if rgb.shape != (128, 256, 3):
        raise ValueError(
            f"Invalid tiled RGB: {rgb.shape}"
        )

    images = [
        rgb[:, :128],
        rgb[:, 128:],
    ]

    detections = []

    for image in images:
        masks = color_masks(image)

        if color not in masks:
            return [], [0, 0]

        objects = [
            d for d in components(masks[color])
            if 15 <= d["area"] <= 300
        ]

        objects.sort(
            key=lambda d: d["area"],
            reverse=True
        )

        detections.append(
            objects[:MAX_CANDIDATES_PER_VIEW]
        )

    candidates = []

    for a in detections[0]:
        for b in detections[1]:
            rays = [
                ray_from_calibration(
                    calibration[CAMERAS[0]],
                    (a["cx"], a["cy"]),
                ),
                ray_from_calibration(
                    calibration[CAMERAS[1]],
                    (b["cx"], b["cy"]),
                ),
            ]

            try:
                xyz, distances = triangulate(rays)
            except (
                RuntimeError,
                ValueError,
                np.linalg.LinAlgError,
            ):
                continue

            residual = max(distances)

            if residual > MAX_RESIDUAL:
                continue

            # Broad physical workspace gate, not object GT.
            if not .01 <= xyz[2] <= .60:
                continue

            if not np.isfinite(xyz).all():
                continue

            candidates.append({
                "xyz": np.asarray(xyz).tolist(),
                "residual_m": float(residual),
                "pixels": [
                    [float(a["cx"]), float(a["cy"])],
                    [float(b["cx"]), float(b["cy"])],
                ],
            })

    # Explicitly non-oracle selection.
    candidates.sort(
        key=lambda c: c["residual_m"]
    )

    return candidates, [
        len(detections[0]),
        len(detections[1]),
    ]


def evaluate_observation(
    rgb, target, color, calibration, gt_xyz
):
    candidates, view_counts = detect_stereo(
        rgb, color, calibration
    )

    result = {
        "color": color,
        "target_id": target,
        "view_detection_counts": view_counts,
        "candidate_count": len(candidates),
        "detected": bool(candidates),
        "ambiguous": len(candidates) > 1,
        "selected_xyz_m": None,
        "selected_residual_mm": None,
        "selected_error_cm": None,
        "oracle_candidate_error_cm": None,
    }

    if not candidates:
        return result

    # Selected WITHOUT consulting ground truth.
    selected = candidates[0]

    prediction = np.asarray(
        selected["xyz"], dtype=float
    )

    result["selected_xyz_m"] = prediction.tolist()
    result["selected_residual_mm"] = (
        1000 * selected["residual_m"]
    )
    result["selected_error_cm"] = float(
        100 * np.linalg.norm(
            prediction - gt_xyz
        )
    )

    # Diagnostic only: measures whether a physically
    # correct candidate existed among the matches.
    # NEVER use this to construct model inputs.
    result["oracle_candidate_error_cm"] = float(
        100 * min(
            np.linalg.norm(
                np.asarray(c["xyz"]) - gt_xyz
            )
            for c in candidates
        )
    )

    return result


def recorded_color_map(paths):
    """Per-scene target identities from executed phase metadata.

    This is an offline research association, not a deployable
    RGB-only identity tracker.
    """
    mapping = {}
    conflicts = []

    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d["metadata"].item())

        params = meta.get("params") or {}
        object_id = params.get("object_id")
        color = params.get("color")

        if object_id is None or color is None:
            continue

        scene = int(path.parent.parent.name)
        key = (scene, int(object_id))
        color = str(color)

        if key in mapping and mapping[key] != color:
            conflicts.append((key, mapping[key], color))
        else:
            mapping[key] = color

    if conflicts:
        raise RuntimeError(
            f"Inconsistent recorded object colors: {conflicts}"
        )

    return mapping


def main():
    torch.set_num_threads(1)

    calibration = load_calibration()

    paths = sorted({
        path
        for root in ROOTS if root.exists()
        for path in root.rglob("phase_transitions/*.npz")
    })

    color_map = recorded_color_map(paths)

    print("\n========== RECORDED TARGET COLORS ==========")
    for (scene, object_id), color in sorted(color_map.items()):
        print(
            f"scene={scene} object={object_id} color={color}"
        )

    print("========== FIXED CALIBRATION ==========")

    for name, c in calibration.items():
        print(
            name,
            "origin=", c["origin"].round(5),
            "fovy=", round(c["fovy"], 4),
        )

    rows = []

    missing_colors = []

    for path in paths:
        with np.load(
            path, allow_pickle=False
        ) as d:
            meta = json.loads(
                d["metadata"].item()
            )

            if not {
                "physical_before",
                "physical_after",
            }.issubset(d.files):
                continue

            params = meta.get("params") or {}
            target = params.get("object_id")

            if target is None:
                continue

            target = int(target)
            scene = int(path.parent.parent.name)
            color = color_map.get((scene, target))

            if color is None:
                missing_colors.append((scene, target, str(path)))
                continue

            physical_before = json.loads(
                d["physical_before"].item()
            )
            physical_after = json.loads(
                d["physical_after"].item()
            )

            scene = int(
                path.parent.parent.name
            )

            record = {
                "scene": scene,
                "phase": meta["phase"],
                "success": bool(meta["success"]),
                "duration_steps": int(
                    meta["duration_steps"]
                ),
                "path": str(path),
                "target_color": color,
            }

            for boundary, physical in (
                ("before", physical_before),
                ("after", physical_after),
            ):
                gt = np.asarray(
                    physical["object_pose"],
                    dtype=float,
                )[target, :3]

                record[boundary] = evaluate_observation(
                    d[f"rgb_{boundary}"],
                    target,
                    color,
                    calibration,
                    gt,
                )

            rows.append(record)

    print("\n========== STEREO COVERAGE ==========")
    print("Labeled phases:", len(rows))

    for phase in sorted({
        r["phase"] for r in rows
    }):
        group = [
            r for r in rows
            if r["phase"] == phase
        ]

        for boundary in ("before", "after"):
            detected = [
                r[boundary]
                for r in group
                if r[boundary]["detected"]
            ]

            errors = [
                r["selected_error_cm"]
                for r in detected
            ]

            oracle_errors = [
                r["oracle_candidate_error_cm"]
                for r in detected
            ]

            if errors:
                median = float(np.median(errors))
                p90 = float(np.percentile(errors, 90))
                oracle_median = float(
                    np.median(oracle_errors)
                )
            else:
                median = p90 = oracle_median = None

            print(
                f"{phase:25s} "
                f"{boundary:6s} "
                f"coverage={len(detected)}/{len(group)} "
                f"median_cm={median} "
                f"p90_cm={p90} "
                f"oracle_median_cm={oracle_median}",
                flush=True
            )

    all_obs = [
        r[boundary]
        for r in rows
        for boundary in ("before", "after")
    ]

    detected = [
        obs for obs in all_obs
        if obs["detected"]
    ]

    errors = [
        obs["selected_error_cm"]
        for obs in detected
    ]

    print("\n========== OVERALL ==========")
    print(
        "Observations detected:",
        len(detected), "/", len(all_obs)
    )

    print(
        "Ambiguous candidate sets:",
        sum(x["ambiguous"] for x in all_obs)
    )

    if errors:
        print(
            "Median error (cm):",
            round(float(np.median(errors)), 3)
        )
        print(
            "90th percentile error (cm):",
            round(float(np.percentile(errors, 90)), 3)
        )
        print(
            "Within 2 cm:",
            sum(x <= 2 for x in errors),
            "/", len(errors)
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)

    OUT.write_text(json.dumps({
        "method": "fixed_calibration_rgb_stereo",
        "calibration_source": str(
            CALIBRATION_SOURCE
        ),
        "selection_uses_ground_truth": False,
        "oracle_error_is_diagnostic_only": True,
        "metadata_assisted_target_color": True,
        "target_colors_from_scene_phase_metadata": True,
        "missing_target_color_records": missing_colors,
        "records": rows,
    }, indent=2))

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
