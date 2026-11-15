"""Validate RGB-only localization of the dropped box.

Uses:
  - Existing two-camera RGB detections
  - Fixed camera calibration
  - Saved post-drop simulator snapshot

Privileged object position is read ONLY after triangulation,
for offline error measurement.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import mujoco

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS
from experiments.candidate_audit.two_phase import restore

SCENE = 100164
STEP = 150
TARGET = 1

ROOT = Path("experiments/object_recovery")
SNAPSHOT = (
    ROOT / "regrasp_audit/snapshots/"
    f"scene{SCENE}_step{STEP}.pt"
)
DETECTIONS = ROOT / "rgb_detections.csv"

# Initial identification from previously observed moving track.
# These are used only for the known failure case.
SEEDS = {
    0: np.array([59.7, 60.2]),
    1: np.array([53.4, 66.5]),
}


def find_detection(camera):
    candidates = []

    with DETECTIONS.open() as f:
        for r in csv.DictReader(f):
            if (
                int(r["scene"]) == SCENE
                and int(r["step"]) == STEP
                and int(r["camera"]) == camera
                and r["color"] == "blue"
            ):
                p = np.array([
                    float(r["cx"]),
                    float(r["cy"]),
                ])

                dist = float(np.linalg.norm(
                    p - SEEDS[camera]
                ))

                candidates.append((
                    dist, p, int(r["area"])
                ))

    if not candidates:
        raise RuntimeError(
            f"No blue detection in camera {camera}"
        )

    candidates.sort(key=lambda x: x[0])

    dist, point, area = candidates[0]

    if dist > 8:
        raise RuntimeError(
            f"Target association uncertain: "
            f"camera={camera}, distance={dist:.2f}"
        )

    return point, area


def camera_ray(sim, camera_name, pixel):
    """Convert one image pixel to a world-space ray.

    MuJoCo camera convention:
      +X right, +Y up, -Z forward.
    """

    cam_id = sim.model.camera(camera_name).id

    position = sim.data.cam_xpos[cam_id].copy()

    rotation = (
        sim.data.cam_xmat[cam_id]
        .reshape(3, 3)
        .copy()
    )

    fovy = float(
        sim.model.cam_fovy[cam_id]
    )

    height = width = sim.resolution

    f = (
        0.5 * height
        / np.tan(np.deg2rad(fovy) / 2)
    )

    u, v = pixel

    direction_camera = np.array([
        (u - (width - 1) / 2) / f,
        -(v - (height - 1) / 2) / f,
        -1.0,
    ])

    direction_world = (
        rotation @ direction_camera
    )

    direction_world /= np.linalg.norm(
        direction_world
    )

    return position, direction_world, fovy


def triangulate(rays):
    """Least-squares closest point to both 3D rays."""

    A = np.zeros((3, 3))
    b = np.zeros(3)

    for origin, direction in rays:
        projection = (
            np.eye(3)
            - np.outer(direction, direction)
        )

        A += projection
        b += projection @ origin

    if np.linalg.cond(A) > 1e8:
        raise RuntimeError(
            "Camera rays are poorly conditioned"
        )

    point = np.linalg.solve(A, b)

    distances = []

    for origin, direction in rays:
        offset = point - origin

        depth = float(
            np.dot(offset, direction)
        )

        if depth <= 0:
            raise RuntimeError(
                "Triangulated point is behind a camera"
            )

        perpendicular = (
            offset - depth * direction
        )

        distances.append(
            float(np.linalg.norm(perpendicular))
        )

    return point, distances


def main():
    rec = torch.load(
        SNAPSHOT,
        map_location="cpu",
        weights_only=False,
    )

    sim = VariedBoxEnv(
        config=rec["config"],
        resolution=128,
    )

    try:
        restore(sim, rec["sim"])

        print(
            "[SCENE]",
            SCENE,
            "step",
            STEP,
        )

        print("[CAMERAS]", CAMERAS)

        rays = []

        for camera_index, name in enumerate(CAMERAS):
            pixel, area = find_detection(
                camera_index
            )

            origin, direction, fovy = camera_ray(
                sim, name, pixel
            )

            rays.append((origin, direction))

            print(
                f"[CAMERA {camera_index}] "
                f"name={name} "
                f"pixel={pixel.round(2)} "
                f"area={area} "
                f"fovy={fovy:.2f}"
            )

        if len(rays) != 2:
            raise RuntimeError(
                "Expected exactly two RGB cameras"
            )

        predicted, residuals = triangulate(rays)

        print("\n===== RGB TRIANGULATION =====")

        print(
            "Estimated object position:",
            predicted.round(5),
        )

        print(
            "Ray residuals (mm):",
            (1000 * np.array(residuals)).round(2),
        )

        # OFFLINE VALIDATION ONLY.
        # Do not use this value to control the robot.
        actual = np.asarray(
            sim.privileged()["object_pose"]
        )[TARGET, :3]

        error = float(
            np.linalg.norm(
                predicted - actual
            )
        )

        xy_error = float(
            np.linalg.norm(
                predicted[:2] - actual[:2]
            )
        )

        print("\n===== OFFLINE VALIDATION =====")

        print(
            "Actual object position:",
            actual.round(5),
        )

        print(
            f"3D localization error: "
            f"{100*error:.2f} cm"
        )

        print(
            f"XY localization error: "
            f"{100*xy_error:.2f} cm"
        )

        print(
            "Current wrist joints:",
            sim.proprio()[:3].round(5),
        )

        result = {
            "scene": SCENE,
            "step": STEP,
            "estimated_xyz": predicted.tolist(),
            "actual_xyz_offline": actual.tolist(),
            "error_3d_m": error,
            "error_xy_m": xy_error,
            "ray_residuals_m": residuals,
        }

        output = ROOT / "triangulation_result.json"

        output.write_text(
            json.dumps(result, indent=2)
        )

        print("[SAVED]", output)

    finally:
        sim.close()


if __name__ == "__main__":
    main()
