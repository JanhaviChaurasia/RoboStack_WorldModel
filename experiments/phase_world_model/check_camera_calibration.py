"""Check whether recorded stereo views have fixed world extrinsics.

Uses saved simulator states only for offline calibration analysis.
Does not execute actions or alter saved data.
"""

from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS
from experiments.candidate_audit.two_phase import restore


ROOT = Path("experiments/world_model_transfer/scenes")
STAGES = (
    "base_running.pt",
    "second_held.pt",
    "second_aligned.pt",
)


def camera_state(sim, name):
    cam_id = sim.model.camera(name).id

    return {
        "position": np.asarray(
            sim.data.cam_xpos[cam_id], dtype=float
        ).copy(),
        "rotation": np.asarray(
            sim.data.cam_xmat[cam_id], dtype=float
        ).reshape(3, 3).copy(),
        "fovy": float(sim.model.cam_fovy[cam_id]),
    }


def main():
    torch.set_num_threads(1)

    names = list(CAMERAS[:2])
    print("Stereo camera names:", names)

    observations = defaultdict(list)

    for scene_dir in sorted(ROOT.iterdir()):
        if not scene_dir.is_dir():
            continue

        for stage in STAGES:
            path = scene_dir / stage

            if not path.exists():
                continue

            rec = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            sim = VariedBoxEnv(
                config=rec["config"],
                resolution=128,
            )

            try:
                restore(sim, rec["sim"])

                for name in names:
                    state = camera_state(sim, name)

                    observations[name].append({
                        "scene": scene_dir.name,
                        "stage": stage,
                        "step": int(sim.elapsed_steps),
                        **state,
                    })
            finally:
                sim.close()

    if not all(observations[name] for name in names):
        raise RuntimeError(
            "Could not find calibration snapshots "
            "for both cameras"
        )

    print("\n========== CAMERA POSE VARIATION ==========")

    fixed = True

    for name in names:
        samples = observations[name]
        reference = samples[0]

        max_position = 0.0
        max_rotation = 0.0
        max_fovy = 0.0

        for sample in samples:
            max_position = max(
                max_position,
                float(np.linalg.norm(
                    sample["position"]
                    - reference["position"]
                )),
            )

            relative = (
                reference["rotation"].T
                @ sample["rotation"]
            )

            cosine = np.clip(
                (np.trace(relative) - 1.0) / 2.0,
                -1.0, 1.0,
            )

            angle = float(
                np.rad2deg(np.arccos(cosine))
            )

            max_rotation = max(max_rotation, angle)

            max_fovy = max(
                max_fovy,
                abs(
                    sample["fovy"]
                    - reference["fovy"]
                ),
            )

        print(f"\nCamera: {name}")
        print("Snapshots:", len(samples))
        print(
            "Reference position:",
            reference["position"].round(6),
        )
        print(
            "Max translation difference (mm):",
            round(max_position * 1000, 6),
        )
        print(
            "Max rotation difference (deg):",
            round(max_rotation, 6),
        )
        print(
            "Max FOV difference (deg):",
            round(max_fovy, 6),
        )

        # Conservative numerical tolerance for fixed cameras.
        if (
            max_position > 1e-5
            or max_rotation > 1e-3
            or max_fovy > 1e-5
        ):
            fixed = False

    print("\n========== CONCLUSION ==========")

    if fixed:
        print(
            "[PASS] Camera extrinsics are consistent "
            "across available saved snapshots."
        )
        print(
            "[NEXT] Validate stereo triangulation "
            "against held-out physical labels."
        )
    else:
        print(
            "[DYNAMIC] Camera extrinsics vary across snapshots."
        )
        print(
            "[NEXT] Need time-aligned camera poses or "
            "a calibrated pose reconstruction method."
        )


if __name__ == "__main__":
    main()
