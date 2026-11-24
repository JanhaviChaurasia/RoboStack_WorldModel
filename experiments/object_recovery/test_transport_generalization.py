"""Unseen-scene RGB pickup diagnostic.

Frozen controller parameters. One attempted pickup per scene.
Scene specification assists object identity/calibration; dynamic
pickup location comes from RGB stereo, not privileged object pose.
Privileged signals are used only after manipulation for evaluation.
"""

import csv
from pathlib import Path

import numpy as np

from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.signals import row_lifted
from cube_pick.sharpa import CAMERAS

from experiments.object_recovery.run_integrated import RecoveryController
from experiments.object_recovery.track_rgb import color_masks, components
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

OUT = Path("experiments/object_recovery/generalization")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = range(100216, 100221)
ROWS = []


def stereo_candidates(sim, color):
    frames = sim.render()

    detections = [
        [
            d for d in components(color_masks(frames[c])[color])
            if 15 <= d["area"] <= 400
        ]
        for c in range(2)
    ]

    result = []

    for a in detections[0]:
        for b in detections[1]:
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
                xyz = np.asarray(xyz, dtype=float)
                residual = float(max(residuals))

            except (
                ValueError, RuntimeError,
                np.linalg.LinAlgError
            ):
                continue

            if not np.all(np.isfinite(xyz)):
                continue

            if not .015 <= xyz[2] <= .10:
                continue

            if residual > .008:
                continue

            result.append((xyz, residual))

    return result


def select_target(sim, preferred_color):
    """Select an unambiguous detected target for this diagnostic.

    The nominal scene positions are used to identify which static
    grasp calibration applies. The live pickup target remains RGB.
    """
    config = sim.config

    colors = [
        preferred_color,
        "purple" if preferred_color == "orange" else "orange",
    ]

    for color in colors:
        candidates = stereo_candidates(sim, color)

        associations = []

        for xyz, residual in candidates:
            for obj_id, spec in enumerate(config.objects):
                if spec.material != color:
                    continue

                nominal_xy = np.asarray(spec.xy, dtype=float)
                xy_error = float(
                    np.linalg.norm(xyz[:2] - nominal_xy)
                )

                if xy_error < .035:
                    associations.append((
                        xy_error + 3 * residual,
                        obj_id, xyz, residual
                    ))

        associations.sort(key=lambda item: item[0])

        if not associations:
            continue

        best = associations[0]

        # Reject ambiguous pairings rather than using an
        # arbitrary object ID or a privileged live pose.
        alternatives = [
            row for row in associations[1:]
            if row[1] != best[1]
            or np.linalg.norm(row[2] - best[2]) > .01
        ]

        if alternatives and alternatives[0][0] - best[0] < .005:
            continue

        return color, best[1], best[2], best[3]

    return None


for index, seed in enumerate(SEEDS):
    print(f"\n========== SCENE {seed} ==========", flush=True)

    row = {
        "seed": seed,
        "color": "",
        "object_id": "",
        "rgb_residual_mm": "",
        "pickup_success": 0,
        "offline_lifted": 0,
        "physical_displacement_m": "",
        "steps": "",
        "failure": "",
        "transport_success": 0,
        "transport_reason": "",
        "transport_xy_error_cm": "",
        "retained_after_transport": 0,
        "transport_steps": "",
    }

    env = None

    try:
        env = StackTaskEnv(
            TaskConfig(
                target_count=4,
                horizon=1800,
                terminate_on_ground=False,
            ),
            seed,
        )

        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        selection = select_target(
            sim,
            "orange" if index % 2 == 0 else "purple"
        )

        if selection is None:
            row["failure"] = "no_unambiguous_rgb_target"
            print("[FAIL] No unambiguous RGB target")
            continue

        color, target_id, rgb_xyz, residual = selection

        row["color"] = color
        row["object_id"] = target_id
        row["rgb_residual_mm"] = round(1000 * residual, 3)

        print("Color:", color)
        print("Object ID:", target_id)
        print("RGB pickup XYZ:", rgb_xyz.round(5))
        print("Ray residual (mm):", round(1000 * residual, 3))

        # Offline baseline, never fed into the controller.
        initial_xyz = np.asarray(
            sim.privileged()["object_pose"],
            dtype=float
        )[target_id, :3].copy()

        controller = RecoveryController(
            sim,
            target=target_id,
            color=color
        )

        successful = bool(controller.pickup(rgb_xyz))

        row["pickup_success"] = int(successful)
        row["steps"] = controller.steps

        if sim.history:
            row["offline_lifted"] = int(
                bool(
                    np.asarray(
                        row_lifted(sim.history[-1])
                    )[target_id]
                )
            )

        final_xyz = np.asarray(
            sim.privileged()["object_pose"],
            dtype=float
        )[target_id, :3].copy()

        row["physical_displacement_m"] = round(
            float(final_xyz[2] - initial_xyz[2]), 5
        )

        if not successful:
            row["failure"] = "pickup_not_visually_confirmed"
        elif not row["offline_lifted"]:
            row["failure"] = "not_lifted_offline"

        print("RGB pickup success:", successful)
        print("Offline lifted:", bool(row["offline_lifted"]))
        print(
            "Physical Z displacement (cm):",
            round(100 * (final_xyz[2] - initial_xyz[2]), 2)
        )
        print("Controller steps:", controller.steps)

        if successful and row["offline_lifted"]:
            pickup_steps = controller.steps

            print(
                "\\n========== CROSS-SCENE TRANSPORT ==========",
                flush=True
            )

            # Generalization ablation: additional transport clearance.
            # Fixed 8 cm wrist lift; proprioception-only control.
            # No privileged object pose/contact enters the command.
            wrist = sim.proprio()[:3].astype(float)
            elevated = wrist.copy()
            elevated[2] += 0.08

            print(
                "[CLEARANCE] Wrist start:",
                wrist.round(4),
                flush=True
            )
            print(
                "[CLEARANCE] Target:",
                elevated.round(4),
                flush=True
            )

            raised = controller.move(
                "GENERALIZATION_CLEARANCE_LIFT",
                elevated,
                controller.closed,
                [.002, .002, .003],
                max_steps=120,
                tolerance=.006,
            )

            if raised:
                raised_rgb, raised_residual = (
                    controller.locate(mode="held")
                )
                print(
                    "[CLEARANCE] Raised RGB:",
                    None if raised_rgb is None
                    else raised_rgb.round(4),
                    flush=True
                )
            else:
                raised_rgb = None

            if not raised or raised_rgb is None:
                ok, reason, visual = (
                    False, "clearance_lift_failed", None
                )
            else:
                ok, reason, visual = controller.transport()

            row["transport_success"] = int(bool(ok))
            row["transport_reason"] = str(reason)
            row["transport_steps"] = (
                controller.steps - pickup_steps
            )

            final_pose = np.asarray(
                sim.privileged()["object_pose"],
                dtype=float
            )[target_id, :3]

            xy_error = float(np.linalg.norm(
                final_pose[:2] - controller.goal
            ))

            retained = bool(np.asarray(
                row_lifted(sim.history[-1])
            )[target_id])

            row["transport_xy_error_cm"] = round(
                100 * xy_error, 3
            )
            row["retained_after_transport"] = int(retained)

            print("[TRANSPORT] RGB success:", ok)
            print("[TRANSPORT] Reason:", reason)
            print("[TRANSPORT] Physical XY error cm:",
                  round(100 * xy_error, 3))
            print("[TRANSPORT] Still lifted:", retained)
            print("[TRANSPORT] Steps:",
                  row["transport_steps"])


    except Exception as exc:
        row["failure"] = (
            f"{type(exc).__name__}: {exc}"
        )
        print("[ERROR]", row["failure"], flush=True)

    finally:
        ROWS.append(row)
        if env is not None:
            env.close()


output = OUT / "grasp_transport_clearance_5_unseen_scenes.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(ROWS[0]))
    writer.writeheader()
    writer.writerows(ROWS)

print("\n========== GRASP GENERALIZATION ==========")

attempted = [
    r for r in ROWS if r["object_id"] != ""
]

visually_successful = sum(
    r["pickup_success"] for r in ROWS
)

physically_lifted = sum(
    r["offline_lifted"] for r in ROWS
)

print("Scenes:", len(ROWS))
print("Selected targets:", len(attempted))
print("RGB pickup confirmations:", visually_successful)
print("Physically lifted:", physically_lifted)
print(
    "Jointly confirmed:",
    sum(
        bool(r["pickup_success"])
        and bool(r["offline_lifted"])
        for r in ROWS
    ),
    "/", len(ROWS)
)

for r in ROWS:
    print(
        f"seed={r['seed']} "
        f"color={r['color']} "
        f"rgb={r['pickup_success']} "
        f"lifted={r['offline_lifted']} "
        f"steps={r['steps']} "
        f"failure={r['failure']}"
    )

print("[SAVED]", output)

print("\\n========== TRANSPORT SUMMARY ==========")
print(
    "RGB transport successes:",
    sum(r["transport_success"] for r in ROWS),
    "/", len(ROWS)
)
print(
    "Physically retained after transport:",
    sum(r["retained_after_transport"] for r in ROWS),
    "/", len(ROWS)
)
print(
    "Joint transport success (RGB, lift, XY < 2 cm):",
    sum(
        bool(r["transport_success"])
        and bool(r["retained_after_transport"])
        and r["transport_xy_error_cm"] != ""
        and float(r["transport_xy_error_cm"]) < 2
        for r in ROWS
    ),
    "/", len(ROWS)
)
