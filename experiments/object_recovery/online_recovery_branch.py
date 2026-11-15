"""RGB-targeted recovery pickup feasibility test.

The recovery controller uses:
  - previously RGB-triangulated box XYZ
  - robot proprioception and actuator targets
  - fixed grasp calibration

Privileged physics is used only for offline evaluation.

This is an isolated recovery test, not yet an online
hierarchical JEPA MPC integration.
"""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.box_stacking import BoxStackController
from assignment.training.data.signals import (
    row_hand_parts,
    row_lifted,
)
from experiments.candidate_audit.two_phase import restore


ROOT = Path("experiments/object_recovery")
SNAPSHOT = ROOT / "online_drop_snapshot.pt"
TARGET = 1

data = json.loads(
    (ROOT / "triangulation_result.json").read_text()
)
box_xyz = None

rec = torch.load(
    SNAPSHOT, map_location="cpu", weights_only=False
)


def load_calibration(config):
    """Extract released grasp parameters offline.

    The reference controller is initialized in a separate,
    reset simulator. Only its fixed grasp-center and finger
    parameters are retained.

    No source/goal/object pose is transferred.
    """
    env = VariedBoxEnv(config=config, resolution=128)

    try:
        controller = BoxStackController(env)

        # Force calibration for object 1, not the default
        # placement order.
        controller.order = [TARGET]
        controller.profiles.order = [TARGET]
        controller.cursor = 0
        controller.select(env)

        if controller.index != TARGET:
            raise RuntimeError(
                "Calibration selected the wrong object"
            )

        center = controller.center.copy()
        opened = controller.open.copy()
        closed = controller.closed.copy()

        # VariedBoxController's additional closure margin.
        spec = env.config.objects[TARGET]

        if spec.size[0] >= 0.060:
            previous_bias = (
                0.2 if spec.material == "purple" else 0.1
            )

            for j, name in enumerate(env.joint_names[3:]):
                if name.endswith(
                    ("PIP", "DIP", "IP", "MCP_FE")
                ):
                    closed[j] += 0.3 - previous_bias

            closed = np.clip(
                closed, env.low[3:], env.high[3:]
            )

        offset = env.rotation @ center

        return center, offset, opened, closed

    finally:
        env.close()


sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])

    # Online detector output supplies the stereo pixels.
    # The physical object pose is NOT consulted.
    from cube_pick.sharpa import CAMERAS
    from experiments.object_recovery.test_triangulation import (
        camera_ray, triangulate
    )

    pixels = np.asarray(
        rec["detector"]["pixels"], dtype=np.float64
    )

    rays = [
        camera_ray(sim, CAMERAS[c], pixels[c])[:2]
        for c in range(2)
    ]

    box_xyz, residuals = triangulate(rays)

    if max(residuals) > 0.012:
        raise RuntimeError("Stereo localization unreliable")

    print("========== AUTOMATIC RECOVERY HANDOFF ==========")
    print("Detected at:", rec["step"])
    print("Fall interval:",
          rec["detector"]["fall_start"],
          rec["detector"]["fall_end"])
    print("RGB target XYZ:", box_xyz.round(5))
    print("Stereo residual (mm):",
          (1000 * np.asarray(residuals)).round(3))
    print("Frozen planner goal index:",
          rec["planner"]["index"])

    center, offset, opened, closed = load_calibration(
        rec["config"]
    )

    wrist_start = sim.proprio()[:3].astype(float)

    # These are wrist-coordinate targets, NOT grasp-center
    # coordinates.
    clearance = 0.18

    above = np.r_[
        box_xyz[:2],
        clearance,
    ] - offset

    grasp = box_xyz - offset

    print("========== RECOVERY TARGET ==========")
    print("RGB box XYZ:", box_xyz.round(5))
    print("Grasp-center calibration:", center.round(5))
    print("World grasp offset:", offset.round(5))
    print("Starting wrist:", wrist_start.round(5))
    print("Wrist above box:", above.round(5))
    print("Wrist at grasp:", grasp.round(5))

    # Physical evaluation only.
    initial_pose = np.asarray(
        sim.privileged()["object_pose"]
    )[TARGET, :3].copy()

    records = []
    last_frames = []

    def evaluate(phase):
        row = sim.history[-1]

        contact = bool(
            (np.asarray(row_hand_parts(row)[0])[TARGET] >= 2).any()
        )

        lifted = bool(
            np.asarray(row_lifted(row))[TARGET]
        )

        position = np.asarray(
            sim.privileged()["object_pose"]
        )[TARGET, :3].copy()

        records.append({
            "step": int(sim.elapsed_steps),
            "phase": phase,
            "contact": contact,
            "lifted": lifted,
            "z": float(position[2]),
            "rise": float(
                position[2] - initial_pose[2]
            ),
            "xy": position[:2].tolist(),
        })

    def command(desired_wrist, fingers, limits):
        """Bounded raw actuator command.

        limits specify maximum target increments per step.
        """
        desired = np.r_[
            desired_wrist,
            fingers,
        ]

        delta = np.clip(
            desired - sim.targets,
            -limits,
            limits,
        )

        action = np.clip(
            delta / sim.action_scale,
            -1.0, 1.0
        ).astype(np.float32)

        sim.step(action)

    def move_to(name, desired, fingers, limits, max_steps=120,
                tolerance=0.005):
        print(f"\n[PHASE] {name}")

        for k in range(max_steps):
            command(desired, fingers, limits)
            evaluate(name)

            wrist = sim.proprio()[:3].astype(float)
            error = float(np.linalg.norm(wrist - desired))

            if k % 20 == 0:
                print(
                    f"  step={sim.elapsed_steps} "
                    f"wrist={wrist.round(4)} "
                    f"error_cm={100*error:.2f}"
                )

            if error < tolerance and k >= 4:
                print(
                    f"  reached after {k+1} steps "
                    f"(error={100*error:.3f} cm)"
                )
                return True

            if sim.status != "running":
                break

        print(f"  FAILED to reach {name}")
        return False

    def run_sequence():
        # 1. Raise hand before horizontal movement.
        clear = wrist_start.copy()
        clear[2] = above[2]

        if not move_to(
            "CLEAR",
            clear,
            opened,
            np.r_[[.003, .003, .006],
                  np.full(len(opened), np.inf)],
            max_steps=100,
        ):
            return

        # 2. Move above RGB-estimated object center.
        if not move_to(
            "APPROACH",
            above,
            opened,
            np.r_[[.005, .005, .006],
                  np.full(len(opened), np.inf)],
            max_steps=120,
        ):
            return

        # 3. Descend into the calibrated grasp pose.
        if not move_to(
            "DESCEND",
            grasp,
            opened,
            np.r_[[.003, .003, .004],
                  np.full(len(opened), np.inf)],
            max_steps=120,
            tolerance=0.006,
        ):
            return

        # 4. Close fingers gradually.
        print("\n[PHASE] CLOSE")

        for k in range(25):
            fraction = min(1.0, (k + 1) / 15)
            fingers = opened + fraction * (
                closed - opened
            )

            command(
                grasp,
                fingers,
                np.r_[[.003, .003, .004],
                      np.full(len(opened), np.inf)],
            )
            evaluate("CLOSE")

        # 5. Lift while retaining grip.
        lift = grasp.copy()
        lift[2] = above[2]

        move_to(
            "LIFT",
            lift,
            closed,
            np.r_[[.003, .003, .006],
                  np.full(len(opened), np.inf)],
            max_steps=120,
            tolerance=0.006,
        )

        # 6. Hold briefly to test grip retention.
        print("\n[PHASE] HOLD")

        for k in range(15):
            command(
                lift,
                closed,
                np.r_[[.003, .003, .003],
                      np.full(len(opened), np.inf)],
            )
            evaluate("HOLD")


        # 7. SHORT TRANSPORT RETENTION TEST
        # Direction comes from RGB pickup localization and
        # the known task placement goal, never object truth.
        goal_xy = np.array([
            sim.config.goal_x,
            sim.config.goal_y,
        ], dtype=float)

        direction = goal_xy - box_xyz[:2]
        direction /= max(np.linalg.norm(direction), 1e-9)

        wrist_before_transport = sim.proprio()[:3].astype(float)

        transport_target = wrist_before_transport.copy()
        transport_target[:2] += 0.05 * direction

        print("\\n[PHASE] TRANSPORT")
        print(
            "Transport displacement (cm):",
            (5.0 * direction).round(3)
        )

        move_to(
            "TRANSPORT",
            transport_target,
            closed,
            np.r_[
                [.003, .003, .003],
                np.full(len(closed), np.inf)
            ],
            max_steps=80,
            tolerance=0.004,
        )

        print("\\n[PHASE] TRANSPORT_HOLD")

        for k in range(10):
            command(
                transport_target,
                closed,
                np.r_[
                    [.003, .003, .003],
                    np.full(len(closed), np.inf)
                ],
            )
            evaluate("TRANSPORT_HOLD")


        # Offline diagnostic: RGB localization after transport.
        # No privileged position is used to select detections.
        from cube_pick.sharpa import CAMERAS
        from experiments.object_recovery.track_rgb import (
            color_masks, components
        )
        from experiments.object_recovery.test_triangulation import (
            camera_ray, triangulate
        )

        frames = sim.render()

        # Fixed grasp calibration provides a rough object-location
        # prior even if the box has shifted within the fingers.
        wrist_now = sim.proprio()[:3].astype(float)
        expected_center = wrist_now + offset

        candidates = []

        detections = [
            [
                d for d in components(color_masks(frames[cam])["blue"])
                if 15 <= d["area"] <= 300
            ]
            for cam in range(2)
        ]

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

                prior_distance = np.linalg.norm(
                    xyz - expected_center
                )
                ray_error = max(residuals)

                if prior_distance > 0.10 or ray_error > 0.015:
                    continue

                candidates.append((
                    prior_distance + 3 * ray_error,
                    xyz,
                    ray_error,
                    a["area"],
                    b["area"],
                    a,
                    b,
                ))

        candidates.sort(key=lambda c: c[0])

        print("\\n========== HELD-OBJECT RGB LOCALIZATION ==========")
        print("Wrist + grasp offset:", expected_center.round(5))
        print("Blue components:", [len(x) for x in detections])

        for rank, candidate in enumerate(candidates[:5]):
            score, xyz, residual, area0, area1, a, b = candidate
            print(
                f"Candidate {rank}: "
                f"xyz={xyz.round(5)} "
                f"ray_error_mm={1000*residual:.2f} "
                f"areas=({area0},{area1}) "
                f"score={score:.4f}"
            )

        # Validation only. Never use this value to choose
        # a candidate or command a recovery action.
        actual = np.asarray(
            sim.privileged()["object_pose"]
        )[TARGET, :3]

        if candidates:
            selected = candidates[0]
            _, centroid_xyz, _, _, _, a, b = selected

            # Alternative: center of each segmented bounding box.
            # Use the same associated components, without
            # selecting anything using ground truth.
            bbox_pixels = [
                np.array([
                    (d["x0"] + d["x1"]) / 2,
                    (d["y0"] + d["y1"]) / 2,
                ])
                for d in (a, b)
            ]

            bbox_rays = [
                camera_ray(
                    sim, CAMERAS[cam], bbox_pixels[cam]
                )[:2]
                for cam in range(2)
            ]

            bbox_xyz, bbox_residuals = triangulate(
                bbox_rays
            )

            print("\\n===== LOCALIZATION COMPARISON =====")
            print("Camera 0 bbox:", bbox_pixels[0])
            print("Camera 1 bbox:", bbox_pixels[1])

            print("Color centroid XYZ:",
                  centroid_xyz.round(5))
            print("Bounding-box XYZ:",
                  bbox_xyz.round(5))

            # Offline evaluation only.
            for name, estimate_test in [
                ("color_centroid", centroid_xyz),
                ("bounding_box", bbox_xyz),
            ]:
                xy_err = np.linalg.norm(
                    estimate_test[:2] - actual[:2]
                )
                xyz_err = np.linalg.norm(
                    estimate_test - actual
                )
                print(
                    f"[{name}] "
                    f"XY_error_cm={100*xy_err:.3f} "
                    f"3D_error_cm={100*xyz_err:.3f}"
                )

            print(
                "Bounding-box ray residuals (mm):",
                (100*np.array(bbox_residuals)*10).round(2)
            )

        if candidates:
            estimate = candidates[0][1]
            print(
                "RGB XY error (cm):",
                round(
                    100*np.linalg.norm(
                        estimate[:2] - actual[:2]
                    ), 3
                )
            )
            print(
                "RGB 3D error (cm):",
                round(
                    100*np.linalg.norm(
                        estimate - actual
                    ), 3
                )
            )
        else:
            print(
                "No reliable stereo association. "
                "Do not proceed with visual transport."
            )


        # FULL VISUAL-FEEDBACK TRANSPORT
        # No privileged object positions are used for control.
        print("\\n========== CLOSED-LOOP VISUAL TRANSPORT ==========")

        def locate_held_box(predicted_xyz):
            images = sim.render()
            options = []

            objects = [
                [
                    d for d in components(
                        color_masks(images[cam])["blue"]
                    )
                    if 15 <= d["area"] <= 300
                ]
                for cam in range(2)
            ]

            for a in objects[0]:
                for b in objects[1]:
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
                    distance = np.linalg.norm(xyz - predicted_xyz)

                    if residual > 0.015 or distance > 0.065:
                        continue

                    score = distance + 3.0 * residual
                    options.append((score, xyz, residual))

            if not options:
                return None, None

            options.sort(key=lambda x: x[0])
            _, xyz, residual = options[0]
            return xyz, residual

        current_estimate = candidates[0][1].copy()
        target_xy = np.array(
            [sim.config.goal_x, sim.config.goal_y],
            dtype=float
        )

        visual_transport_ok = True

        for correction in range(8):
            error_xy = target_xy - current_estimate[:2]
            distance = np.linalg.norm(error_xy)

            print(
                f"[CORRECTION {correction}] "
                f"visual_xy={current_estimate[:2].round(4)} "
                f"error_cm={distance*100:.2f}"
            )

            if distance < 0.008:
                print("[VISUAL] Placement XY tolerance reached")
                break

            displacement = (
                error_xy / distance * min(0.04, distance)
            )

            wrist_before = sim.proprio()[:3].astype(float)
            desired = wrist_before.copy()
            desired[:2] += displacement

            reached = move_to(
                "VISUAL_TRANSPORT",
                desired,
                closed,
                np.r_[
                    [.003, .003, .003],
                    np.full(len(closed), np.inf)
                ],
                max_steps=80,
                tolerance=0.004,
            )

            if not reached:
                print("[VISUAL] Wrist target not reached")
                visual_transport_ok = False
                break

            wrist_after = sim.proprio()[:3].astype(float)

            # Motion-based prior for the same tracked object.
            # This is a prediction, not an assumed rigid grasp.
            predicted_xyz = current_estimate + (
                wrist_after - wrist_before
            )

            updated, residual = locate_held_box(predicted_xyz)

            if updated is None:
                print("[VISUAL] Object association lost")
                visual_transport_ok = False
                break

            innovation = np.linalg.norm(
                updated - predicted_xyz
            )

            print(
                f"  new_xyz={updated.round(4)} "
                f"ray_error_mm={residual*1000:.2f} "
                f"motion_innovation_cm={innovation*100:.2f}"
            )

            current_estimate = updated

        # Hold the final actuator targets without opening.
        wrist_final = sim.proprio()[:3].astype(float)

        for _ in range(10):
            command(
                wrist_final,
                closed,
                np.r_[
                    [.003, .003, .003],
                    np.full(len(closed), np.inf)
                ],
            )
            evaluate("FINAL_TRANSPORT_HOLD")


        # POST-DROP RGB RELOCALIZATION
        # Search for the same blue box near its predicted
        # trajectory, without using privileged object position.
        print("\\n========== POST-DROP RELOCALIZATION ==========")

        images = sim.render()
        components_by_camera = [
            [
                d for d in components(
                    color_masks(images[cam])["blue"]
                )
                if 15 <= d["area"] <= 300
            ]
            for cam in range(2)
        ]

        # Predict where the object would have moved if it
        # had remained attached to the hand. This is only
        # an association prior, not a forced object location.
        predicted_drop_xyz = (
            current_estimate
            + sim.proprio()[:3].astype(float)
            - wrist_before
        )

        print(
            "Motion-predicted position:",
            predicted_drop_xyz.round(5)
        )

        drop_candidates = []

        for a in components_by_camera[0]:
            for b in components_by_camera[1]:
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
                horizontal_distance = np.linalg.norm(
                    xyz[:2] - predicted_drop_xyz[:2]
                )

                # Dropped objects must be near table height.
                # This is a broad workspace constraint,
                # not a privileged pose measurement.
                if not 0.015 <= xyz[2] <= 0.10:
                    continue
                if residual > 0.012:
                    continue
                if horizontal_distance > 0.12:
                    continue

                score = horizontal_distance + 3 * residual

                drop_candidates.append({
                    "score": score,
                    "xyz": xyz,
                    "residual": residual,
                    "areas": (a["area"], b["area"]),
                })

        drop_candidates.sort(
            key=lambda d: d["score"]
        )

        print(
            "Candidate count:",
            len(drop_candidates)
        )

        for rank, candidate in enumerate(
            drop_candidates[:8]
        ):
            print(
                f"[DROP CANDIDATE {rank}] "
                f"xyz={candidate['xyz'].round(5)} "
                f"residual_mm="
                f"{1000*candidate['residual']:.2f} "
                f"areas={candidate['areas']}"
            )

        if drop_candidates:
            estimate = drop_candidates[0]["xyz"]

            # Offline validation only.
            actual = np.asarray(
                sim.privileged()["object_pose"]
            )[TARGET, :3]

            print(
                "[OFFLINE] Actual dropped XYZ:",
                actual.round(5)
            )
            print(
                "[OFFLINE] Relocalization error (cm):",
                round(
                    100*np.linalg.norm(
                        estimate - actual
                    ), 3
                )
            )

            # Don't use this estimate for automatic grasping
            # until object association has been validated.
            if len(drop_candidates) > 1:
                margin = (
                    drop_candidates[1]["score"]
                    - drop_candidates[0]["score"]
                )
                print(
                    "Association score margin:",
                    round(margin, 5)
                )
        else:
            print(
                "[RECOVERY] No suitable dropped-box "
                "candidate found"
            )

        # Final image-space measurement.
        final_visual, final_residual = locate_held_box(
            current_estimate
        )

        print("\\n========== FINAL VISUAL TRANSPORT RESULT ==========")
        print("Transport completed:", visual_transport_ok)

        if final_visual is not None:
            visual_error = np.linalg.norm(
                final_visual[:2] - target_xy
            )
            print("Visual object XYZ:", final_visual.round(5))
            print("Visual goal XY error (cm):",
                  round(100*visual_error, 3))
        else:
            print("Final visual localization unavailable")

        # Offline physics evaluation only.
        actual_final = np.asarray(
            sim.privileged()["object_pose"]
        )[TARGET, :3].copy()

        physics_error = np.linalg.norm(
            actual_final[:2] - target_xy
        )

        print("OFFLINE actual XYZ:", actual_final.round(5))
        print("OFFLINE goal XY error (cm):",
              round(100*physics_error, 3))

        final_row = sim.history[-1]
        print(
            "OFFLINE final contact:",
            bool(
                (
                    np.asarray(row_hand_parts(final_row)[0])[TARGET]
                    >= 2
                ).any()
            )
        )
        print(
            "OFFLINE final lifted:",
            bool(np.asarray(row_lifted(final_row))[TARGET])
        )

        # Keep the hand closed. Do not release yet.

        # SECOND RGB-GUIDED PICKUP ATTEMPT
        # The target comes from post-drop stereo association.
        # Privileged measurements remain evaluation-only.
        print("\\n========== SECOND RGB-GUIDED PICKUP ==========")

        if len(drop_candidates) != 1:
            print(
                "[RECOVERY 2] Ambiguous or missing object "
                "association. Abort pickup."
            )
        else:
            new_box_xyz = drop_candidates[0]["xyz"].copy()

            new_above = np.r_[
                new_box_xyz[:2], 0.18
            ] - offset

            new_grasp = new_box_xyz - offset

            start_record = len(records)
            wrist_now = sim.proprio()[:3].astype(float)

            print("[RECOVERY 2] RGB target:", new_box_xyz.round(5))
            print("[RECOVERY 2] Wrist above:", new_above.round(5))
            print("[RECOVERY 2] Wrist grasp:", new_grasp.round(5))

            clear_target = wrist_now.copy()
            clear_target[2] = new_above[2]

            ok = move_to(
                "REGRASP2_CLEAR",
                clear_target,
                opened,
                np.r_[
                    [.003, .003, .006],
                    np.full(len(opened), np.inf)
                ],
                max_steps=100,
            )

            if ok:
                ok = move_to(
                    "REGRASP2_APPROACH",
                    new_above,
                    opened,
                    np.r_[
                        [.005, .005, .006],
                        np.full(len(opened), np.inf)
                    ],
                    max_steps=120,
                )

            if ok:
                ok = move_to(
                    "REGRASP2_DESCEND",
                    new_grasp,
                    opened,
                    np.r_[
                        [.003, .003, .004],
                        np.full(len(opened), np.inf)
                    ],
                    max_steps=120,
                    tolerance=.006,
                )

            if ok:
                print("\\n[PHASE] REGRASP2_CLOSE")

                for k in range(25):
                    fraction = min(1.0, (k + 1) / 15)
                    fingers = opened + fraction * (closed - opened)

                    command(
                        new_grasp,
                        fingers,
                        np.r_[
                            [.003, .003, .004],
                            np.full(len(opened), np.inf)
                        ],
                    )
                    evaluate("REGRASP2_CLOSE")

                new_lift = new_grasp.copy()
                new_lift[2] = new_above[2]

                ok = move_to(
                    "REGRASP2_LIFT",
                    new_lift,
                    closed,
                    np.r_[
                        [.003, .003, .006],
                        np.full(len(opened), np.inf)
                    ],
                    max_steps=120,
                    tolerance=.006,
                )

            if ok:
                for _ in range(15):
                    command(
                        new_lift,
                        closed,
                        np.r_[
                            [.003, .003, .003],
                            np.full(len(opened), np.inf)
                        ],
                    )
                    evaluate("REGRASP2_HOLD")

            new_records = records[start_record:]
            lift_rows = [
                r for r in new_records
                if r["phase"] in (
                    "REGRASP2_LIFT",
                    "REGRASP2_HOLD",
                )
            ]
            hold_rows = [
                r for r in new_records
                if r["phase"] == "REGRASP2_HOLD"
            ]

            # All rises in records are relative to the FIRST
            # dropped position; both resting heights are similar.
            # Compare to the new drop's measured RGB height
            # using the offline object-Z measurements.
            sustained = sum(
                r["contact"]
                and r["z"] > new_box_xyz[2] + .02
                for r in lift_rows
            )

            held_at_end = (
                len(hold_rows) >= 5
                and all(
                    r["contact"]
                    and r["lifted"]
                    for r in hold_rows[-5:]
                )
            )

            success = bool(
                ok and sustained >= 5 and held_at_end
            )

            print("\\n========== SECOND PICKUP RESULT ==========")
            print("Motion phases completed:", ok)
            print("New attempt control steps:", len(new_records))
            print("New contact steps:", sum(
                r["contact"] for r in new_records
            ))
            print("New lifted steps:", sum(
                r["lifted"] for r in new_records
            ))
            print("Sustained pickup steps:", sustained)
            print("Held during final 5 steps:", held_at_end)
            print("SECOND PICKUP SUCCESS:", success)

            result_second = {
                "scene": 100164,
                "target": TARGET,
                "rgb_target_xyz": new_box_xyz.tolist(),
                "motion_completed": bool(ok),
                "sustained_steps": int(sustained),
                "held_at_end": bool(held_at_end),
                "success": success,
                "records": new_records,
            }

            (
                ROOT / "second_pickup_result.json"
            ).write_text(
                json.dumps(result_second, indent=2)
            )


        # Preserve the post-recovery physical state for
        # independent transport and placement experiments.
        if (
            "result_second" in locals()
            and result_second["success"]
        ):
            from experiments.candidate_audit.two_phase import snapshot

            saved = {
                "config": rec["config"],
                "sim": snapshot(sim),
                "target_object": TARGET,
                "rgb_pickup_xyz": new_box_xyz.copy(),
                "grasp_offset": offset.copy(),
                "open_fingers": opened.copy(),
                "closed_fingers": closed.copy(),
                "recovery_attempt": 2,
            }

            output = ROOT / "second_pickup_snapshot.pt"
            torch.save(saved, output)

            print(
                "[SAVED] Successful held-object snapshot:",
                output
            )
        last_frames.append(
            np.concatenate(list(sim.render()), axis=1)
        )

    run_sequence()

    print("\n========== PICKUP EVALUATION ==========")

    if records:
        max_rise = max(r["rise"] for r in records)

        contacts = sum(r["contact"] for r in records)
        lifted = sum(r["lifted"] for r in records)

        final_position = np.asarray(
            sim.privileged()["object_pose"]
        )[TARGET, :3]

        print("Executed control steps:", len(records))
        print("Contact steps:", contacts)
        print("Lifted steps:", lifted)
        print("Max object rise (cm):", round(max_rise * 100, 3))
        print("Final object XYZ:", final_position.round(5))

        # Conservative first-pass outcome definition.
        lift_records = [
            r for r in records
            if r["phase"] in ("LIFT", "HOLD")
        ]

        joint_success = sum(
            r["contact"] and r["rise"] > 0.02
            for r in lift_records
        )

        success = joint_success >= 5

        print(
            "Sustained contact + >2cm rise:",
            joint_success,
            "steps",
        )
        print("OFFLINE PICKUP SUCCESS:", success)

        result = {
            "scene": 100164,
            "snapshot_step": 150,
            "target": TARGET,
            "rgb_target": box_xyz.tolist(),
            "max_rise_m": float(max_rise),
            "contact_steps": int(contacts),
            "lifted_steps": int(lifted),
            "joint_success_steps": int(joint_success),
            "offline_success": bool(success),
            "records": records,
        }

        output = ROOT / "pickup_result.json"
        output.write_text(json.dumps(result, indent=2))

        print("[SAVED]", output)

finally:
    sim.close()
