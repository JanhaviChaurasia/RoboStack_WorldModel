"""Continuous frozen-JEPA -> RGB recovery -> official score test.

One task environment and one physical simulation throughout the episode.
No intermediate simulator snapshots are loaded.

Current scope:
    - RGB failure detection
    - Recovery of the detected blue box
    - RGB-guided transport
    - Conservative visual placement
    - Official hands-off finalization

This is a scene-specific integration test, not yet the complete
multi-object recovery supervisor.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.box_stacking import BoxStackController
from cube_pick.sharpa import CAMERAS

from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.evaluate import scene_goal_frames

from experiments.candidate_audit.two_phase import (
    create_agent, image, GOALS
)
from experiments.object_recovery.online_failure_monitor import (
    OnlineDropObserver
)
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

ROOT = Path("experiments/object_recovery")
ROOT.mkdir(parents=True, exist_ok=True)


def calibration(config, target=1):
    """Extract fixed hand calibration in a separate environment.

    Provisional: uses the supplied controller's fixed hand
    parameters. No calibrated object's pose or source is
    transferred into the live simulation.
    """
    env = VariedBoxEnv(config=config, resolution=128)
    try:
        ctrl = BoxStackController(env)
        ctrl.order = [target]
        ctrl.profiles.order = [target]
        ctrl.cursor = 0
        ctrl.select(env)

        if ctrl.index != target:
            raise RuntimeError("Calibration target mismatch")

        center = ctrl.center.copy()
        opened = ctrl.open.copy()
        closed = ctrl.closed.copy()

        spec = env.config.objects[target]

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

        return env.rotation @ center, opened, closed
    finally:
        env.close()


class RecoveryController:
    def __init__(self, sim, target=1, color="blue"):
        self.sim = sim
        self.target = target
        self.color = color
        self.offset, self.opened, self.closed = calibration(
            sim.config, target
        )

        self.goal = np.array([
            sim.config.goal_x,
            sim.config.goal_y
        ], dtype=float)

        self.steps = 0

    def command(self, wrist, fingers, wrist_limit):
        if self.sim.status != "running":
            return False

        desired = np.r_[wrist, fingers]
        limits = np.r_[
            np.asarray(wrist_limit, dtype=float),
            np.full(len(fingers), np.inf)
        ]

        delta = np.clip(
            desired - self.sim.targets,
            -limits,
            limits
        )

        action = np.clip(
            delta / self.sim.action_scale,
            -1, 1
        ).astype(np.float32)

        self.sim.step(action)
        self.steps += 1
        return self.sim.status == "running"

    def move(self, phase, desired, fingers,
             limits, max_steps=120, tolerance=.005):
        print(f"[RECOVERY] {phase}", flush=True)

        for k in range(max_steps):
            if not self.command(desired, fingers, limits):
                return False

            wrist = self.sim.proprio()[:3].astype(float)
            error = np.linalg.norm(wrist - desired)

            if error < tolerance and k >= 4:
                print(
                    f"  reached at step {self.sim.elapsed_steps}, "
                    f"error_cm={100*error:.2f}",
                    flush=True
                )
                return True

        wrist = self.sim.proprio()[:3].astype(float)
        target = np.asarray(desired, dtype=float)

        print(f"  FAILED: {phase}", flush=True)
        print("  final wrist:", wrist.round(5), flush=True)
        print("  desired wrist:", target.round(5), flush=True)
        print(
            "  residual error (cm):",
            (100 * (target - wrist)).round(3),
            flush=True
        )
        print(
            "  actuator wrist targets:",
            self.sim.targets[:3].round(5),
            flush=True
        )
        print(
            "  simulator status:",
            self.sim.status,
            flush=True
        )
        return False

    def triangulate_pixels(self, pixels):
        rays = [
            camera_ray(
                self.sim, CAMERAS[c],
                np.asarray(pixels[c], dtype=float)
            )[:2]
            for c in range(2)
        ]
        xyz, residuals = triangulate(rays)
        return np.asarray(xyz), max(residuals)

    def locate(self, prior=None, mode="held"):
        """RGB-only stereo association, with geometric priors."""
        frames = self.sim.render()

        import os

        max_component_area = (
            350
            if os.environ.get(
                "ROBO_EXTENDED_COMPONENT_AREA", "0"
            ) == "1"
            else 300
        )

        detections = [
            [
                d for d in components(
                    color_masks(frames[c])[self.color]
                )
                if 15 <= d["area"] <= max_component_area
            ]
            for c in range(2)
        ]

        wrist = self.sim.proprio()[:3].astype(float)
        hand_prior = wrist + self.offset

        candidates = []

        for a in detections[0]:
            for b in detections[1]:
                pixels = [
                    [a["cx"], a["cy"]],
                    [b["cx"], b["cy"]]
                ]

                try:
                    xyz, residual = self.triangulate_pixels(
                        pixels
                    )
                except (
                    RuntimeError, ValueError,
                    np.linalg.LinAlgError
                ):
                    continue

                # A slightly larger stereo residual is
                # permissible only with two independent
                # geometric consistency checks.
                import os

                if residual > .012:
                    adaptive = (
                        os.environ.get(
                            "ROBO_ADAPTIVE_STEREO", "0"
                        ) == "1"
                        and mode == "held"
                        and prior is not None
                        and residual <= .018
                        and np.linalg.norm(
                            xyz - prior
                        ) <= .030
                        and np.linalg.norm(
                            xyz - hand_prior
                        ) <= .060
                    )

                    if not adaptive:
                        continue

                    print(
                        "[ADAPTIVE STEREO]",
                        f"step={self.sim.elapsed_steps}",
                        f"object={self.target}",
                        f"residual_mm={1000*residual:.2f}",
                        f"prior_error_cm="
                        f"{100*np.linalg.norm(xyz-prior):.2f}",
                        flush=True,
                    )

                if mode == "held":
                    if not .09 <= xyz[2] <= .55:
                        continue
                    hand_distance = np.linalg.norm(
                        xyz - hand_prior
                    )
                    if hand_distance > .10:
                        continue
                else:
                    if not .015 <= xyz[2] <= .10:
                        continue
                    hand_distance = 0.0

                motion_distance = (
                    np.linalg.norm(xyz - prior)
                    if prior is not None else 0.0
                )

                if prior is not None:
                    gate = .055 if mode == "held" else .12
                    # Ground localization only constrains XY.
                    if mode == "ground":
                        motion_distance = np.linalg.norm(
                            xyz[:2] - prior[:2]
                        )

                    if motion_distance > gate:
                        continue

                score = (
                    motion_distance
                    + 2.0 * residual
                    + 0.1 * hand_distance
                )

                candidates.append(
                    (score, xyz, residual)
                )

        candidates.sort(key=lambda item: item[0])

        if not candidates:
            import os

            if (
                mode == "held"
                and os.environ.get(
                    "ROBO_DEBUG_STEREO", "0"
                ) == "1"
            ):
                count = getattr(
                    self, "_stereo_debug_count", 0
                )

                if count < 6:
                    self._stereo_debug_count = count + 1

                    raw = [
                        components(
                            color_masks(frames[c])[self.color]
                        )
                        for c in range(2)
                    ]

                    print(
                        "[STEREO DEBUG]",
                        f"step={self.sim.elapsed_steps}",
                        f"object={self.target}",
                        f"color={self.color}",
                        f"raw_blobs={[len(x) for x in raw]}",
                        f"filtered_blobs={[len(x) for x in detections]}",
                        f"raw_areas={[sorted([d['area'] for d in x], reverse=True)[:8] for x in raw]}",
                        flush=True,
                    )

                    rejected = {
                        "triangulation": 0,
                        "residual": 0,
                        "height": 0,
                        "hand_gate": 0,
                        "motion_gate": 0,
                    }
                    nearest = []

                    for a in detections[0]:
                        for b in detections[1]:
                            try:
                                xyz, res = self.triangulate_pixels(
                                    [[a["cx"], a["cy"]],
                                     [b["cx"], b["cy"]]]
                                )
                            except (
                                RuntimeError,
                                ValueError,
                                np.linalg.LinAlgError,
                            ):
                                rejected["triangulation"] += 1
                                continue

                            hd = float(np.linalg.norm(
                                xyz - hand_prior
                            ))
                            md = (
                                float(np.linalg.norm(xyz - prior))
                                if prior is not None else 0.0
                            )

                            nearest.append(
                                (round(md, 4),
                                 round(hd, 4),
                                 round(float(res), 4),
                                 np.asarray(xyz).round(4).tolist())
                            )

                            if res > .012:
                                rejected["residual"] += 1
                            elif not .09 <= xyz[2] <= .55:
                                rejected["height"] += 1
                            elif hd > .10:
                                rejected["hand_gate"] += 1
                            elif prior is not None and md > .055:
                                rejected["motion_gate"] += 1

                    print(
                        "[STEREO REJECTION]",
                        rejected,
                        "nearest=",
                        sorted(nearest)[:4],
                        flush=True,
                    )

                    from pathlib import Path
                    from PIL import Image

                    folder = Path(
                        "experiments/phase_world_model/"
                        "learning_data/stereo_failure_debug"
                    )
                    folder.mkdir(parents=True, exist_ok=True)

                    pair = np.concatenate(
                        [np.asarray(f, dtype=np.uint8)
                         for f in frames[:2]],
                        axis=1,
                    )

                    Image.fromarray(pair).save(
                        folder /
                        f"step_{self.sim.elapsed_steps}_"
                        f"object_{self.target}.png"
                    )

            return None, None

        return candidates[0][1], candidates[0][2]

    def pickup(self, box_xyz):
        """Previously validated bounded RGB-guided grasp."""
        print("\n========== RGB PICKUP ==========", flush=True)
        print("Target:", np.round(box_xyz, 5), flush=True)

        wrist_start = self.sim.proprio()[:3].astype(float)

        above = np.r_[
            box_xyz[:2], .18
        ] - self.offset

        grasp = box_xyz - self.offset

        clear = wrist_start.copy()
        clear[2] = above[2]

        import os

        if (
            os.environ.get("ROBO_FAST_HANDOFF") == "1"
            and wrist_start[2] > above[2] + .025
        ):
            transfer = np.r_[
                above[:2], wrist_start[2]
            ]

            stages = [
                (
                    "HIGH_CLEARANCE_TRANSFER",
                    transfer,
                    [.010, .010, .006],
                    140,
                    .008,
                ),
                (
                    "DESCEND",
                    grasp,
                    [.003, .003, .006],
                    150,
                    .006,
                ),
            ]
        else:
            stages = [
                ("CLEAR", clear, [.003, .003, .006], 100, .005),
                ("APPROACH", above, [.005, .005, .006], 120, .005),
                ("DESCEND", grasp, [.003, .003, .004], 120, .006),
            ]

        for name, desired, limits, budget, tolerance in stages:
            reached = self.move(
                name, desired, self.opened,
                limits, budget, tolerance
            )

            if not reached:
                # Reachable-height grasp fallback for tall boxes.
                # Validated previously on the 8.5 cm purple box.
                box_height = float(
                    self.sim.config.objects[self.target].size[2]
                )

                if name != "DESCEND" or box_height < .075:
                    return False

                actual = self.sim.proprio()[:3].astype(float)
                xy_error = float(np.linalg.norm(
                    actual[:2] - desired[:2]
                ))
                z_error = float(actual[2] - desired[2])

                # Experimental fallback for a tall box.
                # Do not force the wrist further downward.
                if not (
                    xy_error < .006
                    and .005 < z_error < .025
                    and self.sim.status == "running"
                ):
                    return False

                print(
                    "[GRASP FALLBACK] Testing reachable height",
                    flush=True
                )
                print(
                    "[GRASP FALLBACK] Actual wrist:",
                    actual.round(5),
                    flush=True
                )
                print(
                    "[GRASP FALLBACK] Z above target (cm):",
                    round(100*z_error, 3),
                    flush=True
                )

                # Use actual proprioception, not privileged
                # object position, for the grasp command.
                grasp = actual.copy()

        print("[RECOVERY] CLOSE", flush=True)

        for k in range(25):
            fraction = min(1.0, (k + 1) / 15)
            fingers = self.opened + fraction * (
                self.closed - self.opened
            )

            if not self.command(
                grasp, fingers, [.003, .003, .004]
            ):
                return False

        lift = grasp.copy()
        lift[2] = above[2]

        if not self.move(
            "LIFT", lift, self.closed,
            [.003, .003, .006], 120, .006
        ):
            return False

        for _ in range(15):
            if not self.command(
                lift, self.closed, [.003, .003, .003]
            ):
                return False

        observed, residual = self.locate(mode="held")

        if observed is None:
            print("[RECOVERY] No visually held box", flush=True)
            return False

        print(
            "[RECOVERY] Held RGB XYZ:",
            np.round(observed, 5),
            "ray_mm:",
            round(1000*residual, 2),
            flush=True
        )
        return True

    def transport(self, prefix_hold_steps=10):
        """Short retention prefix, then visual closed-loop transport.

        Default preserves the previously validated controller.
        Alternative holds are research interventions only.
        """
        if not isinstance(prefix_hold_steps, int) or not (
            0 <= prefix_hold_steps <= 60
        ):
            raise ValueError("Invalid prefix hold duration")
        print("\\n========== VISUAL TRANSPORT ==========", flush=True)

        # The immediate post-pickup RGB measurement was unreliable:
        # ray residual ~11.6 mm in the first continuous run.
        # First execute the previously validated 5 cm retention
        # prefix and 10-step hold, then initialize tracking.
        wrist_before = self.sim.proprio()[:3].astype(float)
        rough_center = wrist_before + self.offset

        direction = self.goal - rough_center[:2]
        norm = float(np.linalg.norm(direction))

        if norm < 1e-8:
            return False, "invalid_transport_direction", None

        direction /= norm

        prefix_target = wrist_before.copy()
        prefix_target[:2] += .05 * direction

        print(
            "[TRANSPORT] 5 cm retention prefix",
            flush=True
        )

        if not self.move(
            "TRANSPORT_PREFIX",
            prefix_target,
            self.closed,
            [.003, .003, .003],
            max_steps=80,
            tolerance=.004,
        ):
            return False, "prefix_motion_failed", None

        for _ in range(prefix_hold_steps):
            if not self.command(
                prefix_target,
                self.closed,
                [.003, .003, .003],
            ):
                return False, "prefix_hold_interrupted", None

        # Start the slip reference only after the prefix.
        current, residual = self.locate(mode="held")

        if current is None:
            return False, "prefix_tracking_lost", None

        print(
            "[TRANSPORT] Post-prefix RGB XYZ:",
            np.round(current, 5),
            "ray_mm:",
            round(1000 * residual, 2),
            flush=True
        )

        # Require a better measurement than the rejected
        # post-pickup initialization.
        if residual > .008:
            return False, "poor_reference_quality", current

        wrist = self.sim.proprio()[:3].astype(float)
        reference_relative_z = current[2] - wrist[2]

        print(
            "[TRANSPORT] Relative-Z reference (cm):",
            round(100 * reference_relative_z, 3),
            flush=True
        )

        occlusion_bridges_used = 0

        for iteration in range(80):
            error = self.goal - current[:2]
            distance = float(np.linalg.norm(error))

            print(
                f"[TRANSPORT {iteration:02d}] "
                f"step={self.sim.elapsed_steps} "
                f"error_cm={100*distance:.2f}",
                flush=True
            )

            if distance < .010:
                return True, "visual_goal_reached", current

            before = self.sim.proprio()[:3].astype(float)

            # Conservative profile is unchanged by default.
            # Faster profile is an experimental intervention.
            import os
            profile = os.environ.get(
                "ROBO_TRANSPORT_PROFILE", "conservative"
            )
            if profile not in ("conservative", "fast"):
                raise ValueError(
                    f"Unknown transport profile: {profile}"
                )

            xy_step = .015 if profile == "fast" else .01
            xy_limit = .003 if profile == "fast" else .002

            move_xy = error / distance * min(
                xy_step, distance
            )

            desired = before.copy()
            desired[:2] += move_xy

            shadow = getattr(self, "transport_shadow", None)
            if shadow is not None:
                shadow.begin_iteration(
                    iteration, current, error, distance, before
                )

            for _ in range(5):
                if not self.command(
                    desired, self.closed,
                    [xy_limit, xy_limit, .002]
                ):
                    return False, "episode_ended", current

            after = self.sim.proprio()[:3].astype(float)
            prior = current + (after - before)

            updated, residual = self.locate(
                prior=prior, mode="held"
            )

            if shadow is not None:
                shadow.end_iteration(
                    observed=updated,
                    residual=residual,
                )

            if (
                updated is None
                and os.environ.get(
                    "ROBO_HELD_TRACKING_RECOVERY", "0"
                ) == "1"
            ):
                print(
                    "[RGB RECOVERY] Lost held-object stereo; "
                    "stopping XY transport",
                    flush=True,
                )

                # Try stationary re-observation first.
                # This uses executed wrist motion and the
                # last visual position, not privileged poses.
                for retry in range(3):
                    hold = self.sim.proprio()[:3].astype(float)

                    if not self.command(
                        hold, self.closed,
                        [.002, .002, .002]
                    ):
                        break

                    actual = self.sim.proprio()[:3].astype(float)

                    updated, residual = self.locate(
                        prior=prior + (actual - after),
                        mode="held",
                    )

                    if updated is not None and residual <= .008:
                        after = actual
                        print(
                            "[RGB RECOVERED]",
                            f"method=stationary retry={retry+1}",
                            f"step={self.sim.elapsed_steps}",
                            flush=True,
                        )
                        break

                    updated = None

                # Small upward motion can improve camera
                # visibility, but is not guaranteed to.
                if updated is None and self.sim.status == "running":
                    start = self.sim.proprio()[:3].astype(float)
                    target = start.copy()
                    target[2] += .010

                    if target[2] <= .55:
                        if self.move(
                            "RGB_RECOVERY_LIFT",
                            target,
                            self.closed,
                            [.002, .002, .004],
                            max_steps=20,
                            tolerance=.006,
                        ):
                            actual = self.sim.proprio()[:3].astype(float)
                            updated, residual = self.locate(
                                prior=prior + (actual - after),
                                mode="held",
                            )

                            if updated is not None and residual <= .008:
                                after = actual
                                print(
                                    "[RGB RECOVERED]",
                                    "method=small_lift",
                                    f"step={self.sim.elapsed_steps}",
                                    flush=True,
                                )
                            else:
                                updated = None

                if updated is None:
                    print(
                        "[RGB RECOVERY FAILED]",
                        f"step={self.sim.elapsed_steps}",
                        flush=True,
                    )

            # Experimental bounded continuation through a
            # short stereo occlusion. No privileged poses.
            if (
                updated is None
                and os.environ.get(
                    "ROBO_OCCLUSION_BRIDGE", "0"
                ) == "1"
                and occlusion_bridges_used < 2
                and self.sim.status == "running"
            ):
                ground_prior = np.array([
                    prior[0], prior[1], .03
                ], dtype=float)

                ground, ground_residual = self.locate(
                    prior=ground_prior,
                    mode="ground",
                )

                if ground is not None:
                    print(
                        "[OCCLUSION GROUND VETO]",
                        f"step={self.sim.elapsed_steps}",
                        f"xyz={np.round(ground, 4)}",
                        flush=True,
                    )

                else:
                    # The last observation was valid. Predict
                    # just one small motion using wrist movement.
                    remaining = self.goal - prior[:2]
                    remaining_norm = float(
                        np.linalg.norm(remaining)
                    )

                    if remaining_norm > .01:
                        start_wrist = (
                            self.sim.proprio()[:3]
                            .astype(float)
                        )

                        target_wrist = start_wrist.copy()
                        target_wrist[:2] += (
                            remaining / remaining_norm
                            * min(.012, remaining_norm)
                        )

                        occlusion_bridges_used += 1

                        print(
                            "[OCCLUSION BRIDGE]",
                            f"step={self.sim.elapsed_steps}",
                            f"attempt={occlusion_bridges_used}",
                            f"remaining_cm={100*remaining_norm:.2f}",
                            flush=True,
                        )

                        completed = True

                        for _ in range(5):
                            if not self.command(
                                target_wrist,
                                self.closed,
                                [xy_limit, xy_limit, .002],
                            ):
                                completed = False
                                break

                        after_bridge = (
                            self.sim.proprio()[:3]
                            .astype(float)
                        )

                        bridge_prior = (
                            prior + after_bridge - start_wrist
                        )

                        if completed:
                            candidate, candidate_residual = (
                                self.locate(
                                    prior=bridge_prior,
                                    mode="held",
                                )
                            )

                            if candidate is not None:
                                updated = candidate
                                residual = candidate_residual
                                after = after_bridge

                                print(
                                    "[OCCLUSION REACQUIRED]",
                                    f"step={self.sim.elapsed_steps}",
                                    f"residual_mm={1000*residual:.2f}",
                                    flush=True,
                                )
                            else:
                                print(
                                    "[OCCLUSION UNRESOLVED]",
                                    f"step={self.sim.elapsed_steps}",
                                    flush=True,
                                )

            if (
                updated is None
                and os.environ.get(
                    "ROBO_MONO_AUDIT", "0"
                ) == "1"
            ):
                # Passive RGB geometry audit.
                # Uses only cameras and proprioceptive prediction.
                audit_frames = self.sim.render()

                for cam_idx in range(2):
                    blobs = components(
                        color_masks(
                            audit_frames[cam_idx]
                        )[self.color]
                    )

                    ranked = []

                    for blob in blobs:
                        try:
                            origin, direction = camera_ray(
                                self.sim,
                                CAMERAS[cam_idx],
                                np.array([
                                    blob["cx"],
                                    blob["cy"],
                                ], dtype=float),
                            )[:2]

                            origin = np.asarray(
                                origin, dtype=float
                            ).reshape(3)
                            direction = np.asarray(
                                direction, dtype=float
                            ).reshape(3)

                            direction /= np.linalg.norm(
                                direction
                            )

                            difference = prior - origin

                            depth = float(
                                np.dot(
                                    difference,
                                    direction
                                )
                            )

                            ray_error = float(
                                np.linalg.norm(
                                    difference
                                    - depth * direction
                                )
                            )

                            ranked.append({
                                "ray_error_cm": round(
                                    100 * ray_error, 3
                                ),
                                "depth_m": round(depth, 4),
                                "area": blob["area"],
                                "normal_area": bool(
                                    15 <= blob["area"] <= 300
                                ),
                                "pixel": [
                                    round(blob["cx"], 1),
                                    round(blob["cy"], 1),
                                ],
                            })

                        except (
                            ValueError,
                            RuntimeError,
                            np.linalg.LinAlgError,
                        ):
                            continue

                    ranked.sort(
                        key=lambda x: x["ray_error_cm"]
                    )

                    print(
                        "[MONO AUDIT]",
                        f"step={self.sim.elapsed_steps}",
                        f"object={self.target}",
                        f"camera={cam_idx}",
                        f"blobs={len(blobs)}",
                        f"nearest={ranked[:4]}",
                        flush=True,
                    )

            if updated is None:
                print(
                    "[TRACKING LOST] step=",
                    self.sim.elapsed_steps,
                    "predicted_xyz=",
                    np.round(prior, 5),
                    flush=True
                )

                # Offline diagnostics ONLY.
                from assignment.training.data.signals import (
                    row_hand_parts, row_lifted
                )

                physical_xyz = np.asarray(
                    self.sim.privileged()["object_pose"]
                )[self.target, :3].copy()

                history_row = self.sim.history[-1]
                contact = bool(
                    (np.asarray(
                        row_hand_parts(history_row)[0]
                    )[self.target] >= 2).any()
                )
                lifted = bool(
                    np.asarray(row_lifted(history_row))[
                        self.target
                    ]
                )

                print(
                    "[OFFLINE FAILURE] object_xyz=",
                    physical_xyz.round(5),
                    "contact=", contact,
                    "lifted=", lifted,
                    flush=True
                )

                # RGB-only diagnostic. This does not
                # modify the subsequent controller decision.
                ground_prior = np.array([
                    prior[0], prior[1], .03
                ])
                ground_xyz, ground_residual = self.locate(
                    prior=ground_prior,
                    mode="ground"
                )

                print(
                    "[RGB GROUND CANDIDATE]",
                    None if ground_xyz is None
                    else ground_xyz.round(5),
                    "ray_mm=",
                    None if ground_residual is None
                    else round(1000 * ground_residual, 2),
                    flush=True
                )

                return False, "tracking_lost", current

            relative_z = updated[2] - after[2]
            relative_drop = (
                reference_relative_z - relative_z
            )

            print(
                f"    xyz={np.round(updated, 4)} "
                f"ray_mm={1000*residual:.2f} "
                f"relative_drop_cm={100*relative_drop:.2f}",
                flush=True
            )

            current = updated

            # Temporal confirmation for noisy stereo depth.
            # This is optional and does not use privileged state.
            temporal_slip = (
                os.environ.get(
                    "ROBO_TEMPORAL_SLIP_FILTER", "0"
                ) == "1"
            )

            if temporal_slip:
                noisy_depth = residual > .010

                # A large apparent drop should never be
                # ignored, even under poor triangulation.
                if relative_drop > .030:
                    return (
                        False, "large_possible_slip", current
                    )

                if relative_drop > .015:
                    if not noisy_depth:
                        # High-confidence measurement:
                        # preserve original immediate abort.
                        return (
                            False, "possible_slip", current
                        )

                    consecutive = getattr(
                        self, "_noisy_slip_count", 0
                    ) + 1
                    self._noisy_slip_count = consecutive

                    print(
                        "[SLIP UNCERTAIN]",
                        f"step={self.sim.elapsed_steps}",
                        f"drop_cm={100*relative_drop:.2f}",
                        f"residual_mm={1000*residual:.2f}",
                        f"consecutive={consecutive}",
                        flush=True,
                    )

                    if consecutive >= 3:
                        # Preserve the last accepted stereo quality
                        # for the high-level near-goal decision.
                        self.last_transport_visual_residual = float(
                            residual
                        )
                        return (
                            False,
                            "persistent_possible_slip",
                            current,
                        )
                else:
                    self._noisy_slip_count = 0

            elif relative_drop > .015:
                return False, "possible_slip", current

        return False, "iteration_limit", current


    def wait_for_settled_box(self, last_xyz, max_samples=24):
        """Wait for an RGB-tracked box to rest near table height.

        Uses:
          - two-camera RGB triangulation
          - previous object XY as the association prior
          - temporal stationarity
          - a broad expected table-height range

        No contact flags or privileged object poses are used.
        """
        print(
            "\\n========== WAIT FOR DROPPED BOX ==========",
            flush=True
        )

        prior = np.asarray(last_xyz, dtype=float).copy()
        previous = None
        stable_count = 0

        # Hold wrist fixed while the dropped object settles.
        wrist = self.sim.proprio()[:3].astype(float)

        for sample in range(max_samples):
            for _ in range(5):
                if not self.command(
                    wrist,
                    self.closed,
                    [.002, .002, .002]
                ):
                    return None

            observed, residual = self.locate(
                prior=np.r_[prior[:2], .03],
                mode="ground"
            )

            if observed is None:
                stable_count = 0
                previous = None
                print(
                    f"[SETTLE {sample:02d}] no stereo candidate",
                    flush=True
                )
                continue

            # Keep association near the last observed
            # position, even while the box is falling.
            if np.linalg.norm(
                observed[:2] - prior[:2]
            ) > .08:
                stable_count = 0
                previous = None
                continue

            prior = observed.copy()

            on_table = (
                .020 <= observed[2] <= .050
                and residual <= .008
            )

            if previous is not None:
                motion = np.linalg.norm(
                    observed - previous
                )
            else:
                motion = float("inf")

            if on_table and motion <= .004:
                stable_count += 1
            else:
                stable_count = 0

            print(
                f"[SETTLE {sample:02d}] "
                f"step={self.sim.elapsed_steps} "
                f"xyz={np.round(observed, 4)} "
                f"motion_mm={1000*motion:.2f} "
                f"ray_mm={1000*residual:.2f} "
                f"stable={stable_count}/3",
                flush=True
            )

            previous = observed.copy()

            if stable_count >= 3:
                print(
                    "[RECOVERY] Settled RGB target:",
                    np.round(observed, 5),
                    flush=True
                )
                return observed.copy()

        print(
            "[RECOVERY] No stationary ground target confirmed",
            flush=True
        )
        return None


    def fast_nonterminal_withdraw(self):
        """Open-hand lift above stack; do not park or idle.

        Development mode. Physical support must be assessed by
        the normal observation/scoring process.
        """
        import os

        if self.sim.status != "running":
            return False

        wrist = self.sim.proprio()[:3].astype(float)
        clearance_z = float(
            getattr(self, "transfer_clearance_z", .45)
        )

        desired = wrist.copy()
        desired[2] = max(wrist[2], clearance_z)

        print(
            "[FAST HANDOFF] vertical clearance",
            f"target_z={desired[2]:.3f}",
            flush=True,
        )

        return self.move(
            "FAST_HANDOFF_CLEAR",
            desired,
            self.opened,
            [.005, .005, .012],
            max_steps=110,
            tolerance=.010,
        )

    def nonterminal_withdraw(self):
        """Replicate V2 finalization motion without ending episode.

        Uses ordinary policy actions:
          open + lift -> park -> settle

        No privileged state is used to control the hand.
        """
        print(
            "\\n========== NONTERMINAL WITHDRAW ==========",
            flush=True
        )

        import os

        if os.environ.get("ROBO_FAST_HANDOFF") == "1":
            return self.fast_nonterminal_withdraw()

        sim = self.sim

        if sim.status != "running":
            return False

        retreat_xy = sim.proprio()[:2].astype(float)

        lift = np.r_[
            retreat_xy, .70, self.opened
        ]
        park = np.r_[
            -.35, -.25, .70, self.opened
        ]

        # Match the bounded actuator motion used by
        # MixedStackEnv.finalize_step().
        lift_steps = int(np.ceil(np.max(
            np.abs(lift - sim.targets) / sim.action_scale
        ))) + 10

        park_steps = int(np.ceil(np.max(
            np.abs(park - lift) / sim.action_scale
        ))) + 10

        print(
            "[WITHDRAW] lift_steps=", lift_steps,
            "park_steps=", park_steps,
            flush=True
        )

        def apply(desired):
            if sim.status != "running":
                return False

            action = np.clip(
                (desired - sim.targets) / sim.action_scale,
                -1, 1
            ).astype(np.float32)

            sim.step(action)
            self.steps += 1

            return sim.status == "running"

        for _ in range(lift_steps):
            if not apply(lift):
                return False

        for _ in range(park_steps):
            if not apply(park):
                return False

        # Match the 31-step hands-off verification window.
        for _ in range(31):
            if sim.status != "running":
                return False

            sim.step(np.zeros_like(
                sim.action_scale, dtype=np.float32
            ))
            self.steps += 1

        wrist = sim.proprio()[:3].astype(float)

        park_error = float(np.max(
            np.abs(wrist - park[:3])
        ))

        print(
            "[WITHDRAW] Final wrist:",
            wrist.round(5),
            flush=True
        )
        print(
            "[WITHDRAW] Park error (cm):",
            round(100 * park_error, 3),
            flush=True
        )
        print(
            "[WITHDRAW] Episode status:",
            sim.status,
            flush=True
        )

        return (
            sim.status == "running"
            and park_error < .005
        )

    def placement(self, estimate, rest_z):
        """Conservative visual lowering near the support."""
        print("\n========== PLACEMENT ==========", flush=True)

        release_z = rest_z + .007
        reason = "lowering_limit"
        released = False
        self.last_placement_estimate = np.asarray(
            estimate, dtype=float
        ).copy()

        for i in range(50):
            if estimate[2] <= release_z:
                reason = "release_height_reached"
                break

            before = self.sim.proprio()[:3].astype(float)
            desired = before.copy()

            desired[2] -= min(
                .006,
                max(.001, estimate[2] - release_z)
            )

            for _ in range(5):
                if not self.command(
                    desired, self.closed,
                    [.0015, .0015, .002]
                ):
                    return False, "episode_ended"

            after = self.sim.proprio()[:3].astype(float)
            prior = estimate + (after - before)

            updated, _ = self.locate(
                prior=prior, mode="held"
            )

            if updated is None:
                reason = "visual_tracking_lost"
                break

            estimate = updated
            self.last_placement_estimate = np.asarray(
                estimate, dtype=float
            ).copy()

            error = np.linalg.norm(
                estimate[:2] - self.goal
            )

            print(
                f"[LOWER {i:02d}] "
                f"z={estimate[2]:.4f} "
                f"xy_error_cm={100*error:.2f}",
                flush=True
            )

            if error > .035:
                reason = "alignment_lost"
                break

        if (
            reason == "release_height_reached"
            and self.sim.status == "running"
        ):
            wrist = self.sim.proprio()[:3].astype(float)

            for k in range(30):
                fraction = min(1.0, (k + 1) / 25.0)
                fingers = self.closed + fraction * (
                    self.opened - self.closed
                )
                if not self.command(
                    wrist, fingers, [.0015, .0015, .002]
                ):
                    break

            import os
            release_hold = int(os.environ.get(
                "ROBO_UPPER_RELEASE_HOLD", "31"
            ))
            if not 0 <= release_hold <= 31:
                raise ValueError("Invalid upper release hold")

            for _ in range(release_hold):
                if not self.command(
                    wrist, self.opened,
                    [.0015, .0015, .002]
                ):
                    break

            released = True

        print(
            "[PLACEMENT] Reason:", reason,
            "Explicit release:", released,
            flush=True
        )

        return released, reason


def main(scene):
    torch.set_num_threads(1)

    agent = create_agent()

    goals, init_frame = scene_goal_frames(
        GOALS, scene
    )

    agent.reset(
        goal_frames=goals,
        init_frame=init_frame,
        seed=scene
    )

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=1800,
            terminate_on_ground=False,
        ),
        scene
    )

    env.reset(("init", scene))
    env.env.resolution = 128

    sim = env.env

    # The existing observer currently hardcodes scene 100164.
    if scene != 100164:
        raise ValueError(
            "Current RGB observer is validated for scene 100164 only"
        )

    observer = OnlineDropObserver()

    detected = None
    outcome = None
    details = {
        "scene": scene,
        "drop_detected": False,
        "pickup_succeeded": False,
        "transport_succeeded": False,
        "release_attempted": False,
    }

    try:
        print("========== FROZEN JEPA MPC ==========", flush=True)

        for step in range(1800):
            if step % STRIDE == 0:
                frame = image(sim)

                detected = observer.update(step, frame)

                if detected is not None:
                    print(
                        "\n[HANDOFF] Automatic RGB drop at",
                        step, flush=True
                    )
                    print(
                        "[HANDOFF] Fall interval:",
                        detected["fall_start"],
                        detected["fall_end"],
                        flush=True
                    )
                    print(
                        "[HANDOFF] JEPA goal:",
                        agent.index, flush=True
                    )
                    break

                block = agent.step(frame)

                if step % 25 == 0:
                    print(
                        f"[JEPA] step={step} goal={agent.index}",
                        flush=True
                    )

            _, _, terminated, truncated, _ = env.step(
                block[step % STRIDE]
            )

            if terminated or truncated:
                print("[JEPA] Episode ended", flush=True)
                break

        if detected is not None and sim.status == "running":
            details["drop_detected"] = True
            details["drop_step"] = int(sim.elapsed_steps)

            controller = RecoveryController(
                sim, target=1
            )

            box_xyz, residual = controller.triangulate_pixels(
                detected["pixels"]
            )

            if residual > .012:
                print("[STOP] Stereo handoff invalid", flush=True)
            else:
                print(
                    "[HANDOFF] RGB dropped-box XYZ:",
                    np.round(box_xyz, 5),
                    flush=True
                )

                # Count failed complete pickup/transport attempts.
                # The initial JEPA failure triggered recovery;
                # this budget counts recovery attempts only.
                max_attempts = 3
                attempts = []
                current_target = box_xyz.copy()

                for attempt in range(1, max_attempts + 1):
                    print(
                        f"\\n========== RECOVERY ATTEMPT "
                        f"{attempt}/{max_attempts} ==========",
                        flush=True
                    )

                    record = {
                        "attempt": attempt,
                        "rgb_target_xyz": current_target.tolist(),
                    }

                    pickup_ok = controller.pickup(current_target)
                    record["pickup_succeeded"] = bool(pickup_ok)

                    if not pickup_ok:
                        record["result"] = "pickup_failed"
                        attempts.append(record)

                        if attempt == max_attempts:
                            break

                        settled = controller.wait_for_settled_box(
                            current_target
                        )

                        if settled is None:
                            record["result"] = (
                                "pickup_failed_no_relocalization"
                            )
                            break

                        current_target = settled
                        continue

                    details["pickup_succeeded"] = True

                    transport_ok, reason, position = (
                        controller.transport()
                    )

                    record["transport_succeeded"] = bool(
                        transport_ok
                    )
                    record["transport_reason"] = reason

                    if transport_ok:
                        details["transport_succeeded"] = True
                        details["transport_reason"] = reason

                        released, placement_reason = (
                            controller.placement(
                                position,
                                rest_z=float(current_target[2])
                            )
                        )

                        details["release_attempted"] = bool(
                            released
                        )
                        details["placement_reason"] = placement_reason

                        # Perform terminal-equivalent withdrawal
                        # without terminating the episode.
                        withdrawn = controller.nonterminal_withdraw()
                        details["nonterminal_withdraw_succeeded"] = bool(
                            withdrawn
                        )

                        if withdrawn:
                            # Evaluation-only diagnostic.
                            # Never used to command the robot.
                            provisional = sim.score(window=31)

                            details["provisional_height_m"] = float(
                                provisional["height_m"]
                            )
                            details["provisional_scored_objects"] = [
                                int(i) for i in
                                provisional["object_indices"]
                            ]

                            print(
                                "\\n========== FIRST LAYER CHECK ==========",
                                flush=True
                            )
                            print(
                                "Episode still running:",
                                sim.status == "running",
                                flush=True
                            )
                            print(
                                "Provisional stable height (m):",
                                provisional["height_m"],
                                flush=True
                            )
                            print(
                                "Provisional scored objects:",
                                provisional["object_indices"],
                                flush=True
                            )

                        if withdrawn:
                            from experiments.candidate_audit.two_phase import (
                                snapshot
                            )

                            output = ROOT / "first_layer_running_snapshot.pt"

                            torch.save({
                                "config": sim.config,
                                "sim": snapshot(sim),
                                "scene": scene,
                                "first_box": controller.target,
                                "goal_xy": controller.goal.copy(),
                                "stable_height_offline": float(
                                    provisional["height_m"]
                                ),
                            }, output)

                            print(
                                "[SAVED] Running first-layer state:",
                                output,
                                flush=True
                            )

                        record["result"] = "placement_attempted"
                        record["placement_reason"] = placement_reason
                        attempts.append(record)
                        break

                    record["result"] = "transport_failed"
                    attempts.append(record)

                    print(
                        "[RECOVERY] Transport failed:",
                        reason,
                        flush=True
                    )

                    if attempt == max_attempts:
                        print(
                            "[RECOVERY] Three failed attempts; "
                            "defer box",
                            flush=True
                        )
                        break

                    # A missing held-object observation is NOT
                    # by itself proof of a physical drop.
                    # Require a settled ground target before
                    # attempting another pickup.
                    settled = controller.wait_for_settled_box(
                        position if position is not None
                        else current_target
                    )

                    if settled is None:
                        print(
                            "[RECOVERY] Cannot confirm a "
                            "regraspable dropped box",
                            flush=True
                        )
                        break

                    current_target = settled

                details["attempts"] = attempts
                details["attempt_count"] = len(attempts)

                details["recovery_control_steps"] = (
                    controller.steps
                )

        print(
            "\n========== OFFICIAL FINALIZATION ==========",
            flush=True
        )

        if sim.status == "running":
            sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        outcome = sim.outcome()

        details["outcome"] = outcome
        details["final_stable_height_m"] = (
            outcome.get("final_stable_height_m")
        )

        print(
            "Final stable height (m):",
            details["final_stable_height_m"],
            flush=True
        )
        print(
            "Scored objects:",
            outcome.get("scored_objects"),
            flush=True
        )
        print(
            "Park reached:",
            outcome.get("park_reached"),
            flush=True
        )
        print("Outcome:", outcome, flush=True)

        output = ROOT / f"integrated_scene{scene}.json"
        output.write_text(
            json.dumps(details, indent=2, default=str)
        )
        print("[SAVED]", output, flush=True)

    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=int, default=100164)
    args = parser.parse_args()
    main(args.scene)
