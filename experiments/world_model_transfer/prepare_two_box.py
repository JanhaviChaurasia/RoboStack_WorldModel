"""Cross-scene two-box preparation for world-model experiments.

Actions: RGB stereo + proprioception + fixed object calibration.
Offline physics: first-layer validation only.
Output: held and aligned second-box snapshots, plus JEPA context.
"""
import argparse
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.task import StackTaskEnv, TaskConfig
from cube_pick.sharpa import CAMERAS
from experiments.candidate_audit.two_phase import snapshot
from experiments.world_model_transfer.phase_recorder import PhaseRecorder, save_execution_audit
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.object_recovery.track_rgb import color_masks, components
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

OUT = Path(os.environ.get(
    "ROBO_PREP_OUTPUT_ROOT",
    "experiments/world_model_transfer/scenes",
))
OUT.mkdir(parents=True, exist_ok=True)

STRIDE = 5


def find_target(sim, exclude=(), preferred=("orange", "purple")):
    frames = sim.render()
    choices = []

    for color in preferred:
        try:
            detections = [
                [
                    d for d in components(color_masks(frames[c])[color])
                    if 15 <= d["area"] <= 400
                ]
                for c in range(2)
            ]
        except KeyError:
            continue

        for left in detections[0]:
            for right in detections[1]:
                try:
                    rays = [
                        camera_ray(
                            sim, CAMERAS[cam],
                            np.array([det["cx"], det["cy"]])
                        )[:2]
                        for cam, det in enumerate((left, right))
                    ]
                    xyz, errors = triangulate(rays)
                    xyz = np.asarray(xyz, dtype=float)
                    residual = float(max(errors))
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    continue

                if not np.isfinite(xyz).all():
                    continue
                if not .015 <= xyz[2] <= .10 or residual > .008:
                    continue

                for idx, spec in enumerate(sim.config.objects):
                    if idx in exclude or spec.material != color:
                        continue

                    error = np.linalg.norm(
                        np.asarray(spec.xy, dtype=float) - xyz[:2]
                    )
                    if error < .035:
                        choices.append((
                            float(error + 3 * residual),
                            idx, color, xyz.copy(), residual
                        ))

        # Prefer the first color with an unambiguous identity.
        candidates = sorted(
            (c for c in choices if c[2] == color),
            key=lambda x: x[0]
        )
        if not candidates:
            continue
        if len(candidates) > 1:
            if candidates[1][0] - candidates[0][0] < .005:
                print("[TARGET] Ambiguous", color, flush=True)
                continue

        _, idx, chosen_color, xyz, residual = candidates[0]
        return idx, chosen_color, xyz, residual

    return None


class Trace:
    """Record control-step actions and stride-aligned camera images."""
    def __init__(self, sim):
        self.actions = []
        self.frames = deque(maxlen=3)
        self.frames.append(self.tiled(sim))
        original = sim.step

        def traced(action):
            a = np.asarray(action, dtype=np.float32).copy()
            result = original(action)
            self.actions.append(a)
            if len(self.actions) % STRIDE == 0:
                self.frames.append(self.tiled(sim))
            return result

        sim.step = traced

    @staticmethod
    def tiled(sim):
        return np.ascontiguousarray(
            np.concatenate(sim.render()[:2], axis=1),
            dtype=np.uint8
        )

    def context(self):
        if len(self.frames) != 3:
            raise RuntimeError("Need 3 frame-aligned observations")
        if len(self.actions) % STRIDE:
            raise RuntimeError("Snapshot is not stride-aligned")

        return {
            "context_frames": np.stack(list(self.frames)),
            "prior_actions": np.asarray(
                self.actions[-2 * STRIDE:], dtype=np.float32
            ).reshape(2, STRIDE, 25),
        }


def command_block(controller, wrist, fingers, limits):
    for _ in range(STRIDE):
        if not controller.command(wrist, fingers, limits):
            return False
    return True


def first_layer_release(sim, controller, target):
    height = float(sim.config.objects[target].size[2])
    target_z = height / 2 - float(controller.offset[2]) + .004

    last_z = float(sim.proprio()[2])
    stalled = 0
    reached = False

    for _ in range(85):
        wrist = sim.proprio()[:3].astype(float)

        if wrist[2] <= target_z + .005:
            reached = True
            break

        desired = wrist.copy()
        desired[2] = max(target_z, wrist[2] - .005)

        # Five steps is the validated default.
        # Three steps is an experimental fast-lowering profile.
        import os
        lower_steps = int(os.environ.get(
            "ROBO_FIRST_RELEASE_BLOCK_STEPS", "5"
        ))
        if lower_steps not in (3, 5):
            raise ValueError("Unsupported first-layer lowering block")

        for _ in range(lower_steps):
            if not controller.command(
                desired, controller.closed,
                [.0015, .0015, .002]
            ):
                return False

        current = float(sim.proprio()[2])
        stalled = stalled + 1 if last_z - current < .0003 else 0
        last_z = current

        if stalled >= 5:
            reached = current <= target_z + .020
            break

    if not reached or sim.status != "running":
        return False

    wrist = sim.proprio()[:3].astype(float)

    import os
    opening_steps = int(os.environ.get(
        "ROBO_GROUND_OPENING_STEPS", "40"
    ))
    if not 30 <= opening_steps <= 40:
        raise ValueError("Invalid ground opening duration")

    for k in range(opening_steps):
        fraction = min(1.0, (k + 1) / 30.0)
        fingers = controller.closed + fraction * (
            controller.opened - controller.closed
        )
        if not controller.command(
            wrist, fingers, [.0015, .0015, .002]
        ):
            return False

    for _ in range(15):
        if not controller.command(
            wrist, controller.opened, [.0015, .0015, .002]
        ):
            return False

    return bool(controller.nonterminal_withdraw())


def _clearance_transport_unobserved(sim, controller):
    wrist = sim.proprio()[:3].astype(float)
    raised = wrist.copy()
    raised[2] += .08

    support_height = getattr(
        controller, "transport_support_height", None
    )

    required_center_z = None

    if support_height is not None:
        object_height = float(
            controller.transport_object_height
        )
        margin = .04

        # Entire carried box must clear the supported stack.
        required_center_z = (
            support_height + object_height / 2 + margin
        )

        # The existing grasp model uses:
        # object_center = wrist + controller.offset
        required_wrist_z = (
            required_center_z - float(controller.offset[2])
        )

        raised[2] = max(
            raised[2], required_wrist_z
        )

        print(
            "[STACK CLEARANCE]",
            f"support_cm={100*support_height:.2f}",
            f"carried_height_cm={100*object_height:.2f}",
            f"required_center_cm={100*required_center_z:.2f}",
            f"target_wrist_cm={100*raised[2]:.2f}",
            flush=True,
        )

    if not controller.move(
        "CLEARANCE_LIFT", raised, controller.closed,
        [.002, .002, .006 if required_center_z is not None else .003],
        max_steps=160 if required_center_z is not None else 120,
        tolerance=.006
    ):
        return False, "clearance_failed", None

    visible, _ = controller.locate(mode="held")
    if visible is None:
        return False, "raised_rgb_missing", None

    if required_center_z is not None:
        # The wrist-to-object offset may differ from the
        # nominal grasp model. Correct using observed RGB.
        #
        # Never move horizontally until the carried object's
        # lower surface clears the existing stack.
        for correction in range(4):
            actual_center_z = float(visible[2])
            gap = required_center_z - actual_center_z

            print(
                "[STACK CLEARANCE CHECK]",
                f"iteration={correction}",
                f"observed_center_cm={100*actual_center_z:.2f}",
                f"required_center_cm={100*required_center_z:.2f}",
                f"gap_cm={100*gap:.2f}",
                flush=True,
            )

            if gap <= .005:
                print(
                    "[STACK CLEARANCE VERIFIED]",
                    f"observed_center_cm={100*actual_center_z:.2f}",
                    flush=True,
                )
                break

            if correction == 3:
                return (
                    False,
                    "insufficient_stack_clearance",
                    visible,
                )

            wrist = sim.proprio()[:3].astype(float)
            corrected = wrist.copy()

            # Correct the measured height error with a
            # small margin, bounded per correction.
            corrected[2] += min(.06, gap + .01)

            # Conservative workspace ceiling. This is
            # not a substitute for collision checking.
            if corrected[2] > .55:
                return (
                    False,
                    "clearance_workspace_limit",
                    visible,
                )

            if not controller.move(
                "STACK_CLEARANCE_CORRECTION",
                corrected,
                controller.closed,
                [.002, .002, .008],
                max_steps=100,
                tolerance=.006,
            ):
                return (
                    False,
                    "clearance_correction_failed",
                    visible,
                )

            updated, residual = controller.locate(
                prior=visible + (
                    sim.proprio()[:3].astype(float) - wrist
                ),
                mode="held",
            )

            if updated is None or residual > .008:
                return (
                    False,
                    "clearance_tracking_lost",
                    visible,
                )

            visible = updated

        else:
            return (
                False,
                "insufficient_stack_clearance",
                visible,
            )

    return controller.transport()




def clearance_transport(sim, controller):
    """Existing clearance/transport with optional passive recording."""
    from experiments.phase_world_model.transport_observation_recorder import (
        run_observed_clearance_transport,
    )

    return run_observed_clearance_transport(
        sim, controller, _clearance_transport_unobserved
    )


def align_for_snapshot(sim, controller, trace, held):
    """Advance to the next five-step JEPA observation boundary.

    Uses ordinary executed holding commands, never synthetic
    actions or interpolated simulator states.
    """
    remainder = len(trace.actions) % STRIDE
    missing = (-remainder) % STRIDE

    if missing:
        print(
            f"[ALIGN] Adding {missing} holding steps "
            f"for JEPA action-block alignment",
            flush=True,
        )

    wrist = sim.proprio()[:3].astype(float)
    fingers = (
        controller.closed if held else controller.opened
    )

    for _ in range(missing):
        if not controller.command(
            wrist,
            fingers,
            [.0015, .0015, .002],
        ):
            raise RuntimeError(
                "Episode ended while aligning the snapshot"
            )

    assert len(trace.actions) % STRIDE == 0
    assert len(trace.frames) == 3
    assert sim.status == "running"



def save_transport_failure_state(
    sim, trace, folder, seed, phase, target, color,
    reason, last_visual
):
    """Save exact abort state; never advances simulation.

    Simulator snapshot is for matched counterfactual restoration.
    Observation fields are the only permitted recovery inputs.
    """
    if os.environ.get("ROBO_SAVE_TRANSPORT_FAILURES") != "1":
        return

    name = f"{phase}_failure.pt"
    path = folder / name

    if path.exists():
        raise RuntimeError(f"Refusing to overwrite {path}")

    observation = {
        "rgb": trace.tiled(sim).copy(),
        "proprio": np.asarray(
            sim.proprio(), dtype=np.float32
        ).copy(),
        "last_visual_xyz": (
            None if last_visual is None
            else np.asarray(
                last_visual, dtype=np.float64
            ).copy()
        ),
        "last_visual_may_be_stale": True,
        "elapsed_steps": int(sim.elapsed_steps),
    }

    record = {
        "config": sim.config,
        "sim": snapshot(sim),
        "seed": int(seed),
        "phase": phase,
        "target_object": int(target),
        "color": color,
        "failure_reason": str(reason),
        "observation": observation,
        "action_count": len(trace.actions),
        "exploratory_horizon": 6000,
        "official_budget_steps": 1800,
        "privileged_state_for_restore_only": True,
    }

    torch.save(record, path)

    print(
        f"[FAILURE SNAPSHOT] {path} "
        f"step={sim.elapsed_steps} "
        f"reason={reason}",
        flush=True,
    )


def main(seed):
    torch.set_num_threads(1)

    print(f"\n========== SCENE {seed} ==========", flush=True)

    folder = OUT / str(seed)
    folder.mkdir(parents=True, exist_ok=True)

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,  # Exploratory feasibility, NOT official 180 s.
            terminate_on_ground=False
        ),
        seed
    )

    sim = None
    trace = None

    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128
        trace = Trace(sim)
        recorder = PhaseRecorder(
            sim, trace,
            folder / "phase_transitions",
            enabled=os.environ.get("ROBO_PHASE_RECORD") == "1",
            label_physics=(
                os.environ.get("ROBO_PHASE_PHYSICAL_LABEL") == "1"
            ),
        )

        selection = recorder.run(
            "first_target_selection",
            lambda: find_target(sim),
            success=lambda r: r is not None,
        )
        if selection is None:
            print("[STOP] No unambiguous first target")
            return

        first, color, xyz, residual = selection
        print(
            "[FIRST]", first, color,
            "RGB", xyz.round(4),
            "residual_mm", round(residual * 1000, 2),
            flush=True
        )

        ctl = RecoveryController(sim, target=first, color=color)

        if not recorder.run(
            "first_pickup",
            lambda: ctl.pickup(xyz),
            success=bool,
            params={
                "object_id": int(first),
                "color": color,
                "target_xyz": xyz.tolist(),
            },
        ):
            print("[STOP] First pickup failed")
            return

        ok, reason, visual = recorder.run(
            "first_transport",
            lambda: clearance_transport(sim, ctl),
            success=lambda r: bool(r[0] and r[2] is not None),
            params={"object_id": int(first)},
        )
        print("[FIRST TRANSPORT]", ok, reason, flush=True)

        if not ok or visual is None:
            save_transport_failure_state(
                sim, trace, folder, seed,
                "first_transport", first, color,
                reason if not ok else "missing_visual",
                visual,
            )
            return

        if not recorder.run(
            "first_layer_release",
            lambda: first_layer_release(sim, ctl, first),
            success=bool,
            params={"object_id": int(first)},
        ):
            print("[STOP] First-layer placement failed")
            return

        # Offline collection-quality check, not an action command.
        base_score = sim.score(window=31)
        print("[FIRST SCORE]", base_score, flush=True)

        if first not in base_score["object_indices"]:
            print("[STOP] Base box not officially supported")
            return

        align_for_snapshot(
            sim, ctl, trace, held=False
        )

        torch.save({
            "config": sim.config,
            "sim": snapshot(sim),
            "seed": seed,
            "base_id": first,
            "base_color": color,
            **trace.context()
        }, folder / "base_running.pt")

        print("[SAVED] First layer", flush=True)

        second_choice = recorder.run(
            "second_target_selection",
            lambda: find_target(
                sim,
                exclude=(first,),
                preferred=("purple", "orange"),
            ),
            success=lambda r: r is not None,
            params={"excluded_object_id": int(first)},
        )

        if second_choice is None:
            print("[STOP] No unambiguous second target")
            return

        second, second_color, second_xyz, second_residual = (
            second_choice
        )

        print(
            "[SECOND]", second, second_color,
            "RGB", second_xyz.round(4),
            "residual_mm", round(second_residual * 1000, 2),
            flush=True
        )

        ctl2 = RecoveryController(
            sim, target=second, color=second_color
        )

        if not recorder.run(
            "second_pickup",
            lambda: ctl2.pickup(second_xyz),
            success=bool,
            params={
                "object_id": int(second),
                "color": second_color,
                "target_xyz": second_xyz.tolist(),
            },
        ):
            print("[STOP] Second pickup failed")
            return

        align_for_snapshot(
            sim, ctl2, trace, held=True
        )

        torch.save({
            "config": sim.config,
            "sim": snapshot(sim),
            "seed": seed,
            "base_id": first,
            "target_object": second,
            "color": second_color,
            "rgb_source_xyz": second_xyz,
            **trace.context()
        }, folder / "second_held.pt")

        print("[SAVED] Second box held", flush=True)

        ok, reason, visual = recorder.run(
            "second_transport",
            lambda: clearance_transport(sim, ctl2),
            success=lambda r: bool(r[0] and r[2] is not None),
            params={"object_id": int(second)},
        )
        print("[SECOND TRANSPORT]", ok, reason, flush=True)

        if not ok or visual is None:
            save_transport_failure_state(
                sim, trace, folder, seed,
                "second_transport", second, second_color,
                reason if not ok else "missing_visual",
                visual,
            )
            print("[STOP] Second transport unsuccessful")
            return

        align_for_snapshot(
            sim, ctl2, trace, held=True
        )

        torch.save({
            "config": sim.config,
            "sim": snapshot(sim),
            "seed": seed,
            "base_id": first,
            "base_color": color,
            "target_object": second,
            "color": second_color,
            "rgb_source_xyz": second_xyz,
            "visual_object_xyz": np.asarray(visual, dtype=float),
            "goal_xy": ctl2.goal.copy(),
            **trace.context()
        }, folder / "second_aligned.pt")

        print(
            "[SAVED] Second box aligned:",
            folder / "second_aligned.pt",
            flush=True
        )
        print("[STEPS]", sim.elapsed_steps, flush=True)

    finally:
        if sim is not None:
            audit_dir = os.environ.get("ROBO_PHASE_AUDIT")
            if audit_dir and trace is not None:
                save_execution_audit(
                    sim, trace,
                    Path(audit_dir) / f"scene{seed}.json",
                )
            sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100221)
    args = parser.parse_args()
    main(args.seed)
