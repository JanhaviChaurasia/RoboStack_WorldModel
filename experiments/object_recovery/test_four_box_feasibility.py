"""Extended-time four-box stacking feasibility experiment.

Starts from a verified, running two-box snapshot.
Tests orange as layer 3 and blue as layer 4.

NOT an official 180-second benchmark run.
No privileged object pose/contact is used for motion control.
"""

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from cube_pick.sharpa import CAMERAS

from experiments.candidate_audit.two_phase import (
    restore, snapshot
)
from experiments.object_recovery.run_integrated import (
    RecoveryController
)
from experiments.object_recovery.track_rgb import (
    color_masks, components
)
from experiments.object_recovery.test_triangulation import (
    camera_ray, triangulate
)

ROOT = Path("experiments/object_recovery")
SOURCE = ROOT / "two_box_running_snapshot.pt"

rec = torch.load(
    SOURCE, map_location="cpu", weights_only=False
)

# This is an explicitly extended-time feasibility test.
config = replace(rec["config"], time_limit=600.0)
sim = VariedBoxEnv(config=config, resolution=128)

GOAL = np.asarray(rec["goal_xy"], dtype=float)

# The first two layers are already stable.
STACK_ORDER = [1, 0]
NEXT_COLORS = ["orange", "blue"]

# Known nominal layer height, not a privileged live measurement.
tower_height = sum(
    float(config.objects[i].size[2])
    for i in STACK_ORDER
)

results = []


def locate_ground_box(color):
    """Find a remaining ground object using stereo RGB."""
    frames = sim.render()

    detections = [
        [
            d for d in components(
                color_masks(frames[cam])[color]
            )
            if 15 <= d["area"] <= 400
        ]
        for cam in range(2)
    ]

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

            try:
                xyz, residuals = triangulate(rays)
            except (
                RuntimeError, ValueError,
                np.linalg.LinAlgError
            ):
                continue

            xyz = np.asarray(xyz, dtype=float)
            residual = float(max(residuals))

            if not .015 <= xyz[2] <= .065:
                continue
            if residual > .008:
                continue
            if np.linalg.norm(xyz[:2] - GOAL) < .10:
                continue

            # Static metadata is only used for object identity
            # and hand calibration, not as the pickup pose.
            for idx, spec in enumerate(config.objects):
                if idx in STACK_ORDER:
                    continue
                if spec.material != color:
                    continue

                distance = np.linalg.norm(
                    xyz[:2] - np.asarray(spec.xy)
                )

                if distance < .045:
                    candidates.append((
                        float(distance + 3*residual),
                        idx, xyz, residual
                    ))

    candidates.sort(key=lambda x: x[0])

    if not candidates:
        return None

    # Avoid accepting a clearly ambiguous association.
    if (
        len(candidates) > 1
        and candidates[1][0] - candidates[0][0] < .005
    ):
        print("[VISION] Ambiguous ground-box association")
        return None

    return candidates[0]


def print_offline_state(label, target, support):
    """Diagnostic only. Never consulted for motion control."""
    pose = np.asarray(
        sim.privileged()["object_pose"]
    )[:, :3]

    row = sim.history[-1]
    support_matrix = np.asarray(row["object_support"])

    print(
        f"[{label}] step={sim.elapsed_steps} "
        f"upper_xyz={pose[target].round(4)} "
        f"lower_xyz={pose[support].round(4)} "
        f"support={bool(support_matrix[support, target])} "
        f"hand_contacts="
        f"{np.asarray(row['object_hand_contacts'])[target]}",
        flush=True
    )


def raise_for_stack(controller, box_height, support_top):
    """Raise held box above the known nominal stack geometry."""
    observed, residual = controller.locate(mode="held")

    if observed is None:
        print("[CLEARANCE] Held box not visible")
        return False

    # The object bottom should clear the support with margin.
    required_center = (
        support_top + box_height / 2 + .065
    )

    wrist = sim.proprio()[:3].astype(float)

    desired = wrist.copy()
    desired[2] += max(
        0.0, required_center - observed[2] + .015
    )

    print(
        "[CLEARANCE] RGB center Z:",
        round(float(observed[2]), 4)
    )
    print(
        "[CLEARANCE] Minimum intended center Z:",
        round(required_center, 4)
    )
    print(
        "[CLEARANCE] Wrist target Z:",
        round(float(desired[2]), 4)
    )

    if desired[2] > .65:
        print("[CLEARANCE] Required wrist height too high")
        return False

    if np.linalg.norm(desired - wrist) < .005:
        return True

    if not controller.move(
        "STACK_CLEARANCE_LIFT",
        desired,
        controller.closed,
        [.002, .002, .003],
        max_steps=180,
        tolerance=.006
    ):
        return False

    updated, _ = controller.locate(mode="held")

    if updated is None:
        print("[CLEARANCE] Visual tracking lost after lift")
        return False

    if updated[2] < required_center - .01:
        print("[CLEARANCE] Insufficient observed clearance")
        return False

    return True


def lower_to_support(controller, visual, support_top, box_height):
    """Slow RGB-guided lowering toward the expected support level."""
    resting_center = support_top + box_height / 2

    # Provisional RGB center-height correction from the
    # successful purple second-layer placement.
    # This may need recalibration for other objects.
    visual_target_z = resting_center - .0075

    print(
        "[PLACE] Nominal support top:", round(support_top, 4),
        "target visual center:", round(visual_target_z, 4)
    )

    current = np.asarray(visual, dtype=float).copy()

    for i in range(45):
        error_z = float(current[2] - visual_target_z)

        if error_z <= .004:
            print(
                "[PLACE] Release height reached",
                flush=True
            )
            return True

        before = sim.proprio()[:3].astype(float)
        desired = before.copy()
        desired[2] -= min(.005, max(0., error_z))

        for _ in range(5):
            if not controller.command(
                desired, controller.closed,
                [.0015, .0015, .002]
            ):
                return False

        after = sim.proprio()[:3].astype(float)
        prior = current + (after - before)

        updated, residual = controller.locate(
            prior=prior, mode="held"
        )

        if updated is None:
            print(
                "[PLACE] Tracking lost during lowering",
                flush=True
            )
            return False

        current = updated
        xy_error = np.linalg.norm(current[:2] - GOAL)

        print(
            f"[LOWER {i:02d}] "
            f"step={sim.elapsed_steps} "
            f"xyz={current.round(4)} "
            f"xy_error_cm={100*xy_error:.2f}",
            flush=True
        )

        if xy_error > .025:
            print("[PLACE] Horizontal alignment lost")
            return False

    print("[PLACE] Lowering limit")
    return False


def stationary_release(controller, target, support):
    """Successful second-layer procedure: open, settle, withdraw."""
    wrist = sim.proprio()[:3].astype(float)

    print("[RELEASE] Stationary finger opening")

    print_offline_state("BEFORE_OPEN", target, support)

    for k in range(40):
        alpha = min(1., (k + 1) / 30.)

        fingers = (
            controller.closed
            + alpha * (controller.opened - controller.closed)
        )

        if not controller.command(
            wrist, fingers,
            [.0015, .0015, .002]
        ):
            return False

        if k in (9, 19, 29, 39):
            print_offline_state(
                f"OPEN_{k+1}", target, support
            )

    for k in range(15):
        if not controller.command(
            wrist, controller.opened,
            [.0015, .0015, .002]
        ):
            return False

    print_offline_state("BEFORE_WITHDRAW", target, support)

    ok = controller.nonterminal_withdraw()

    print_offline_state("AFTER_WITHDRAW", target, support)

    return ok


def attempt_layer(color, expected_height):
    global tower_height

    support = STACK_ORDER[-1]
    support_top = tower_height

    print(
        f"\n========== LAYER {len(STACK_ORDER)+1}: "
        f"{color.upper()} ==========",
        flush=True
    )
    print("Simulation step:", sim.elapsed_steps)
    print("Current nominal tower height:", tower_height)

    found = locate_ground_box(color)

    if found is None:
        print("[FAIL] No unique RGB source")
        return False

    _, target, xyz, residual = found

    print("RGB source XYZ:", xyz.round(5))
    print("Target object:", target)
    print("Stereo residual (mm):", round(1000*residual, 2))

    controller = RecoveryController(
        sim, target=target, color=color
    )

    # 1. Pick up using the existing tested primitive.
    if not controller.pickup(xyz):
        print("[FAIL] Pickup")
        return False

    # 2. Extra clearance above the existing stack.
    if not raise_for_stack(
        controller, expected_height, support_top
    ):
        print("[FAIL] Clearance lift")
        return False

    # 3. RGB-guided horizontal transport.
    # Existing method uses a 5 cm retention prefix,
    # then 1 cm increments.
    ok, reason, visual = controller.transport()

    print("[TRANSPORT] Result:", ok, reason)

    if not ok or visual is None:
        print("[FAIL] Horizontal transport")
        return False

    # 4. Controlled support-relative lowering.
    if not lower_to_support(
        controller,
        visual,
        support_top,
        expected_height
    ):
        print("[FAIL] Support lowering")
        return False

    # 5. Keep wrist stationary while opening fingers.
    if not stationary_release(
        controller, target, support
    ):
        print("[FAIL] Release/withdrawal")
        return False

    # Offline checkpoint evaluation.
    # This must not be used as a learned controller input.
    score = sim.score(window=31)

    print(
        "[OFFLINE] Stable height (m):",
        score["height_m"]
    )
    print(
        "[OFFLINE] Scored objects:",
        score["object_indices"]
    )

    expected_ids = set(STACK_ORDER + [target])
    scored_ids = set(score["object_indices"])

    # This gate is for this diagnostic experiment only,
    # not an online decision available to an RGB agent.
    if not expected_ids.issubset(scored_ids):
        print("[FAIL] New layer did not survive scoring")
        return False

    STACK_ORDER.append(target)
    tower_height += expected_height

    output = (
        ROOT / f"running_{len(STACK_ORDER)}_box_snapshot.pt"
    )

    torch.save({
        "config": sim.config,
        "sim": snapshot(sim),
        "order": STACK_ORDER.copy(),
        "goal_xy": GOAL.copy(),
    }, output)

    print("[SAVED]", output)
    return True


try:
    restore(sim, rec["sim"])

    print("========== FOUR-BOX FEASIBILITY ==========")
    print("Status:", sim.status)
    print("Starting step:", sim.elapsed_steps)
    print("Extended time limit:", sim.config.time_limit)
    print("Max simulation steps:", sim.max_steps)

    if sim.status != "running":
        raise RuntimeError("Restored state is not running")

    if sim.max_steps <= sim.elapsed_steps + 100:
        raise RuntimeError(
            "Extended time limit was not applied correctly"
        )

    initial_score = sim.score(window=31)
    print("Initial supported height:", initial_score["height_m"])
    print("Initial scored objects:", initial_score["object_indices"])

    if set(initial_score["object_indices"]) != {0, 1}:
        raise RuntimeError("Starting tower is not the validated two-box state")

    for color in NEXT_COLORS:
        candidates = [
            (i, spec)
            for i, spec in enumerate(config.objects)
            if i not in STACK_ORDER and spec.material == color
        ]

        if len(candidates) != 1:
            print("[STOP] Ambiguous remaining object identity:", color)
            break

        target_height = float(candidates[0][1].size[2])

        success = attempt_layer(color, target_height)

        results.append({
            "color": color,
            "success": bool(success),
            "simulation_step": sim.elapsed_steps,
        })

        if not success:
            print(
                "[STOP] Layer failed; no further stacking attempts",
                flush=True
            )
            break

    if sim.status == "running":
        sim.stop("agent_stop")

    while sim.status == "finalizing":
        sim.finalize_step()

    outcome = sim.outcome()

    print("\n========== FINAL FEASIBILITY RESULT ==========")
    print(
        "Stable height (m):",
        outcome["final_stable_height_m"]
    )
    print(
        "Scored objects:",
        outcome["scored_objects"]
    )
    print(
        "Scored object count:",
        outcome["scored_object_count"]
    )
    print(
        "Elapsed seconds:",
        outcome["elapsed_seconds"]
    )
    print(
        "Extended time limit (s):",
        outcome["time_limit_seconds"]
    )
    print("Park reached:", outcome.get("park_reached"))

    output = ROOT / "four_box_feasibility_result.json"
    output.write_text(json.dumps({
        "experimental_mode": "extended_time_feasibility",
        "official_180_second_result": False,
        "attempts": results,
        "outcome": outcome,
    }, indent=2, default=str))

    print("[SAVED]", output)

finally:
    sim.close()
