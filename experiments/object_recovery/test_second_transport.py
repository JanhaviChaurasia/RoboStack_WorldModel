"""Transport the held purple box above the stable blue first layer.

No intentional lowering or release.
RGB controls transport; physics is used only for evaluation.
"""

from pathlib import Path
import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.signals import row_hand_parts, row_lifted
from experiments.candidate_audit.two_phase import restore, snapshot
from experiments.object_recovery.run_integrated import RecoveryController

ROOT = Path("experiments/object_recovery")

rec = torch.load(
    ROOT / "second_box_held_snapshot.pt",
    map_location="cpu",
    weights_only=False,
)

sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])
    assert sim.status == "running"

    target = int(rec["target_object"])

    controller = RecoveryController(
        sim,
        target=target,
        color=rec["color"],
    )

    goal = np.asarray(rec["goal_xy"], dtype=float)

    print("========== SECOND-LAYER TRANSPORT ==========")
    print("Starting step:", sim.elapsed_steps)
    print("Target object:", target)
    print("Color:", rec["color"])
    print("Goal XY:", goal)

    initial, residual = controller.locate(mode="held")

    if initial is None:
        raise RuntimeError(
            "Purple box not visible in held-object tracker"
        )

    print("Initial RGB XYZ:", initial.round(5))
    print("Initial ray residual (mm):", round(residual * 1000, 2))

    # EXTRA CLEARANCE BEFORE CROSSING THE EXISTING TOWER.
    # Use wrist proprioception and closed-finger commands.
    # No privileged object pose enters control.
    print("\\n========== EXTRA TRANSPORT CLEARANCE ==========")

    wrist_start = sim.proprio()[:3].astype(float)
    elevated = wrist_start.copy()
    elevated[2] += .08

    print("Starting wrist:", wrist_start.round(5))
    print("Elevated wrist target:", elevated.round(5))

    raised = controller.move(
        "SECOND_LAYER_CLEARANCE_LIFT",
        elevated,
        controller.closed,
        [.002, .002, .003],
        max_steps=120,
        tolerance=.006,
    )

    if not raised:
        print("[STOP] Additional lift unsuccessful")
        success, reason, final_visual = (
            False, "clearance_lift_failed", None
        )
    else:
        raised_visual, raised_residual = controller.locate(
            mode="held"
        )

        print(
            "Raised RGB XYZ:",
            None if raised_visual is None
            else raised_visual.round(5)
        )
        print(
            "Raised stereo residual (mm):",
            None if raised_residual is None
            else round(1000 * raised_residual, 2)
        )

        if raised_visual is None:
            success, reason, final_visual = (
                False, "raised_object_tracking_lost", None
            )
        else:
            # Original transport remains unchanged.
            success, reason, final_visual = controller.transport()

    print("\n========== TRANSPORT RESULT ==========")
    print("Transport successful:", success)
    print("Transport reason:", reason)
    print("Control steps:", controller.steps)
    print("Final simulation step:", sim.elapsed_steps)

    if final_visual is not None:
        print("Final RGB XYZ:", np.round(final_visual, 5))
        print(
            "Visual goal error (cm):",
            round(
                100 * np.linalg.norm(
                    final_visual[:2] - goal
                ), 3
            )
        )

    # Offline evaluation only.
    row = sim.history[-1]

    actual = np.asarray(
        sim.privileged()["object_pose"]
    )[target, :3].copy()

    contact = bool(
        (np.asarray(row_hand_parts(row)[0])[target] >= 2).any()
    )
    lifted = bool(np.asarray(row_lifted(row))[target])

    print("\n========== OFFLINE EVALUATION ==========")
    print("Physical XYZ:", actual.round(5))
    print("Contact:", contact)
    print("Lifted:", lifted)
    print(
        "Physical XY goal error (cm):",
        round(100 * np.linalg.norm(actual[:2] - goal), 3)
    )

    # Evaluate whether the blue base is still supported,
    # without using the score to make control decisions.
    score = sim.score(window=31)
    print("Current supported height (offline):", score["height_m"])
    print("Current scored objects (offline):", score["object_indices"])

    # Save only a successful, visually completed transport.
    # Contact/lift labels do NOT determine online commands.
    if success:
        output = ROOT / "second_box_aligned_snapshot.pt"

        torch.save({
            **rec,
            "sim": snapshot(sim),
            "visual_object_xyz": np.asarray(
                final_visual, dtype=float
            ),
            "transport_success": True,
            "transport_steps": controller.steps,
        }, output)

        print("[SAVED]", output)
    else:
        print(
            "[STOP] No placement attempted. "
            "The original held-box snapshot remains intact."
        )

finally:
    sim.close()
