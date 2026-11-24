"""Second-layer placement from the aligned purple-box snapshot.

Online decisions:
  RGB stereo, wrist proprioception, known box dimensions,
  known first-layer geometry, actuator targets.

Privileged physics:
  diagnostic measurements only, after actions.
"""

from pathlib import Path
import json

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController

ROOT = Path("experiments/object_recovery")

rec = torch.load(
    ROOT / "second_box_aligned_snapshot.pt",
    map_location="cpu",
    weights_only=False,
)

sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])
    assert sim.status == "running"

    target = int(rec["target_object"])
    controller = RecoveryController(
        sim, target=target, color=rec["color"]
    )

    # Geometric target, not live privileged object position.
    base_top_z = 0.060
    purple_height = float(sim.config.objects[target].size[2])

    resting_center_z = base_top_z + purple_height / 2
    # Experimental correction for the observed ~7.7 mm
    # RGB-to-physical center-height bias.
    # Do not transfer this correction to other scenes yet.
    visual_release_z = resting_center_z - 0.0075

    current = np.asarray(
        rec["visual_object_xyz"], dtype=float
    ).copy()

    print("========== SECOND-LAYER PLACEMENT ==========")
    print("Start step:", sim.elapsed_steps)
    print("RGB purple XYZ:", current.round(5))
    print("First-layer top Z:", base_top_z)
    print("Purple height:", purple_height)
    print("Expected resting center Z:", resting_center_z)
    print("Visual release target Z:", visual_release_z)

    reason = "lowering_limit"
    ready = False
    tracking_losses = 0

    for i in range(35):
        error_z = float(current[2] - visual_release_z)

        if error_z <= 0.004:
            ready = True
            reason = "release_height_reached"
            break

        before = sim.proprio()[:3].astype(float)

        desired = before.copy()
        desired[2] -= min(0.005, error_z)

        # Five small wrist commands per observation.
        for _ in range(5):
            if not controller.command(
                desired,
                controller.closed,
                [.0015, .0015, .002]
            ):
                reason = "episode_ended"
                break

        if sim.status != "running":
            break

        after = sim.proprio()[:3].astype(float)
        prior = current + (after - before)

        updated, residual = controller.locate(
            prior=prior,
            mode="held"
        )

        if updated is None:
            tracking_losses += 1
            reason = "tracking_lost"
            print(
                "[LOWER] Visual tracking lost. "
                "No further downward commands.",
                flush=True
            )
            break

        current = updated

        xy_error = float(np.linalg.norm(
            current[:2] - controller.goal
        ))

        print(
            f"[LOWER {i:02d}] "
            f"step={sim.elapsed_steps} "
            f"rgb_xyz={current.round(4)} "
            f"xy_error_cm={100*xy_error:.2f} "
            f"ray_mm={1000*residual:.2f}",
            flush=True
        )

        if xy_error > .025:
            reason = "horizontal_alignment_lost"
            print("[STOP] Placement alignment unreliable")
            break

    print("\n========== RELEASE DECISION ==========")
    print("Ready:", ready)
    print("Reason:", reason)
    print("Last RGB XYZ:", current.round(5))

    # Record state for evaluation only.
    physical_before = np.asarray(
        sim.privileged()["object_pose"]
    )[:, :3].copy()

    print(
        "[OFFLINE] Object centers before withdrawal:",
        physical_before.round(5)
    )

    withdrawn = False

    if ready and sim.status == "running":
        # Reuse the already-validated nonterminal opening,
        # lifting and parking primitive.
        # Experimental release: open fingers at a fixed
        # wrist pose BEFORE lifting and parking the hand.
        # Privileged measurements below are logging-only.
        print("\\n========== STATIONARY FINGER RELEASE ==========")

        wrist_release = sim.proprio()[:3].astype(float)

        def offline_trace(label):
            pose = np.asarray(
                sim.privileged()["object_pose"]
            )[:, :3]
            row = sim.history[-1]

            delta_xy = np.linalg.norm(
                pose[target, :2] - pose[1, :2]
            )

            supports = np.asarray(
                row["object_support"]
            )

            print(
                f"[{label}] step={sim.elapsed_steps} "
                f"purple={pose[target].round(4)} "
                f"blue={pose[1].round(4)} "
                f"separation_cm={100*delta_xy:.2f} "
                f"support_1_to_0={bool(supports[1, target])} "
                f"hand_contacts={np.asarray(row['object_hand_contacts'])[target]}",
                flush=True
            )

        offline_trace("BEFORE_OPEN")

        # Open gradually while keeping the wrist stationary.
        for k in range(40):
            fraction = min(1.0, (k + 1) / 30.0)

            fingers = (
                controller.closed
                + fraction * (
                    controller.opened - controller.closed
                )
            )

            if not controller.command(
                wrist_release,
                fingers,
                [.0015, .0015, .002]
            ):
                break

            if k % 5 == 4:
                offline_trace(f"OPEN_{k+1:02d}")

        # Hold the same pose with fully opened fingers.
        # No privileged signal determines the commands.
        for k in range(15):
            if not controller.command(
                wrist_release,
                controller.opened,
                [.0015, .0015, .002]
            ):
                break

            if k % 5 == 4:
                offline_trace(f"SETTLE_{k+1:02d}")

        print("\\n========== WITHDRAW AFTER OPEN ==========")
        offline_trace("BEFORE_WITHDRAW")

        withdrawn = controller.nonterminal_withdraw()

        offline_trace("AFTER_WITHDRAW")

    else:
        print(
            "[STOP] Explicit second-layer release skipped."
        )

    print("\n========== NONTERMINAL RESULT ==========")
    print("Withdrawn:", withdrawn)
    print("Episode status:", sim.status)

    if withdrawn:
        # Evaluation only: never used to command the hand.
        provisional = sim.score(window=31)
        print(
            "Provisional height (m):",
            provisional["height_m"]
        )
        print(
            "Provisional scored objects:",
            provisional["object_indices"]
        )


    # Save the stable two-box state BEFORE terminal finalization.
    if withdrawn and sim.status == "running":
        from experiments.candidate_audit.two_phase import snapshot

        diagnostic_score = sim.score(window=31)

        if set(diagnostic_score["object_indices"]) == {0, 1}:
            output = ROOT / "two_box_running_snapshot.pt"

            torch.save({
                "config": sim.config,
                "sim": snapshot(sim),
                "scene": 100164,
                "first_two_boxes": [1, 0],
                "goal_xy": np.asarray(
                    [sim.config.goal_x, sim.config.goal_y],
                    dtype=float
                ),
            }, output)

            print(
                "[SAVED] Two-box running snapshot:",
                output,
                flush=True
            )
        else:
            print(
                "[WARNING] Two-box state not stable; "
                "snapshot not saved",
                flush=True
            )

    # Terminal official evaluation even if placement aborted.
    if sim.status == "running":
        sim.stop("agent_stop")

    while sim.status == "finalizing":
        sim.finalize_step()

    outcome = sim.outcome()

    print("\n========== OFFICIAL SECOND-LAYER RESULT ==========")
    print(
        "Final stable height (m):",
        outcome["final_stable_height_m"]
    )
    print("Scored objects:", outcome["scored_objects"])
    print(
        "Scored object count:",
        outcome["scored_object_count"]
    )
    print("Park reached:", outcome.get("park_reached"))
    print("Outcome:", outcome)

    # Post-finalization physical diagnostics only.
    # None of these measurements are used by the controller.
    final_row = sim.history[-1]
    final_positions = np.asarray(
        sim.privileged()["object_pose"]
    )[:, :3]

    print("\\n========== FINAL PHYSICAL DIAGNOSTICS ==========")
    print("Final object centers:")
    print(final_positions.round(5))

    print(
        "Purple/blue horizontal separation (cm):",
        round(
            100 * np.linalg.norm(
                final_positions[target, :2]
                - final_positions[1, :2]
            ), 3
        )
    )

    for name in (
        "object_table_support",
        "object_support",
        "object_hand_contacts",
        "object_ground_contacts",
    ):
        if name in final_row:
            print(
                name + ":",
                np.asarray(final_row[name]).tolist()
            )


    result = {
        "target": target,
        "color": rec["color"],
        "ready_for_release": ready,
        "release_reason": reason,
        "nonterminal_withdraw": withdrawn,
        "outcome": outcome,
    }

    output = ROOT / "second_layer_placement_result.json"
    output.write_text(
        json.dumps(result, indent=2, default=str)
    )
    print("[SAVED]", output)

finally:
    sim.close()
