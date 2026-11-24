"""Matched object-choice counterfactual from a saved one-box state.

Offline research experiment, NOT a submission-compatible agent.

Controls: stereo RGB, wrist proprioception, fixed calibration.
Privileged physics: matched-state restoration and outcome labels only.
All branches obey the official 180-second control-step budget.
"""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.phase_world_model.physical_labels import capture_physical_label
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.world_model_transfer.prepare_two_box import (
    Trace, find_target
)
from experiments.world_model_transfer.phase_recorder import (
    PhaseRecorder
)


def raise_for_stack(controller, box_height, support_top):
    """Previously tested clearance primitive, unchanged in behavior."""
    sim = controller.sim
    observed, residual = controller.locate(mode="held")

    if observed is None:
        print("[CLEARANCE] Held box not visible", flush=True)
        return False

    required_center = support_top + box_height / 2 + .065
    wrist = sim.proprio()[:3].astype(float)

    desired = wrist.copy()
    desired[2] += max(
        0.0, required_center - observed[2] + .015
    )

    print(
        "[CLEARANCE] RGB Z:", round(float(observed[2]), 4),
        "required:", round(required_center, 4),
        "wrist target:", round(float(desired[2]), 4),
        flush=True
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
        print("[CLEARANCE] Tracking lost after lift")
        return False

    if updated[2] < required_center - .01:
        print("[CLEARANCE] Insufficient observed clearance")
        return False

    return True


def lower_to_support(controller, visual, support_top, box_height):
    """Previously tested support-relative lowering primitive."""
    sim = controller.sim
    goal = controller.goal

    resting_center = support_top + box_height / 2
    visual_target_z = resting_center - .0075

    print(
        "[PLACE] Support top:", round(support_top, 4),
        "visual target Z:", round(visual_target_z, 4),
        flush=True
    )

    current = np.asarray(visual, dtype=float).copy()

    for i in range(45):
        error_z = float(current[2] - visual_target_z)

        if error_z <= .004:
            print("[PLACE] Release height reached")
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
            print("[PLACE] Tracking lost during lowering")
            return False

        current = updated
        xy_error = np.linalg.norm(
            current[:2] - goal
        )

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


def stationary_release(controller):
    """Previously tested 40 + 15 + nonterminal withdrawal."""
    sim = controller.sim
    wrist = sim.proprio()[:3].astype(float)

    print("[RELEASE] Stationary finger opening", flush=True)

    for k in range(40):
        alpha = min(1., (k + 1) / 30.)

        fingers = (
            controller.closed
            + alpha * (
                controller.opened - controller.closed
            )
        )

        if not controller.command(
            wrist, fingers,
            [.0015, .0015, .002]
        ):
            return False

    for _ in range(15):
        if not controller.command(
            wrist, controller.opened,
            [.0015, .0015, .002]
        ):
            return False

    return bool(controller.nonterminal_withdraw())


def run_branch(seed, target_color, expected_id, out, prefix_hold_steps=10):
    source = (
        Path("experiments/world_model_transfer/scenes")
        / str(seed) / "base_running.pt"
    )

    rec = torch.load(
        source, map_location="cpu", weights_only=False
    )

    # Retain the physical scene, but enforce the official
    # episode control-step deadline.
    config = replace(rec["config"], time_limit=180.0)

    sim = VariedBoxEnv(
        config=config, resolution=128
    )

    folder = out / f"scene{seed}" / target_color
    folder.mkdir(parents=True, exist_ok=True)

    report = {
        "seed": seed,
        "branch": target_color,
        "expected_object_id": expected_id,
        "experimental_mode": "matched_counterfactual",
        "initialization": "restored_one_box_snapshot",
        "online_submission_agent": False,
        "primitive_results": {},
        "transport_prefix_hold_steps": prefix_hold_steps,
    }

    try:
        restore(sim, rec["sim"])

        assert sim.status == "running"
        assert sim.max_steps == 1800, (
            f"Unexpected deadline: {sim.max_steps}"
        )

        initial_step = int(sim.elapsed_steps)
        base_id = int(rec["base_id"])
        base_height = float(
            sim.config.objects[base_id].size[2]
        )

        trace = Trace(sim)
        initial_rgb = trace.tiled(sim)
        initial_proprio = np.asarray(
            sim.proprio(), dtype=np.float32
        ).copy()
        np.savez_compressed(
            folder / "decision_observation.npz",
            rgb=initial_rgb,
            proprio=initial_proprio,
            elapsed_steps=np.asarray(initial_step),
        )
        initial_sha = hashlib.sha256(
            initial_rgb.tobytes()
        ).hexdigest()

        recorder = PhaseRecorder(
            sim, trace,
            folder / "transitions",
            enabled=True,
        )

        report.update({
            "initial_step": initial_step,
            "initial_rgb_sha256": initial_sha,
            "base_id": base_id,
            "nominal_base_height_m": base_height,
            "remaining_control_steps": 1800 - initial_step,
        })

        # Offline diagnostic, not an online decision variable.
        initial_score = sim.score(window=31)
        report["physical_initial"] = (
            capture_physical_label(sim)
        )
        report["initial_offline_height_m"] = float(
            initial_score["height_m"]
        )
        report["initial_offline_scored_objects"] = list(
            map(int, initial_score["object_indices"])
        )

        print(
            f"\n========== {seed} / {target_color} ==========",
            flush=True
        )
        print(
            "[START]", initial_step,
            "remaining:", 1800 - initial_step,
            "base:", base_id,
            "rgb_sha:", initial_sha,
            flush=True
        )

        def record(name, fn, success, params=None):
            result = recorder.run(
                name, fn, success, params=params
            )
            report["primitive_results"][name] = bool(
                success(result)
            )
            return result

        selection = record(
            "target_selection",
            lambda: find_target(
                sim,
                exclude=(base_id,),
                preferred=(target_color,),
            ),
            lambda r: r is not None,
            {"color": target_color},
        )

        if selection is None:
            report["failure"] = "target_not_detected"

        else:
            target, color, xyz, residual = selection

            report["target_id"] = int(target)
            report["initial_rgb_target_xyz"] = (
                np.asarray(xyz).tolist()
            )
            report["stereo_residual_m"] = float(residual)

            if target != expected_id:
                report["failure"] = "unexpected_target_identity"

            else:
                controller = RecoveryController(
                    sim, target=target, color=color
                )

                box_height = float(
                    sim.config.objects[target].size[2]
                )

                report["target_height_m"] = box_height

                pickup_ok = record(
                    "pickup",
                    lambda: controller.pickup(xyz),
                    bool,
                    {
                        "object_id": int(target),
                        "color": color,
                        "target_xyz": xyz.tolist(),
                    },
                )

                if not pickup_ok:
                    report["failure"] = "pickup"

                else:
                    clear_ok = record(
                        "clearance",
                        lambda: raise_for_stack(
                            controller, box_height, base_height
                        ),
                        bool,
                        {
                            "object_id": int(target),
                            "support_top_m": base_height,
                        },
                    )

                    if not clear_ok:
                        report["failure"] = "clearance"

                    else:
                        transport = record(
                            "transport",
                            lambda: controller.transport(prefix_hold_steps=prefix_hold_steps),
                            lambda r: bool(
                                r[0] and r[2] is not None
                            ),
                            {"object_id": int(target)},
                        )

                        ok, reason, visual = transport
                        report["transport_reason"] = str(reason)

                        if not ok or visual is None:
                            report["failure"] = "transport"

                        else:
                            lower_ok = record(
                                "lower_to_support",
                                lambda: lower_to_support(
                                    controller, visual,
                                    base_height, box_height
                                ),
                                bool,
                                {
                                    "object_id": int(target),
                                    "support_top_m": base_height,
                                },
                            )

                            if not lower_ok:
                                report["failure"] = "lowering"

                            else:
                                release_ok = record(
                                    "stationary_release",
                                    lambda: stationary_release(
                                        controller
                                    ),
                                    bool,
                                    {"object_id": int(target)},
                                )

                                report["failure"] = (
                                    None if release_ok
                                    else "release_or_withdraw"
                                )

        # Offline label only; never fed into the controller.
        report["physical_after_primitive"] = (
            capture_physical_label(sim)
        )
        report["end_observation_file"] = (
            "end_observation.npz"
        )
        np.savez_compressed(
            folder / "end_observation.npz",
            rgb=trace.tiled(sim),
            proprio=np.asarray(
                sim.proprio(), dtype=np.float32
            ).copy(),
            elapsed_steps=np.asarray(sim.elapsed_steps),
        )
        report["end_policy_step"] = int(
            sim.elapsed_steps
        )
        report["branch_control_steps"] = (
            report["end_policy_step"] - initial_step
        )

        # Physical evaluation only. Never feeds back into
        # target selection or manipulation commands.
        if sim.status == "running":
            sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        outcome = sim.outcome()

        report["outcome"] = outcome
        report["physical_final"] = (
            capture_physical_label(sim)
        )
        report["final_height_m"] = float(
            outcome["final_stable_height_m"]
        )
        report["final_count"] = int(
            outcome["scored_object_count"]
        )

        actions = np.asarray(
            trace.actions, dtype=np.float32
        ).reshape(-1, 25)

        report["executed_actions"] = len(actions)
        report["action_sha256"] = hashlib.sha256(
            np.ascontiguousarray(actions).tobytes()
        ).hexdigest()

        assert len(actions) == report["branch_control_steps"]

        path = folder / "result.json"
        path.write_text(
            json.dumps(report, indent=2, default=str)
        )

        print(
            "[RESULT]",
            "color=", target_color,
            "steps=", report["branch_control_steps"],
            "failure=", report.get("failure"),
            "height_cm=", round(
                100 * report["final_height_m"], 3
            ),
            "count=", report["final_count"],
            "stop_reason=", outcome["stop_reason"],
            flush=True
        )

        return report

    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=100224
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "experiments/phase_world_model/counterfactual"
        ),
    )
    args = parser.parse_args()

    # Identity validated by the previous RGB availability
    # audit, not by reading live privileged poses.
    if args.seed != 100224:
        raise ValueError(
            "Only scene 100224 has validated branch IDs"
        )

    torch.set_num_threads(1)

    results = [
        run_branch(args.seed, "orange", 1, args.out),
        run_branch(args.seed, "purple", 2, args.out),
    ]

    first, second = results

    assert (
        first["initial_step"] == second["initial_step"]
    )
    assert (
        first["initial_rgb_sha256"]
        == second["initial_rgb_sha256"]
    )
    assert first["base_id"] == second["base_id"]

    print("\n========== MATCHED COUNTERFACTUAL ==========")
    for r in results:
        print(
            f"{r['branch']:>8}: "
            f"height={100*r['final_height_m']:.3f} cm "
            f"count={r['final_count']} "
            f"steps={r['branch_control_steps']} "
            f"failure={r.get('failure')} "
            f"stop={r['outcome']['stop_reason']}"
        )

    difference = (
        100 * (
            first["final_height_m"]
            - second["final_height_m"]
        )
    )
    print(
        f"Orange minus purple height: {difference:+.3f} cm"
    )
    print("[PASS] Matched initial RGB and simulator step")
    print("[DONE] Counterfactual branch collection")


if __name__ == "__main__":
    main()
