"""Matched-state transport recovery feasibility experiment.

Strategies:
  reacquire_first: try held-object reacquisition, then ground recovery
  ground_first: try visible ground recovery, then held reacquisition

Ground truth is used only for offline reporting.
Controller parameters are unchanged.
No arbitrary arm search trajectories.
"""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.world_model_transfer.prepare_two_box import (
    clearance_transport,
)

ROOT = Path(
    "experiments/phase_world_model/recovery_branch_states"
)
OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "matched_recovery_branches.json"
)

OFFICIAL_LIMIT = 1800
HOLD_STEPS = 10
MAX_REACQUIRE_ATTEMPTS = 2
REFERENCE_RESIDUAL_LIMIT = 0.008


def held_reacquisition(sim, ctl):
    """Preserve grasp and attempt bounded visual reacquisition."""
    for attempt in range(MAX_REACQUIRE_ATTEMPTS):
        xyz, residual = ctl.locate(mode="held")

        if xyz is not None and residual <= REFERENCE_RESIDUAL_LIMIT:
            return xyz, {
                "attempts": attempt + 1,
                "residual_mm": 1000 * residual,
            }

        if attempt == MAX_REACQUIRE_ATTEMPTS - 1:
            break

        # Hold current wrist and grasp. No invented search motion.
        wrist = sim.proprio()[:3].astype(float)

        for _ in range(HOLD_STEPS):
            if sim.elapsed_steps >= OFFICIAL_LIMIT:
                return None, {"reason": "budget_exhausted"}

            if not ctl.command(
                wrist, ctl.closed, [.003, .003, .003]
            ):
                return None, {"reason": "hold_interrupted"}

    return None, {"reason": "no_reliable_held_reference"}


def attempt_ground_recovery(sim, ctl):
    """Only attempt pickup when an RGB ground target is found."""
    ground, residual = ctl.locate(mode="ground")

    if ground is None:
        return None, {"reason": "ground_not_detected"}

    if sim.elapsed_steps >= OFFICIAL_LIMIT:
        return False, {"reason": "budget_exhausted"}

    found = ground.copy()
    succeeded = bool(ctl.pickup(found))

    return succeeded, {
        "reason": "pickup_completed" if succeeded else "pickup_failed",
        "ground_xyz": found.tolist(),
        "ground_residual_mm": float(1000 * residual),
    }


def attempt_transport(sim, ctl, from_ground):
    if sim.elapsed_steps >= OFFICIAL_LIMIT:
        return False, "budget_exhausted", None

    if from_ground:
        result = clearance_transport(sim, ctl)
    else:
        result = ctl.transport()

    ok = bool(result[0])
    reason = str(result[1])

    visual = result[2] if len(result) >= 3 else None

    return ok, reason, visual


def run_branch(record, strategy):
    sim = VariedBoxEnv(
        config=record["config"],
        resolution=128,
    )

    try:
        restore(sim, record["sim"])

        initial_step = int(sim.elapsed_steps)
        target = int(record["target_object"])

        ctl = RecoveryController(
            sim, target=target, color=record["color"]
        )

        before = np.asarray(
            sim.privileged()["object_pose"], dtype=float
        )[target, :3].copy()

        # Offline physical label copied before any action.
        # It never enters the decisions below.

        stages = []
        recovered = False
        transport_success = False
        transport_reason = None
        recovery_method = None

        if strategy == "reacquire_first":
            xyz, info = held_reacquisition(sim, ctl)
            stages.append(["reacquire", info])

            if xyz is not None:
                recovered = True
                recovery_method = "held"
            else:
                pickup, info = attempt_ground_recovery(sim, ctl)
                stages.append(["ground_pickup", info])

                if pickup is True:
                    recovered = True
                    recovery_method = "ground"

        elif strategy == "ground_first":
            pickup, info = attempt_ground_recovery(sim, ctl)
            stages.append(["ground_pickup", info])

            if pickup is True:
                recovered = True
                recovery_method = "ground"
            else:
                xyz, info = held_reacquisition(sim, ctl)
                stages.append(["reacquire", info])

                if xyz is not None:
                    recovered = True
                    recovery_method = "held"

        else:
            raise ValueError(strategy)

        if recovered:
            transport_success, transport_reason, transport_visual = (
                attempt_transport(
                    sim,
                    ctl,
                    from_ground=(recovery_method == "ground"),
                )
            )
            stages.append([
                "transport",
                {
                    "success": transport_success,
                    "reason": transport_reason,
                },
            ])

        after = np.asarray(
            sim.privileged()["object_pose"], dtype=float
        )[target, :3].copy()

        used = int(sim.elapsed_steps) - initial_step

        return {
            "scene": int(record["seed"]),
            "failure_phase": record["phase"],
            "failure_reason": record["failure_reason"],
            "strategy": strategy,
            "initial_step": initial_step,
            "final_step": int(sim.elapsed_steps),
            "additional_steps": used,
            "within_official_budget": bool(
                sim.elapsed_steps <= OFFICIAL_LIMIT
            ),
            "remaining_budget_steps": max(
                0, OFFICIAL_LIMIT - int(sim.elapsed_steps)
            ),
            "recovered_visual_target": recovered,
            "recovery_method": recovery_method,
            "transport_completed": transport_success,
            "transport_reason": transport_reason,
            "sim_status": str(sim.status),
            "physical_before_xyz": before.tolist(),
            "physical_after_xyz": after.tolist(),
            "physical_displacement_cm": float(
                100 * np.linalg.norm(after - before)
            ),
            "stages": stages,
        }

    finally:
        sim.close()


def main():
    paths = sorted(
        ROOT.glob("*/*_transport_failure.pt")
    )

    if len(paths) != 4:
        raise RuntimeError(
            f"Expected four failure snapshots, got {len(paths)}"
        )

    results = []

    for path in paths:
        record = torch.load(
            path, map_location="cpu", weights_only=False
        )

        print(
            f"\n========== SCENE {record['seed']} ==========",
            flush=True
        )

        for strategy in ("reacquire_first", "ground_first"):
            print(f"\n[BRANCH] {strategy}", flush=True)

            result = run_branch(record, strategy)
            results.append(result)

            print(
                "[RESULT]",
                "recovered=", result["recovered_visual_target"],
                "method=", result["recovery_method"],
                "transport=", result["transport_completed"],
                "reason=", result["transport_reason"],
                "steps=", result["additional_steps"],
                "remaining=", result["remaining_budget_steps"],
                flush=True
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))

    print("\n========== SUMMARY ==========")

    for result in results:
        print(
            result["scene"],
            result["strategy"],
            "recovered=", result["recovered_visual_target"],
            "transport=", result["transport_completed"],
            "steps=", result["additional_steps"],
            "budget_ok=", result["within_official_budget"],
        )

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
