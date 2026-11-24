"""Matched-state scored recovery for scene 100228.

No privileged physics used for control.
Uses frozen active sensing, transport and first-layer release.
Evaluation uses stop/finalize/outcome.
"""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.world_model_transfer.prepare_two_box import (
    first_layer_release,
)
from experiments.phase_world_model.active_reacquisition import (
    OFFSETS,
    MAX_MOVE_STEPS,
    MAX_ACCEPTED_RESIDUAL_M,
)

SOURCE = Path(
    "experiments/phase_world_model/recovery_branch_states/"
    "100228/first_transport_failure.pt"
)

OUTPUT = Path(
    "experiments/phase_world_model/learning_data/"
    "scored_active_recovery_100228.json"
)

LIMIT = 1800


class BudgetReached(RuntimeError):
    pass


def install_budget_guard(sim):
    original = sim.step

    def guarded(action):
        if sim.elapsed_steps >= LIMIT:
            raise BudgetReached("Official action budget exhausted")
        return original(action)

    sim.step = guarded


def active_reacquire(sim, ctl):
    """Exact reversible motion pattern from successful audit."""
    start = int(sim.elapsed_steps)
    origin = sim.proprio()[:3].astype(float).copy()
    observations = []

    def check(stage):
        xyz, residual = ctl.locate(mode="held")

        accepted = (
            xyz is not None
            and residual <= MAX_ACCEPTED_RESIDUAL_M
        )

        row = {
            "stage": stage,
            "step": int(sim.elapsed_steps),
            "accepted": bool(accepted),
            "xyz": (
                None if xyz is None
                else np.asarray(xyz, dtype=float).tolist()
            ),
            "residual_mm": (
                None if residual is None
                else 1000 * float(residual)
            ),
        }

        observations.append(row)
        return accepted

    if check("initial"):
        return True, observations

    for i, offset in enumerate(OFFSETS):
        desired = origin + np.asarray(offset, dtype=float)

        ctl.move(
            f"ACTIVE_REACQUIRE_{i}",
            desired,
            ctl.closed,
            [.002, .002, .002],
            max_steps=MAX_MOVE_STEPS,
            tolerance=.003,
        )

        if check(f"after_motion_{i}"):
            return True, observations

        if sim.status != "running":
            break

    return False, observations


def finalize(sim):
    if sim.status == "running":
        sim.stop("agent_stop")

    while sim.status == "finalizing":
        sim.finalize_step()

    if sim.status != "done":
        raise RuntimeError(
            f"Finalization failed: {sim.status}"
        )

    outcome = sim.outcome()

    return {
        "height_cm": 100.0 * float(
            outcome["final_stable_height_m"]
        ),
        "scored_object_count": int(
            outcome["scored_object_count"]
        ),
        "scored_objects": str(
            outcome.get("scored_objects")
        ),
    }


def run_branch(record, name):
    sim = VariedBoxEnv(
        config=record["config"], resolution=128
    )

    try:
        restore(sim, record["sim"])
        assert sim.status == "running"

        start_step = int(sim.elapsed_steps)
        assert start_step == 258

        install_budget_guard(sim)

        result = {
            "branch": name,
            "start_step": start_step,
            "reacquired": False,
            "observations": [],
            "transport_success": False,
            "transport_reason": None,
            "release_success": False,
            "error": None,
        }

        if name == "recover":
            ctl = RecoveryController(
                sim,
                target=int(record["target_object"]),
                color=record["color"],
            )

            try:
                found, observations = active_reacquire(
                    sim, ctl
                )
                result["reacquired"] = bool(found)
                result["observations"] = observations

                if found:
                    ok, reason, visual = ctl.transport()

                    result["transport_success"] = bool(ok)
                    result["transport_reason"] = str(reason)

                    if ok and visual is not None:
                        result["release_success"] = bool(
                            first_layer_release(
                                sim, ctl, ctl.target
                            )
                        )

            except BudgetReached as exc:
                result["error"] = str(exc)

        elif name != "abort":
            raise ValueError(name)

        result["final_step"] = int(sim.elapsed_steps)
        result["additional_steps"] = (
            result["final_step"] - start_step
        )
        result["budget_ok"] = (
            result["final_step"] <= LIMIT
        )
        result["outcome"] = finalize(sim)

        return result

    finally:
        sim.close()


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Result already exists: {OUTPUT}"
        )

    record = torch.load(
        SOURCE, map_location="cpu", weights_only=False
    )

    assert record["seed"] == 100228
    assert record["failure_reason"] == "tracking_lost"
    assert record["phase"] == "first_transport"

    rows = []

    for name in ("abort", "recover"):
        print(f"\n========== {name} ==========", flush=True)

        row = run_branch(record, name)
        rows.append(row)

        print(
            "[SCORE]",
            "height_cm=", round(
                row["outcome"]["height_cm"], 3
            ),
            "objects=", row["outcome"]["scored_object_count"],
            "final_step=", row["final_step"],
            "budget_ok=", row["budget_ok"],
            flush=True,
        )

    improvement = (
        rows[1]["outcome"]["height_cm"]
        - rows[0]["outcome"]["height_cm"]
    )

    print("\n========== MATCHED RESULT ==========")
    print("Abort height (cm):", rows[0]["outcome"]["height_cm"])
    print("Recovery height (cm):", rows[1]["outcome"]["height_cm"])
    print("Gain (cm):", improvement)
    print("Transport recovered:", rows[1]["transport_success"])
    print("Release completed:", rows[1]["release_success"])
    print("Recovery steps:", rows[1]["additional_steps"])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "scene": 100228,
        "source": str(SOURCE),
        "gain_cm": improvement,
        "branches": rows,
        "caveat": (
            "Single retrospective matched-state experiment; "
            "not a learned policy or RGB-only submission."
        ),
    }, indent=2))

    print("[SAVED]", OUTPUT)


if __name__ == "__main__":
    main()
