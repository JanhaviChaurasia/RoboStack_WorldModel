"""Matched-state counterfactual recovery collection.

Supports FIRST-TRANSPORT failures.

Actions:
    ABORT
    PASSIVE_RECOVER
    ACTIVE_RECOVER

Simulator snapshots are used exclusively for restoration.
Privileged object state is not used by the controller or
action selection.

All results use stop/finalize/outcome scoring and a
hard 1800-control-step execution limit.
"""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController

from experiments.world_model_transfer.prepare_two_box import (
    first_layer_release,
)

from experiments.phase_world_model.score_recovered_transport_lowered import (
    reacquire as passive_reacquire,
)

from experiments.phase_world_model.score_active_recovery_100228 import (
    active_reacquire,
)


LIMIT = 1800

ACTIONS = (
    "ABORT",
    "PASSIVE_RECOVER",
    "ACTIVE_RECOVER",
)

OUTPUT_ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "counterfactual_runs"
)


class BudgetReached(RuntimeError):
    pass


def install_budget_guard(sim):
    original = sim.step

    def guarded(action):
        if int(sim.elapsed_steps) >= LIMIT:
            raise BudgetReached(
                "Control budget exhausted"
            )
        return original(action)

    sim.step = guarded


def finalize(sim):
    if sim.status == "running":
        sim.stop("agent_stop")

    while sim.status == "finalizing":
        sim.finalize_step()

    if sim.status != "done":
        raise RuntimeError(
            f"Unexpected final status: {sim.status}"
        )

    outcome = sim.outcome()

    return {
        "final_stable_height_m": float(
            outcome["final_stable_height_m"]
        ),
        "scored_object_count": int(
            outcome["scored_object_count"]
        ),
        "scored_objects": str(
            outcome.get("scored_objects")
        ),
    }


def run_branch(record, action):
    sim = VariedBoxEnv(
        config=record["config"],
        resolution=128,
    )

    try:
        restore(sim, record["sim"])

        if sim.status != "running":
            raise RuntimeError(
                f"Snapshot is not running: {sim.status}"
            )

        start = int(sim.elapsed_steps)

        if start >= LIMIT:
            raise RuntimeError(
                f"Snapshot exceeds action budget: {start}"
            )

        install_budget_guard(sim)

        result = {
            "scene": int(record["seed"]),
            "snapshot_phase": record["phase"],
            "failure_reason": record["failure_reason"],
            "action": action,
            "start_step": start,
            "remaining_initial_steps": LIMIT - start,
            "reacquired": False,
            "reacquisition_detail": None,
            "transport_success": False,
            "transport_reason": None,
            "release_success": False,
            "execution_outcome": "not_attempted",
            "error": None,
        }

        if action != "ABORT":
            ctl = RecoveryController(
                sim,
                target=int(record["target_object"]),
                color=record["color"],
            )

            try:
                if action == "PASSIVE_RECOVER":
                    observation = passive_reacquire(ctl)

                    found = bool(
                        observation["success"]
                    )

                    result["reacquisition_detail"] = (
                        observation
                    )

                elif action == "ACTIVE_RECOVER":
                    found, observations = (
                        active_reacquire(sim, ctl)
                    )

                    result["reacquisition_detail"] = {
                        "checks": observations,
                    }

                else:
                    raise ValueError(action)

                result["reacquired"] = bool(found)

                if not found:
                    result["execution_outcome"] = (
                        "reacquisition_failed"
                    )

                else:
                    ok, reason, visual = ctl.transport()

                    result["transport_success"] = bool(ok)
                    result["transport_reason"] = str(reason)

                    if not ok or visual is None:
                        result["execution_outcome"] = (
                            "transport_failed"
                        )

                    else:
                        released = first_layer_release(
                            sim, ctl, ctl.target
                        )

                        result["release_success"] = bool(
                            released
                        )

                        result["execution_outcome"] = (
                            "completed"
                            if released
                            else "placement_failed"
                        )

            except BudgetReached as exc:
                result["execution_outcome"] = (
                    "budget_exhausted"
                )
                result["error"] = str(exc)

        else:
            result["execution_outcome"] = (
                "abort"
            )

        result["end_step"] = int(sim.elapsed_steps)
        result["additional_steps"] = (
            result["end_step"] - start
        )
        result["within_budget"] = bool(
            result["end_step"] <= LIMIT
        )

        result["finalized_outcome"] = finalize(sim)

        return result

    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--snapshot",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--actions",
        nargs="+",
        choices=ACTIONS,
        default=list(ACTIONS),
    )

    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect snapshot without simulation",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if not args.snapshot.is_file():
        raise FileNotFoundError(args.snapshot)

    record = torch.load(
        args.snapshot,
        map_location="cpu",
        weights_only=False,
    )

    if record["phase"] != "first_transport":
        raise RuntimeError(
            "This collector currently supports "
            "first_transport only."
        )

    print("========== SNAPSHOT ==========")
    print("Scene:", record["seed"])
    print("Phase:", record["phase"])
    print("Failure:", record["failure_reason"])
    print(
        "Step:",
        record["observation"]["elapsed_steps"],
    )
    print("Actions:", args.actions)

    if args.inspect:
        print("[INSPECTION COMPLETE] No simulation run")
        return

    snapshot_key = hashlib.sha256(
        args.snapshot.read_bytes()
    ).hexdigest()[:12]

    output = args.output

    if output is None:
        output = (
            OUTPUT_ROOT
            / f"scene_{record['seed']}_{snapshot_key}.json"
        )

    if output.exists():
        raise RuntimeError(
            f"Refusing to overwrite: {output}"
        )

    results = []

    for action in args.actions:
        print(
            f"\n========== {action} ==========",
            flush=True,
        )

        try:
            row = run_branch(record, action)
        except Exception:
            print(
                "[UNEXPECTED ERROR]",
                action,
                flush=True,
            )
            traceback.print_exc()
            raise

        results.append(row)

        score = row["finalized_outcome"]

        print(
            "[RESULT]",
            "height_cm=",
            round(
                100 * score["final_stable_height_m"],
                3,
            ),
            "objects=",
            score["scored_object_count"],
            "steps=",
            row["additional_steps"],
            "outcome=",
            row["execution_outcome"],
            flush=True,
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(json.dumps({
        "schema": "matched_counterfactual_v1",
        "scene": int(record["seed"]),
        "snapshot": str(args.snapshot),
        "snapshot_sha256_prefix": snapshot_key,
        "budget_steps": LIMIT,
        "actions": results,
        "limitations": [
            "Controller uses wrist proprioception",
            "Object identity and color are metadata assisted",
            "Recovery plans use fixed existing controllers",
            "Simulator snapshot used for restoration only",
            "Source config may have exploratory horizon",
            "Finalization uses official-style scoring",
            "Not yet RGB-only competition submission",
        ],
    }, indent=2))

    print("\n========== COMPARISON ==========")

    for row in results:
        score = row["finalized_outcome"]

        print(
            row["action"],
            "height_cm=",
            round(
                100 * score["final_stable_height_m"], 3
            ),
            "cost_steps=",
            row["additional_steps"],
            "outcome=",
            row["execution_outcome"],
        )

    print("\n[SAVED]", output)


if __name__ == "__main__":
    main()
