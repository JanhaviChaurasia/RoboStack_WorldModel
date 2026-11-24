"""Matched-state hands-off scoring after transport recovery.

Scene 100230, second transport, failure step 1110.

Branches:
  abort_now:
      Stop from the failure state.
  reacquire_transport_release:
      10-step observation hold, held-object reacquisition,
      existing transport, stationary release, withdrawal.

No privileged object state is used for control.
Both branches use exactly the same restored simulator state.

The control budget is forcibly capped at 1800 steps.
"""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController

SOURCE = Path(
    "experiments/phase_world_model/recovery_branch_states/"
    "100230/second_transport_failure.pt"
)

OUTPUT = Path(
    "experiments/phase_world_model/learning_data/"
    "scored_recovery_100230_lowered.json"
)

LIMIT = 1800


class BudgetReached(RuntimeError):
    pass


def install_budget_guard(sim):
    """Protect actual action execution, not just reported steps."""
    original_step = sim.step

    def guarded_step(action):
        if int(sim.elapsed_steps) >= LIMIT:
            raise BudgetReached(
                f"Reached control budget {LIMIT}"
            )
        return original_step(action)

    sim.step = guarded_step


def finalize(sim):
    """Use the repository's official stop/finalize protocol."""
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


def reacquire(ctl):
    """Reproduce the validated 100230 recovery mechanism."""
    sim = ctl.sim

    for attempt in range(2):
        xyz, residual = ctl.locate(mode="held")

        if xyz is not None and residual <= .008:
            return {
                "success": True,
                "attempts": attempt + 1,
                "residual_mm": 1000 * float(residual),
            }

        if attempt == 1:
            break

        wrist = sim.proprio()[:3].astype(float)

        for _ in range(10):
            if not ctl.command(
                wrist, ctl.closed,
                [.003, .003, .003],
            ):
                return {
                    "success": False,
                    "reason": "hold_interrupted",
                }

    return {
        "success": False,
        "reason": "reference_unavailable",
    }


def stationary_release_and_withdraw(ctl):
    """Existing stationary-release strategy; no new placement law."""
    sim = ctl.sim
    wrist = sim.proprio()[:3].astype(float)

    for k in range(40):
        fraction = min(1.0, (k + 1) / 30.0)

        fingers = (
            ctl.closed
            + fraction * (ctl.opened - ctl.closed)
        )

        if not ctl.command(
            wrist, fingers,
            [.0015, .0015, .002],
        ):
            return False, "release_interrupted"

    for _ in range(15):
        if not ctl.command(
            wrist, ctl.opened,
            [.0015, .0015, .002],
        ):
            return False, "open_hold_interrupted"

    withdrawn = bool(
        ctl.nonterminal_withdraw()
    )

    return (
        withdrawn,
        "withdraw_completed"
        if withdrawn else "withdraw_failed",
    )



def load_base_id():
    directory = Path(
        "experiments/phase_world_model/"
        "recovery_branch_states/100230/phase_transitions"
    )

    paths = sorted(directory.glob("*_first_pickup.npz"))

    if len(paths) != 1:
        raise RuntimeError(
            f"Expected one first-pickup record: {paths}"
        )

    with np.load(paths[0], allow_pickle=False) as d:
        metadata = json.loads(d["metadata"].item())

    return int(metadata["params"]["object_id"])


def lower_release_withdraw(ctl, visual, base_id):
    sim = ctl.sim

    base_height = float(
        sim.config.objects[base_id].size[2]
    )
    target_height = float(
        sim.config.objects[ctl.target].size[2]
    )

    rest_z = base_height + 0.5 * target_height

    print(
        "[PLACEMENT GEOMETRY]",
        "base_height_cm=", round(base_height * 100, 3),
        "target_height_cm=", round(target_height * 100, 3),
        "rest_center_z_cm=", round(rest_z * 100, 3),
        "observed_center_z_cm=",
        round(float(visual[2]) * 100, 3),
        flush=True,
    )

    released, reason = ctl.placement(
        np.asarray(visual, dtype=float),
        rest_z,
    )

    if not released:
        return False, f"placement_failed:{reason}"

    withdrawn = bool(ctl.nonterminal_withdraw())

    return (
        withdrawn,
        "lowered_released_withdrawn"
        if withdrawn else "withdraw_failed",
    )


def run_branch(record, branch):
    sim = VariedBoxEnv(
        config=record["config"],
        resolution=128,
    )

    try:
        restore(sim, record["sim"])

        assert sim.status == "running"

        start = int(sim.elapsed_steps)
        assert start == 1110, start

        # Before the controller executes any new action.
        install_budget_guard(sim)

        result = {
            "branch": branch,
            "initial_step": start,
            "reacquisition": None,
            "transport": None,
            "release": None,
            "error": None,
        }

        if branch == "reacquire_transport_release":
            ctl = RecoveryController(
                sim,
                target=int(record["target_object"]),
                color=record["color"],
            )

            try:
                observation = reacquire(ctl)
                result["reacquisition"] = observation

                if observation["success"]:
                    ok, reason, visual = ctl.transport()

                    result["transport"] = {
                        "success": bool(ok),
                        "reason": str(reason),
                        "has_visual": visual is not None,
                    }

                    if ok and visual is not None:
                        released, release_reason = (
                            lower_release_withdraw(
                                ctl,
                                visual,
                                record["base_id"],
                            )
                        )

                        result["release"] = {
                            "success": bool(released),
                            "reason": release_reason,
                        }

            except BudgetReached as exc:
                result["error"] = str(exc)

        elif branch != "abort_now":
            raise ValueError(branch)

        result["final_control_step"] = int(
            sim.elapsed_steps
        )
        result["additional_control_steps"] = (
            int(sim.elapsed_steps) - start
        )
        result["within_1800_step_budget"] = (
            int(sim.elapsed_steps) <= LIMIT
        )

        # No further controller actions after this point.
        result["official_outcome"] = finalize(sim)

        return result

    finally:
        sim.close()


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Results already exist: {OUTPUT}"
        )

    record = torch.load(
        SOURCE,
        map_location="cpu",
        weights_only=False,
    )

    assert int(record["seed"]) == 100230
    assert record["phase"] == "second_transport"
    assert record["failure_reason"] == (
        "poor_reference_quality"
    )

    record["base_id"] = load_base_id()

    assert record["base_id"] != record["target_object"]

    results = []

    for branch in (
        "abort_now",
        "reacquire_transport_release",
    ):
        print(
            f"\n========== {branch} ==========",
            flush=True,
        )

        row = run_branch(record, branch)
        results.append(row)

        print(
            "[SCORE]",
            "height_cm=",
            round(
                100 * row["official_outcome"][
                    "final_stable_height_m"
                ],
                3,
            ),
            "objects=",
            row["official_outcome"][
                "scored_object_count"
            ],
            "final_step=",
            row["final_control_step"],
            "budget_ok=",
            row["within_1800_step_budget"],
            flush=True,
        )

    baseline, recovery = results

    baseline_height = baseline["official_outcome"][
        "final_stable_height_m"
    ]

    recovery_height = recovery["official_outcome"][
        "final_stable_height_m"
    ]

    delta_cm = 100 * (
        recovery_height - baseline_height
    )

    print("\n========== MATCHED COMPARISON ==========")
    print(
        "Abort stable height (cm):",
        round(100 * baseline_height, 3),
    )
    print(
        "Recovery stable height (cm):",
        round(100 * recovery_height, 3),
    )
    print(
        "Height gain (cm):",
        round(delta_cm, 3),
    )
    print(
        "Recovery control cost (steps):",
        recovery["additional_control_steps"],
    )

    OUTPUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUTPUT.write_text(json.dumps({
        "scene": 100230,
        "source": str(SOURCE),
        "official_action_limit": LIMIT,
        "height_gain_cm": delta_cm,
        "branches": results,
        "limitations": [
            "Exploratory simulator configured with long horizon",
            "Action execution capped at official 1800 steps",
            "A single matched-state comparison",
            "Recovery strategy selected after inspecting this scene",
            "Privileged simulator state used for restoration only",
            "Not a deployable image-only planning agent",
        ],
    }, indent=2))

    print("\n[SAVED]", OUTPUT)


if __name__ == "__main__":
    main()
