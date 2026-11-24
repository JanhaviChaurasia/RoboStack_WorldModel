"""Bounded RGB-based active reacquisition of possibly held objects.

Matched-state diagnostic:
    passive: no movement; one held localization
    active: reversible small wrist movements, closed gripper

No privileged information determines actions.
Physical truth is used only for offline evaluation.
"""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController


ROOT = Path(
    "experiments/phase_world_model/recovery_branch_states"
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "active_reacquisition_results.json"
)

SCENES = (100228, 100229)

OFFICIAL_LIMIT = 1800

# Small reversible movements relative to starting wrist.
# No downward probing or gripper opening.
OFFSETS = (
    (0.012, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    (0.0, 0.012, 0.0),
    (0.0, 0.0, 0.0),
)

MAX_MOVE_STEPS = 30
MAX_TOTAL_ACTIONS = 120
MAX_ACCEPTED_RESIDUAL_M = 0.008


def measure(ctl):
    position, residual = ctl.locate(mode="held")

    if position is None:
        return {
            "found": False,
            "accepted": False,
            "xyz": None,
            "residual_mm": None,
        }

    return {
        "found": True,
        "accepted": bool(
            residual <= MAX_ACCEPTED_RESIDUAL_M
        ),
        "xyz": np.asarray(
            position, dtype=float
        ).tolist(),
        "residual_mm": float(
            1000.0 * residual
        ),
    }


def run_branch(record, branch):
    sim = VariedBoxEnv(
        config=record["config"],
        resolution=128,
    )

    try:
        restore(sim, record["sim"])
        assert sim.status == "running"

        target = int(record["target_object"])

        ctl = RecoveryController(
            sim,
            target=target,
            color=record["color"],
        )

        start_step = int(sim.elapsed_steps)
        start_wrist = np.asarray(
            sim.proprio()[:3], dtype=float
        ).copy()

        # Offline truth. Never used by the policy below.
        physical_start = np.asarray(
            sim.privileged()["object_pose"],
            dtype=float
        )[target, :3].copy()

        checks = []
        actions_budget = min(
            MAX_TOTAL_ACTIONS,
            OFFICIAL_LIMIT - start_step
        )

        def check(label):
            result = measure(ctl)
            result["stage"] = label
            result["step"] = int(sim.elapsed_steps)
            checks.append(result)
            return result

        initial = check("initial")

        motion_results = []

        if branch == "active" and not initial["accepted"]:
            for index, offset in enumerate(OFFSETS):
                if sim.status != "running":
                    break

                used = int(sim.elapsed_steps) - start_step
                remaining = actions_budget - used

                if remaining <= 0:
                    break

                desired = (
                    start_wrist
                    + np.asarray(offset, dtype=float)
                )

                reached = ctl.move(
                    f"ACTIVE_REACQUIRE_{index}",
                    desired,
                    ctl.closed,
                    [.002, .002, .002],
                    max_steps=min(
                        MAX_MOVE_STEPS,
                        remaining,
                    ),
                    tolerance=.003,
                )

                motion_results.append({
                    "index": index,
                    "offset_xyz_m": list(offset),
                    "reached": bool(reached),
                    "step": int(sim.elapsed_steps),
                })

                result = check(
                    f"after_motion_{index}"
                )

                if result["accepted"]:
                    break

        elif branch != "passive":
            raise ValueError(branch)

        accepted = [
            r for r in checks
            if r["accepted"]
        ]

        final_wrist = np.asarray(
            sim.proprio()[:3], dtype=float
        )

        physical_end = np.asarray(
            sim.privileged()["object_pose"],
            dtype=float
        )[target, :3]

        selected = accepted[-1] if accepted else None

        # Offline diagnostic only.
        localization_error_cm = (
            float(
                100 * np.linalg.norm(
                    np.asarray(
                        selected["xyz"], dtype=float
                    ) - physical_end
                )
            )
            if selected else None
        )

        relative_before = (
            physical_start - start_wrist
        )
        relative_after = (
            physical_end - final_wrist
        )

        return {
            "scene": int(record["seed"]),
            "failure_reason": record["failure_reason"],
            "branch": branch,
            "start_step": start_step,
            "end_step": int(sim.elapsed_steps),
            "additional_steps": (
                int(sim.elapsed_steps) - start_step
            ),
            "official_budget_ok": bool(
                sim.elapsed_steps <= OFFICIAL_LIMIT
            ),
            "initial_detection": initial,
            "accepted_detection": (
                selected is not None
            ),
            "selected_detection": selected,
            "offline_localization_error_cm":
                localization_error_cm,
            "offline_hand_relative_change_cm": float(
                100 * np.linalg.norm(
                    relative_after - relative_before
                )
            ),
            "offline_physical_start_xyz":
                physical_start.tolist(),
            "offline_physical_end_xyz":
                physical_end.tolist(),
            "motions": motion_results,
            "checks": checks,
            "status": str(sim.status),
        }

    finally:
        sim.close()


def main():
    if OUT.exists():
        raise RuntimeError(
            f"Result exists: {OUT}. "
            "Do not silently overwrite experimental results."
        )

    results = []

    for scene in SCENES:
        matches = sorted(
            (ROOT / str(scene)).glob(
                "*_transport_failure.pt"
            )
        )

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one snapshot for {scene}: {matches}"
            )

        record = torch.load(
            matches[0],
            map_location="cpu",
            weights_only=False,
        )

        for branch in ("passive", "active"):
            print(
                f"\n========== {scene} / {branch} ==========",
                flush=True
            )

            result = run_branch(record, branch)
            results.append(result)

            print(
                "[RESULT]",
                "detected=", result[
                    "accepted_detection"
                ],
                "steps=", result[
                    "additional_steps"
                ],
                "offline_error_cm=", result[
                    "offline_localization_error_cm"
                ],
                "hand_relative_change_cm=", result[
                    "offline_hand_relative_change_cm"
                ],
                flush=True,
            )

    print("\n========== MATCHED COMPARISON ==========")

    for row in results:
        print(
            row["scene"],
            row["branch"],
            "accepted=", row["accepted_detection"],
            "steps=", row["additional_steps"],
            "physical_relative_change_cm=",
            round(
                row[
                    "offline_hand_relative_change_cm"
                ], 3
            ),
        )

    OUT.parent.mkdir(
        parents=True, exist_ok=True
    )
    OUT.write_text(
        json.dumps(results, indent=2)
    )
    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
