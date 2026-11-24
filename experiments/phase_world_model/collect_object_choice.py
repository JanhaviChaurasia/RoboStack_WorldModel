"""Matched initial-state object-choice counterfactuals.

Branches: ORANGE_FIRST versus PURPLE_FIRST.
Both branches start from an identical simulator snapshot.

Oracle-assisted object-ID association is used by find_target().
This is NOT yet an RGB-only submission agent.

No post-action information is used to select a branch.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import snapshot, restore
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
    find_target,
    clearance_transport,
    first_layer_release,
)
from experiments.phase_world_model.collect_counterfactuals import (
    install_budget_guard,
    finalize,
    BudgetReached,
)

ROOT = Path(
    "experiments/phase_world_model/learning_data/object_choice"
)

LIMIT = 1800
COLORS = ("orange", "purple")


def evaluate(snapshot_state, config, choice, seed, reference_rgb):
    sim = VariedBoxEnv(config=config, resolution=128)

    try:
        restore(sim, copy.deepcopy(snapshot_state))
        assert sim.status == "running"

        start = int(sim.elapsed_steps)
        assert start == 0, start

        # Independent validation of the restored observation.
        initial_rgb = np.asarray(sim.render(), dtype=np.uint8)
        rgb_hash = hashlib.sha256(
            initial_rgb.tobytes()
        ).hexdigest()

        if not np.array_equal(initial_rgb, reference_rgb):
            if initial_rgb.shape != reference_rgb.shape:
                raise RuntimeError(
                    f"Restored image shape mismatch: "
                    f"{initial_rgb.shape} vs {reference_rgb.shape}"
                )

            difference = np.abs(
                initial_rgb.astype(np.int16)
                - reference_rgb.astype(np.int16)
            )

            raise RuntimeError(
                "Restored RGB mismatch: "
                f"changed_values={np.count_nonzero(difference)} "
                f"max_abs_difference={difference.max()} "
                f"mean_abs_difference={difference.mean():.6f}"
            )

        install_budget_guard(sim)

        object_id, color, xyz, residual = choice
        ctl = RecoveryController(
            sim, target=int(object_id), color=color
        )

        row = {
            "scene": int(seed),
            "action": f"{color.upper()}_FIRST",
            "object_id_oracle_assisted": int(object_id),
            "initial_rgb_sha256": rgb_hash,
            "initial_step": start,
            "stereo_residual_mm": float(residual * 1000),
            "initial_visual_xyz": np.asarray(
                xyz, dtype=float
            ).tolist(),
            "pickup_success": False,
            "transport_success": False,
            "transport_reason": None,
            "release_success": False,
            "execution_outcome": "not_started",
            "error": None,
        }

        try:
            picked = bool(ctl.pickup(
                np.asarray(xyz, dtype=float)
            ))
            row["pickup_success"] = picked

            if not picked:
                row["execution_outcome"] = "pickup_failed"
            else:
                ok, reason, visual = clearance_transport(
                    sim, ctl
                )

                row["transport_success"] = bool(ok)
                row["transport_reason"] = str(reason)

                if not ok or visual is None:
                    row["execution_outcome"] = "transport_failed"
                else:
                    released = bool(
                        first_layer_release(
                            sim, ctl, int(object_id)
                        )
                    )

                    row["release_success"] = released
                    row["execution_outcome"] = (
                        "completed"
                        if released else "placement_failed"
                    )

        except BudgetReached as exc:
            row["execution_outcome"] = "budget_exhausted"
            row["error"] = str(exc)

        row["final_step"] = int(sim.elapsed_steps)
        row["additional_steps"] = row["final_step"] - start
        row["within_budget"] = row["final_step"] <= LIMIT
        row["finalized_outcome"] = finalize(sim)

        return row

    finally:
        sim.close()


def collect_scene(seed):
    folder = ROOT / str(seed)
    output = folder / "matched_object_choice.json"

    if output.exists():
        print(
            f"[ALREADY COLLECTED] scene={seed} {output}",
            flush=True,
        )
        return

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,
            terminate_on_ground=False,
        ),
        seed,
    )

    sim = None

    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        assert sim.status == "running"
        assert int(sim.elapsed_steps) == 0

        initial_rgb = np.asarray(
            sim.render(), dtype=np.uint8
        ).copy()

        initial_hash = hashlib.sha256(
            initial_rgb.tobytes()
        ).hexdigest()

        choices = {}

        for color in COLORS:
            selected = find_target(
                sim, preferred=(color,)
            )

            if selected is not None:
                choices[color] = selected

        if len(choices) != 2:
            print(
                f"[SKIP] scene={seed} "
                f"available_colors={sorted(choices)}",
                flush=True,
            )
            return

        if int(choices["orange"][0]) == int(
            choices["purple"][0]
        ):
            raise RuntimeError(
                "Distinct colors mapped to the same object"
            )

        # Take one common pre-action snapshot.
        initial_state = snapshot(sim)
        config = sim.config

        folder.mkdir(parents=True, exist_ok=True)

        # Save observation, never a physical pose label,
        # as the model-facing decision input.
        image_path = folder / "initial_rgb.npz"
        np.savez_compressed(
            image_path,
            rgb=initial_rgb,
        )

        results = []

        for color in COLORS:
            print(
                f"\n[BRANCH] scene={seed} "
                f"action={color.upper()}_FIRST",
                flush=True,
            )

            result = evaluate(
                initial_state,
                config,
                choices[color],
                seed,
                initial_rgb,
            )

            if result["initial_rgb_sha256"] != initial_hash:
                raise RuntimeError(
                    "Restored branch RGB differs from origin"
                )

            results.append(result)

            outcome = result["finalized_outcome"]

            print(
                "[RESULT]",
                "action=", result["action"],
                "height_cm=", round(
                    100 * outcome["final_stable_height_m"], 3
                ),
                "objects=", outcome["scored_object_count"],
                "cost=", result["additional_steps"],
                "status=", result["execution_outcome"],
                flush=True,
            )

        orange, purple = results

        gain_cm = 100 * (
            purple["finalized_outcome"]["final_stable_height_m"]
            - orange["finalized_outcome"]["final_stable_height_m"]
        )

        data = {
            "schema": "object_choice_counterfactual_v1",
            "scene": int(seed),
            "decision_stage": "before_first_pickup",
            "initial_rgb_file": str(image_path),
            "initial_rgb_sha256": initial_hash,
            "actions": results,
            "purple_minus_orange_height_cm": float(gain_cm),
            "limitations": [
                "One-box terminal score, not complete four-box score",
                "Object ID association uses scene config",
                "Controller uses proprioception",
                "Exploratory 6000-step environment with 1800-step guard",
                "RGB file is the decision observation",
                "Retrospective matched-state research benchmark",
            ],
        }

        output.write_text(json.dumps(data, indent=2))

        print(
            f"\n[COMPARISON] scene={seed} "
            f"purple_minus_orange_cm={gain_cm:+.3f}",
            flush=True,
        )
        print("[SAVED]", output, flush=True)

    finally:
        if sim is not None:
            sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
    )
    args = parser.parse_args()

    for seed in args.seeds:
        print(
            f"\n========== SCENE {seed} ==========",
            flush=True,
        )
        collect_scene(seed)


if __name__ == "__main__":
    main()
