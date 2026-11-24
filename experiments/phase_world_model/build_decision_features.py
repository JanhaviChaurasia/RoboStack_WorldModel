"""Attach decision-time visual belief to recovery benchmarks.

No simulation steps, no training and no privileged pose inputs.
"""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.phase_world_model.validate_stereo_state import (
    load_calibration,
    detect_stereo,
)

ROOT = Path("experiments/phase_world_model")
DATA = ROOT / "learning_data"

SOURCE = DATA / "recovery_decision_benchmark.json"
OUTPUT = DATA / "recovery_decision_features.json"


def main():
    benchmark = json.loads(SOURCE.read_text())
    calibration = load_calibration()

    records = []

    for comparison in benchmark["comparisons"]:
        scene = int(comparison["scene"])

        paths = sorted(
            (ROOT / "recovery_branch_states" / str(scene)).glob(
                "*_transport_failure.pt"
            )
        )

        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one snapshot for {scene}: {paths}"
            )

        rec = torch.load(
            paths[0],
            map_location="cpu",
            weights_only=False,
        )

        obs = rec["observation"]
        rgb = np.asarray(obs["rgb"], dtype=np.uint8)
        wrist = np.asarray(
            obs["proprio"], dtype=float
        ).reshape(-1)[:3]

        candidates, counts = detect_stereo(
            rgb, rec["color"], calibration
        )

        selected = candidates[0] if candidates else None

        belief = {
            "phase": rec["phase"],
            "failure_reason": rec["failure_reason"],
            "target_color": rec["color"],
            "remaining_steps": (
                1800 - int(obs["elapsed_steps"])
            ),
            "wrist_xyz": wrist.tolist(),
            "stereo_available": bool(candidates),
            "stereo_candidate_count": len(candidates),
            "camera_component_counts": list(counts),
            "stereo_xyz": (
                np.asarray(
                    selected["xyz"], dtype=float
                ).tolist()
                if selected else None
            ),
            "stereo_residual_mm": (
                1000 * float(selected["residual_m"])
                if selected else None
            ),
            "last_visual_xyz": (
                None
                if obs["last_visual_xyz"] is None
                else np.asarray(
                    obs["last_visual_xyz"],
                    dtype=float
                ).tolist()
            ),
            "last_visual_may_be_stale": True,
        }

        actions = comparison["branches"]

        records.append({
            "scene": scene,
            "snapshot_path": str(paths[0]),
            "belief": belief,
            "candidate_actions": {
                name: {
                    "terminal_height_cm":
                        float(row["terminal_height_cm"]),
                    "cost_steps":
                        int(row["cost_steps"]),
                    "budget_valid":
                        bool(row["control_budget_valid"]),
                }
                for name, row in actions.items()
            },
            "reward_gain_cm": float(
                comparison["recovery_gain_cm"]
            ),
            "recovery_cost_steps": int(
                comparison["recovery_cost_steps"]
            ),
        })

    OUTPUT.write_text(json.dumps({
        "schema": "decision_belief_v1",
        "records": records,
        "limitations": [
            "Only two matched counterfactual states",
            "Outcome values are post-execution labels",
            "Controller failure reason is already observed",
            "Last visual coordinate may be stale",
            "Object color and identity are metadata assisted",
            "Wrist state comes from proprioception",
            "No learned decision model or ranking evaluation yet",
        ],
    }, indent=2))

    print("========== DECISION-TIME BELIEFS ==========")

    for r in records:
        b = r["belief"]

        print(
            f"scene={r['scene']} "
            f"failure={b['failure_reason']} "
            f"stereo_available={b['stereo_available']} "
            f"candidates={b['stereo_candidate_count']} "
            f"remaining={b['remaining_steps']} "
            f"gain_cm={r['reward_gain_cm']:+.3f} "
            f"cost={r['recovery_cost_steps']}"
        )

    print("[SAVED]", OUTPUT)


if __name__ == "__main__":
    main()
