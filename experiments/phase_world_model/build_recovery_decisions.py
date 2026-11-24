"""Decision-level recovery benchmark.

Uses existing matched-state, finalized comparisons.
Never treats unscored feasibility runs as reward labels.
"""

import json
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data"
)

SOURCES = [
    (
        ROOT / "scored_recovery_100230_lowered.json",
        "100230",
    ),
    (
        ROOT / "scored_active_recovery_100228.json",
        "100228",
    ),
]

OUT = ROOT / "recovery_decision_benchmark.json"



def extract(path, scene):
    data = json.loads(path.read_text())
    results = []

    for branch in data["branches"]:
        outcome = branch.get("official_outcome")
        if outcome is None:
            outcome = branch.get("outcome")
        if outcome is None:
            raise RuntimeError(f"Missing finalized outcome: {path}")

        if "final_stable_height_m" in outcome:
            height_cm = 100.0 * float(
                outcome["final_stable_height_m"]
            )
        else:
            height_cm = float(outcome["height_cm"])

        start_step = branch.get(
            "initial_step", branch.get("start_step")
        )
        if start_step is None:
            raise RuntimeError(f"Missing start step: {path}")

        final_step = branch.get(
            "final_control_step", branch.get("final_step")
        )
        if final_step is None:
            raise RuntimeError(f"Missing final step: {path}")

        start_step = int(start_step)
        final_step = int(final_step)

        cost_steps = branch.get(
            "additional_control_steps",
            branch.get("additional_steps")
        )
        if cost_steps is None:
            cost_steps = final_step - start_step
        cost_steps = int(cost_steps)

        if cost_steps != final_step - start_step:
            raise RuntimeError(
                f"Inconsistent action cost in {path}"
            )

        budget_valid = branch.get(
            "within_1800_step_budget",
            branch.get("budget_ok")
        )
        if budget_valid is None:
            budget_valid = final_step <= 1800

        if bool(budget_valid) != (final_step <= 1800):
            raise RuntimeError(
                f"Inconsistent budget validity in {path}"
            )

        action = (
            "abort"
            if branch["branch"] in ("abort", "abort_now")
            else "recovery"
        )

        results.append({
            "scene": int(scene),
            "action": action,
            "initial_step": start_step,
            "remaining_initial_steps": 1800 - start_step,
            "cost_steps": cost_steps,
            "terminal_height_cm": height_cm,
            "scored_objects": int(
                outcome["scored_object_count"]
            ),
            "control_budget_valid": bool(budget_valid),
            "source": str(path),
        })

    assert len(results) == 2
    assert {r["action"] for r in results} == {
        "abort", "recovery"
    }
    assert len({
        r["initial_step"] for r in results
    }) == 1

    return results


def main():
    rows = []

    for path, scene in SOURCES:
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(extract(path, scene))

    print("========== MATCHED DECISIONS ==========")

    comparisons = []

    for scene in sorted({r["scene"] for r in rows}):
        pair = {
            r["action"]: r
            for r in rows if r["scene"] == scene
        }

        abort = pair["abort"]
        recovery = pair["recovery"]

        gain = (
            recovery["terminal_height_cm"]
            - abort["terminal_height_cm"]
        )

        comparison = {
            "scene": scene,
            "recovery_gain_cm": gain,
            "recovery_cost_steps":
                recovery["cost_steps"],
            "preferred_action_by_height": (
                "recovery" if gain > 0
                else "abort" if gain < 0
                else "tie"
            ),
            "branches": pair,
        }

        comparisons.append(comparison)

        print(
            f"scene={scene} "
            f"abort={abort['terminal_height_cm']:.3f}cm "
            f"recovery={recovery['terminal_height_cm']:.3f}cm "
            f"gain={gain:+.3f}cm "
            f"cost={recovery['cost_steps']} steps "
            f"decision={comparison['preferred_action_by_height']}"
        )

    OUT.write_text(json.dumps({
        "task": "matched_state_recovery_decision",
        "decision_stage": "immediately_after_transport_abort",
        "action_space": ["abort", "recovery"],
        "reward": "final_hands_off_stable_height_cm",
        "comparisons": comparisons,
        "limitations": [
            "Only two scored matched states",
            "Recovery strategies differ between scenes",
            "Actions were designed after inspecting outcomes",
            "No trained action-ranking predictor",
            "Decision-time RGB must be loaded separately",
            "Experimental controller uses proprioception",
            "No submission-compatible agent established",
        ],
    }, indent=2))

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
