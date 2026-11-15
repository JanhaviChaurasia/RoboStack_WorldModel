"""Official hands-off STOP evaluation from saved baseline MPC states."""

import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore

SNAPSHOTS = Path(
    "experiments/visual_critic/candidate_training/snapshots"
)
BASELINE_DIR = Path("experiments/recovery_eval_20")
OUTPUT = Path("experiments/visual_critic/stopping_oracle.json")


def load_baseline():
    matches = list(BASELINE_DIR.glob("*plannerbaseline*.json"))
    assert len(matches) == 1, (
        f"Expected one baseline report, found {len(matches)}"
    )

    report = json.loads(matches[0].read_text())
    return {
        int(e["scene_seed"]): e
        for e in report["episodes"]
    }


def evaluate_stop(path):
    rec = torch.load(
        path, map_location="cpu", weights_only=False
    )

    sim = VariedBoxEnv(
        config=rec["config"],
        resolution=128,
    )

    try:
        restore(sim, rec["sim"])

        assert sim.status == "running", (
            f"Snapshot status: {sim.status}"
        )

        # This is the simulator's actual STOP mechanism.
        # It releases the object, withdraws the hand,
        # parks, and verifies the tower.
        sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        assert sim.status == "done"

        outcome = sim.outcome()

        return {
            "scene": int(rec["scene"]),
            "step": int(rec["step"]),
            "height_m": float(
                outcome["final_stable_height_m"]
            ),
            "count": int(
                outcome["scored_object_count"]
            ),
            "park_reached": bool(
                outcome.get("park_reached", False)
            ),
            "finalization_seconds": float(
                outcome["finalization_seconds"]
            ),
        }
    finally:
        sim.close()


def main():
    files = sorted(SNAPSHOTS.glob("*.pt"))
    assert len(files) == 24, (
        f"Expected 24 snapshots, found {len(files)}"
    )

    baseline = load_baseline()
    results = []

    print(
        f"{'Scene':>8} {'Step':>6} "
        f"{'STOP boxes':>11} {'STOP cm':>9} "
        f"{'Baseline final':>15} {'Difference':>11}"
    )
    print("-" * 70)

    for path in files:
        result = evaluate_stop(path)
        scene = result["scene"]

        if scene not in baseline:
            raise ValueError(
                f"Scene {scene} not in paired baseline report"
            )

        reference = baseline[scene]
        result["baseline_final_count"] = int(
            reference["final_count"]
        )
        result["baseline_peak_count"] = int(
            reference["max_placed"]
        )

        delta = (
            result["count"]
            - result["baseline_final_count"]
        )

        result["count_difference"] = delta
        results.append(result)

        print(
            f"{scene:>8} "
            f"{result['step']:>6} "
            f"{result['count']:>11} "
            f"{100*result['height_m']:>9.2f} "
            f"{result['baseline_final_count']:>15} "
            f"{delta:>+11}",
            flush=True,
        )

    OUTPUT.write_text(json.dumps(results, indent=2))

    print("\n===== STOPPING ORACLE SUMMARY =====")

    print("Snapshots:", len(results))
    print("Scenes:", len(set(r["scene"] for r in results)))

    print(
        "STOP improves retained count:",
        sum(r["count_difference"] > 0 for r in results),
    )
    print(
        "STOP equals retained count:",
        sum(r["count_difference"] == 0 for r in results),
    )
    print(
        "STOP loses retained count:",
        sum(r["count_difference"] < 0 for r in results),
    )

    print(
        "Mean STOP count:",
        round(np.mean([r["count"] for r in results]), 3),
    )
    print(
        "Mean baseline final count:",
        round(np.mean([
            r["baseline_final_count"] for r in results
        ]), 3),
    )
    print(
        "Mean STOP height (cm):",
        round(100*np.mean([
            r["height_m"] for r in results
        ]), 3),
    )

    best = []
    for scene in sorted(set(r["scene"] for r in results)):
        options = [r for r in results if r["scene"] == scene]
        choice = max(options, key=lambda r: r["height_m"])
        best.append(choice)

    print("\n===== BEST STOP CHECKPOINT PER SCENE =====")
    print(
        "Mean best STOP count:",
        round(np.mean([r["count"] for r in best]), 3),
    )
    print(
        "Mean baseline final count:",
        round(np.mean([
            r["baseline_final_count"] for r in best
        ]), 3),
    )
    print(
        "Mean best STOP height (cm):",
        round(100*np.mean([
            r["height_m"] for r in best
        ]), 3),
    )
    print(
        "Scenes where best STOP retains more boxes:",
        sum(
            r["count"] > r["baseline_final_count"]
            for r in best
        ),
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
