"""Frozen RGB model evaluation on sequentially screened holdout."""

import json
from pathlib import Path
import numpy as np

from experiments.phase_world_model.fit_object_choice import (
    ROOT, MODEL, load_scene, predict,
)

MANIFEST = ROOT / "holdout_eligibility_manifest.json"
OUTPUT = ROOT / "object_choice_screened_holdout_evaluation.json"

def main():
    if OUTPUT.exists():
        raise RuntimeError(f"Refusing to overwrite {OUTPUT}")

    screening = json.loads(MANIFEST.read_text())
    if not screening["complete"]:
        raise RuntimeError("Holdout screening incomplete")

    scenes = screening["eligible_scenes"]
    assert len(scenes) == 4
    assert scenes == sorted(scenes)

    model = json.loads(MODEL.read_text())
    assert model["training_scenes"] == list(range(100236, 100242))
    assert model["alpha"] == 10.0

    results = []

    print("========== FROZEN HOLDOUT EVALUATION ==========")

    for scene in scenes:
        x, actual_delta, heights = load_scene(scene)
        prediction = float(predict(model, x))

        choice = "PURPLE" if prediction > 0 else "ORANGE"

        orange = float(heights["ORANGE_FIRST"])
        purple = float(heights["PURPLE_FIRST"])

        oracle = max(orange, purple)
        selected = purple if choice == "PURPLE" else orange

        result = {
            "scene": scene,
            "predicted_delta_cm": prediction,
            "actual_delta_cm": float(actual_delta),
            "selected": choice,
            "model_regret_cm": oracle - selected,
            "orange_regret_cm": oracle - orange,
            "purple_regret_cm": oracle - purple,
            "correct": (
                choice == ("PURPLE" if actual_delta > 0 else "ORANGE")
                if abs(actual_delta) > 1e-6 else None
            ),
        }
        results.append(result)

        print(
            f"scene={scene} predicted={prediction:+.3f} "
            f"actual={actual_delta:+.3f} "
            f"choice={choice} "
            f"regret={result['model_regret_cm']:.3f}"
        )

    print("\n========== HELD-OUT METRICS ==========")
    metrics = {}

    for name in (
        "model_regret_cm",
        "orange_regret_cm",
        "purple_regret_cm",
    ):
        metrics[name] = float(np.mean([r[name] for r in results]))
        print(name, round(metrics[name], 4))

    valid = [r for r in results if r["correct"] is not None]
    metrics["correct_choices"] = sum(r["correct"] for r in valid)
    metrics["non_tied_scenes"] = len(valid)
    metrics["prediction_mae_cm"] = float(np.mean([
        abs(r["predicted_delta_cm"] - r["actual_delta_cm"])
        for r in results
    ]))

    print(
        "Correct choices:",
        metrics["correct_choices"],
        "/", metrics["non_tied_scenes"],
    )
    print(
        "Prediction MAE:",
        round(metrics["prediction_mae_cm"], 4), "cm"
    )
    print(
        "Eligibility:",
        screening["eligible_count"],
        "/", screening["screened_count"],
    )

    OUTPUT.write_text(json.dumps({
        "protocol": "frozen_model_sequentially_screened_holdout",
        "training_scenes": model["training_scenes"],
        "evaluation_scenes": scenes,
        "screening_manifest": str(MANIFEST),
        "metrics": metrics,
        "results": results,
        "limitations": [
            "Conditional on both objects being detectable",
            "Four eligible held-out pairs only",
            "Skipped scenes are not action failures",
            "Only one attempted placement per branch",
            "Oracle-assisted object identity and controller proprio",
            "No model changes after development evaluation",
        ],
    }, indent=2))

    print("[SAVED]", OUTPUT)

if __name__ == "__main__":
    main()
