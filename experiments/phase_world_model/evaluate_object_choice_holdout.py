"""One-pass held-out evaluation of frozen RGB object-choice model."""

import json
from pathlib import Path

import numpy as np

from experiments.phase_world_model.fit_object_choice import (
    ROOT,
    MODEL,
    load_scene,
    predict,
)

SCENES = (100242, 100243, 100244, 100245)
OUT = ROOT / "object_choice_holdout_evaluation.json"


def main():
    if OUT.exists():
        raise RuntimeError(f"Refusing to overwrite {OUT}")

    model = json.loads(MODEL.read_text())

    assert model["training_scenes"] == list(range(100236, 100242))
    assert model["alpha"] == 10.0

    missing = [
        s for s in SCENES
        if not (
            ROOT / str(s) / "matched_object_choice.json"
        ).exists()
    ]

    if missing:
        raise RuntimeError(
            f"Missing held-out comparisons: {missing}. "
            "Do not silently change the evaluation set."
        )

    rows = []

    for scene in SCENES:
        x, delta, heights = load_scene(scene)

        pred = float(predict(model, x))
        choice = "PURPLE" if pred > 0 else "ORANGE"

        orange = float(heights["ORANGE_FIRST"])
        purple = float(heights["PURPLE_FIRST"])

        chosen_height = (
            purple if choice == "PURPLE" else orange
        )
        oracle_height = max(orange, purple)

        row = {
            "scene": scene,
            "actual_delta_cm": float(delta),
            "predicted_delta_cm": pred,
            "selected_action": choice,
            "orange_height_cm": orange,
            "purple_height_cm": purple,
            "selected_height_cm": chosen_height,
            "oracle_height_cm": oracle_height,
            "model_regret_cm": oracle_height - chosen_height,
            "orange_regret_cm": oracle_height - orange,
            "purple_regret_cm": oracle_height - purple,
            "correct_choice": (
                choice == ("PURPLE" if delta > 0 else "ORANGE")
                if abs(delta) > 1e-6 else None
            ),
        }

        rows.append(row)

        print(
            f"scene={scene} "
            f"predicted={pred:+.3f}cm "
            f"actual={delta:+.3f}cm "
            f"choice={choice} "
            f"regret={row['model_regret_cm']:.3f}cm"
        )

    print("\n========== HELD-OUT COMPARISON ==========")

    metrics = {}

    for key in (
        "model_regret_cm",
        "orange_regret_cm",
        "purple_regret_cm",
    ):
        metrics[key] = float(np.mean([
            r[key] for r in rows
        ]))
        print(key, round(metrics[key], 4))

    metrics["prediction_mae_cm"] = float(np.mean([
        abs(r["actual_delta_cm"] - r["predicted_delta_cm"])
        for r in rows
    ]))

    correctness = [
        r["correct_choice"] for r in rows
        if r["correct_choice"] is not None
    ]

    metrics["correct_choices"] = sum(correctness)
    metrics["non_tied_scenes"] = len(correctness)

    print(
        "correct_choices:",
        metrics["correct_choices"],
        "/",
        metrics["non_tied_scenes"],
    )
    print(
        "prediction_MAE_cm:",
        round(metrics["prediction_mae_cm"], 4),
    )

    OUT.write_text(json.dumps({
        "evaluation": "frozen_scene_disjoint_holdout",
        "training_scenes": model["training_scenes"],
        "evaluation_scenes": list(SCENES),
        "model_file": str(MODEL),
        "rows": rows,
        "metrics": metrics,
        "limitations": [
            "Only four held-out scenes",
            "One-placement objective, not four-object return",
            "Oracle-assisted target identity in execution",
            "Controller uses proprioception",
            "Frozen RGB ridge baseline, not a learned dynamics model",
        ],
    }, indent=2))

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
