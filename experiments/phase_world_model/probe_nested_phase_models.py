"""Nested scene-disjoint phase-model selection.

Outer fold: hold out one entire scene.
Inner folds: choose the prediction model per phase using
only outer-training scenes.

Research diagnostic, not independent final-test evidence.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_world_model.probe_3d_dynamics import (
    load_records, phase_means, fit_ridge, predict_ridge
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "nested_phase_models.json"
)


def predict_models(train, test):
    """Fit on train; return both candidate predictions for test."""
    means = phase_means(train)

    Xtrain = np.stack([r["x"] for r in train])
    Xtest = np.stack([r["x"] for r in test])

    endpoints = np.stack([
        means[r["phase"]]["endpoint"]
        for r in train
    ])

    residuals = np.stack([
        100.0 * (r["true_after"] - endpoint)
        for r, endpoint in zip(train, endpoints)
    ])

    model = fit_ridge(
        Xtrain, residuals, alpha=100.0
    )

    correction = predict_ridge(
        model, Xtest
    ) / 100.0

    predictions = []

    for i, r in enumerate(test):
        mean = means[r["phase"]]

        phase_average = (
            r["visual_before"] + mean["delta"]
        )

        learned = (
            mean["endpoint"] + correction[i]
        )

        predictions.append({
            "phase_mean": phase_average,
            "geometry_residual": learned,
        })

    return predictions


def select_phase_models(train):
    """Inner LOSO, with no access to outer held-out scene."""
    scenes = sorted({
        r["scene"] for r in train
    })

    errors = defaultdict(
        lambda: defaultdict(list)
    )

    for inner_scene in scenes:
        inner_train = [
            r for r in train
            if r["scene"] != inner_scene
        ]
        inner_test = [
            r for r in train
            if r["scene"] == inner_scene
        ]

        training_phases = {
            r["phase"] for r in inner_train
        }

        inner_test = [
            r for r in inner_test
            if r["phase"] in training_phases
        ]

        if not inner_test:
            continue

        predicted = predict_models(
            inner_train, inner_test
        )

        for record, alternatives in zip(
            inner_test, predicted
        ):
            for name, xyz in alternatives.items():
                error = 100 * np.linalg.norm(
                    xyz - record["true_after"]
                )

                errors[record["phase"]][name].append(
                    float(error)
                )

    decisions = {}
    evidence = {}

    for phase in ("pickup", "transport", "release"):
        baseline = errors[phase]["phase_mean"]
        learned = errors[phase]["geometry_residual"]

        if len(baseline) < 2 or len(learned) < 2:
            decisions[phase] = "phase_mean"
            evidence[phase] = {
                "reason": "insufficient_inner_examples"
            }
            continue

        base_error = float(np.mean(baseline))
        learned_error = float(np.mean(learned))

        decisions[phase] = (
            "geometry_residual"
            if learned_error < base_error
            else "phase_mean"
        )

        evidence[phase] = {
            "n": len(baseline),
            "phase_mean_error_cm": base_error,
            "geometry_residual_error_cm": learned_error,
        }

    return decisions, evidence


def main():
    records = load_records()
    scenes = sorted({
        r["scene"] for r in records
    })

    rows = []
    selections = []

    for outer_scene in scenes:
        train = [
            r for r in records
            if r["scene"] != outer_scene
        ]

        test = [
            r for r in records
            if r["scene"] == outer_scene
        ]

        choices, inner_evidence = select_phase_models(
            train
        )

        predictions = predict_models(train, test)

        selections.append({
            "outer_scene": outer_scene,
            "chosen_models": choices,
            "inner_evidence": inner_evidence,
        })

        for record, alternatives in zip(
            test, predictions
        ):
            actual = record["true_after"]

            errors = {
                name: float(
                    100 * np.linalg.norm(xyz - actual)
                )
                for name, xyz in alternatives.items()
            }

            chosen = choices[record["phase"]]

            rows.append({
                "scene": outer_scene,
                "phase": record["phase"],
                "source": record["path"],
                "selected_model": chosen,
                "phase_mean_error_cm":
                    errors["phase_mean"],
                "geometry_residual_error_cm":
                    errors["geometry_residual"],
                "nested_selected_error_cm":
                    errors[chosen],
            })

        print(
            f"[OUTER {outer_scene}] "
            f"choices={choices}",
            flush=True
        )

    print("\n========== NESTED LOSO ==========")

    results = {}

    for key in (
        "phase_mean_error_cm",
        "geometry_residual_error_cm",
        "nested_selected_error_cm",
    ):
        scene_errors = []

        for scene in scenes:
            subset = [
                r[key] for r in rows
                if r["scene"] == scene
            ]
            scene_errors.append(
                float(np.mean(subset))
            )

        results[key] = float(
            np.mean(scene_errors)
        )

        print(
            f"{key}: {results[key]:.3f} cm"
        )

    print("\n========== PER-SCENE PERFORMANCE ==========")

    for scene in scenes:
        subset = [
            r for r in rows
            if r["scene"] == scene
        ]

        baseline = np.mean([
            r["phase_mean_error_cm"]
            for r in subset
        ])

        selected = np.mean([
            r["nested_selected_error_cm"]
            for r in subset
        ])

        print(
            f"{scene}: "
            f"baseline={baseline:.2f} "
            f"selected={selected:.2f} "
            f"gain={baseline-selected:+.2f} cm"
        )

    OUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUT.write_text(json.dumps({
        "method": "nested_leave_one_scene_out",
        "scenes": scenes,
        "summary": results,
        "selections": selections,
        "predictions": rows,
        "caveat": (
            "Nested evaluation reduces within-fold selection "
            "leakage, but the candidate model family was "
            "developed after examining this small dataset. "
            "Independent-scene confirmation remains necessary."
        ),
    }, indent=2))

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
