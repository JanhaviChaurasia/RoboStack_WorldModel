"""Outcome-mixture dynamics baseline.

Fits on development scenes only.
Evaluates on previously examined confirmation scenes.

The outcome-conditioned oracle is diagnostic only.
It is never used by the mixture predictor.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(
    "experiments/phase_world_model/"
    "learning_data/outcome_model"
)

CLASSES = (
    "completed",
    "observation_failure",
    "other_failure",
)

PHASES = ("pickup", "transport", "release")


def load():
    rows = []

    with (ROOT / "transitions.jsonl").open() as f:
        for line in f:
            rows.append(json.loads(line))

    dev = [
        r for r in rows
        if r["split"] == "development"
    ]

    test = [
        r for r in rows
        if r["split"] == "confirmation"
    ]

    assert set(r["scene"] for r in dev).isdisjoint(
        set(r["scene"] for r in test)
    )

    return dev, test


def target(row):
    label = row["label"]

    return np.concatenate([
        np.asarray(
            label["target_displacement_m"], dtype=float
        ),
        [float(label["duration_steps"])],
    ])


def fit(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["input"]["phase"]].append(row)

    model = {}

    for phase in PHASES:
        examples = groups[phase]

        if not examples:
            raise RuntimeError(
                f"No development examples for {phase}"
            )

        counts = Counter(
            r["label"]["outcome"] for r in examples
        )

        # Fixed Laplace smoothing to avoid claiming
        # zero probability for unseen outcomes.
        n = len(examples)

        probabilities = {
            label: (counts[label] + 1.0)
            / (n + len(CLASSES))
            for label in CLASSES
        }

        unconditional = np.mean(
            [target(r) for r in examples],
            axis=0
        )

        conditional = {}

        for label in CLASSES:
            matching = [
                r for r in examples
                if r["label"]["outcome"] == label
            ]

            # If an outcome was never observed in training,
            # use the phase mean, not a fabricated endpoint.
            conditional[label] = (
                np.mean(
                    [target(r) for r in matching],
                    axis=0
                )
                if matching else unconditional.copy()
            )

        model[phase] = {
            "n": n,
            "counts": dict(counts),
            "probabilities": probabilities,
            "unconditional": unconditional,
            "conditional": conditional,
        }

    return model


def predict(model, row):
    phase = row["input"]["phase"]
    stats = model[phase]

    probability = stats["probabilities"]

    mixture = sum(
        probability[label] * stats["conditional"][label]
        for label in CLASSES
    )

    # Diagnostic: true outcome is known only after execution.
    actual_outcome = row["label"]["outcome"]

    oracle = stats["conditional"][actual_outcome]

    return {
        "probabilities": probability,
        "phase_mean": stats["unconditional"],
        "mixture": mixture,
        "oracle_conditional": oracle,
    }


def main():
    dev, test = load()
    model = fit(dev)

    print("========== DEVELOPMENT OUTCOME PRIORS ==========")

    for phase in PHASES:
        stats = model[phase]
        print(
            phase,
            "n=", stats["n"],
            "counts=", stats["counts"],
            "probabilities=", {
                k: round(v, 3)
                for k, v in stats["probabilities"].items()
            },
        )

    print("\n========== CONFIRMATION ==========")

    rows = []

    for record in test:
        predicted = predict(model, record)
        truth = target(record)

        outcome = record["label"]["outcome"]

        one_hot = np.asarray([
            float(outcome == label)
            for label in CLASSES
        ])

        probs = np.asarray([
            predicted["probabilities"][label]
            for label in CLASSES
        ])

        # Multiclass Brier: lower is better.
        brier = float(
            np.sum((probs - one_hot) ** 2)
        )

        errors = {}

        for name in (
            "phase_mean",
            "mixture",
            "oracle_conditional",
        ):
            estimate = predicted[name]

            errors[name] = {
                "displacement_error_cm": float(
                    100 * np.linalg.norm(
                        estimate[:3] - truth[:3]
                    )
                ),
                "duration_error_steps": float(
                    abs(estimate[3] - truth[3])
                ),
            }

        rows.append({
            "scene": record["scene"],
            "phase": record["input"]["phase"],
            "outcome": outcome,
            "source": record["source"],
            "brier": brier,
            "predicted_probabilities": (
                predicted["probabilities"]
            ),
            "errors": errors,
        })

    scenes = sorted({r["scene"] for r in rows})

    for name in (
        "phase_mean",
        "mixture",
        "oracle_conditional",
    ):
        scene_disp = []
        scene_time = []

        for scene in scenes:
            subset = [
                r for r in rows
                if r["scene"] == scene
            ]

            scene_disp.append(np.mean([
                r["errors"][name]["displacement_error_cm"]
                for r in subset
            ]))

            scene_time.append(np.mean([
                r["errors"][name]["duration_error_steps"]
                for r in subset
            ]))

        print(
            f"{name:>20}: "
            f"displacement={np.mean(scene_disp):.2f}cm "
            f"duration={np.mean(scene_time):.1f}steps"
        )

    print("\n========== OUTCOME CALIBRATION ==========")

    print(
        "Mean multiclass Brier:",
        round(float(np.mean([
            r["brier"] for r in rows
        ])), 4)
    )

    for phase in PHASES:
        subset = [
            r for r in rows
            if r["phase"] == phase
        ]

        print(
            phase,
            "n=", len(subset),
            "actual=", dict(Counter(
                r["outcome"] for r in subset
            )),
            "brier=", round(
                float(np.mean([
                    r["brier"] for r in subset
                ])), 4
            ) if subset else None,
        )

    print("\n========== FAILURE TRANSITIONS ==========")

    for row in rows:
        if row["outcome"] == "completed":
            continue

        print(
            row["scene"],
            row["phase"],
            row["outcome"],
            "phase_mean_cm=",
            round(
                row["errors"]["phase_mean"][
                    "displacement_error_cm"
                ], 2
            ),
            "mixture_cm=",
            round(
                row["errors"]["mixture"][
                    "displacement_error_cm"
                ], 2
            ),
            "oracle_cm=",
            round(
                row["errors"]["oracle_conditional"][
                    "displacement_error_cm"
                ], 2
            ),
        )

    output = ROOT / "outcome_baseline_results.json"

    output.write_text(json.dumps({
        "model": "phase_conditioned_outcome_mixture",
        "train_scenes": sorted({
            r["scene"] for r in dev
        }),
        "confirmation_scenes": scenes,
        "probability_smoothing": "Laplace alpha=1",
        "oracle_is_non_deployable": True,
        "model_parameters": {
            phase: {
                "counts": stats["counts"],
                "probabilities": stats["probabilities"],
                "unconditional":
                    stats["unconditional"].tolist(),
                "conditional": {
                    k: v.tolist()
                    for k, v in stats["conditional"].items()
                },
            }
            for phase, stats in model.items()
        },
        "predictions": rows,
    }, indent=2))

    print("\n[SAVED]", output)


if __name__ == "__main__":
    main()
