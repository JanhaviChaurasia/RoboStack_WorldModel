"""Scene-held-out evaluation of learned physical transitions.

No simulator execution. No privileged state used as model input.
Each held-out scene is completely excluded from training.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

DATA = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection/all_attempts/"
    "physical_transitions_all_attempts.jsonl"
)

OUT = DATA.parent / "transition_model_loso_predictions.json"

CLASSES = (
    "successful_addition",
    "no_addition",
    "support_loss",
)

MODES = ("constant", "geometry", "support_aware")

rows = [
    json.loads(line)
    for line in DATA.read_text().splitlines()
    if line.strip()
]

scenes = sorted({int(r["scene"]) for r in rows})

assert len(rows) == 35
assert len(scenes) == 3

# Fixed feature scales, selected before evaluating folds.
# These are inductive assumptions, not fitted hyperparameters.
SCALES = np.array([
    .20, .20, .06,       # Initial visual XYZ (m)
    .04, .04, .04,       # Object dimensions (m)
    .012,                # Stereo residual (m)
    .15,                 # Estimated support height (m)
    2.0,                 # Stacking layer
    900.0,               # Remaining control steps
], dtype=float)


def features(row, mode):
    x = row["input"]

    vector = np.asarray(
        list(x["observed_xyz"])
        + list(x["size_m"])
        + [
            x["stereo_residual_m"],
            x["support_height_estimate_m"],
            x["layer"],
            x["remaining_steps"],
        ],
        dtype=float,
    )

    if mode == "geometry":
        # Initial position, size and visual quality.
        return vector[:7] / SCALES[:7]

    if mode == "support_aware":
        # Geometry + support geometry, layer and budget.
        # Include the planner's provisional IDs, NOT
        # privileged physical support identities.
        provisional = {
            int(i)
            for i in x["provisional_stack_ids"]
        }

        support_bits = np.array([
            float(i in provisional)
            for i in range(4)
        ])

        return np.r_[
            vector / SCALES,
            support_bits * .8,
        ]

    raise ValueError(mode)


def execution_label(row):
    e = row["execution_target"]
    return int(
        e["placement_completed"]
        and e["withdrawal_completed"]
        and e["controller_failure"] is None
    )


def physical_label(row):
    return CLASSES.index(
        row["physical_target"]["outcome_class"]
    )


def predict(train, test, mode, label_fn, classes):
    labels = np.array([
        label_fn(row) for row in train
    ], dtype=int)

    k = len(classes)

    # Dirichlet-smoothed training-fold prior.
    counts = np.bincount(
        labels, minlength=k
    ).astype(float)

    prior = (
        counts + .5
    ) / (
        counts.sum() + .5 * k
    )

    if mode == "constant":
        return prior

    test_x = features(test, mode)

    train_x = np.stack([
        features(row, mode)
        for row in train
    ])

    distance2 = np.sum(
        (train_x - test_x) ** 2,
        axis=1,
    )

    weights = np.exp(
        -.5 * distance2
    )

    weighted_counts = np.bincount(
        labels,
        weights=weights,
        minlength=k,
    )

    # Prior shrinkage is essential with few examples.
    strength = 3.0

    probability = (
        strength * prior + weighted_counts
    ) / (
        strength + weights.sum()
    )

    assert np.all(np.isfinite(probability))
    assert abs(probability.sum() - 1) < 1e-9

    return probability


def evaluate(task, eligible, label_fn, classes):
    print(f"\n========== {task} ==========")

    predictions = []

    for held_out in scenes:
        train = [
            r for r in eligible
            if r["scene"] != held_out
        ]

        test = [
            r for r in eligible
            if r["scene"] == held_out
        ]

        print(
            f"\nHeld-out scene {held_out}: "
            f"train={len(train)}, test={len(test)}"
        )

        if not train:
            raise RuntimeError("Empty training fold")

        for row in test:
            y = label_fn(row)
            item = {
                "scene": held_out,
                "first": row["forced_first_object"],
                "layer": row["layer"],
                "action": row["attempted_object_id"],
                "actual": classes[y],
                "predictions": {},
            }

            for mode in MODES:
                probabilities = predict(
                    train, row, mode,
                    label_fn, classes
                )

                item["predictions"][mode] = {
                    cls: float(probabilities[i])
                    for i, cls in enumerate(classes)
                }

            predictions.append(item)

    print("\nOVERALL SCORES")
    print(
        f"{'Model':<18} "
        f"{'Brier':>11} "
        f"{'Log loss':>11}"
    )

    for mode in MODES:
        briers = []
        log_losses = []

        for item in predictions:
            p = np.array([
                item["predictions"][mode][c]
                for c in classes
            ])

            y = classes.index(item["actual"])
            target = np.eye(len(classes))[y]

            # Multiclass Brier: sum of squared
            # class probability errors, per sample.
            briers.append(
                float(np.sum((p - target) ** 2))
            )

            log_losses.append(
                -float(np.log(max(p[y], 1e-12)))
            )

        print(
            f"{mode:<18} "
            f"{np.mean(briers):11.5f} "
            f"{np.mean(log_losses):11.5f}"
        )

    print("\nPER-SCENE BRIER SCORES")

    for scene in scenes:
        subset = [
            item for item in predictions
            if item["scene"] == scene
        ]

        print(f"  Scene {scene}, n={len(subset)}")

        for mode in MODES:
            errors = []

            for item in subset:
                p = np.array([
                    item["predictions"][mode][c]
                    for c in classes
                ])

                y = classes.index(item["actual"])
                target = np.eye(len(classes))[y]
                errors.append(np.sum((p-target)**2))

            print(
                f"    {mode:<16} "
                f"{np.mean(errors):.5f}"
            )

    return predictions


print("=== DATASET ===")
print("Episodes:", len({
    (r["scene"], r["forced_first_object"])
    for r in rows
}))
print("Attempts:", len(rows))
print("Scenes:", scenes)

execution = evaluate(
    "EXECUTION COMPLETION",
    rows,
    execution_label,
    ("failed", "completed"),
)

physical_rows = [
    r for r in rows
    if r["physical_target"]["valid"]
]

print("\nPhysical target distribution:")
print(dict(Counter(
    r["physical_target"]["outcome_class"]
    for r in physical_rows
)))

physical = evaluate(
    "PHYSICAL STACK TRANSITION",
    physical_rows,
    physical_label,
    CLASSES,
)

OUT.write_text(json.dumps({
    "evaluation": "leave_one_scene_out",
    "execution": execution,
    "physical": physical,
}, indent=2))

print("\n[SAVED]", OUT)

print("\n=== PHYSICAL MODEL DISAGREEMENTS ===")

for item in physical:
    a = item["predictions"]["geometry"]
    b = item["predictions"]["support_aware"]

    a_class = max(a, key=a.get)
    b_class = max(b, key=b.get)

    if a_class != b_class:
        print(
            f"scene={item['scene']} "
            f"first={item['first']} "
            f"layer={item['layer']} "
            f"object={item['action']} "
            f"actual={item['actual']} "
            f"geometry={a_class} "
            f"support_aware={b_class}"
        )
