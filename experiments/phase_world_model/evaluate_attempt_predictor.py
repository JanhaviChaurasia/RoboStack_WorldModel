"""Scene-held-out evaluation of an attempt-level physical world model.

Inputs: only logged pre-action observations and planner estimates.
Targets: offline hands-off physical outcomes.

No simulation, privileged inference, controller changes, or MPC changes.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection"
)

DATASET = ROOT / "physical_transitions_complete.jsonl"

CLASSES = (
    "successful_addition",
    "no_addition",
    "support_loss",
)

rows = [
    json.loads(s)
    for s in DATASET.read_text().splitlines()
    if s.strip()
]


def features(r):
    xyz = np.asarray(r["observed_xyz"], float)
    size = np.asarray(r["size_m"], float)

    return np.array([
        float(r["layer"] == 1),
        float(r["layer"]),
        xyz[0],
        xyz[1],
        size[0] * size[1],
        size[2],
        np.log1p(
            1000.0 * max(
                0.0, float(r["stereo_residual_m"])
            )
        ),
        float(r["support_height_estimate_m"]),
        float(r["remaining_steps"]) / 1800.0,
    ], dtype=float)


def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_model(train):
    x = np.stack([features(r) for r in train])
    y = np.array([
        CLASSES.index(r["outcome_class"])
        for r in train
    ])

    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-3)
    z = (x - mean) / std

    counts = np.bincount(y, minlength=3) + 1.0
    prior = counts / counts.sum()

    w = np.zeros((z.shape[1], 3))
    b = np.log(prior)

    one_hot = np.eye(3)[y]
    regularization = 1.0

    for _ in range(1500):
        p = softmax(z @ w + b)
        error = p - one_hot

        grad_w = (
            z.T @ error / len(z)
            + regularization * w
        )
        grad_b = error.mean(axis=0)

        w -= 0.05 * grad_w
        b -= 0.05 * grad_b

    return mean, std, w, b


def predict(model, row):
    mean, std, w, b = model
    z = (features(row) - mean) / std
    return softmax((z @ w + b)[None, :])[0]


def constant_prior(train):
    counts = np.ones(3)
    for row in train:
        counts[CLASSES.index(row["outcome_class"])] += 1
    return counts / counts.sum()


def layer_prior(train, row):
    prior = constant_prior(train)

    # Smooth the layer-conditioned distribution
    # toward the global training distribution.
    counts = 5.0 * prior

    for r in train:
        if (r["layer"] == 1) == (row["layer"] == 1):
            counts[CLASSES.index(r["outcome_class"])] += 1

    return counts / counts.sum()


def brier(p, y):
    target = np.eye(3)[y]
    return float(np.mean(
        np.sum((p - target) ** 2, axis=1)
    ))


def log_loss(p, y):
    p = np.clip(p, 1e-8, 1.0)
    return float(np.mean(-np.log(
        p[np.arange(len(y)), y]
    )))


def main():
    scenes = sorted({int(r["scene"]) for r in rows})

    pooled = {
        name: {"predictions": [], "labels": []}
        for name in ("constant", "layer", "learned")
    }

    print("=== DATASET ===")
    print("Transitions:", len(rows))
    print("Scenes:", scenes)
    print("Outcome counts:", dict(Counter(
        r["outcome_class"] for r in rows
    )))

    print("\n=== LEAVE-ONE-SCENE-OUT ===")

    for scene in scenes:
        train = [
            r for r in rows if int(r["scene"]) != scene
        ]
        test = [
            r for r in rows if int(r["scene"]) == scene
        ]

        model = fit_model(train)
        prior = constant_prior(train)

        predictions = {
            "constant": np.stack([
                prior for _ in test
            ]),
            "layer": np.stack([
                layer_prior(train, r) for r in test
            ]),
            "learned": np.stack([
                predict(model, r) for r in test
            ]),
        }

        labels = np.array([
            CLASSES.index(r["outcome_class"])
            for r in test
        ])

        print(f"\nHeld-out scene {scene}, n={len(test)}")

        for name, p in predictions.items():
            print(
                f"  {name:<10}"
                f"Brier={brier(p, labels):.4f} "
                f"LogLoss={log_loss(p, labels):.4f}"
            )

            pooled[name]["predictions"].extend(
                p.tolist()
            )
            pooled[name]["labels"].extend(
                labels.tolist()
            )

    print("\n=== POOLED HELD-OUT RESULTS ===")

    for name, data in pooled.items():
        p = np.asarray(data["predictions"])
        y = np.asarray(data["labels"])

        print(
            f"{name:<10}"
            f"Brier={brier(p, y):.4f} "
            f"LogLoss={log_loss(p, y):.4f}"
        )

    print("\n=== FIRST-ACTION PREDICTIONS ===")

    for scene in scenes:
        train = [
            r for r in rows if int(r["scene"]) != scene
        ]
        test = [
            r for r in rows
            if int(r["scene"]) == scene
            and r["layer"] == 1
        ]

        model = fit_model(train)

        print(f"\nScene {scene}:")

        for r in sorted(
            test,
            key=lambda r: r["attempted_object_id"]
        ):
            p = predict(model, r)

            print(
                f"  object={r['attempted_object_id']} "
                f"P(add)={p[0]:.3f} "
                f"P(no_add)={p[1]:.3f} "
                f"P(loss)={p[2]:.3f} "
                f"actual={r['outcome_class']}"
            )


if __name__ == "__main__":
    main()
