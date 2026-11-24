"""Scene-disjoint prediction of physical stacking outcomes.

Only decision-time inputs are used.
Physical support labels are targets only.
No simulation, checkpoint changes, or MPC modifications.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection/all_attempts"
)
DATASET = ROOT / "rgb_physical_transitions.jsonl"

CLASSES = (
    "successful_addition",
    "no_addition",
    "support_loss",
)

# Fixed before evaluation; no test-scene hyperparameter tuning.
L2 = 0.2
LEARNING_RATE = 0.05
ITERATIONS = 1200


def geometry_features(row):
    x = row["input"]

    xyz = np.asarray(x["observed_xyz"], dtype=float)
    size = np.asarray(x["size_m"], dtype=float)

    area = float(size[0] * size[1])

    candidates = x["candidate_observations"]
    other_areas = [
        float(c["size_m"][0] * c["size_m"][1])
        for c in candidates
    ]

    max_area = max(other_areas, default=area)

    color = str(x["candidate_color"]).lower()
    color_features = [
        float(color == c)
        for c in ("orange", "purple", "blue", "green")
    ]

    return np.array([
        *xyz,
        *size,
        area,
        area / max(max_area, 1e-8),
        np.log1p(
            1000.0 * max(
                0.0,
                float(x["stereo_residual_m"])
            )
        ),
        float(x["support_height_estimate_m"]),
        len(x["provisional_stack_ids"]),
        float(x["remaining_steps"]) / 1800.0,
        float(x["layer"]),
        *color_features,
    ], dtype=np.float64)


def rgb_features(path):
    with np.load(path, allow_pickle=False) as data:
        rgb = np.asarray(data["rgb"], dtype=np.float32)

    assert rgb.shape == (128, 256, 3)

    rgb /= 255.0

    # Two cameras, each split into four coarse spatial cells.
    # This provides a compact appearance/spatial summary.
    output = []

    for camera in (rgb[:, :128], rgb[:, 128:]):
        for ys in (slice(0, 64), slice(64, 128)):
            for xs in (slice(0, 64), slice(64, 128)):
                patch = camera[ys, xs]
                output.extend(
                    patch.mean(axis=(0, 1)).tolist()
                )

        output.extend(
            camera.std(axis=(0, 1)).tolist()
        )

    return np.asarray(output, dtype=np.float64)


def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit(X, y):
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-3)
    Z = (X - mean) / std

    counts = np.bincount(y, minlength=3) + 1.0
    prior = counts / counts.sum()

    weights = np.zeros((X.shape[1], 3))
    bias = np.log(prior)

    targets = np.eye(3)[y]

    for _ in range(ITERATIONS):
        p = softmax(Z @ weights + bias)
        error = p - targets

        grad_weights = (
            Z.T @ error / len(Z) + L2 * weights
        )
        grad_bias = error.mean(axis=0)

        weights -= LEARNING_RATE * grad_weights
        bias -= LEARNING_RATE * grad_bias

    return mean, std, weights, bias


def predict(model, X):
    mean, std, weights, bias = model
    Z = (X - mean) / std
    return softmax(Z @ weights + bias)


def metrics(probabilities, targets):
    eye = np.eye(3)[targets]
    brier = np.mean(
        np.sum((probabilities - eye) ** 2, axis=1)
    )

    selected = probabilities[np.arange(len(targets)), targets]
    logloss = -np.mean(
        np.log(np.clip(selected, 1e-10, 1))
    )

    accuracy = np.mean(
        probabilities.argmax(axis=1) == targets
    )

    return brier, logloss, accuracy


def main():
    rows = [
        json.loads(line)
        for line in DATASET.read_text().splitlines()
        if line.strip()
    ]

    scenes = np.asarray([r["scene"] for r in rows])
    y = np.asarray([
        CLASSES.index(r["target"]["outcome_class"])
        for r in rows
    ])

    geometry = np.stack([
        geometry_features(r) for r in rows
    ])

    visual = np.stack([
        rgb_features(r["input"]["rgb_path"])
        for r in rows
    ])

    assert len(rows) == 73
    assert len(set(scenes.tolist())) == 10

    features = {
        "geometry": geometry,
        "geometry_rgb": np.concatenate(
            [geometry, visual], axis=1
        ),
    }

    predictions = {
        name: np.zeros((len(rows), 3))
        for name in ("constant", *features)
    }

    print("========== DATA ==========")
    print("Scenes:", sorted(set(scenes.tolist())))
    print("Samples:", len(rows))
    print("Geometry features:", geometry.shape[1])
    print("Visual features:", visual.shape[1])
    print("Outcome counts:", dict(Counter(
        r["target"]["outcome_class"] for r in rows
    )))

    for heldout in sorted(set(scenes.tolist())):
        train = scenes != heldout
        test = scenes == heldout

        assert not np.any(train & test)

        counts = np.bincount(
            y[train], minlength=3
        ) + 1.0
        prior = counts / counts.sum()

        predictions["constant"][test] = prior

        for name, X in features.items():
            model = fit(X[train], y[train])
            predictions[name][test] = predict(
                model, X[test]
            )

    print("\n========== POOLED SCENE-HELD-OUT ==========")
    print("Model                  Brier     LogLoss   Accuracy")

    for name, p in predictions.items():
        brier, logloss, accuracy = metrics(p, y)
        print(
            f"{name:<22} "
            f"{brier:8.4f} "
            f"{logloss:9.4f} "
            f"{accuracy:9.3f}"
        )

    print("\n========== PER-SCENE BRIER ==========")

    for scene in sorted(set(scenes.tolist())):
        test = scenes == scene
        values = {
            name: round(
                metrics(p[test], y[test])[0], 4
            )
            for name, p in predictions.items()
        }
        print(f"scene={scene} n={test.sum()} {values}")

    print("\n========== FIRST-ATTEMPT PREDICTIONS ==========")
    print("P(add) from geometry versus geometry+RGB")

    for scene in sorted(set(scenes.tolist())):
        indices = [
            i for i, r in enumerate(rows)
            if r["scene"] == scene and r["layer"] == 1
        ]

        print(f"\nScene {scene}:")

        for i in sorted(
            indices,
            key=lambda k: rows[k]["attempted_object_id"]
        ):
            r = rows[i]
            print(
                f"  object={r['attempted_object_id']} "
                f"geom={predictions['geometry'][i,0]:.3f} "
                f"rgb={predictions['geometry_rgb'][i,0]:.3f} "
                f"actual={CLASSES[y[i]]}"
            )

    print("\nNo model has been deployed or saved.")


if __name__ == "__main__":
    main()
