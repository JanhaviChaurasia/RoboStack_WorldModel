"""Scene-disjoint phase outcome and duration prediction.

Development scenes: fit models and select regularization.
Confirmation scenes: one held-out evaluation.

Permitted inputs: phase, remaining budget, initial RGB.
Forbidden inputs: physical poses, object IDs, label fields,
future observations, post-phase outcomes.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("experiments/phase_world_model")
SOURCE = ROOT / "learning_data/outcome_model/transitions.jsonl"
OUTPUT = ROOT / "learning_data/outcome_model/phase_model_evaluation.json"

PHASES = ("pickup", "transport", "release")
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def rgb_features(path):
    with np.load(path, allow_pickle=False) as f:
        if "rgb_before" not in f:
            raise ValueError(
                f"{path}: missing rgb_before; keys={list(f.files)}"
            )
        rgb = np.asarray(f["rgb_before"])

    if rgb.ndim == 4 and rgb.shape[0] == 2:
        panels = [rgb[0], rgb[1]]
    elif rgb.ndim == 3 and rgb.shape[-1] == 3:
        midpoint = rgb.shape[1] // 2
        panels = [
            rgb[:, :midpoint],
            rgb[:, midpoint:],
        ]
    else:
        raise ValueError(
            f"Unexpected initial RGB shape: {path} {rgb.shape}"
        )

    features = []

    for panel in panels:
        img = panel.astype(np.float64)

        if img.max() > 1.5:
            img /= 255.0

        pixels = img.reshape(-1, 3)

        # Coarse, deliberately low-dimensional visual state.
        features.extend(pixels.mean(axis=0).tolist())
        features.extend(pixels.std(axis=0).tolist())

        chroma = (
            pixels.max(axis=1) - pixels.min(axis=1)
        )
        brightness = pixels.max(axis=1)

        features.append(float(np.mean(chroma > 0.20)))
        features.append(float(np.mean(brightness > 0.60)))

    return features


def load_data():
    rows = [
        json.loads(line)
        for line in SOURCE.read_text().splitlines()
        if line.strip()
    ]

    assert len(rows) == 38

    development = {
        r["scene"] for r in rows
        if r["split"] == "development"
    }
    confirmation = {
        r["scene"] for r in rows
        if r["split"] == "confirmation"
    }

    assert development.isdisjoint(confirmation)
    assert len(development) == len(confirmation) == 5

    X, duration, failure = [], [], []

    for row in rows:
        inp = row["input"]
        lab = row["label"]

        phase = inp["phase"]
        assert phase in PHASES

        image_path = Path(row["source"])
        if not image_path.exists():
            image_path = ROOT.parent.parent / image_path

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        phase_onehot = [
            float(phase == p) for p in PHASES
        ]

        # Normalized budget, not actual action duration.
        budget = float(inp["remaining_steps"]) / 1800.0

        visual = rgb_features(image_path)

        X.append(phase_onehot + [budget] + visual)

        duration.append(float(lab["duration_steps"]))
        failure.append(float(lab["outcome"] != "completed"))

    return (
        rows,
        np.asarray(X, dtype=np.float64),
        np.asarray(duration, dtype=np.float64),
        np.asarray(failure, dtype=np.float64),
    )


class Ridge:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0

        Z = (X - self.mean) / self.std
        Z = np.column_stack([np.ones(len(Z)), Z])

        penalty = np.eye(Z.shape[1])
        penalty[0, 0] = 0.0

        self.weights = np.linalg.solve(
            Z.T @ Z + self.alpha * penalty,
            Z.T @ y,
        )

        return self

    def predict(self, X):
        Z = (X - self.mean) / self.std
        Z = np.column_stack([np.ones(len(Z)), Z])
        return Z @ self.weights


def phase_baseline(rows, train_idx, test_idx, labels, failure=False):
    global_prior = float(labels[train_idx].mean())

    predictions = []

    for i in test_idx:
        phase = rows[i]["input"]["phase"]

        matches = [
            j for j in train_idx
            if rows[j]["input"]["phase"] == phase
        ]

        values = labels[matches]

        if failure:
            # Laplace-smoothed Bernoulli probability.
            pred = (values.sum() + 1.0) / (len(values) + 2.0)
        else:
            pred = (
                float(values.mean())
                if len(values) else global_prior
            )

        predictions.append(pred)

    return np.asarray(predictions)


def model_predict(X, y, train_idx, test_idx, alpha, failure):
    model = Ridge(alpha).fit(
        X[train_idx], y[train_idx]
    )

    pred = model.predict(X[test_idx])

    if failure:
        # Constrained probability forecast.
        pred = np.clip(pred, 0.0, 1.0)
    else:
        pred = np.maximum(1.0, pred)

    return pred


def loss(pred, truth, failure):
    if failure:
        return float(np.mean((pred - truth) ** 2))
    return float(np.mean(np.abs(pred - truth)))


def select_alpha(rows, X, labels, development_idx, failure):
    scenes = sorted({
        rows[i]["scene"] for i in development_idx
    })

    scores = {}

    for alpha in ALPHAS:
        predictions = []
        truths = []

        for scene in scenes:
            train_idx = np.asarray([
                i for i in development_idx
                if rows[i]["scene"] != scene
            ])
            test_idx = np.asarray([
                i for i in development_idx
                if rows[i]["scene"] == scene
            ])

            pred = model_predict(
                X, labels, train_idx, test_idx,
                alpha, failure,
            )

            predictions.extend(pred.tolist())
            truths.extend(labels[test_idx].tolist())

        scores[str(alpha)] = loss(
            np.asarray(predictions),
            np.asarray(truths),
            failure,
        )

    best = min(
        ALPHAS,
        key=lambda a: (scores[str(a)], -a),
    )

    return best, scores


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Refusing to overwrite existing result: {OUTPUT}"
        )

    rows, X, duration, failure = load_data()

    dev = np.asarray([
        i for i, r in enumerate(rows)
        if r["split"] == "development"
    ])
    conf = np.asarray([
        i for i, r in enumerate(rows)
        if r["split"] == "confirmation"
    ])

    print("========== DATA ==========")
    print("Development:", len(dev))
    print("Confirmation:", len(conf))
    print("Features:", X.shape[1])
    print("Development failures:", int(failure[dev].sum()))
    print("Confirmation failures:", int(failure[conf].sum()))

    results = {}

    for name, labels, is_failure in (
        ("duration_steps", duration, False),
        ("execution_failure", failure, True),
    ):
        alpha, cv_scores = select_alpha(
            rows, X, labels, dev, is_failure
        )

        baseline_pred = phase_baseline(
            rows, dev, conf, labels, is_failure
        )
        learned_pred = model_predict(
            X, labels, dev, conf, alpha, is_failure
        )

        baseline_error = loss(
            baseline_pred, labels[conf], is_failure
        )
        learned_error = loss(
            learned_pred, labels[conf], is_failure
        )

        metric = "Brier" if is_failure else "MAE_steps"

        print(f"\n========== {name} ==========")
        print("Selected ridge alpha:", alpha)
        print("Dev LOSO errors:", cv_scores)
        print("Confirmation phase baseline:", round(baseline_error, 5))
        print("Confirmation learned model:", round(learned_error, 5))
        print("Metric:", metric)

        results[name] = {
            "metric": metric,
            "selected_alpha": alpha,
            "development_loso": cv_scores,
            "confirmation_phase_baseline": baseline_error,
            "confirmation_learned": learned_error,
            "confirmation_predictions": [
                {
                    "scene": rows[i]["scene"],
                    "phase": rows[i]["input"]["phase"],
                    "truth": float(labels[i]),
                    "baseline": float(b),
                    "learned": float(p),
                }
                for i, b, p in zip(
                    conf, baseline_pred, learned_pred
                )
            ],
        }

    OUTPUT.write_text(json.dumps({
        "dataset": str(SOURCE),
        "development_scenes": sorted({
            rows[i]["scene"] for i in dev
        }),
        "confirmation_scenes": sorted({
            rows[i]["scene"] for i in conf
        }),
        "feature_description": (
            "phase onehot + remaining budget + "
            "per-camera RGB means/std, chroma and brightness"
        ),
        "models": results,
        "limitations": [
            "Tiny dataset, only two development failures",
            "Failure probability is ridge-clipped, not calibrated",
            "No recovery-action diversity",
            "RGB features are coarse global statistics",
            "Confirmation results must not be used for tuning",
        ],
    }, indent=2))

    print("\n[SAVED]", OUTPUT)


if __name__ == "__main__":
    main()
