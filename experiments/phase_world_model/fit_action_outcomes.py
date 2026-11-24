"""Action-conditioned visual outcome model for first object choice.

17 development scenes (100236-100241, eligible 100250-100269).
No test scenes loaded. No privileged features.
LOSO grouped by scene, fixed alpha, no tuning.
"""

import json
from pathlib import Path
import numpy as np

from experiments.phase_world_model.fit_object_choice import (
    ROOT, features
)

ALPHA = 10.0
TIME_PENALTY = 0.003

SCENES = (
    list(range(100236, 100242))
    + list(range(100250, 100270))
)

MODEL_PATH = ROOT / "action_outcome_model.json"
REPORT_PATH = ROOT / "action_outcome_development.json"


def load_data():
    scenes = []
    X = []
    heights = []
    durations = []
    successes = []
    rgb_count = 0

    for seed in SCENES:
        folder = ROOT / str(seed)
        record_path = folder / "matched_object_choice.json"

        if not record_path.exists():
            continue

        record = json.loads(record_path.read_text())

        actions = {
            a["action"]: a
            for a in record["actions"]
        }

        assert set(actions) == {
            "ORANGE_FIRST", "PURPLE_FIRST"
        }

        with np.load(
            folder / "initial_rgb.npz",
            allow_pickle=False
        ) as f:
            visual = features(f["rgb"])

        rgb_count += 1

        # Each action gets its own conditioning vector.
        # The visual-action interaction lets appearance
        # affect orange and purple differently.
        for action_id, name in enumerate(
            ("ORANGE_FIRST", "PURPLE_FIRST")
        ):
            a = actions[name]
            color = float(action_id)

            # Shared visual features, action identity,
            # and their interaction.
            x = np.r_[
                visual,
                color,
                visual * color,
            ]

            score = a["finalized_outcome"]
            height = 100 * float(
                score["final_stable_height_m"]
            )

            supported = (
                int(score["scored_object_count"]) > 0
            )

            scenes.append(seed)
            X.append(x)
            heights.append(height)
            durations.append(float(a["additional_steps"]))
            successes.append(float(supported))

    return (
        np.asarray(scenes),
        np.asarray(X, dtype=float),
        np.asarray(heights, dtype=float),
        np.asarray(durations, dtype=float),
        np.asarray(successes, dtype=float),
        rgb_count,
    )


class Ridge:
    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-10] = 1

        Z = (X - self.mean) / self.std

        self.intercept = float(y.mean())

        self.weights = np.linalg.solve(
            Z.T @ Z + ALPHA * np.eye(Z.shape[1]),
            Z.T @ (y - self.intercept),
        )

        return self

    def predict(self, X):
        Z = (X - self.mean) / self.std
        return self.intercept + Z @ self.weights

    def serialize(self):
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "intercept": self.intercept,
        }


def fit_models(X, height, duration, success):
    return {
        "height": Ridge().fit(X, height),
        "duration": Ridge().fit(X, duration),
        "success": Ridge().fit(X, success),
    }


def predict(models, X):
    height = np.maximum(
        models["height"].predict(X), 0.0
    )
    duration = np.maximum(
        models["duration"].predict(X), 1.0
    )
    success = np.clip(
        models["success"].predict(X), 0, 1
    )

    return height, duration, success


def main():
    if MODEL_PATH.exists() or REPORT_PATH.exists():
        raise RuntimeError(
            "Refusing to overwrite model or evaluation"
        )

    scene, X, height, duration, success, n = load_data()
    unique = sorted(set(scene.tolist()))

    print("========== DATA ==========")
    print("Eligible scenes:", n)
    print("Branches:", len(X))
    print("Feature dimensions:", X.shape[1])
    print("Successful supported branches:", int(success.sum()))
    print("Scene IDs:", unique)

    assert n == 17, (
        f"Expected 17 eligible scenes, found {n}"
    )
    assert len(X) == 2 * n

    records = []

    for seed in unique:
        train = scene != seed
        test = scene == seed

        assert train.sum() == 2 * (n - 1)
        assert test.sum() == 2

        models = fit_models(
            X[train],
            height[train],
            duration[train],
            success[train],
        )

        h, t, p = predict(models, X[test])

        actual_h = height[test]
        actual_t = duration[test]
        actual_p = success[test]

        # Ordered branches: orange, purple.
        assert len(h) == 2

        model_scores = h - TIME_PENALTY * t

        # Compare against fold-specific action priors.
        train_h = height[train].reshape(-1, 2)
        train_t = duration[train].reshape(-1, 2)

        prior_scores = (
            train_h.mean(axis=0)
            - TIME_PENALTY * train_t.mean(axis=0)
        )

        model_choice = int(np.argmax(model_scores))
        prior_choice = int(np.argmax(prior_scores))

        # Report stable-height regret, without subtracting
        # opportunity cost from the physical benchmark.
        oracle_height = float(actual_h.max())

        def regret(choice):
            return oracle_height - float(actual_h[choice])

        records.append({
            "scene": seed,
            "actual_height_cm": actual_h.tolist(),
            "predicted_height_cm": h.tolist(),
            "actual_steps": actual_t.tolist(),
            "predicted_steps": t.tolist(),
            "actual_supported": actual_p.tolist(),
            "predicted_support_probability": p.tolist(),
            "model_choice": model_choice,
            "prior_choice": prior_choice,
            "model_regret_cm": regret(model_choice),
            "prior_regret_cm": regret(prior_choice),
            "orange_regret_cm": regret(0),
            "purple_regret_cm": regret(1),
            "height_absolute_error_cm":
                np.abs(h - actual_h).tolist(),
            "duration_absolute_error_steps":
                np.abs(t - actual_t).tolist(),
            "support_squared_error":
                ((p - actual_p) ** 2).tolist(),
        })

    print("\n========== SCENE-DISJOINT DEVELOPMENT ==========")

    for r in records:
        name = ("ORANGE", "PURPLE")[r["model_choice"]]
        actual = r["actual_height_cm"]
        pred = r["predicted_height_cm"]

        print(
            f"{r['scene']} "
            f"actual=({actual[0]:.2f},{actual[1]:.2f}) "
            f"predicted=({pred[0]:.2f},{pred[1]:.2f}) "
            f"chosen={name} "
            f"regret={r['model_regret_cm']:.2f}"
        )

    print("\n========== AGGREGATE METRICS ==========")

    metrics = {}

    for field in (
        "model_regret_cm",
        "prior_regret_cm",
        "orange_regret_cm",
        "purple_regret_cm",
    ):
        value = float(np.mean([r[field] for r in records]))
        metrics[field] = value
        print(field, round(value, 4))

    for name, field in (
        ("height_MAE_cm", "height_absolute_error_cm"),
        ("duration_MAE_steps", "duration_absolute_error_steps"),
        ("support_Brier", "support_squared_error"),
    ):
        value = float(np.mean([
            v for r in records for v in r[field]
        ]))
        metrics[name] = value
        print(name, round(value, 4))

    full = fit_models(X, height, duration, success)

    MODEL_PATH.write_text(json.dumps({
        "schema": "action_conditioned_outcome_ridge_v1",
        "training_scenes": unique,
        "alpha": ALPHA,
        "time_penalty_cm_per_step": TIME_PENALTY,
        "model_input": "initial RGB features and candidate color",
        "models": {
            key: model.serialize()
            for key, model in full.items()
        },
        "limitations": [
            "One-placement outcomes",
            "Oracle-assisted execution",
            "Ridge support probabilities not calibrated",
            "Action duration point predictions only",
            "No uncertainty distribution or multi-step dynamics",
        ],
    }, indent=2))

    REPORT_PATH.write_text(json.dumps({
        "protocol": "development_leave_one_scene_out",
        "metrics": metrics,
        "records": records,
    }, indent=2))

    print("\n[SAVED]", MODEL_PATH)
    print("[SAVED]", REPORT_PATH)


if __name__ == "__main__":
    main()
