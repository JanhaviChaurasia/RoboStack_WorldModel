"""RGB-only paired object-choice regression baseline.

Fixed ridge alpha, no hyperparameter search.
Train: scenes 100236-100241.
Held-out scenes are never loaded during development fitting.

This predicts a one-placement height difference, not a
four-object return or a complete dynamics world model.
"""

import json
from pathlib import Path
import numpy as np

ROOT = Path(
    "experiments/phase_world_model/learning_data/object_choice"
)
DEV = tuple(range(100236, 100242))
ALPHA = 10.0
MODEL = ROOT / "object_choice_rgb_model.json"
REPORT = ROOT / "object_choice_development_evaluation.json"


def features(rgb):
    rgb = np.asarray(rgb)
    if rgb.ndim == 4 and rgb.shape[0] == 2:
        panels = [rgb[0], rgb[1]]
    elif rgb.ndim == 3 and rgb.shape[-1] == 3:
        mid = rgb.shape[1] // 2
        panels = [rgb[:, :mid], rgb[:, mid:]]
    else:
        raise ValueError(f"Unexpected RGB shape: {rgb.shape}")

    result = []

    for panel in panels:
        a = panel.astype(float) / 255.0
        r, g, b = a[..., 0], a[..., 1], a[..., 2]

        mx = a.max(axis=2)
        mn = a.min(axis=2)
        diff = mx - mn

        saturation = diff / np.maximum(mx, 1e-8)

        hue = np.zeros_like(mx)
        valid = diff > 1e-8

        rm = valid & (mx == r)
        gm = valid & (mx == g) & ~rm
        bm = valid & ~(rm | gm)

        hue[rm] = ((g[rm] - b[rm]) / diff[rm]) % 6
        hue[gm] = (b[gm] - r[gm]) / diff[gm] + 2
        hue[bm] = (r[bm] - g[bm]) / diff[bm] + 4
        hue /= 6.0

        visible = (saturation > .28) & (mx > .15)

        yy, xx = np.indices(mx.shape)
        xx = xx / max(1, mx.shape[1] - 1)
        yy = yy / max(1, mx.shape[0] - 1)

        for color in ("orange", "purple"):
            if color == "orange":
                mask = visible & (hue >= .025) & (hue <= .16)
            else:
                mask = visible & (hue >= .68) & (hue <= .90)

            area = float(mask.mean())

            if mask.any():
                cx = float(xx[mask].mean())
                cy = float(yy[mask].mean())
                spread = float(
                    np.sqrt(
                        xx[mask].var() + yy[mask].var()
                    )
                )
            else:
                cx = cy = spread = 0.0

            result.extend([area, cx, cy, spread])

    return np.asarray(result, dtype=float)


def load_scene(scene):
    path = ROOT / str(scene) / "matched_object_choice.json"
    data = json.loads(path.read_text())

    actions = {a["action"]: a for a in data["actions"]}
    assert set(actions) == {"ORANGE_FIRST", "PURPLE_FIRST"}

    heights = {
        name: 100.0 * float(
            row["finalized_outcome"]["final_stable_height_m"]
        )
        for name, row in actions.items()
    }

    with np.load(
        ROOT / str(scene) / "initial_rgb.npz",
        allow_pickle=False,
    ) as f:
        rgb = f["rgb"]

    return (
        features(rgb),
        heights["PURPLE_FIRST"] - heights["ORANGE_FIRST"],
        heights,
    )


def fit(X, y):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale < 1e-8] = 1.0

    Z = (X - mean) / scale

    intercept = float(y.mean())
    centered_y = y - intercept

    weights = np.linalg.solve(
        Z.T @ Z + ALPHA * np.eye(Z.shape[1]),
        Z.T @ centered_y,
    )

    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "intercept": intercept,
    }


def predict(model, X):
    return (
        model["intercept"]
        + (
            (X - np.asarray(model["mean"]))
            / np.asarray(model["scale"])
        ) @ np.asarray(model["weights"])
    )


def evaluate(dev_scenes):
    data = [load_scene(s) for s in dev_scenes]
    X = np.stack([x[0] for x in data])
    y = np.asarray([x[1] for x in data])

    results = []

    for i, scene in enumerate(dev_scenes):
        train = np.arange(len(y)) != i

        model = fit(X[train], y[train])

        predicted = float(predict(model, X[i]))

        # Mean-difference baseline uses only training scenes.
        prior = float(y[train].mean())

        actual_orange = data[i][2]["ORANGE_FIRST"]
        actual_purple = data[i][2]["PURPLE_FIRST"]
        oracle = max(actual_orange, actual_purple)

        def score(choice):
            return (
                actual_purple if choice == "PURPLE"
                else actual_orange
            )

        model_choice = (
            "PURPLE" if predicted > 0 else "ORANGE"
        )
        prior_choice = (
            "PURPLE" if prior > 0 else "ORANGE"
        )

        results.append({
            "scene": scene,
            "actual_delta_cm": float(y[i]),
            "predicted_delta_cm": predicted,
            "training_prior_delta_cm": prior,
            "model_choice": model_choice,
            "prior_choice": prior_choice,
            "model_regret_cm": oracle - score(model_choice),
            "prior_regret_cm": oracle - score(prior_choice),
            "orange_regret_cm": oracle - actual_orange,
            "purple_regret_cm": oracle - actual_purple,
        })

    return results, fit(X, y)


def main():
    if MODEL.exists() or REPORT.exists():
        raise RuntimeError(
            "Model/report already exists; refusing to overwrite."
        )

    rows, final_model = evaluate(DEV)

    print("========== LEAVE-ONE-SCENE-OUT ==========")

    for row in rows:
        print(
            f"scene={row['scene']} "
            f"actual_delta={row['actual_delta_cm']:+.3f}cm "
            f"predicted={row['predicted_delta_cm']:+.3f}cm "
            f"choice={row['model_choice']} "
            f"regret={row['model_regret_cm']:.3f}cm"
        )

    print("\n========== MEAN REGRET (CM) ==========")

    for key in (
        "model_regret_cm",
        "prior_regret_cm",
        "orange_regret_cm",
        "purple_regret_cm",
    ):
        print(key, round(np.mean([
            r[key] for r in rows
        ]), 4))

    final_model.update({
        "schema": "rgb_object_choice_ridge_v1",
        "training_scenes": list(DEV),
        "alpha": ALPHA,
        "feature_count": len(final_model["weights"]),
        "prediction_target": "purple_minus_orange_height_cm",
        "model_status": "development_baseline",
    })

    MODEL.write_text(json.dumps(final_model, indent=2))
    REPORT.write_text(json.dumps({
        "evaluation": "development_leave_one_scene_out",
        "results": rows,
    }, indent=2))

    print("\n[SAVED]", MODEL)
    print("[SAVED]", REPORT)


if __name__ == "__main__":
    main()
