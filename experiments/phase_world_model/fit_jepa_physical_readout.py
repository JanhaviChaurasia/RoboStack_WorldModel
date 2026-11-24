"""Frozen-JEPA physical motion readout.

Train: scenes 100277..100283
Validation: scenes 100284, 100285

One-step (5 control steps) action-conditioned prediction.

Physical labels are used as offline current-state inputs and
future-state supervision. This is NOT an RGB-only agent.

Compare:
  static physical state
  action-only linear readout
  frozen-JEPA latent-delta linear readout

No JEPA finetuning; no validation-scene fitting.
"""

import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import load_model


ROOT = Path(
    "experiments/phase_world_model/learning_data/two_layer_mpc"
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "jepa_physical_readout"
)

TRAIN = tuple(range(100277, 100284))
VALIDATION = (100284, 100285)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 16
ALPHA = 100.0


def load_scene(scene):
    path = ROOT / f"scene_{scene}_jepa_aligned.npz"

    with np.load(path, allow_pickle=False) as data:
        frames = data["frames"].copy()
        actions = data["action_blocks"].copy()
        labels = [
            json.loads(str(v))
            for v in data["physical_labels"]
        ]

    xyz = np.asarray([
        np.asarray(label["object_pose"], dtype=np.float32)[:, :3]
        for label in labels
    ], dtype=np.float32)

    assert xyz.shape == (len(frames), 4, 3)
    assert len(frames) == len(actions) + 1

    return frames, actions, xyz


def ridge_fit(x, y, alpha=ALPHA):
    """Regularized linear regression with training-only scaling."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.maximum(scale, 1e-6)

    xn = (x - mean) / scale

    ym = y.mean(axis=0)
    yn = y - ym

    # Dual ridge is efficient when feature count is large,
    # primal ridge otherwise.
    if len(xn) < xn.shape[1]:
        kernel = xn @ xn.T
        coef_dual = np.linalg.solve(
            kernel + alpha * np.eye(len(xn)),
            yn,
        )
        weights = xn.T @ coef_dual
    else:
        weights = np.linalg.solve(
            xn.T @ xn + alpha * np.eye(xn.shape[1]),
            xn.T @ yn,
        )

    return {
        "mean": mean,
        "scale": scale,
        "target_mean": ym,
        "weights": weights,
    }


def ridge_predict(model, x):
    x = np.asarray(x, dtype=np.float64)
    xn = (x - model["mean"]) / model["scale"]

    return (
        xn @ model["weights"]
        + model["target_mean"]
    )


def to_tensor(x):
    return torch.from_numpy(
        np.ascontiguousarray(x)
    ).to(DEVICE)


@torch.inference_mode()
def extract_features(
    jepa, frames, actions, action_mean, action_std
):
    """Predict latent change from context and action history.

    For context ending at frame i:
      context RGB = frames[i-2:i+1]
      prior actions = actions[i-2:i]
      next action = actions[i]
      target physical motion = xyz[i+1] - xyz[i]
    """

    n = len(actions)
    latent_features = []
    action_features = []
    target_indices = []

    for start in range(2, n, BATCH):
        end = min(start + BATCH, n)
        indices = list(range(start, end))

        contexts = np.stack([
            frames[i-2:i+1]
            for i in indices
        ])

        raw_actions = np.stack([
            actions[i-2:i+1]
            for i in indices
        ]).reshape(-1, 3, 125)

        normalized = (
            raw_actions - action_mean[None, None, :]
        ) / action_std[None, None, :]

        context_z = jepa.encode(
            to_tensor(contexts)
        ).float()

        action_z = jepa.action_encoder(
            to_tensor(normalized.astype(np.float32))
        )

        predicted_z = jepa.rollout(
            context_z,
            action_z,
            1,
        ).float()[:, 0]

        current_z = context_z[:, -1]

        latent_delta = (
            predicted_z - current_z
        ).cpu().numpy()

        future_action = normalized[:, -1]

        latent_features.append(latent_delta)
        action_features.append(future_action)
        target_indices.extend(indices)

    return (
        np.concatenate(latent_features).astype(np.float64),
        np.concatenate(action_features).astype(np.float64),
        np.asarray(target_indices),
    )


def prepare_scene(
    scene, jepa, action_mean, action_std
):
    frames, actions, xyz = load_scene(scene)

    latent_x, action_x, indices = extract_features(
        jepa, frames, actions, action_mean, action_std
    )

    current_xyz = xyz[indices]
    future_xyz = xyz[indices + 1]

    delta = future_xyz - current_xyz

    return {
        "scene": scene,
        "jepa_features": latent_x,
        "action_features": action_x,
        "current_xyz": current_xyz,
        "future_xyz": future_xyz,
        "target_delta": delta.reshape(len(indices), 12),
        "moving": np.linalg.norm(
            delta, axis=-1
        ) > .002,
    }


def metrics(prediction, future, moving):
    error = 100 * np.linalg.norm(
        prediction - future,
        axis=-1,
    )

    result = {
        "all_mean_cm": float(error.mean()),
        "all_median_cm": float(np.median(error)),
        "moving_count": int(moving.sum()),
        "moving_mean_cm": (
            float(error[moving].mean())
            if moving.any() else None
        ),
        "stationary_mean_cm": (
            float(error[~moving].mean())
            if (~moving).any() else None
        ),
    }

    return result


def main():
    torch.set_num_threads(1)

    jepa, info = load_model(
        "checkpoints/jepa/smwm-c3/model.pt",
        DEVICE,
    )

    mean = np.tile(
        np.asarray(info["action_mean"], dtype=np.float32),
        5,
    )
    std = np.tile(
        np.asarray(info["action_std"], dtype=np.float32),
        5,
    )

    assert mean.shape == std.shape == (125,)
    assert np.all(std > 0)

    print("[JEPA]", jepa.cfg.method, DEVICE, flush=True)

    records = {}

    for scene in TRAIN + VALIDATION:
        row = prepare_scene(scene, jepa, mean, std)
        records[scene] = row

        print(
            f"[EXTRACT] scene={scene} "
            f"windows={len(row['target_delta'])} "
            f"moving={int(row['moving'].sum())}",
            flush=True,
        )

    train_jepa = np.concatenate([
        records[s]["jepa_features"] for s in TRAIN
    ])

    train_action = np.concatenate([
        records[s]["action_features"] for s in TRAIN
    ])

    train_y = np.concatenate([
        records[s]["target_delta"] for s in TRAIN
    ])

    print(
        "[TRAIN]",
        "samples=", len(train_y),
        "latent_dim=", train_jepa.shape[1],
        "action_dim=", train_action.shape[1],
        flush=True,
    )

    jepa_readout = ridge_fit(
        train_jepa, train_y
    )

    action_readout = ridge_fit(
        train_action, train_y
    )

    results = []

    for scene in VALIDATION:
        row = records[scene]

        n = len(row["target_delta"])

        jepa_delta = ridge_predict(
            jepa_readout,
            row["jepa_features"],
        ).reshape(n, 4, 3)

        action_delta = ridge_predict(
            action_readout,
            row["action_features"],
        ).reshape(n, 4, 3)

        future = row["future_xyz"]
        current = row["current_xyz"]
        moving = row["moving"]

        predictions = {
            "static": current,
            "action_only": current + action_delta,
            "jepa_readout": current + jepa_delta,
        }

        print(
            f"\n========== HELD-OUT SCENE {scene} ==========",
            flush=True,
        )

        for name, predicted in predictions.items():
            result = metrics(predicted, future, moving)

            print(
                f"[METRIC] scene={scene} "
                f"model={name} "
                f"all_cm={result['all_mean_cm']:.4f} "
                f"moving_cm={result['moving_mean_cm']} "
                f"stationary_cm="
                f"{result['stationary_mean_cm']:.4f}",
                flush=True,
            )

            results.append({
                "scene": scene,
                "model": name,
                **result,
            })

    OUT.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        OUT / "readout.npz",
        jepa_mean=jepa_readout["mean"],
        jepa_scale=jepa_readout["scale"],
        jepa_target_mean=jepa_readout["target_mean"],
        jepa_weights=jepa_readout["weights"],
        action_mean=action_readout["mean"],
        action_scale=action_readout["scale"],
        action_target_mean=action_readout["target_mean"],
        action_weights=action_readout["weights"],
        train_scenes=np.asarray(TRAIN),
        validation_scenes=np.asarray(VALIDATION),
    )

    (OUT / "evaluation.json").write_text(
        json.dumps(results, indent=2)
    )

    print(
        "\n[SAVED]",
        OUT / "readout.npz",
        flush=True,
    )
    print(
        "[SAVED]",
        OUT / "evaluation.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
