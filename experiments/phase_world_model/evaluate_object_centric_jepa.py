"""Evaluate target-conditioned physical prediction.

Uses the planner's executed target IDs, NOT ground-truth
motion, to identify the manipulated object.

No retraining, no controller changes.

Validation scenes have already been examined, so this is a
diagnostic comparison, not a new blind evaluation.
"""

import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import load_model
from experiments.phase_world_model.fit_jepa_physical_readout import (
    ROOT, DEVICE, prepare_scene, ridge_predict, metrics
)

READOUT = Path(
    "experiments/phase_world_model/learning_data/"
    "jepa_physical_readout/readout.npz"
)

SCENES = (100284, 100285)


def active_targets(scene, count):
    path = ROOT / f"scene_{scene}.json"
    episode = json.loads(path.read_text())

    target_ids = np.full(count, -1, dtype=int)

    # prepare_scene() starts with transition at frame i=2.
    for j in range(count):
        current_step = (j + 2) * 5

        for layer in episode["layers"]:
            start = int(layer["start_step"])
            end = int(layer["end_step"])

            if start <= current_step < end:
                target_ids[j] = int(layer["object_id"])
                break

    return target_ids


def model_predict(data, features, prefix):
    model = {
        "mean": data[f"{prefix}_mean"],
        "scale": data[f"{prefix}_scale"],
        "target_mean": data[f"{prefix}_target_mean"],
        "weights": data[f"{prefix}_weights"],
    }
    return ridge_predict(model, features)


def main():
    torch.set_num_threads(1)

    jepa, info = load_model(
        "checkpoints/jepa/smwm-c3/model.pt",
        DEVICE,
    )

    mean = np.tile(
        np.asarray(info["action_mean"], np.float32), 5
    )
    std = np.tile(
        np.asarray(info["action_std"], np.float32), 5
    )

    with np.load(READOUT) as saved:
        readout = {k: saved[k].copy() for k in saved.files}

    pooled = {
        name: {"errors": [], "moving": []}
        for name in (
            "static",
            "action_only",
            "jepa",
            "action_target_only",
            "jepa_target_only",
        )
    }

    for scene in SCENES:
        row = prepare_scene(scene, jepa, mean, std)

        current = row["current_xyz"]
        future = row["future_xyz"]
        moving = row["moving"]

        count = len(current)
        target_ids = active_targets(scene, count)

        action_delta = model_predict(
            readout,
            row["action_features"],
            "action",
        ).reshape(count, 4, 3)

        jepa_delta = model_predict(
            readout,
            row["jepa_features"],
            "jepa",
        ).reshape(count, 4, 3)

        target_mask = (
            np.arange(4)[None, :]
            == target_ids[:, None]
        )[:, :, None]

        predictions = {
            "static": current,
            "action_only": current + action_delta,
            "jepa": current + jepa_delta,
            "action_target_only": (
                current + action_delta * target_mask
            ),
            "jepa_target_only": (
                current + jepa_delta * target_mask
            ),
        }

        print(
            f"\n========== SCENE {scene} =========="
        )
        print(
            "[TARGET COVERAGE]",
            int(np.count_nonzero(target_ids >= 0)),
            "/",
            count,
        )

        for name, predicted in predictions.items():
            result = metrics(predicted, future, moving)

            print(
                f"[RESULT] model={name:19s} "
                f"all={result['all_mean_cm']:.4f}cm "
                f"moving={result['moving_mean_cm']:.4f}cm "
                f"stationary="
                f"{result['stationary_mean_cm']:.4f}cm"
            )

            errors = 100 * np.linalg.norm(
                predicted - future, axis=-1
            )

            pooled[name]["errors"].append(errors)
            pooled[name]["moving"].append(moving)

    print("\n========== POOLED VALIDATION ==========")

    for name, parts in pooled.items():
        error = np.concatenate(parts["errors"])
        moving = np.concatenate(parts["moving"])

        print(
            f"[POOLED] {name:19s} "
            f"all={error.mean():.4f}cm "
            f"moving={error[moving].mean():.4f}cm "
            f"stationary={error[~moving].mean():.4f}cm"
        )


if __name__ == "__main__":
    main()
