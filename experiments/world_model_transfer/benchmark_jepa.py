"""Frozen JEPA evaluation on matched release branches.

This is a prediction benchmark, NOT a release-selection policy.
No simulator execution, no training, no privileged inputs to JEPA.
"""
import csv
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import load_model

ROOT = Path("experiments/world_model_transfer")
SCENES = {
    100164: ROOT,
    100221: ROOT / "scenes/100221",
    100222: ROOT / "scenes/100222",
    100224: ROOT / "scenes/100224",
}
BRANCHES = ("immediate_withdraw", "stationary_release")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HORIZONS = (1, 4, 8, 16)  # Five control steps per block.

torch.set_num_threads(1)

model, info = load_model(
    "checkpoints/jepa/smwm-c3/model.pt",
    DEVICE,
)

mean = np.tile(
    np.asarray(info["action_mean"], np.float32), 5
)
std = np.tile(
    np.asarray(info["action_std"], np.float32), 5
)

assert mean.shape == std.shape == (125,)
assert np.all(std > 0)


def load_record(path):
    with np.load(path) as f:
        return {k: f[k].copy() for k in f.files}


def to_tensor(array):
    return torch.from_numpy(
        np.ascontiguousarray(array)
    ).to(DEVICE)


@torch.inference_mode()
def encode(frames):
    return model.encode(
        to_tensor(frames)[None]
    ).float()[0]


@torch.inference_mode()
def predict(context_z, history, future, horizon):
    raw = np.concatenate(
        [history, future[:horizon]],
        axis=0,
    ).reshape(horizon + 2, 125)

    normalized = (raw - mean) / std
    action_embeddings = model.action_encoder(
        to_tensor(normalized)[None]
    )

    return model.rollout(
        context_z[None],
        action_embeddings,
        horizon,
    ).float()[0]


def mse(x, y):
    return float((x - y).square().mean().item())


rows = []

print("========== FROZEN JEPA BENCHMARK ==========")
print("Device:", DEVICE)
print("Model:", model.cfg.method)
print("Scenes:", list(SCENES))

for seed, folder in SCENES.items():
    records = {
        name: load_record(folder / f"{name}.npz")
        for name in BRANCHES
    }

    immediate = records[BRANCHES[0]]
    stationary = records[BRANCHES[1]]

    assert np.array_equal(
        immediate["context_frames"],
        stationary["context_frames"],
    ), f"Scene {seed}: context mismatch"

    assert np.array_equal(
        immediate["prior_actions"],
        stationary["prior_actions"],
    ), f"Scene {seed}: action history mismatch"

    context_z = encode(immediate["context_frames"])
    history = immediate["prior_actions"]

    print(f"\n========== SCENE {seed} ==========")

    height_i = float(immediate["height_m"])
    height_s = float(stationary["height_m"])
    winner = (
        "immediate" if height_i > height_s else "stationary"
    )

    print(
        f"Heights cm: immediate={100*height_i:.3f}, "
        f"stationary={100*height_s:.3f}"
    )
    print("Observed winner:", winner)

    for horizon in HORIZONS:
        predicted = {}
        actual = {}

        for name, rec in records.items():
            assert len(rec["future_actions"]) >= horizon
            assert len(rec["future_frames"]) >= horizon

            predicted[name] = predict(
                context_z,
                history,
                rec["future_actions"],
                horizon,
            )

            actual[name] = encode(
                rec["future_frames"][:horizon]
            )

        name_i, name_s = BRANCHES

        # Prediction accuracy for each branch.
        error_i = mse(
            predicted[name_i][-1],
            actual[name_i][-1],
        )
        error_s = mse(
            predicted[name_s][-1],
            actual[name_s][-1],
        )

        # Counterfactual action substitution:
        # predict using the opposite branch's actions,
        # then compare against the current branch's truth.
        swapped_i = mse(
            predicted[name_s][-1],
            actual[name_i][-1],
        )
        swapped_s = mse(
            predicted[name_i][-1],
            actual[name_s][-1],
        )

        # Distances between the two predicted futures
        # and the two actually observed futures.
        predicted_gap = mse(
            predicted[name_i][-1],
            predicted[name_s][-1],
        )
        actual_gap = mse(
            actual[name_i][-1],
            actual[name_s][-1],
        )

        # Relative-motion agreement:
        # This tests whether the predicted difference points
        # in a similar latent direction to the true difference.
        pdiff = (
            predicted[name_i][-1] - predicted[name_s][-1]
        )
        adiff = (
            actual[name_i][-1] - actual[name_s][-1]
        )

        cosine = float(
            torch.nn.functional.cosine_similarity(
                pdiff[None], adiff[None], dim=-1
            )[0].item()
        )

        # Both predictions are evaluated at equal elapsed time.
        # No oracle outcome is used to make predictions.
        row = {
            "scene": seed,
            "steps": horizon * 5,
            "winner": winner,
            "height_immediate_m": height_i,
            "height_stationary_m": height_s,
            "mse_immediate": error_i,
            "mse_stationary": error_s,
            "swapped_mse_immediate": swapped_i,
            "swapped_mse_stationary": swapped_s,
            "correct_beats_swapped_immediate": int(
                error_i < swapped_i
            ),
            "correct_beats_swapped_stationary": int(
                error_s < swapped_s
            ),
            "predicted_branch_gap": predicted_gap,
            "actual_branch_gap": actual_gap,
            "branch_difference_cosine": cosine,
        }
        rows.append(row)

        print(
            f"steps={horizon*5:2d} "
            f"MSE=(I:{error_i:.5f}, S:{error_s:.5f}) "
            f"swapped=(I:{swapped_i:.5f}, "
            f"S:{swapped_s:.5f}) "
            f"gap=(pred:{predicted_gap:.5f}, "
            f"real:{actual_gap:.5f}) "
            f"direction_cos={cosine:.3f}"
        )

output = ROOT / "jepa_four_scene_benchmark.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== AGGREGATE ==========")

for steps in (5, 20, 40, 80):
    subset = [r for r in rows if r["steps"] == steps]

    accuracy = np.mean([
        value
        for r in subset
        for value in (
            r["correct_beats_swapped_immediate"],
            r["correct_beats_swapped_stationary"],
        )
    ])

    cosine = np.mean([
        r["branch_difference_cosine"] for r in subset
    ])

    error = np.mean([
        value
        for r in subset
        for value in (
            r["mse_immediate"],
            r["mse_stationary"],
        )
    ])

    print(
        f"steps={steps:2d} "
        f"correct_action_wins={100*accuracy:.1f}% "
        f"mean_MSE={error:.6f} "
        f"mean_direction_cos={cosine:.3f}"
    )

print("[SAVED]", output)
print("[DONE] Frozen JEPA prediction benchmark")
