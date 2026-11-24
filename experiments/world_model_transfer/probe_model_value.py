"""Small-sample world-model value probe.

Five matched release states; leave-one-SCENE-out evaluation.
No simulator calls, model training, or controller modifications.

Recorded future actions are oracle candidate inputs, NOT
a deployable action-generation mechanism.

Readout: fixed ridge regularization, with no hyperparameter search.
"""
from pathlib import Path
import os
import numpy as np
import torch

from assignment.training.training.jepa import load_model

ROOT = Path("experiments/world_model_transfer")
SCENES = [100164, 100221, 100222, 100224, 100231]
H = int(os.environ.get("JEPA_PROBE_H", "8"))  # Blocks of five steps
REG = 1.0                     # Fixed, not tuned
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_num_threads(1)

model, info = load_model(
    "checkpoints/jepa/smwm-c3/model.pt",
    DEVICE
)

mean = np.tile(
    np.asarray(info["action_mean"], np.float32), 5
)
std = np.tile(
    np.asarray(info["action_std"], np.float32), 5
)

assert mean.shape == std.shape == (125,)
assert np.all(std > 0)


def tensor(x):
    return torch.from_numpy(
        np.ascontiguousarray(x)
    ).to(DEVICE)


@torch.inference_mode()
def encode(frames):
    return model.encode(tensor(frames)[None]).float()[0]


@torch.inference_mode()
def make_features(record):
    context = encode(record["context_frames"])

    future = record["future_frames"]
    actions = record["future_actions"]

    assert len(future) >= H
    assert len(actions) >= H

    raw = np.concatenate([
        record["prior_actions"],
        actions[:H],
    ]).reshape(H + 2, 125)

    normalized = (raw - mean) / std

    prediction = model.rollout(
        context[None],
        model.action_encoder(
            tensor(normalized)[None]
        ),
        H,
    )[0].float()

    actual40 = encode(future[H-1:H])[0]
    final = encode(future[-1:])[0]

    return {
        "initial": context[-1].cpu().numpy(),
        "actions": normalized[2:].reshape(-1),
        "predicted": prediction[-1].cpu().numpy(),
        "actual40": actual40.cpu().numpy(),
        "actual_final": final.cpu().numpy(),
    }


def read(path):
    with np.load(path) as f:
        return {key: f[key].copy() for key in f.files}


# Each scene is ONE paired decision, not two independent
# examples. Target = advantage of stationary over immediate.
features = {
    name: [] for name in (
        "initial",
        "actions",
        "predicted",
        "actual40",
        "actual_final",
    )
}
advantages = []
heights = []

print("========== DATASET ==========")

for seed in SCENES:
    folder = (
        ROOT if seed == 100164
        else ROOT / "scenes" / str(seed)
    )

    a = read(folder / "immediate_withdraw.npz")
    b = read(folder / "stationary_release.npz")

    assert np.array_equal(
        a["context_frames"], b["context_frames"]
    )
    assert np.array_equal(
        a["prior_actions"], b["prior_actions"]
    )

    fa = make_features(a)
    fb = make_features(b)

    hi = 100.0 * float(a["height_m"])
    hs = 100.0 * float(b["height_m"])

    heights.append((hi, hs))
    advantages.append(hs - hi)

    # The initial-state model predicts the relative benefit
    # of stationary versus immediate from the same initial
    # observation. Unlike action-based models, it receives
    # no candidate-dependent future information.
    features["initial"].append(fa["initial"])

    for name in (
        "actions",
        "predicted",
        "actual40",
        "actual_final",
    ):
        features[name].append(
            fb[name] - fa[name]
        )

    print(
        f"{seed}: immediate={hi:.3f}cm "
        f"stationary={hs:.3f}cm "
        f"advantage={hs-hi:+.3f}cm"
    )

advantages = np.asarray(advantages, np.float64)
heights = np.asarray(heights, np.float64)

for name in features:
    features[name] = np.stack(features[name]).astype(
        np.float64
    )


def ridge_prediction(x_train, y_train, x_test):
    """Fixed regularized linear kernel regression.

    Train-only feature scaling; no held-out statistics.
    """
    scale = np.sqrt(
        np.mean(np.sum(x_train * x_train, axis=1))
    )

    scale = max(float(scale), 1e-10)
    train = x_train / scale
    test = x_test / scale

    kernel = train @ train.T

    weights = np.linalg.solve(
        kernel + REG * np.eye(len(train)),
        y_train,
    )

    return float((test @ train.T) @ weights)


def evaluate(name, x):
    predictions = []

    for i in range(len(SCENES)):
        train = np.array([
            j for j in range(len(SCENES))
            if j != i
        ])

        prediction = ridge_prediction(
            x[train],
            advantages[train],
            x[i],
        )
        predictions.append(prediction)

    predictions = np.asarray(predictions)

    # Predicted positive advantage => choose stationary.
    choose_stationary = predictions >= 0
    actual_stationary = advantages > 0

    accuracy = float(np.mean(
        choose_stationary == actual_stationary
    ))

    chosen_heights = np.where(
        choose_stationary, heights[:, 1], heights[:, 0]
    )
    best_heights = heights.max(axis=1)

    regret = best_heights - chosen_heights

    print(f"\n========== {name} ==========")
    for seed, pred, actual, loss in zip(
        SCENES, predictions, advantages, regret
    ):
        selected = (
            "stationary" if pred >= 0 else "immediate"
        )
        print(
            f"{seed}: predicted_delta={pred:+.3f}cm "
            f"actual_delta={actual:+.3f}cm "
            f"choose={selected:>10} "
            f"regret={loss:.3f}cm"
        )

    print(
        f"ACCURACY={accuracy:.3f} "
        f"MEAN_REGRET_CM={regret.mean():.3f} "
        f"MEAN_HEIGHT_CM={chosen_heights.mean():.3f}"
    )


print("\n========== FIXED POLICY BASELINES ==========")
for name, index in (
    ("always_immediate", 0),
    ("always_stationary", 1),
):
    selected = heights[:, index]
    regret = heights.max(axis=1) - selected
    print(
        f"{name}: mean_height={selected.mean():.3f}cm "
        f"mean_regret={regret.mean():.3f}cm"
    )

print(
    "oracle: mean_height="
    f"{heights.max(axis=1).mean():.3f}cm"
)

print("\n========== LEAVE-ONE-SCENE-OUT ==========")
print("Regularization:", REG)
print("Number of independent paired states:", len(SCENES))
print("Prediction horizon:", H * 5, "control steps")

for name in (
    "initial",
    "actions",
    "predicted",
    "actual40",
    "actual_final",
):
    evaluate(name, features[name])

print("\n========== INTERPRETATION NOTES ==========")
print("initial: no candidate dynamics")
print("actions: recorded actions, no world model")
print("predicted: frozen JEPA + recorded candidate actions")
print("actual40: hindsight observation, not deployable")
print("actual_final: hindsight outcome image, not deployable")
print("Five independent states cannot establish generalization.")
