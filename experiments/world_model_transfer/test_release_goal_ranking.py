"""Does frozen JEPA's native goal-distance objective rank release plans?

Offline diagnostic, not an unbiased evaluation of a trained planner.
"""
from pathlib import Path
import numpy as np
import torch

from assignment.training.training.jepa import load_model

ROOT = Path("experiments/world_model_transfer")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HORIZON = 16

model, info = load_model(
    "checkpoints/jepa/smwm-c3/model.pt", DEVICE
)

mean = np.tile(
    np.asarray(info["action_mean"], np.float32), 5
)
std = np.tile(
    np.asarray(info["action_std"], np.float32), 5
)


def read(name):
    with np.load(ROOT / f"{name}.npz") as f:
        return {k: f[k].copy() for k in f.files}


branches = {
    "immediate": read("immediate_withdraw"),
    "stationary": read("stationary_release"),
}


@torch.no_grad()
def encode(frames):
    x = torch.from_numpy(
        np.ascontiguousarray(frames)
    ).to(DEVICE)[None]
    return model.encode(x).float()[0]


@torch.no_grad()
def rollout(data):
    context = encode(data["context_frames"])[None]

    raw = np.concatenate([
        data["prior_actions"],
        data["future_actions"][:HORIZON],
    ], axis=0).reshape(HORIZON + 2, 125)

    normalized = (raw - mean) / std

    actions = torch.from_numpy(
        np.ascontiguousarray(normalized)
    ).to(DEVICE)[None]

    predicted = model.rollout(
        context,
        model.action_encoder(actions),
        HORIZON,
    ).float()[0]

    actual = encode(data["future_frames"][:HORIZON])

    return predicted, actual


def distance(z, goal):
    return float((z - goal).square().mean().item())


# Goal images are derived from the recorded final branch frames.
# Both were captured after the respective wrist withdrawals.
goals = {
    name: encode(data["future_frames"][-1:])[0]
    for name, data in branches.items()
}

trajectories = {
    name: rollout(data)
    for name, data in branches.items()
}

print("========== JEPA RELEASE GOAL RANKING ==========")
print("Goal: stable two-box final observation")
print("Horizon:", HORIZON * 5, "control steps")

stable_goal = goals["stationary"]
failed_goal = goals["immediate"]

for h in (1, 2, 4, 8, 12, 16):
    i = h - 1

    print(f"\nHORIZON {h*5} CONTROL STEPS")
    values = {}

    for name, (pred, actual) in trajectories.items():
        pred_good = distance(pred[i], stable_goal)
        pred_bad = distance(pred[i], failed_goal)

        real_good = distance(actual[i], stable_goal)
        real_bad = distance(actual[i], failed_goal)

        values[name] = pred_good

        print(
            f"{name:>10}: "
            f"pred_good={pred_good:.5f} "
            f"pred_bad={pred_bad:.5f} "
            f"real_good={real_good:.5f} "
            f"real_bad={real_bad:.5f}"
        )

    choice = min(values, key=values.get)

    print(
        "JEPA goal-distance choice:",
        choice,
        "| matches successful release:",
        choice == "stationary"
    )

print("\nNOTE:")
print("A correct choice may reflect hand position or timing.")
print("This does not yet establish contact-sensitive planning.")
