"""Frozen JEPA action-conditioned prediction test on paired releases."""
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.jepa import load_model

ROOT = Path("experiments/world_model_transfer")

device = "cuda" if torch.cuda.is_available() else "cpu"
model, info = load_model(
    "checkpoints/jepa/smwm-c3/model.pt", device
)

mean = np.tile(
    np.asarray(info["action_mean"], np.float32), 5
)
std = np.tile(
    np.asarray(info["action_std"], np.float32), 5
)

assert mean.shape == std.shape == (125,)
assert np.all(std > 0)


def load_branch(name):
    with np.load(ROOT / f"{name}.npz") as data:
        return {k: data[k].copy() for k in data.files}


@torch.no_grad()
def evaluate(name, data, max_steps=4):
    context = data["context_frames"]
    prior = data["prior_actions"]
    future = data["future_actions"]
    future_rgb = data["future_frames"]

    steps = min(max_steps, len(future), len(future_rgb))
    assert steps >= 1

    assert context.shape == (3, 128, 256, 3)
    assert prior.shape == (2, 5, 25)
    assert future.shape[1:] == (5, 25)

    # Two historical action blocks plus candidate future blocks.
    raw = np.concatenate(
        [prior, future[:steps]], axis=0
    ).reshape(steps + 2, 125)

    normalized = (raw - mean) / std

    frames = np.concatenate(
        [context, future_rgb[:steps]], axis=0
    )

    x = torch.from_numpy(
        np.ascontiguousarray(frames)
    ).to(device)[None]

    a = torch.from_numpy(
        np.ascontiguousarray(normalized)
    ).to(device)[None]

    with torch.no_grad():
        real = model.encode(x).float()
        pred = model.rollout(
            real[:, :3],
            model.action_encoder(a),
            steps,
        ).float()

    target = real[:, 3:3+steps]

    # Mean squared latent prediction error.
    model_error = (
        (pred - target).square().mean(dim=-1)
    )[0].cpu().numpy()

    persistence = real[:, 2:3].expand_as(target)
    persistence_error = (
        (persistence - target).square().mean(dim=-1)
    )[0].cpu().numpy()

    print(f"\n========== {name} ==========")
    print(
        "Final stable height:",
        float(data["height_m"])
    )
    print("Scored boxes:", int(data["scored_count"]))

    print(
        "Horizon | JEPA MSE | Persistence MSE | Ratio"
    )
    for i, (j, p) in enumerate(
        zip(model_error, persistence_error), start=1
    ):
        print(
            f"{i*5:>7} | {j:.6f} | {p:.6f} | "
            f"{j/max(p, 1e-12):.3f}"
        )

    return pred, target, model_error


a = load_branch("immediate_withdraw")
b = load_branch("stationary_release")

assert np.array_equal(
    a["context_frames"], b["context_frames"]
), "Branches do not share the same initial observations"

assert np.array_equal(
    a["prior_actions"], b["prior_actions"]
), "Branches do not share the same action history"

print("========== FROZEN JEPA RELEASE AUDIT ==========")
print("Device:", device)
print("JEPA method:", model.cfg.method)
print("Context:", model.cfg.context)
print("Latent dimension:", model.cfg.dim)

pa, ta, ea = evaluate("IMMEDIATE WITHDRAW", a)
pb, tb, eb = evaluate("STATIONARY RELEASE", b)

steps = min(pa.shape[1], pb.shape[1])

pred_separation = (
    (pa[:, :steps] - pb[:, :steps]).square().mean(dim=-1)
)[0].cpu().numpy()

real_separation = (
    (ta[:, :steps] - tb[:, :steps]).square().mean(dim=-1)
)[0].cpu().numpy()

print("\n========== BRANCH DISCRIMINATION ==========")
print("Horizon | Predicted separation | Real separation")

for k in range(steps):
    print(
        f"{(k+1)*5:>7} | "
        f"{pred_separation[k]:.6f} | "
        f"{real_separation[k]:.6f}"
    )

print(
    "\nThis is a prediction diagnostic, "
    "not a learned stability classifier."
)
