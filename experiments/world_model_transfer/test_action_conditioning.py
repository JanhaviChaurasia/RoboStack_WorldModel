"""Action-conditioning audit for the frozen JEPA.

No simulator execution.
Both branches share the same initial observation context.

Compare predictions using:
  - correct future actions
  - opposite branch's future actions
  - zero future actions

Metrics are latent prediction errors, not stability scores.
"""

from pathlib import Path
import numpy as np
import torch

from assignment.training.training.jepa import load_model

ROOT = Path("experiments/world_model_transfer")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model, info = load_model(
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


def read(name):
    with np.load(ROOT / f"{name}.npz") as f:
        return {k: f[k].copy() for k in f.files}


data = {
    "immediate": read("immediate_withdraw"),
    "stationary": read("stationary_release"),
}

assert np.array_equal(
    data["immediate"]["context_frames"],
    data["stationary"]["context_frames"]
)

assert np.array_equal(
    data["immediate"]["prior_actions"],
    data["stationary"]["prior_actions"]
)

# Limit to the diffusion policy's trained 16-block horizon.
# Both recordings contain more than 16 blocks.
H = 16

assert all(
    len(d["future_actions"]) >= H
    and len(d["future_frames"]) >= H
    for d in data.values()
)


def tensor(x):
    return torch.from_numpy(
        np.ascontiguousarray(x)
    ).to(DEVICE)


@torch.no_grad()
def predict(context_latent, history_actions, future_actions):
    raw = np.concatenate(
        [history_actions, future_actions],
        axis=0,
    ).reshape(H + 2, 125)

    normalized = (raw - mean) / std

    a = tensor(normalized)[None]

    act_emb = model.action_encoder(a)

    return model.rollout(
        context_latent,
        act_emb,
        H,
    ).float()[0]


@torch.no_grad()
def encode_frames(frames):
    return model.encode(
        tensor(frames)[None]
    ).float()[0]


context = encode_frames(
    data["immediate"]["context_frames"]
)[None]

actual = {
    key: encode_frames(d["future_frames"][:H])
    for key, d in data.items()
}

history = data["immediate"]["prior_actions"]

actions = {
    key: d["future_actions"][:H]
    for key, d in data.items()
}

# This uses zero RAW actions, then applies the same
# checkpoint normalization as every other condition.
zero_actions = np.zeros_like(actions["immediate"])

predictions = {
    "immediate": predict(
        context, history, actions["immediate"]
    ),
    "stationary": predict(
        context, history, actions["stationary"]
    ),
    "zero": predict(
        context, history, zero_actions
    ),
}


def mse(a, b):
    return (
        (a - b).square().mean(dim=-1)
    ).cpu().numpy()


print("========== ACTION-CONDITIONED JEPA AUDIT ==========")
print("Device:", DEVICE)
print("JEPA:", model.cfg.method)
print("Horizon:", H, "blocks =", 5*H, "control steps")

for branch in ("immediate", "stationary"):
    opposite = (
        "stationary"
        if branch == "immediate"
        else "immediate"
    )

    truth = actual[branch]

    correct = mse(predictions[branch], truth)
    swapped = mse(predictions[opposite], truth)
    zero = mse(predictions["zero"], truth)

    print(f"\n========== ACTUAL: {branch.upper()} ==========")
    print(
        "Steps | Correct-action MSE | "
        "Swapped-action MSE | Zero-action MSE"
    )

    for h in (1, 2, 4, 8, 12, 16):
        i = h - 1

        print(
            f"{5*h:>5} | "
            f"{correct[i]:>18.6f} | "
            f"{swapped[i]:>18.6f} | "
            f"{zero[i]:>15.6f}"
        )

    wins = int(np.sum(correct < swapped))

    print(
        "Correct actions beat swapped actions:",
        f"{wins}/{H} horizons"
    )
    print(
        "Mean correct MSE:",
        float(np.mean(correct))
    )
    print(
        "Mean swapped MSE:",
        float(np.mean(swapped))
    )
    print(
        "Mean zero MSE:",
        float(np.mean(zero))
    )

print("\n========== PAIRWISE ACTION SENSITIVITY ==========")

for h in (1, 2, 4, 8, 12, 16):
    i = h - 1

    predicted_gap = mse(
        predictions["immediate"][i:i+1],
        predictions["stationary"][i:i+1],
    )[0]

    actual_gap = mse(
        actual["immediate"][i:i+1],
        actual["stationary"][i:i+1],
    )[0]

    print(
        f"step={5*h:>2} "
        f"predicted_gap={predicted_gap:.6f} "
        f"actual_gap={actual_gap:.6f}"
    )

print("\n[COMPLETE] No simulator states were changed.")
