"""Adapt scripted-trained zero-aware visual critic to MPC states.

Train on scripted train scenes + MPC train scenes.
Select checkpoint using MPC validation scenes only.
Preserve original scripted test partition for a regression check.
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.visual_critic.train_temporal import (
    StabilityCritic, evaluate, HEIGHT_SCALE,
)

ROOT = Path("experiments/visual_critic")
OUT = ROOT / "adapted"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(6280)
np.random.seed(6280)
torch.set_num_threads(1)

# Explicit, fixed scene-level validation.
# Includes failed scenes and one scene with a 3-box stack.
MPC_VAL_SCENES = {
    100098, 100152, 100175,
    100223, 100287, 100349,
}

with np.load(ROOT / "features.npz") as d:
    scripted_z = d["z"].astype(np.float32)
    scripted_y = d["count"].astype(np.int64)
    scripted_h = d["height"].astype(np.float32)
    scripted_split = d["split"].copy()

with np.load(ROOT / "onpolicy_features.npz") as d:
    mpc_z = d["z"].astype(np.float32)
    mpc_y = d["count"].astype(np.int64)
    mpc_h = d["height"].astype(np.float32)
    mpc_scene = d["scene"].astype(np.int32)

scenes = set(np.unique(mpc_scene).tolist())
assert len(scenes) == 30
assert len(scenes & MPC_VAL_SCENES) == 6

mpc_val = np.isin(mpc_scene, list(MPC_VAL_SCENES))
mpc_train = ~mpc_val

assert len(np.unique(mpc_scene[mpc_train])) == 24
assert len(np.unique(mpc_scene[mpc_val])) == 6

original = torch.load(
    ROOT / "temporal/single.pt",
    map_location="cpu",
    weights_only=True,
)

mu = original["feature_mean"].float().numpy()
std = original["feature_std"].float().numpy()

# Preserve original feature normalization.
def normalize(z):
    return ((z - mu) / std).astype(np.float32)

scripted_x = normalize(scripted_z)
mpc_x = normalize(mpc_z)

def tensor(x, dtype):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)

Xs = tensor(scripted_x[scripted_split == "train"], torch.float32)
Ys = tensor(scripted_y[scripted_split == "train"], torch.long)
Hs = tensor(scripted_h[scripted_split == "train"], torch.float32)

Xm = tensor(mpc_x[mpc_train], torch.float32)
Ym = tensor(mpc_y[mpc_train], torch.long)
Hm = tensor(mpc_h[mpc_train], torch.float32)

Xv = mpc_x[mpc_val]
Yv = mpc_y[mpc_val]
Hv = mpc_h[mpc_val]

Xsv = scripted_x[scripted_split == "val"]
Ysv = scripted_y[scripted_split == "val"]
Hsv = scripted_h[scripted_split == "val"]

model = StabilityCritic(192).to(DEVICE)
model.load_state_dict(original["state_dict"])

def objective(x, y, h):
    logits, presence, positive_h, _ = model(x)

    target_presence = (h > 1e-5).float()

    loss_count = F.cross_entropy(logits, y)
    loss_presence = F.binary_cross_entropy_with_logits(
        presence, target_presence
    )

    positive = target_presence.bool()

    if positive.any():
        loss_height = F.smooth_l1_loss(
            positive_h[positive],
            (h[positive] / HEIGHT_SCALE).clamp(0, 1),
        )
    else:
        loss_height = logits.sum() * 0

    return loss_count + loss_presence + loss_height

def report(label):
    result = {
        "mpc_val": evaluate(model, Xv, Yv, Hv),
        "scripted_val": evaluate(model, Xsv, Ysv, Hsv),
    }
    print(f"\n===== {label} =====")
    print(json.dumps(result, indent=2))
    return result

before = report("BEFORE ADAPTATION")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-3,
)

best_score = float("inf")
best_state = copy.deepcopy(model.state_dict())
best_epoch = 0
stale = 0

# Balanced source mixture:
# each batch includes equal scripted and MPC examples.
# Both sources use physical labels for supervised learning.
steps_per_epoch = max(
    int(np.ceil(len(Xs) / 128)),
    int(np.ceil(len(Xm) / 128)),
)

for epoch in range(1, 61):
    model.train()

    for _ in range(steps_per_epoch):
        si = torch.randint(len(Xs), (128,), device=DEVICE)
        mi = torch.randint(len(Xm), (128,), device=DEVICE)

        x = torch.cat([Xs[si], Xm[mi]], dim=0)
        y = torch.cat([Ys[si], Ym[mi]], dim=0)
        h = torch.cat([Hs[si], Hm[mi]], dim=0)

        loss = objective(x, y, h)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Select strictly on held-out MPC validation scenes.
    result = evaluate(model, Xv, Yv, Hv)
    score = result["height_mae_cm"]

    if score < best_score - 0.001:
        best_score = score
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        stale = 0
    else:
        stale += 1

    if epoch == 1 or epoch % 5 == 0:
        print(
            f"epoch={epoch:02d} "
            f"mpc_height_mae_cm={score:.3f} "
            f"mpc_count_f1={result['count_macro_f1']:.3f} "
            f"best={best_score:.3f}",
            flush=True,
        )

    if stale >= 12:
        break

model.load_state_dict(best_state)

after = report("AFTER ADAPTATION")

checkpoint = {
    "state_dict": best_state,
    "input_dim": 192,
    "window": 1,
    "feature_mean": original["feature_mean"],
    "feature_std": original["feature_std"],
    "height_scale": HEIGHT_SCALE,
    "mpc_val_scenes": sorted(MPC_VAL_SCENES),
}

torch.save(checkpoint, OUT / "single.pt")

(OUT / "comparison.json").write_text(
    json.dumps({
        "best_epoch": best_epoch,
        "before": before,
        "after": after,
        "mpc_validation_scenes": sorted(MPC_VAL_SCENES),
    }, indent=2)
)

print("\n===== SUMMARY =====")
print("Best epoch:", best_epoch)
print(
    "MPC validation height MAE:",
    round(before["mpc_val"]["height_mae_cm"], 3),
    "->",
    round(after["mpc_val"]["height_mae_cm"], 3),
    "cm",
)
print(
    "MPC validation count F1:",
    round(before["mpc_val"]["count_macro_f1"], 3),
    "->",
    round(after["mpc_val"]["count_macro_f1"], 3),
)
print(
    "Scripted validation height MAE:",
    round(before["scripted_val"]["height_mae_cm"], 3),
    "->",
    round(after["scripted_val"]["height_mae_cm"], 3),
    "cm",
)
print("Saved:", OUT / "single.pt")
