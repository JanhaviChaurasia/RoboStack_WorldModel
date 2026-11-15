"""Compare constrained single-frame and temporal JEPA visual critics."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path("experiments/visual_critic")
torch.manual_seed(6280)
np.random.seed(6280)
torch.set_num_threads(1)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW = 7
HEIGHT_SCALE = 0.35


class StabilityCritic(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 7),
        )

    def forward(self, x):
        output = self.net(x)
        count_logits = output[:, :5]
        presence_logit = output[:, 5]
        positive_height = torch.sigmoid(output[:, 6])
        probability = torch.sigmoid(presence_logit)
        height = probability * positive_height * HEIGHT_SCALE
        return count_logits, presence_logit, positive_height, height


def construct_history(z, scenes, conditions, window):
    result = np.empty(
        (len(z), window, z.shape[1]), dtype=np.float32
    )

    # Files were concatenated in episode order.
    # Each (scene, condition) pair is a separate episode.
    start = 0

    while start < len(z):
        end = start + 1
        while (
            end < len(z)
            and scenes[end] == scenes[start]
            and conditions[end] == conditions[start]
        ):
            end += 1

        segment = z[start:end]
        padded = np.concatenate(
            [np.repeat(segment[:1], window - 1, axis=0), segment],
            axis=0,
        )

        for j in range(len(segment)):
            result[start + j] = padded[j:j + window]

        start = end

    return result.reshape(len(z), -1)


def macro_f1(y, pred):
    scores = []
    for cls in range(5):
        tp = np.sum((y == cls) & (pred == cls))
        fp = np.sum((y != cls) & (pred == cls))
        fn = np.sum((y == cls) & (pred != cls))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.)
    return float(np.mean(scores))


@torch.no_grad()
def evaluate(model, x, y, h):
    model.eval()

    logits, presence_logit, _, height = model(
        torch.as_tensor(x, device=DEVICE, dtype=torch.float32)
    )

    pred_count = logits.argmax(-1).cpu().numpy()
    pred_height = height.cpu().numpy()
    pred_present = (
        torch.sigmoid(presence_logit).cpu().numpy() >= .5
    )

    zero = h <= 1e-5
    positive = ~zero

    return {
        "count_accuracy": float(np.mean(pred_count == y)),
        "count_macro_f1": macro_f1(y, pred_count),
        "presence_accuracy": float(
            np.mean(pred_present == positive)
        ),
        "height_mae_cm": float(
            100 * np.abs(pred_height - h).mean()
        ),
        "zero_height_mae_cm": float(
            100 * np.abs(pred_height[zero] - h[zero]).mean()
        ) if zero.any() else None,
        "positive_height_mae_cm": float(
            100 * np.abs(
                pred_height[positive] - h[positive]
            ).mean()
        ) if positive.any() else None,
    }


def train(name, x, y, h, split, out):
    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    mean = x[train_mask].mean(axis=0)
    std = np.maximum(x[train_mask].std(axis=0), 1e-4)
    normalized = (x - mean) / std

    xt = torch.tensor(
        normalized[train_mask], dtype=torch.float32,
        device=DEVICE,
    )
    yt = torch.tensor(
        y[train_mask], dtype=torch.long, device=DEVICE,
    )
    ht = torch.tensor(
        h[train_mask], dtype=torch.float32, device=DEVICE,
    )

    xv = torch.tensor(
        normalized[val_mask], dtype=torch.float32,
        device=DEVICE,
    )
    yv = torch.tensor(
        y[val_mask], dtype=torch.long, device=DEVICE,
    )
    hv = torch.tensor(
        h[val_mask], dtype=torch.float32, device=DEVICE,
    )

    def loss_fn(model, xb, yb, hb):
        logits, presence, positive_height, _ = model(xb)

        has_height = (hb > 1e-5).float()
        count_loss = F.cross_entropy(logits, yb)
        binary_loss = F.binary_cross_entropy_with_logits(
            presence, has_height
        )

        if has_height.sum() > 0:
            positive_loss = F.smooth_l1_loss(
                positive_height[has_height.bool()],
                (hb[has_height.bool()] / HEIGHT_SCALE).clamp(0, 1),
            )
        else:
            positive_loss = logits.sum() * 0

        return count_loss + binary_loss + positive_loss

    model = StabilityCritic(x.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-3
    )

    best = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, 101):
        model.train()
        order = torch.randperm(len(xt), device=DEVICE)

        for indices in order.split(256):
            loss = loss_fn(
                model, xt[indices], yt[indices], ht[indices]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model, xv, yv, hv))

        if val_loss < best - 1e-5:
            best = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if stale >= 15:
            break

    model.load_state_dict(best_state)

    result = {
        "best_epoch": best_epoch,
        "validation": evaluate(
            model, normalized[val_mask],
            y[val_mask], h[val_mask],
        ),
        "test": evaluate(
            model, normalized[test_mask],
            y[test_mask], h[test_mask],
        ),
    }

    torch.save({
        "state_dict": best_state,
        "input_dim": x.shape[1],
        "window": 1 if name == "single" else WINDOW,
        "feature_mean": torch.from_numpy(mean),
        "feature_std": torch.from_numpy(std),
        "height_scale": HEIGHT_SCALE,
    }, out / f"{name}.pt")

    print(f"\n{name.upper()} (best epoch {best_epoch})")
    print(json.dumps(result, indent=2))
    return result


def main():
    with np.load(ROOT / "features.npz") as data:
        z = data["z"].astype(np.float32)
        y = data["count"].astype(np.int64)
        h = data["height"].astype(np.float32)
        split = data["split"].copy()
        scenes = data["scene"].copy()
        conditions = data["condition"].copy()

    out = ROOT / "temporal"
    out.mkdir(exist_ok=True)

    # Verify scenes cannot leak across partitions.
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a != b:
                assert not (
                    set(scenes[split == a]) &
                    set(scenes[split == b])
                )

    history = construct_history(
        z, scenes, conditions, WINDOW
    )

    results = {}
    results["single"] = train(
        "single", z, y, h, split, out
    )
    results["temporal"] = train(
        "temporal", history, y, h, split, out
    )

    (out / "results.json").write_text(
        json.dumps(results, indent=2)
    )

    print("\n===== HELD-OUT COMPARISON =====")
    for metric in (
        "count_macro_f1",
        "presence_accuracy",
        "height_mae_cm",
        "zero_height_mae_cm",
        "positive_height_mae_cm",
    ):
        print(
            metric,
            "single:", round(results["single"]["test"][metric], 4),
            "temporal:", round(results["temporal"]["test"][metric], 4),
        )


if __name__ == "__main__":
    main()
