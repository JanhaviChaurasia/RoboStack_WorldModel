import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Critic(nn.Module):
    def __init__(self, kind):
        super().__init__()

        if kind == "linear":
            self.net = nn.Linear(192, 6)
        elif kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(192, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 6),
            )
        else:
            raise ValueError(kind)

    def forward(self, x):
        result = self.net(x)
        count_logits = result[:, :5]
        normalized_height = result[:, 5]
        return count_logits, normalized_height


def macro_f1(y, pred):
    result = []
    for cls in range(5):
        tp = np.sum((y == cls) & (pred == cls))
        fp = np.sum((y != cls) & (pred == cls))
        fn = np.sum((y == cls) & (pred != cls))
        denom = 2 * tp + fp + fn
        result.append(
            2 * tp / denom if denom else 0.0
        )
    return float(np.mean(result))


def metrics(model, x, y, h, device):
    model.eval()

    with torch.no_grad():
        logits, height = model(
            torch.as_tensor(
                x, dtype=torch.float32, device=device
            )
        )

        predicted_count = (
            logits.argmax(dim=-1).cpu().numpy()
        )
        predicted_height = (
            height.cpu().numpy() * 0.28
        )

    return {
        "accuracy": float(
            np.mean(predicted_count == y)
        ),
        "macro_f1": macro_f1(y, predicted_count),
        "height_mae_m": float(
            np.mean(np.abs(predicted_height - h))
        ),
        "confusion": [
            [
                int(np.sum(
                    (y == i) & (predicted_count == j)
                ))
                for j in range(5)
            ]
            for i in range(5)
        ],
    }


def train(kind, x, labels, heights, splits, device, output):
    train_mask = splits == "train"
    val_mask = splits == "val"

    x_train = torch.as_tensor(
        x[train_mask], dtype=torch.float32,
        device=device,
    )
    y_train = torch.as_tensor(
        labels[train_mask], dtype=torch.long,
        device=device,
    )
    h_train = torch.as_tensor(
        heights[train_mask] / 0.28,
        dtype=torch.float32, device=device,
    )

    x_val = torch.as_tensor(
        x[val_mask], dtype=torch.float32,
        device=device,
    )
    y_val = torch.as_tensor(
        labels[val_mask], dtype=torch.long,
        device=device,
    )
    h_val = torch.as_tensor(
        heights[val_mask] / 0.28,
        dtype=torch.float32, device=device,
    )

    counts = torch.bincount(y_train, minlength=5)
    weights = (
        counts.float().clamp_min(1).rsqrt()
    )
    weights = weights / weights.mean()

    model = Critic(kind).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001 if kind == "mlp" else 0.003,
        weight_decay=1e-3,
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience = 0

    for epoch in range(1, 101):
        model.train()
        order = torch.randperm(
            len(x_train), device=device
        )

        for indices in order.split(256):
            logits, predicted_h = model(
                x_train[indices]
            )

            loss_count = F.cross_entropy(
                logits, y_train[indices],
                weight=weights,
            )
            loss_height = F.smooth_l1_loss(
                predicted_h,
                h_train[indices],
            )

            loss = loss_count + 0.5 * loss_height

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits, predicted_h = model(x_val)
            val_loss = (
                F.cross_entropy(
                    logits, y_val, weight=weights
                )
                + 0.5 * F.smooth_l1_loss(
                    predicted_h, h_val
                )
            ).item()

        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(
                model.state_dict()
            )
            patience = 0
        else:
            patience += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"{kind} epoch={epoch:3d} "
                f"val_loss={val_loss:.4f} "
                f"best={best_loss:.4f}",
                flush=True,
            )

        if patience >= 15:
            break

    assert best_state is not None
    model.load_state_dict(best_state)

    print(
        f"{kind}: best epoch {best_epoch}, "
        f"validation loss {best_loss:.4f}",
        flush=True,
    )

    return model, best_epoch, best_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features", type=Path,
        default=Path(
            "experiments/visual_critic/features.npz"
        ),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path(
            "experiments/visual_critic/probes"
        ),
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(6280)
    np.random.seed(6280)
    torch.set_num_threads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with np.load(args.features) as data:
        z = data["z"].astype(np.float32)
        labels = data["count"].astype(np.int64)
        heights = data["height"].astype(np.float32)
        splits = data["split"]
        conditions = data["condition"]
        scenes = data["scene"]

    train_mask = splits == "train"
    mu = z[train_mask].mean(axis=0)
    std = z[train_mask].std(axis=0).clip(min=1e-4)
    x = (z - mu) / std

    assert np.isfinite(x).all()
    assert labels.min() >= 0 and labels.max() <= 4
    assert set(np.unique(splits)) == {
        "train", "val", "test"
    }

    for name in ("train", "val", "test"):
        print(
            f"{name}: "
            f"{sum(splits == name)} samples, "
            f"{len(set(scenes[splits == name]))} scenes"
        )

    majority = int(np.bincount(
        labels[train_mask], minlength=5
    ).argmax())
    mean_height = float(heights[train_mask].mean())

    reports = {}
    models = {}

    for kind in ("linear", "mlp"):
        print(f"\n===== TRAIN {kind.upper()} =====")

        model, best_epoch, best_loss = train(
            kind, x, labels, heights,
            splits, device, args.out,
        )

        models[kind] = model
        reports[kind] = {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "validation": metrics(
                model,
                x[splits == "val"],
                labels[splits == "val"],
                heights[splits == "val"],
                device,
            ),
        }

        torch.save({
            "kind": kind,
            "model": model.state_dict(),
            "feature_mean": mu,
            "feature_std": std,
            "height_scale_m": 0.28,
            "input_dim": 192,
            "classes": 5,
        }, args.out / f"{kind}.pt")

        print(
            "Validation:",
            json.dumps(
                {
                    k: v
                    for k, v in reports[kind]["validation"].items()
                    if k != "confusion"
                },
                indent=2,
            ),
        )

    # Select the architecture using validation only.
    # Classification is the primary target.
    selected = max(
        models,
        key=lambda k: (
            reports[k]["validation"]["macro_f1"],
            -reports[k]["validation"]["height_mae_m"],
        ),
    )

    print("\nSELECTED MODEL:", selected)

    print("\n===== HELD-OUT TEST =====")
    test_mask = splits == "test"

    baseline_pred = np.full(
        int(test_mask.sum()), majority,
        dtype=np.int64,
    )

    reports["majority_baseline"] = {
        "test": {
            "accuracy": float(
                np.mean(
                    baseline_pred == labels[test_mask]
                )
            ),
            "macro_f1": macro_f1(
                labels[test_mask], baseline_pred
            ),
            "height_mae_m": float(
                np.mean(np.abs(
                    heights[test_mask] - mean_height
                ))
            ),
        }
    }

    for kind, model in models.items():
        reports[kind]["test"] = metrics(
            model,
            x[test_mask],
            labels[test_mask],
            heights[test_mask],
            device,
        )

        print(f"\n{kind.upper()}")
        for key in (
            "accuracy", "macro_f1", "height_mae_m"
        ):
            print(
                key,
                round(reports[kind]["test"][key], 4),
            )

        print("Confusion matrix:")
        for row in reports[kind]["test"]["confusion"]:
            print(row)

        # Report transfer by condition within held-out scenes.
        for condition in ("nominal", "noisy"):
            mask = test_mask & (conditions == condition)
            result = metrics(
                model, x[mask], labels[mask],
                heights[mask], device,
            )
            print(
                condition,
                "F1", round(result["macro_f1"], 3),
                "height MAE",
                round(result["height_mae_m"], 4),
            )

    print("\nMAJORITY BASELINE")
    print(json.dumps(
        reports["majority_baseline"]["test"],
        indent=2,
    ))

    (args.out / "results.json").write_text(
        json.dumps({
            "selected": selected,
            "reports": reports,
        }, indent=2)
    )

    print("\nSaved results and model checkpoints to:", args.out)


if __name__ == "__main__":
    main()
