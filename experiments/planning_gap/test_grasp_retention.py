"""Cross-scene JEPA grasp-retention feasibility test.

Privileged contacts/lift flags are offline labels only.
Inference inputs are frozen JEPA RGB embeddings.
"""

import numpy as np
import torch
from torch import nn
def confusion_matrix(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.array([
        [np.sum((y_true == a) & (y_pred == b)) for b in (0, 1)]
        for a in (0, 1)
    ])

def precision_score(y_true, y_pred, zero_division=0):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float(tp / (tp + fp)) if tp + fp else float(zero_division)

def recall_score(y_true, y_pred, zero_division=0):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    return float(tp / (tp + fn)) if tp + fn else float(zero_division)

def f1_score(y_true, y_pred, zero_division=0):
    p = precision_score(y_true, y_pred, zero_division)
    r = recall_score(y_true, y_pred, zero_division)
    return 2*p*r/(p+r) if p+r else float(zero_division)


from experiments.candidate_audit.two_phase import create_agent
from experiments.planning_gap.diagnose import encode

PHYS_ROOT = "experiments/planning_gap/onpolicy_physics"
RGB_ROOT = "experiments/visual_critic/onpolicy"
SCENES = [100164, 100175]


def load_scene(agent, scene):
    with np.load(f"{PHYS_ROOT}/scene{scene}.npz") as d:
        contact = d["hand_contacts"].copy()
        lifted = d["lifted"].copy()

        if "rgb" in d.files:
            rgb = d["rgb"].copy()
        else:
            with np.load(f"{RGB_ROOT}/scene{scene}.npz") as old:
                rgb = old["rgb"].copy()

    # One observation every 5 steps.
    # Physics row t-1 is the state immediately before control step t.
    block_steps = np.arange(len(rgb)) * 5
    held = np.zeros(len(rgb), dtype=np.float32)

    for k, step in enumerate(block_steps):
        if step == 0:
            continue

        row = step - 1
        held[k] = float(np.any(
            (contact[row] > 0) & (lifted[row] > 0)
        ))

    tiled = np.concatenate([rgb[:, 0], rgb[:, 1]], axis=2)

    with torch.no_grad():
        z = encode(agent, tiled).cpu().numpy()

    # Current visual state plus recent visual motion.
    previous = z[np.maximum(np.arange(len(z)) - 1, 0)]
    earlier = z[np.maximum(np.arange(len(z)) - 3, 0)]

    x = np.concatenate([
        z,
        z - previous,
        z - earlier,
    ], axis=1).astype(np.float32)

    print(
        f"[DATA] scene={scene} "
        f"blocks={len(held)} "
        f"held={int(held.sum())} "
        f"not_held={int((1-held).sum())}",
        flush=True,
    )

    return x, held


def evaluate_fold(train, test, train_scene, test_scene):
    x_train, y_train = train
    x_test, y_test = test

    mean = x_train.mean(axis=0)
    std = np.maximum(x_train.std(axis=0), 1e-3)

    x_train = torch.from_numpy((x_train - mean) / std)
    x_test = torch.from_numpy((x_test - mean) / std)
    y_train_t = torch.from_numpy(y_train)

    torch.manual_seed(2026)

    model = nn.Sequential(
        nn.Linear(x_train.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4,
        weight_decay=1e-2,
    )

    positives = max(1, int(y_train.sum()))
    negatives = max(1, len(y_train) - positives)

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negatives / positives,
            dtype=torch.float32,
        )
    )

    for _ in range(150):
        logits = model(x_train).squeeze(-1)
        loss = loss_fn(logits, y_train_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        probability = torch.sigmoid(
            model(x_test).squeeze(-1)
        ).numpy()

    prediction = (probability >= 0.5).astype(int)
    truth = y_test.astype(int)

    print(
        f"\n===== TRAIN {train_scene} → TEST {test_scene} ====="
    )
    print("Precision:", round(precision_score(
        truth, prediction, zero_division=0
    ), 3))
    print("Recall:   ", round(recall_score(
        truth, prediction, zero_division=0
    ), 3))
    print("F1:       ", round(f1_score(
        truth, prediction, zero_division=0
    ), 3))
    print("Confusion matrix:")
    print(confusion_matrix(
        truth, prediction, labels=[0, 1]
    ))

    if test_scene == 100164:
        print("\n===== FAILURE WINDOW: SCENE 100164 =====")
        for step in range(100, 181, 5):
            k = step // 5
            print(
                f"step={step:3d} "
                f"held_truth={truth[k]} "
                f"held_probability={probability[k]:.3f}"
            )


def main():
    torch.set_num_threads(1)
    agent = create_agent()
    agent.encoder.eval()

    data = {
        scene: load_scene(agent, scene)
        for scene in SCENES
    }

    evaluate_fold(
        data[100175], data[100164],
        100175, 100164,
    )

    evaluate_fold(
        data[100164], data[100175],
        100164, 100175,
    )


if __name__ == "__main__":
    main()
