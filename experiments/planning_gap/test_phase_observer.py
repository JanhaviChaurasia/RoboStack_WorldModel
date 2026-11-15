"""Scene-held-out visual manipulation-phase feasibility test.

Input: frozen JEPA RGB embeddings and temporal differences.
Labels: successful scripted-controller phases, used for training only.
"""

from collections import Counter
import numpy as np
import torch
from torch import nn

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.scripted import ScriptedStackPolicy
from experiments.candidate_audit.two_phase import create_agent
from experiments.planning_gap.diagnose import collect, encode

SCENES = [100035, 100164, 100175]
PHASES = [
    "APPROACH", "GRASP", "LIFT",
    "TRANSPORT", "ALIGN", "VERIFY",
]

PHASE_MAP = {
    "clear": "APPROACH",
    "approach": "APPROACH",
    "descend": "APPROACH",
    "close": "GRASP",
    "lift": "LIFT",
    "transport": "TRANSPORT",
    "lower": "ALIGN",
    "release": "VERIFY",
    "retreat": "VERIFY",
    "settle": "VERIFY",
}


def load_scene(agent, scene):
    frames, actions, _ = collect(scene)

    with torch.no_grad():
        z = encode(agent, frames).float().cpu().numpy()

    # Visual-only features: current latent plus motion history.
    features = np.concatenate([
        z,
        z - z[np.maximum(np.arange(len(z)) - 1, 0)],
        z - z[np.maximum(np.arange(len(z)) - 3, 0)],
    ], axis=1).astype(np.float32)

    env = VariedBoxEnv(seed=scene, resolution=128)
    policy = ScriptedStackPolicy(
        env, mode="nominal", seed=scene, recovery=False
    )

    labels = []
    max_error = 0.0

    try:
        for block in actions:
            first_phase = None

            for step, raw in enumerate(block):
                commanded, label = policy.action(
                    env, env.elapsed_steps
                )
                if commanded is None:
                    raise RuntimeError("Unexpected policy stop")

                max_error = max(
                    max_error,
                    float(np.max(np.abs(commanded - raw))),
                )

                if step == 0:
                    first_phase = label.rsplit("/", 1)[-1]

                env.step(raw)

            if first_phase not in PHASE_MAP:
                raise ValueError(
                    f"Unexpected phase: {first_phase}"
                )

            labels.append(
                PHASES.index(PHASE_MAP[first_phase])
            )

    finally:
        env.close()

    if max_error > 1e-4:
        raise RuntimeError(
            f"Replay mismatch for scene {scene}: {max_error}"
        )

    print(
        f"[DATA] scene={scene} blocks={len(labels)} "
        f"phase_counts={dict(Counter(PHASES[i] for i in labels))}"
    )

    return features, np.asarray(labels, dtype=np.int64)


class PhaseProbe(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, len(PHASES)),
        )

    def forward(self, x):
        return self.net(x)


def test_fold(dataset, held_out):
    train = [dataset[s] for s in SCENES if s != held_out]
    test_x, test_y = dataset[held_out]

    x = np.concatenate([a for a, _ in train])
    y = np.concatenate([b for _, b in train])

    # Fit preprocessing using training scenes only.
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-3)

    train_x = torch.tensor((x - mean) / std)
    train_y = torch.tensor(y)
    held_x = torch.tensor((test_x - mean) / std)

    counts = np.bincount(y, minlength=len(PHASES))
    weights = len(y) / (
        len(PHASES) * np.maximum(counts, 1)
    )
    weights = np.minimum(weights, 10.0)

    torch.manual_seed(2026)
    model = PhaseProbe(x.shape[1])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-3
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32)
    )

    model.train()
    for _ in range(150):
        logits = model(train_x)
        loss = criterion(logits, train_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(held_x).argmax(dim=1).numpy()

    accuracy = float(np.mean(pred == test_y))

    f1_values = []
    print(f"\n===== HELD-OUT SCENE {held_out} =====")
    print(f"Accuracy: {accuracy:.3f}")

    for cls, phase in enumerate(PHASES):
        tp = int(np.sum((pred == cls) & (test_y == cls)))
        fp = int(np.sum((pred == cls) & (test_y != cls)))
        fn = int(np.sum((pred != cls) & (test_y == cls)))

        support = int(np.sum(test_y == cls))
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        f1_values.append(f1)

        print(
            f"{phase:12s} support={support:3d} "
            f"F1={f1:.3f}"
        )

    macro_f1 = float(np.mean(f1_values))
    print(f"Macro F1: {macro_f1:.3f}")

    return accuracy, macro_f1


def main():
    torch.set_num_threads(1)

    agent = create_agent()
    agent.encoder.eval()

    dataset = {
        scene: load_scene(agent, scene)
        for scene in SCENES
    }

    scores = [
        test_fold(dataset, scene)
        for scene in SCENES
    ]

    print("\n===== SCENE-HELD-OUT SUMMARY =====")
    print(
        "Mean accuracy:",
        f"{np.mean([s[0] for s in scores]):.3f}"
    )
    print(
        "Mean macro F1:",
        f"{np.mean([s[1] for s in scores]):.3f}"
    )


if __name__ == "__main__":
    main()
