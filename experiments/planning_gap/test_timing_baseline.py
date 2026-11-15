"""Does scripted-controller timing alone explain phase classification?"""

import numpy as np
import torch

from experiments.candidate_audit.two_phase import create_agent
from experiments.planning_gap.test_phase_observer import (
    SCENES, PHASES, load_scene
)


def macro_f1(pred, truth):
    scores = []
    for cls in range(len(PHASES)):
        tp = np.sum((pred == cls) & (truth == cls))
        fp = np.sum((pred == cls) & (truth != cls))
        fn = np.sum((pred != cls) & (truth == cls))
        scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(scores))


def predict_from_timing(training, n):
    """Nearest matching block index, majority vote across train scenes."""
    prediction = []

    for k in range(n):
        votes = []
        for labels in training:
            idx = min(k, len(labels) - 1)
            votes.append(int(labels[idx]))

        counts = np.bincount(votes, minlength=len(PHASES))
        prediction.append(int(np.argmax(counts)))

    return np.asarray(prediction)


def main():
    torch.set_num_threads(1)
    agent = create_agent()
    agent.encoder.eval()

    labels = {}
    for scene in SCENES:
        _, y = load_scene(agent, scene)
        labels[scene] = y

    print("\n===== TIME-ONLY BASELINE =====")

    scores = []

    for held_out in SCENES:
        training = [
            labels[s] for s in SCENES if s != held_out
        ]

        truth = labels[held_out]
        pred = predict_from_timing(training, len(truth))

        acc = np.mean(pred == truth)
        f1 = macro_f1(pred, truth)
        scores.append(f1)

        print(
            f"held_out={held_out} "
            f"accuracy={acc:.3f} "
            f"macro_f1={f1:.3f}"
        )

    print(
        f"\nMean time-only macro F1: {np.mean(scores):.3f}"
    )
    print("JEPA probe macro F1:    0.974")


if __name__ == "__main__":
    main()
