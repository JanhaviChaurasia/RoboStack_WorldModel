"""Compare fixed geometry priors against learned footprint risk.

Scene-held-out evaluation on second-layer transitions.
No simulator runs, no deployment changes.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection"
)

DATASET = ROOT / "physical_transitions_complete.jsonl"

rows = [
    json.loads(line)
    for line in DATASET.read_text().splitlines()
    if line.strip()
]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def extract_samples():
    samples = []

    for row in rows:
        if row["layer"] != 2:
            continue

        before = row["before_supported_ids"]
        if before is None or len(before) != 1:
            continue

        scene = int(row["scene"])
        first = int(row["forced_first_object"])

        episode_path = (
            ROOT / f"first_{first}"
            / f"scene_{scene}.json"
        )

        episode = json.loads(episode_path.read_text())

        initial = {
            int(obj["object_id"]): obj
            for obj in episode["decisions"][0][
                "candidate_observations"
            ]
        }

        base_id = int(before[0])
        top_id = int(row["attempted_object_id"])

        base = np.asarray(
            initial[base_id]["size_m"],
            dtype=float,
        )
        top = np.asarray(
            row["size_m"],
            dtype=float,
        )

        ratio = float(
            np.prod(top[:2] / base[:2])
        )

        samples.append({
            "scene": scene,
            "first": first,
            "base_id": base_id,
            "top_id": top_id,
            "ratio": ratio,
            "y": int(
                row["outcome_class"]
                == "successful_addition"
            ),
        })

    return samples


def fit_logistic(train):
    x = np.array([
        np.log(s["ratio"]) for s in train
    ])
    y = np.array([
        s["y"] for s in train
    ])

    mean = float(x.mean())
    scale = max(float(x.std()), 0.1)

    z = (x - mean) / scale

    a = 0.0
    b = 0.0

    for _ in range(1000):
        p = sigmoid(a + b * z)

        da = np.mean(p - y)
        db = np.mean(
            (p - y) * z
        ) + 0.5 * b

        a -= 0.05 * da
        b -= 0.05 * db

    return a, b, mean, scale


def learned_probability(model, ratio):
    a, b, mean, scale = model

    z = (np.log(ratio) - mean) / scale
    return float(sigmoid(a + b * z))


def fixed_footprint_probability(ratio):
    return float(sigmoid(-4.0 * np.log(ratio)))


def fixed_order_probability(ratio):
    return 0.8 if ratio < 1.0 else 0.2


def brier(predictions, targets):
    p = np.asarray(predictions, dtype=float)
    y = np.asarray(targets, dtype=float)

    return float(np.mean((p - y) ** 2))


def log_loss(predictions, targets):
    p = np.clip(
        np.asarray(predictions, dtype=float),
        1e-6,
        1 - 1e-6,
    )
    y = np.asarray(targets, dtype=float)

    return float(np.mean(
        -(y * np.log(p)
          + (1 - y) * np.log(1 - p))
    ))


def main():
    samples = extract_samples()

    scenes = sorted({
        s["scene"] for s in samples
    })

    names = [
        "constant",
        "fixed_footprint",
        "fixed_order",
        "learned_geometry",
    ]

    results = {
        name: {"p": [], "y": []}
        for name in names
    }

    print("=== SCENE-HELD-OUT EVALUATION ===")
    print("Samples:", len(samples))
    print("Scenes:", scenes)

    for scene in scenes:
        train = [
            s for s in samples
            if s["scene"] != scene
        ]
        test = [
            s for s in samples
            if s["scene"] == scene
        ]

        # Beta(1,1) smoothed constant baseline.
        prior = (
            1.0 + sum(s["y"] for s in train)
        ) / (
            2.0 + len(train)
        )

        model = fit_logistic(train)

        print(f"\nHeld-out scene: {scene}")
        print(
            "Learned coefficient:",
            f"{model[1]:+.4f}"
        )

        predictions = {
            "constant": [
                prior for s in test
            ],
            "fixed_footprint": [
                fixed_footprint_probability(s["ratio"])
                for s in test
            ],
            "fixed_order": [
                fixed_order_probability(s["ratio"])
                for s in test
            ],
            "learned_geometry": [
                learned_probability(model, s["ratio"])
                for s in test
            ],
        }

        y = [s["y"] for s in test]

        for name in names:
            p = predictions[name]

            print(
                f"  {name:<18} "
                f"Brier={brier(p, y):.4f} "
                f"LogLoss={log_loss(p, y):.4f}"
            )

            results[name]["p"].extend(p)
            results[name]["y"].extend(y)

        print("\n  Per-action predictions:")
        for i, s in enumerate(test):
            print(
                f"  {s['base_id']} -> {s['top_id']} "
                f"ratio={s['ratio']:.3f} "
                f"actual={s['y']} "
                f"fixed={predictions['fixed_footprint'][i]:.3f} "
                f"learned={predictions['learned_geometry'][i]:.3f}"
            )

    print("\n=== POOLED HELD-OUT RESULTS ===")
    print(
        f"{'Model':<19}"
        f"{'Brier':>10}"
        f"{'LogLoss':>12}"
    )

    ranking = []

    for name in names:
        p = results[name]["p"]
        y = results[name]["y"]

        score = brier(p, y)
        loss = log_loss(p, y)

        ranking.append((score, name))

        print(
            f"{name:<19}"
            f"{score:10.4f}"
            f"{loss:12.4f}"
        )

    ranking.sort()

    print("\nLowest Brier:", ranking[0][1])

    baseline = brier(
        results["constant"]["p"],
        results["constant"]["y"],
    )

    learned = brier(
        results["learned_geometry"]["p"],
        results["learned_geometry"]["y"],
    )

    fixed = brier(
        results["fixed_footprint"]["p"],
        results["fixed_footprint"]["y"],
    )

    print(
        "\nLearned vs constant:",
        f"{100 * (baseline - learned) / baseline:+.2f}% improvement"
    )

    print(
        "Learned vs fixed footprint:",
        f"{100 * (fixed - learned) / fixed:+.2f}% improvement"
    )


if __name__ == "__main__":
    main()
