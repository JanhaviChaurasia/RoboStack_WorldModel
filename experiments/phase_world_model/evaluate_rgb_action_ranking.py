"""Scene-held-out first-action world-model ranking.

No new simulation, controller changes, or training artifacts.
Physical outcomes are used only for offline evaluation.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_world_model.evaluate_rgb_physical_outcomes import (
    ROOT, DATASET, CLASSES,
    geometry_features, rgb_features, fit, predict,
)


rows = [
    json.loads(line)
    for line in DATASET.read_text().splitlines()
    if line.strip()
]

scenes = sorted({int(r["scene"]) for r in rows})

y = np.asarray([
    CLASSES.index(r["target"]["outcome_class"])
    for r in rows
])

scene_ids = np.asarray([
    int(r["scene"]) for r in rows
])

G = np.stack([geometry_features(r) for r in rows])
V = np.stack([
    rgb_features(r["input"]["rgb_path"])
    for r in rows
])
GV = np.concatenate([G, V], axis=1)

predictions = {
    "geometry": np.zeros((len(rows), 3)),
    "geometry_rgb": np.zeros((len(rows), 3)),
}

for heldout in scenes:
    train = scene_ids != heldout
    test = scene_ids == heldout

    for name, X in (
        ("geometry", G),
        ("geometry_rgb", GV),
    ):
        model = fit(X[train], y[train])
        predictions[name][test] = predict(
            model, X[test]
        )


by_scene = defaultdict(list)

for i, row in enumerate(rows):
    if int(row["layer"]) != 1:
        continue

    scene = int(row["scene"])
    first = int(row["forced_first_object"])
    obj = int(row["attempted_object_id"])

    assert first == obj

    episode_path = (
        ROOT / f"first_{first}" / f"scene_{scene}.json"
    )

    episode = json.loads(episode_path.read_text())
    outcome = episode["finalized_outcome"]

    size = np.asarray(
        row["input"]["size_m"], dtype=float
    )

    by_scene[scene].append({
        "object": obj,
        "height": float(size[2]),
        "footprint": float(size[0] * size[1]),
        "immediate_cm": (
            100.0 *
            float(row["target"]["after_height_m"])
        ),
        "final_cm": (
            100.0 *
            float(outcome["final_stable_height_m"])
        ),
        "p_geometry": float(
            predictions["geometry"][i, 0]
        ),
        "p_geometry_rgb": float(
            predictions["geometry_rgb"][i, 0]
        ),
    })


methods = (
    "tallest",
    "largest_footprint",
    "geometry",
    "geometry_rgb",
)

summary = defaultdict(list)

print("=== SCENE-HELD-OUT ACTION RANKING ===")

for scene in scenes:
    choices = by_scene[scene]

    assert choices, f"No labeled first choices: {scene}"

    def score(choice, method):
        if method == "tallest":
            return choice["height"]

        if method == "largest_footprint":
            return choice["footprint"]

        p = choice[f"p_{method}"]

        # Expected immediate physically supported height,
        # not predicted full-episode return.
        return p * choice["height"]

    oracle_immediate = max(
        c["immediate_cm"] for c in choices
    )
    oracle_final = max(
        c["final_cm"] for c in choices
    )

    print(
        f"\nScene {scene}: "
        f"eligible={len(choices)} "
        f"oracle_first={oracle_immediate:.3f}cm "
        f"oracle_final={oracle_final:.3f}cm"
    )

    for method in methods:
        selected = max(
            choices,
            key=lambda c: (
                score(c, method),
                -c["object"],
            ),
        )

        immediate_regret = (
            oracle_immediate - selected["immediate_cm"]
        )
        final_regret = (
            oracle_final - selected["final_cm"]
        )

        summary[method].append((
            immediate_regret,
            final_regret,
            selected["object"],
        ))

        print(
            f"  {method:<18}"
            f"object={selected['object']} "
            f"first={selected['immediate_cm']:.3f}cm "
            f"final={selected['final_cm']:.3f}cm "
            f"first_regret={immediate_regret:.3f}cm "
            f"final_regret={final_regret:.3f}cm"
        )

print("\n=== AGGREGATE OVER HELD-OUT SCENES ===")

print(
    "Method                 "
    "First regret   Final regret   "
    "First optimal   Final optimal"
)

for method in methods:
    values = summary[method]

    first_regrets = np.asarray([
        v[0] for v in values
    ])
    final_regrets = np.asarray([
        v[1] for v in values
    ])

    print(
        f"{method:<22}"
        f"{first_regrets.mean():11.4f} "
        f"{final_regrets.mean():13.4f} "
        f"{np.sum(first_regrets < 0.01):13d} "
        f"{np.sum(final_regrets < 0.01):13d}"
    )

print("\nAll regret values are in centimeters.")
print(
    "Final regret is the observed return after "
    "the frozen downstream MPC, not a model "
    "prediction of full-episode return."
)
