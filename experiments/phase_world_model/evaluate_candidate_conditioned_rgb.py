"""Candidate-conditioned RGB physical-transition experiment.

Compare:
1. Geometry only
2. Geometry + global RGB
3. Geometry + candidate-conditioned RGB

Leave-one-scene-out evaluation.
No simulation, controller edits, or model deployment.
"""

import json
from collections import defaultdict

import numpy as np

from experiments.phase_world_model.evaluate_rgb_physical_outcomes import (
    ROOT,
    DATASET,
    CLASSES,
    geometry_features,
    rgb_features,
    fit,
    predict,
    metrics,
)


def candidate_features(row):
    """Observed candidate properties, never privileged poses."""
    x = row["input"]

    xyz = np.asarray(x["observed_xyz"], dtype=float)
    size = np.asarray(x["size_m"], dtype=float)

    color = str(x["candidate_color"]).lower()

    # No object-ID one-hot: use transferable physical properties.
    return np.asarray([
        xyz[0],
        xyz[1],
        xyz[2],
        size[0] * size[1],
        float(color == "orange"),
        float(color == "purple"),
        float(color == "blue"),
        float(color == "green"),
    ], dtype=float)


def conditioned_features(row, geometry, visual):
    """Visual-action interaction with observed candidate geometry.

    Global RGB is shared across actions, but interactions vary
    with the chosen candidate.
    """
    candidate = candidate_features(row)

    interaction = np.outer(
        visual, candidate
    ).reshape(-1)

    return np.concatenate([
        geometry,
        visual,
        interaction,
    ])


def main():
    rows = [
        json.loads(line)
        for line in DATASET.read_text().splitlines()
        if line.strip()
    ]

    scenes = np.asarray(
        [int(r["scene"]) for r in rows]
    )

    labels = np.asarray([
        CLASSES.index(r["target"]["outcome_class"])
        for r in rows
    ])

    G = np.stack([
        geometry_features(r) for r in rows
    ])

    V = np.stack([
        rgb_features(r["input"]["rgb_path"])
        for r in rows
    ])

    GV = np.concatenate([G, V], axis=1)

    GC = np.stack([
        conditioned_features(r, g, v)
        for r, g, v in zip(rows, G, V)
    ])

    feature_sets = {
        "geometry": G,
        "geometry_rgb": GV,
        "candidate_rgb": GC,
    }

    predictions = {
        "constant": np.zeros((len(rows), 3)),
        **{
            name: np.zeros((len(rows), 3))
            for name in feature_sets
        },
    }

    unique_scenes = sorted(set(scenes.tolist()))

    assert len(rows) == 73
    assert len(unique_scenes) == 10

    print("=== FEATURE DIMENSIONS ===")

    for name, X in feature_sets.items():
        print(name, X.shape)

    print("\n=== SCENE-HELD-OUT TRAINING ===")

    for heldout in unique_scenes:
        train = scenes != heldout
        test = scenes == heldout

        counts = (
            np.bincount(labels[train], minlength=3)
            + 1.0
        )

        predictions["constant"][test] = (
            counts / counts.sum()
        )

        for name, X in feature_sets.items():
            model = fit(X[train], labels[train])
            predictions[name][test] = predict(
                model, X[test]
            )

        print(
            f"scene={heldout} "
            f"train={train.sum()} "
            f"test={test.sum()}"
        )

    print("\n=== POOLED PHYSICAL PREDICTION ===")
    print(
        f"{'Model':<20}"
        f"{'Brier':>10}"
        f"{'LogLoss':>11}"
        f"{'Accuracy':>11}"
    )

    for name, p in predictions.items():
        brier, logloss, accuracy = metrics(
            p, labels
        )

        print(
            f"{name:<20}"
            f"{brier:>10.4f}"
            f"{logloss:>11.4f}"
            f"{accuracy:>11.3f}"
        )

    print("\n=== PER-SCENE BRIER ===")

    for scene in unique_scenes:
        mask = scenes == scene
        values = {
            name: round(
                float(metrics(p[mask], labels[mask])[0]),
                4,
            )
            for name, p in predictions.items()
        }

        print(scene, values)

    # Compare predictions for first-layer actions.
    # These are the only actions with matched interventions
    # across the available first-object branches.
    by_scene = defaultdict(list)

    for i, row in enumerate(rows):
        if int(row["layer"]) != 1:
            continue

        scene = int(row["scene"])
        first = int(row["forced_first_object"])
        obj = int(row["attempted_object_id"])

        assert first == obj

        path = (
            ROOT / f"first_{first}"
            / f"scene_{scene}.json"
        )

        episode = json.loads(path.read_text())

        final_cm = (
            100.0 *
            float(
                episode["finalized_outcome"][
                    "final_stable_height_m"
                ]
            )
        )

        height = float(
            row["input"]["size_m"][2]
        )

        area = float(
            np.prod(row["input"]["size_m"][:2])
        )

        immediate_cm = (
            100.0 *
            float(row["target"]["after_height_m"])
        )

        by_scene[scene].append({
            "object": obj,
            "height": height,
            "area": area,
            "immediate_cm": immediate_cm,
            "final_cm": final_cm,
            "index": i,
        })

    methods = (
        "tallest",
        "largest_footprint",
        "geometry",
        "geometry_rgb",
        "candidate_rgb",
    )

    regret = defaultdict(list)
    selected_by_method = defaultdict(list)

    print("\n=== FIRST-ACTION SELECTION ===")

    for scene in unique_scenes:
        choices = by_scene[scene]

        assert choices

        oracle_immediate = max(
            c["immediate_cm"] for c in choices
        )
        oracle_final = max(
            c["final_cm"] for c in choices
        )

        print(f"\nScene {scene}:")

        for method in methods:

            def score(c):
                if method == "tallest":
                    return c["height"]

                if method == "largest_footprint":
                    return c["area"]

                p_add = float(
                    predictions[method][c["index"], 0]
                )

                return p_add * c["height"]

            selected = max(
                choices,
                key=lambda c: (
                    score(c),
                    -c["object"],
                ),
            )

            first_regret = (
                oracle_immediate
                - selected["immediate_cm"]
            )

            final_regret = (
                oracle_final
                - selected["final_cm"]
            )

            regret[method].append((
                first_regret, final_regret
            ))

            selected_by_method[method].append(
                selected["object"]
            )

            print(
                f"  {method:<19}"
                f"id={selected['object']} "
                f"first={selected['immediate_cm']:.3f} "
                f"final={selected['final_cm']:.3f}"
            )

    print("\n=== ACTION-RANKING SUMMARY ===")
    print(
        f"{'Model':<20}"
        f"{'First regret':>14}"
        f"{'Final regret':>14}"
        f"{'Final optimal':>15}"
    )

    for method in methods:
        values = np.asarray(regret[method])

        print(
            f"{method:<20}"
            f"{values[:,0].mean():>14.4f}"
            f"{values[:,1].mean():>14.4f}"
            f"{np.sum(values[:,1] < .01):>15d}/10"
        )

    print("\n=== WHERE CANDIDATE RGB CHANGES CHOICE ===")

    for scene, old, new in zip(
        unique_scenes,
        selected_by_method["geometry_rgb"],
        selected_by_method["candidate_rgb"],
    ):
        if old != new:
            print(
                f"scene={scene} "
                f"global_rgb={old} "
                f"candidate_rgb={new}"
            )

    print("\nNo model files saved.")
    print("No simulator episodes executed.")


if __name__ == "__main__":
    main()
