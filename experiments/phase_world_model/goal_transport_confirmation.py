"""One-time goal-conditioned transport confirmation.

Fit: original five development scenes only.
Evaluate: newly recorded independent scenes.
No test-scene tuning, future observations, or future actions
are used as prediction inputs.

Simulator configuration supplies the goal geometry for this
offline experiment. This is NOT yet a submission agent.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv

from experiments.phase_world_model.probe_3d_dynamics import (
    load_records,
    phase_means,
    fit_ridge,
    predict_ridge,
    canonical_phase,
)
from experiments.phase_world_model.validate_stereo_state import (
    load_calibration,
    detect_stereo,
)

DEV_SCENES = {100221, 100222, 100225, 100228, 100231}
TEST_ROOT = Path(
    "experiments/phase_world_model/independent_scenes"
)
OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "goal_transport_confirmation.json"
)
ALPHA = 100.0
PHASES = ("pickup", "transport", "release")


def goal_for_scene(seed):
    """Offline task goal; never read object poses here."""
    sim = VariedBoxEnv(
        seed=int(seed),
        resolution=128,
        time_limit=180,
    )
    try:
        goal = np.array([
            sim.config.goal_x,
            sim.config.goal_y,
        ], dtype=float)

        if not np.isfinite(goal).all():
            raise ValueError("Nonfinite goal")

        return goal
    finally:
        sim.close()


def feature_with_goal(record):
    goal = record["goal"]
    xyz = record["visual_before"]

    return np.concatenate([
        record["x"],
        goal - xyz[:2],
        goal,
    ])


def nominal_transport(record):
    xyz = record["visual_before"]
    goal = record["goal"]

    return np.array([
        goal[0],
        goal[1],
        xyz[2],
    ], dtype=float)


def read_test_records(calibration):
    records = []
    unavailable = []
    scene_status = {}

    paths = sorted(
        TEST_ROOT.rglob("phase_transitions/*.npz")
    )
    by_scene = defaultdict(list)

    for path in paths:
        scene = int(path.parent.parent.name)
        by_scene[scene].append(path)

    for scene, scene_paths in sorted(by_scene.items()):
        colors = {}

        # Metadata identities are used for this offline
        # research benchmark, not as physical pose inputs.
        for path in scene_paths:
            with np.load(path, allow_pickle=False) as d:
                meta = json.loads(d["metadata"].item())

            params = meta.get("params") or {}

            if ("object_id" in params
                    and "color" in params):
                key = int(params["object_id"])
                value = str(params["color"])

                if key in colors and colors[key] != value:
                    raise RuntimeError(
                        f"Conflicting colors: scene {scene}"
                    )
                colors[key] = value

        goal = goal_for_scene(scene)
        scene_status[scene] = {
            "phase_files": len(scene_paths),
            "goal_xy": goal.tolist(),
            "measurable": 0,
            "missing_stereo": 0,
        }

        for path in scene_paths:
            with np.load(path, allow_pickle=False) as d:
                meta = json.loads(d["metadata"].item())
                phase = canonical_phase(meta["phase"])
                params = meta.get("params") or {}

                if phase not in PHASES:
                    continue
                if int(meta["duration_steps"]) == 0:
                    continue
                if "object_id" not in params:
                    continue

                if not {
                    "physical_before",
                    "physical_after",
                }.issubset(d.files):
                    raise RuntimeError(
                        f"Missing physical labels: {path}"
                    )

                target = int(params["object_id"])
                color = colors.get(target)

                if color is None:
                    raise RuntimeError(
                        f"No target color for {path}"
                    )

                candidates, view_counts = detect_stereo(
                    d["rgb_before"], color, calibration
                )

                if not candidates:
                    unavailable.append({
                        "scene": scene,
                        "phase": phase,
                        "path": str(path),
                        "reason": "stereo_unavailable",
                        "view_counts": view_counts,
                    })
                    scene_status[scene]["missing_stereo"] += 1
                    continue

                chosen = candidates[0]
                xyz = np.asarray(
                    chosen["xyz"], dtype=float
                )

                wrist = np.asarray(
                    d["proprio_before"], dtype=float
                ).reshape(-1)[:3]

                quality = np.array([
                    float(len(candidates) > 1),
                    min(
                        1000 * chosen["residual_m"] / 12,
                        2.0
                    ),
                    min(len(candidates), 10) / 10.0,
                ])

                phase_code = np.array([
                    float(phase == p)
                    for p in PHASES
                ])

                x = np.concatenate([
                    xyz,
                    wrist,
                    xyz - wrist,
                    phase_code,
                    quality,
                    [int(meta["start_step"]) / 1800.0],
                ])

                before = json.loads(
                    d["physical_before"].item()
                )
                after = json.loads(
                    d["physical_after"].item()
                )

                p0 = np.asarray(
                    before["object_pose"], dtype=float
                )[target, :3]
                p1 = np.asarray(
                    after["object_pose"], dtype=float
                )[target, :3]

                records.append({
                    "scene": scene,
                    "phase": phase,
                    "path": str(path),
                    "x": x,
                    "visual_before": xyz,
                    "true_before": p0,
                    "true_after": p1,
                    "true_delta": p1 - p0,
                    "duration": int(meta["duration_steps"]),
                    "success": bool(meta["success"]),
                    "reason": meta.get("reason"),
                    "goal": goal,
                    "candidate_count": len(candidates),
                })
                scene_status[scene]["measurable"] += 1

    return records, unavailable, scene_status


def fit_models(train):
    means = phase_means(train)

    X = np.stack([r["x"] for r in train])

    endpoints = np.stack([
        means[r["phase"]]["endpoint"]
        for r in train
    ])

    residuals = np.stack([
        100 * (r["true_after"] - end)
        for r, end in zip(train, endpoints)
    ])

    original = fit_ridge(
        X, residuals, alpha=ALPHA
    )

    transports = [
        r for r in train
        if r["phase"] == "transport"
    ]

    if len(transports) < 4:
        raise RuntimeError(
            "Insufficient development transports"
        )

    TX = np.stack([
        feature_with_goal(r) for r in transports
    ])

    TY = np.stack([
        100 * (
            r["true_after"]
            - nominal_transport(r)
        )
        for r in transports
    ])

    goal_model = fit_ridge(
        TX, TY, alpha=ALPHA
    )

    return means, original, goal_model


def evaluate(train, test):
    means, original, goal_model = fit_models(train)

    X = np.stack([r["x"] for r in test])
    original_correction = (
        predict_ridge(original, X) / 100
    )

    TX = np.stack([
        feature_with_goal(r) for r in test
    ])
    goal_correction = (
        predict_ridge(goal_model, TX) / 100
    )

    output = []

    for i, r in enumerate(test):
        phase = r["phase"]
        mean = means[phase]

        phase_prediction = (
            r["visual_before"] + mean["delta"]
        )

        old_hybrid = (
            phase_prediction
            if phase == "pickup"
            else mean["endpoint"]
                 + original_correction[i]
        )

        # Only the transport component changes.
        # The existing phase-specific choices are fixed.
        proposed = (
            nominal_transport(r) + goal_correction[i]
            if phase == "transport"
            else old_hybrid
        )

        predictions = {
            "phase_mean": phase_prediction,
            "existing_hybrid": old_hybrid,
            "goal_transport_hybrid": proposed,
        }

        output.append({
            "scene": r["scene"],
            "phase": phase,
            "source": r["path"],
            "success": r["success"],
            "failure_reason": r["reason"],
            "duration_steps": r["duration"],
            "actual_next_xyz_m": r["true_after"].tolist(),
            "errors_cm": {
                key: float(
                    100 * np.linalg.norm(
                        value - r["true_after"]
                    )
                )
                for key, value in predictions.items()
            },
        })

    return output


def summarize(rows, scenes):
    names = (
        "phase_mean",
        "existing_hybrid",
        "goal_transport_hybrid",
    )
    results = {}

    print("\n========== INDEPENDENT CONFIRMATION ==========")

    for name in names:
        per_scene = []

        for scene in scenes:
            subset = [
                r["errors_cm"][name]
                for r in rows if r["scene"] == scene
            ]
            if subset:
                per_scene.append(np.mean(subset))

        results[name] = float(
            np.mean(per_scene)
        ) if per_scene else None

        print(
            f"{name:>23}: "
            f"{results[name]:.3f} cm"
            if results[name] is not None
            else f"{name}: no measurable records"
        )

    print("\n========== TRANSPORT ONLY ==========")

    transport = [
        r for r in rows
        if r["phase"] == "transport"
    ]

    for name in names:
        errors = [
            r["errors_cm"][name]
            for r in transport
        ]

        print(
            f"{name:>23}: "
            f"{np.mean(errors):.3f} cm"
            if errors else f"{name}: no examples"
        )

    print("\n========== PER-SCENE ==========")

    for scene in scenes:
        subset = [
            r for r in rows if r["scene"] == scene
        ]
        print(
            f"scene {scene}: "
            f"n={len(subset)} "
            + " ".join(
                f"{name}="
                f"{np.mean([r['errors_cm'][name] for r in subset]):.2f}"
                for name in names
            )
            if subset else f"scene {scene}: no measurable transitions"
        )

    print("\n========== FAILURE COVERAGE ==========")

    for row in rows:
        if not row["success"]:
            print(
                row["scene"],
                row["phase"],
                row["failure_reason"],
                "existing=",
                round(
                    row["errors_cm"]["existing_hybrid"], 2
                ),
                "goal=",
                round(
                    row["errors_cm"]["goal_transport_hybrid"], 2
                ),
            )

    return results


def main():
    if OUT.exists():
        raise RuntimeError(
            f"Confirmation already exists: {OUT}. "
            "Refusing repeated test evaluation."
        )

    torch.set_num_threads(1)

    train = load_records()

    assert {
        r["scene"] for r in train
    } == DEV_SCENES

    for r in train:
        r["goal"] = goal_for_scene(r["scene"])

    calibration = load_calibration()

    test, unavailable, status = read_test_records(
        calibration
    )

    test_scenes = {
        r["scene"] for r in test
    }

    if DEV_SCENES & test_scenes:
        raise RuntimeError(
            "Development/test scene overlap"
        )

    print("========== DATA PARTITION ==========")
    print("Development records:", len(train))
    print("Development scenes:", sorted(DEV_SCENES))
    print("Confirmation scenes:", sorted(status))
    print("Measurable confirmation records:", len(test))
    print("Missing stereo observations:", len(unavailable))
    print("Confirmation phase counts:",
          dict(Counter(r["phase"] for r in test)))

    if not test:
        raise RuntimeError(
            "No measurable confirmation transitions"
        )

    rows = evaluate(train, test)
    summary = summarize(rows, sorted(status))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "method": "frozen_development_fit_independent_scenes",
        "development_scenes": sorted(DEV_SCENES),
        "confirmation_scenes": sorted(status),
        "alpha": ALPHA,
        "summary": summary,
        "scene_coverage": status,
        "missing_observations": unavailable,
        "predictions": rows,
        "limitations": [
            "Models were developed using five prior scenes",
            "Initial target color association uses offline metadata",
            "Goal coordinates come from simulator configuration",
            "Missing stereo observations excluded from numeric MAE "
            "and reported separately",
            "Only the standard transport primitive is represented",
            "No learned failure classifier or planner yet",
            "No claim of submission compatibility",
        ],
    }, indent=2))

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
