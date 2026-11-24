"""Scene-disjoint probe of object-centric phase-transition features.

Uses physical positions ONLY as prediction targets.
Predictors never receive actual future actions or physical states.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_world_model.object_state import (
    extract_object_state,
    vectorize_state,
    state_summary,
)


ROOT = Path(
    "experiments/phase_world_model/physical_training_scenes"
)
VALIDATION_ROOT = Path(
    "experiments/phase_world_model/physical_label_validation/on"
)
OUT = Path(
    "experiments/phase_world_model/learning_data"
)

PHASES = ("pickup", "transport", "release")


def canonical_phase(name):
    name = str(name).lower()

    for phase in PHASES:
        if phase in name:
            return phase

    return None


def load_data():
    records = []
    paths = (
        sorted(ROOT.rglob("phase_transitions/*.npz"))
        + sorted(
            VALIDATION_ROOT.rglob(
                "phase_transitions/*.npz"
            )
        )
    )

    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d["metadata"].item())

            phase = canonical_phase(meta["phase"])
            duration = int(meta["duration_steps"])

            if phase is None or duration == 0:
                continue

            if not {
                "physical_before",
                "physical_after",
            }.issubset(d.files):
                continue

            params = meta.get("params") or {}
            target = params.get("object_id")

            if target is None:
                continue

            target = int(target)

            before = json.loads(
                d["physical_before"].item()
            )
            after = json.loads(
                d["physical_after"].item()
            )

            p0 = np.asarray(
                before["object_pose"], dtype=float
            )
            p1 = np.asarray(
                after["object_pose"], dtype=float
            )

            if p0.shape != p1.shape or not (
                0 <= target < p0.shape[0]
            ):
                raise ValueError(
                    f"Invalid target object in {path}"
                )

            rgb_state = extract_object_state(
                d["rgb_before"]
            )
            visual = vectorize_state(rgb_state)

            proprio = np.asarray(
                d["proprio_before"], dtype=float
            ).reshape(-1)

            if len(proprio) < 3:
                raise ValueError("Invalid proprioception")

            declared_xyz = params.get("target_xyz")
            xyz = np.zeros(3, dtype=float)

            if declared_xyz is not None:
                xyz = np.asarray(
                    declared_xyz, dtype=float
                ).reshape(3)

            phase_vector = np.array([
                float(phase == p) for p in PHASES
            ])

            # The target's identity is used for offline
            # label association, not as a physical pose input.
            features = np.concatenate([
                visual,
                proprio[:3],
                phase_vector,
                xyz,
                np.array([
                    float(declared_xyz is not None),
                    int(meta["start_step"]) / 1800.0,
                ]),
            ])

            displacement = (
                p1[target, :3] - p0[target, :3]
            )

            records.append({
                "scene": int(
                    before.get(
                        "scene",
                        path.parent.parent.name,
                    )
                ),
                "path": str(path),
                "phase": phase,
                "success": bool(meta["success"]),
                "duration": duration,
                "x": features,
                "y": np.concatenate([
                    displacement,
                    [np.log1p(duration)],
                ]),
                "visibility": state_summary(
                    rgb_state
                ),
            })

    return records


def fit_ridge(X, Y, alpha):
    """Train-only feature standardization; dual ridge."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0

    Z = (X - mean) / std
    ymean = Y.mean(axis=0)
    yc = Y - ymean

    k = Z @ Z.T

    weights = np.linalg.solve(
        k + alpha * np.eye(len(Z)),
        yc,
    )

    return mean, std, Z, weights, ymean


def predict_ridge(model, X):
    mean, std, Z, weights, ymean = model

    normalized = (X - mean) / std

    return normalized @ Z.T @ weights + ymean


def phase_baseline(train, test):
    groups = defaultdict(list)

    for r in train:
        groups[r["phase"]].append(r["y"])

    fallback = np.mean(
        [r["y"] for r in train], axis=0
    )

    return np.stack([
        np.mean(groups[r["phase"]], axis=0)
        if groups[r["phase"]] else fallback
        for r in test
    ])


def evaluate():
    records = load_data()
    scenes = sorted({r["scene"] for r in records})

    print("========== OBJECT-CENTRIC DATA ==========")
    print("Physical transitions:", len(records))
    print("Scenes:", scenes)
    print(
        "Phases:",
        dict(Counter(r["phase"] for r in records))
    )

    if len(scenes) < 3:
        raise RuntimeError(
            "Insufficient independent scenes"
        )

    # Fixed regularization; no held-out test tuning.
    alpha = 100.0
    scale = np.array([100., 100., 100., 1.])

    rows = []

    for scene in scenes:
        train = [
            r for r in records if r["scene"] != scene
        ]
        test = [
            r for r in records if r["scene"] == scene
        ]

        Xtrain = np.stack([r["x"] for r in train])
        Xtest = np.stack([r["x"] for r in test])

        Ytrain = np.stack([
            r["y"] for r in train
        ])

        baseline = phase_baseline(train, test)

        learned = predict_ridge(
            fit_ridge(
                Xtrain,
                Ytrain * scale,
                alpha=alpha,
            ),
            Xtest,
        ) / scale

        no_motion = baseline.copy()
        no_motion[:, :3] = 0.0

        for model_name, prediction in (
            ("no_motion", no_motion),
            ("phase_mean", baseline),
            ("object_ridge", learned),
        ):
            for rec, pred in zip(test, prediction):
                actual = rec["y"]

                duration_estimate = float(
                    np.expm1(np.clip(pred[3], 0, 9))
                )

                rows.append({
                    "scene": scene,
                    "phase": rec["phase"],
                    "model": model_name,
                    "path": rec["path"],
                    "displacement_error_cm": float(
                        100 * np.linalg.norm(
                            pred[:3] - actual[:3]
                        )
                    ),
                    "duration_error_steps": float(
                        abs(
                            duration_estimate
                            - rec["duration"]
                        )
                    ),
                })

    print("\n========== SCENE-AVERAGED LOSO RESULTS ==========")

    for model in (
        "no_motion",
        "phase_mean",
        "object_ridge",
    ):
        subset = [
            r for r in rows if r["model"] == model
        ]

        displacement = []
        duration = []

        for scene in scenes:
            group = [
                r for r in subset
                if r["scene"] == scene
            ]

            displacement.append(
                np.mean([
                    r["displacement_error_cm"]
                    for r in group
                ])
            )

            duration.append(
                np.mean([
                    r["duration_error_steps"]
                    for r in group
                ])
            )

        print(
            f"{model:>12} | "
            f"displacement={np.mean(displacement):.2f} cm | "
            f"duration={np.mean(duration):.1f} steps"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    output = OUT / "object_dynamics_probe.json"

    output.write_text(json.dumps({
        "experiment": "object_centric_loso",
        "regularization": alpha,
        "scenes": scenes,
        "records": len(records),
        "predictions": rows,
        "limitations": [
            "Image-plane detections, not calibrated 3D",
            "No target-specific stereo association",
            "Offline wrist proprioception is used",
            "Physical positions are targets only",
            "Very small development dataset",
        ],
    }, indent=2))

    print("\n[SAVED]", output)


if __name__ == "__main__":
    evaluate()
