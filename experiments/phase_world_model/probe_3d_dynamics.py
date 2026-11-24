"""First 3D object-centric, phase-conditioned dynamics experiment.

Prediction input:
    Pre-action stereo target position
    Pre-action wrist proprioception
    Phase identity
    Elapsed time
    Stereo quality indicators

Offline training targets:
    Physical object displacement
    Physical next position
    Phase duration

No future RGB/actions/privileged state enters predictions.
All evaluation is leave-one-scene-out.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("experiments/phase_world_model/learning_data")
AUDIT = ROOT / "stereo_audit.json"
OUTPUT = ROOT / "geometry_3d_probe.json"

PHASES = ("pickup", "transport", "release")


def canonical_phase(name):
    for phase in PHASES:
        if phase in name:
            return phase
    return None


def load_records():
    audit = json.loads(AUDIT.read_text())
    records = []

    for entry in audit["records"]:
        phase = canonical_phase(entry["phase"])
        before = entry["before"]

        if phase is None or not before["detected"]:
            continue

        path = Path(entry["path"])

        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            physical_before = json.loads(
                data["physical_before"].item()
            )
            physical_after = json.loads(
                data["physical_after"].item()
            )

            target_id = int(
                metadata["params"]["object_id"]
            )

            p0 = np.asarray(
                physical_before["object_pose"],
                dtype=np.float64
            )[target_id, :3]

            p1 = np.asarray(
                physical_after["object_pose"],
                dtype=np.float64
            )[target_id, :3]

            visual_p0 = np.asarray(
                before["selected_xyz_m"],
                dtype=np.float64
            )

            wrist = np.asarray(
                data["proprio_before"],
                dtype=np.float64
            ).reshape(-1)[:3]

            duration = int(metadata["duration_steps"])

            if duration <= 0:
                continue

            if not all(
                np.isfinite(x).all()
                for x in (p0, p1, visual_p0, wrist)
            ):
                raise ValueError(f"Nonfinite data: {path}")

            phase_code = np.array([
                float(phase == p)
                for p in PHASES
            ])

            quality = np.array([
                float(before["ambiguous"]),
                min(
                    float(before["selected_residual_mm"])
                    / 12.0,
                    2.0
                ),
                min(
                    int(before["candidate_count"]),
                    10
                ) / 10.0,
            ])

            features = np.concatenate([
                visual_p0,
                wrist,
                visual_p0 - wrist,
                phase_code,
                quality,
                [int(metadata["start_step"]) / 1800.0],
            ])

            records.append({
                "scene": int(entry["scene"]),
                "phase": phase,
                "path": str(path),
                "x": features,
                "visual_before": visual_p0,
                "true_before": p0,
                "true_after": p1,
                "true_delta": p1 - p0,
                "duration": duration,
                "success": bool(metadata["success"]),
                "ambiguous": bool(before["ambiguous"]),
                "residual_mm": float(
                    before["selected_residual_mm"]
                ),
            })

    # Each physical record is used once.
    paths = [r["path"] for r in records]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Duplicate phase records")

    return records


def phase_means(train):
    groups = defaultdict(list)
    for r in train:
        groups[r["phase"]].append(r)

    means = {}

    for phase, rows in groups.items():
        means[phase] = {
            "delta": np.mean(
                [r["true_delta"] for r in rows],
                axis=0
            ),
            "endpoint": np.mean(
                [r["true_after"] for r in rows],
                axis=0
            ),
            "log_duration": float(np.mean([
                np.log1p(r["duration"]) for r in rows
            ])),
        }

    return means


def fit_ridge(X, Y, alpha=100.0):
    """Train-only standardization and dual ridge."""
    xm = X.mean(axis=0)
    xs = X.std(axis=0)
    xs[xs < 1e-6] = 1.0

    Z = (X - xm) / xs
    ym = Y.mean(axis=0)

    w = np.linalg.solve(
        Z @ Z.T + alpha * np.eye(len(Z)),
        Y - ym,
    )

    return xm, xs, Z, ym, w


def predict_ridge(model, X):
    xm, xs, Z, ym, w = model
    return ((X - xm) / xs) @ Z.T @ w + ym


def run():
    records = load_records()
    scenes = sorted(set(r["scene"] for r in records))

    print("========== 3D TRANSITION DATA ==========")
    print("Records:", len(records))
    print("Scenes:", scenes)
    print("Phases:", dict(Counter(
        r["phase"] for r in records
    )))
    print("Ambiguous start states:", sum(
        r["ambiguous"] for r in records
    ))

    if len(scenes) < 3:
        raise RuntimeError(
            "Insufficient independent scenes"
        )

    predictions = []

    for held_scene in scenes:
        train = [
            r for r in records
            if r["scene"] != held_scene
        ]
        test = [
            r for r in records
            if r["scene"] == held_scene
        ]

        means = phase_means(train)

        if any(
            r["phase"] not in means
            for r in test
        ):
            raise RuntimeError(
                "Held-out phase absent in training"
            )

        Xtrain = np.stack([r["x"] for r in train])
        Xtest = np.stack([r["x"] for r in test])

        # Geometric baseline: typical final physical
        # position for the selected primitive.
        train_endpoints = np.stack([
            means[r["phase"]]["endpoint"]
            for r in train
        ])

        train_residual = np.stack([
            (r["true_after"] - endpoint) * 100.0
            for r, endpoint in zip(
                train, train_endpoints
            )
        ])

        # Residual learned from pre-action geometry.
        model = fit_ridge(
            Xtrain, train_residual,
            alpha=100.0,
        )

        residual_predictions = (
            predict_ridge(model, Xtest) / 100.0
        )

        for i, r in enumerate(test):
            mean = means[r["phase"]]

            # All models start from the same observed
            # pre-action state, not privileged p0.
            no_motion = r["visual_before"]

            phase_delta = (
                r["visual_before"] + mean["delta"]
            )

            endpoint = mean["endpoint"]

            learned = (
                endpoint + residual_predictions[i]
            )

            choices = {
                "no_motion": no_motion,
                "phase_mean": phase_delta,
                "geometry_endpoint": endpoint,
                "geometry_residual": learned,
            }

            for name, predicted in choices.items():
                predictions.append({
                    "scene": held_scene,
                    "phase": r["phase"],
                    "source": r["path"],
                    "model": name,
                    "actual_next_xyz_m":
                        r["true_after"].tolist(),
                    "predicted_next_xyz_m":
                        predicted.tolist(),
                    "next_position_error_cm": float(
                        100 * np.linalg.norm(
                            predicted - r["true_after"]
                        )
                    ),
                    "duration_error_steps": float(
                        abs(
                            np.expm1(mean["log_duration"])
                            - r["duration"]
                        )
                    ),
                    "ambiguous_before": r["ambiguous"],
                    "stereo_residual_mm": r["residual_mm"],
                })

    models = (
        "no_motion",
        "phase_mean",
        "geometry_endpoint",
        "geometry_residual",
    )

    print("\n========== SCENE-AVERAGED LOSO ==========")

    summary = {}

    for name in models:
        per_scene_position = []
        per_scene_duration = []

        for scene in scenes:
            subset = [
                r for r in predictions
                if r["scene"] == scene
                and r["model"] == name
            ]

            per_scene_position.append(
                np.mean([
                    r["next_position_error_cm"]
                    for r in subset
                ])
            )
            per_scene_duration.append(
                np.mean([
                    r["duration_error_steps"]
                    for r in subset
                ])
            )

        position = float(
            np.mean(per_scene_position)
        )
        duration = float(
            np.mean(per_scene_duration)
        )

        summary[name] = {
            "position_error_cm": position,
            "duration_error_steps": duration,
        }

        print(
            f"{name:>19}: "
            f"next_position={position:.2f} cm "
            f"duration={duration:.1f} steps"
        )

    OUTPUT.write_text(json.dumps({
        "method": "leave_one_scene_out",
        "input": "pre_action_stereo_and_proprio",
        "targets": "offline_physical_next_position",
        "records": len(records),
        "scenes": scenes,
        "summary": summary,
        "predictions": predictions,
        "limitations": [
            "Five independent labeled scenes only",
            "Metadata-assisted target color association",
            "Wrist proprioception used offline",
            "Phase endpoint represents mean training endpoint",
            "No future observation used in predictions",
            "No counterfactual planning demonstrated",
        ],
    }, indent=2))

    print("\n[SAVED]", OUTPUT)


if __name__ == "__main__":
    run()
