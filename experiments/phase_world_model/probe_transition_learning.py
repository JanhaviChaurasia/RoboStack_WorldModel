"""Small-data feasibility probe for learned phase-level dynamics.

Inputs:
  Pre-action RGB summary, pre-action proprio, primitive identity,
  and declared target coordinates when available.

Targets (offline only):
  Physical displacement of selected object and phase duration.

Evaluation:
  Leave-one-scene-out; no physical ground truth enters features.

This is a diagnostic, NOT the final object-centric world model.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path("experiments")
OUT = Path("experiments/phase_world_model/learning_data")
OUT.mkdir(parents=True, exist_ok=True)

PHASES = ("pickup", "transport", "release")


def canonical_phase(name):
    name = str(name).lower()
    if "pickup" in name:
        return "pickup"
    if "transport" in name:
        return "transport"
    if "release" in name:
        return "release"
    return None


def scene_from_path(path):
    import re
    s = path.as_posix()

    patterns = (
        r"/scene(\d{5,})/",
        r"/(\d{5,})/phase_transitions/",
    )
    for pattern in patterns:
        match = re.search(pattern, s)
        if match:
            return int(match.group(1))
    return None


def visual_features(rgb):
    """Compact pre-action image summary; no learned visual encoder."""
    rgb = np.asarray(rgb, dtype=np.float32) / 255.0

    assert rgb.shape == (128, 256, 3)

    # 4x8 spatial grid, preserving coarse image structure.
    grid = rgb.reshape(
        4, 32, 8, 32, 3
    ).mean(axis=(1, 3)).reshape(-1)

    mean = rgb.mean(axis=(0, 1))
    std = rgb.std(axis=(0, 1))

    return np.concatenate([grid, mean, std])


def load_records():
    records = []
    seen = set()

    for path in sorted(ROOT.rglob("*.npz")):
        if "phase_transitions" not in path.parts:
            continue

        scene = scene_from_path(path)
        if scene is None:
            continue

        with np.load(path, allow_pickle=False) as d:
            required = {
                "rgb_before", "rgb_after",
                "actions", "metadata",
                "proprio_before",
                "physical_before", "physical_after",
            }

            if not required.issubset(d.files):
                continue

            meta = json.loads(d["metadata"].item())
            phase = canonical_phase(meta["phase"])

            if phase is None or len(d["actions"]) == 0:
                continue

            params = meta.get("params") or {}
            target = params.get("object_id")

            if target is None:
                continue

            before = json.loads(d["physical_before"].item())
            after = json.loads(d["physical_after"].item())

            p0 = np.asarray(
                before["object_pose"], dtype=float
            )
            p1 = np.asarray(
                after["object_pose"], dtype=float
            )

            target = int(target)

            if (
                p0.shape != p1.shape
                or p0.ndim != 2
                or target < 0
                or target >= len(p0)
                or p0.shape[1] < 3
            ):
                raise ValueError(f"Invalid object pose: {path}")

            # Deduplicate repeated physical executions.
            h = hashlib.sha256()
            for key in ("rgb_before", "rgb_after", "actions"):
                a = np.ascontiguousarray(d[key])
                h.update(str(a.shape).encode())
                h.update(str(a.dtype).encode())
                h.update(a.tobytes())

            fingerprint = (scene, h.hexdigest())

            if fingerprint in seen:
                continue
            seen.add(fingerprint)

            observed = visual_features(d["rgb_before"])

            proprio = np.asarray(
                d["proprio_before"], dtype=np.float32
            ).reshape(-1)

            if len(proprio) < 3:
                raise ValueError(f"Invalid proprio: {path}")

            declared_xyz = params.get("target_xyz")
            has_xyz = declared_xyz is not None

            xyz = (
                np.asarray(declared_xyz, dtype=float).reshape(-1)
                if has_xyz else np.zeros(3)
            )

            if len(xyz) != 3:
                raise ValueError(f"Invalid target_xyz: {path}")

            phase_onehot = np.asarray(
                [float(phase == p) for p in PHASES]
            )

            start_step = int(meta["start_step"])
            duration = int(meta["duration_steps"])

            features = np.concatenate([
                observed,
                proprio[:3],
                phase_onehot,
                xyz,
                np.asarray([
                    float(has_xyz),
                    start_step / 1800.0,
                ]),
            ]).astype(np.float64)

            displacement = (
                p1[target, :3] - p0[target, :3]
            )

            records.append({
                "scene": scene,
                "path": str(path),
                "phase": phase,
                "success": bool(meta["success"]),
                "duration": duration,
                "displacement": displacement,
                "features": features,
                "supported_delta": (
                    len(after["supported_object_ids"])
                    - len(before["supported_object_ids"])
                ),
            })

    return records


def fit_ridge(X, Y, alpha=10.0):
    """Ridge with training-only centering and dual solution."""
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)

    Xc = X - xm
    Yc = Y - ym

    kernel = Xc @ Xc.T
    weights = np.linalg.solve(
        kernel + alpha * np.eye(len(X)),
        Yc,
    )

    return xm, ym, Xc, weights


def predict_ridge(model, X):
    xm, ym, Xc, weights = model
    return (X - xm) @ Xc.T @ weights + ym


def phase_mean_predictions(train, test):
    groups = defaultdict(list)

    for r in train:
        groups[r["phase"]].append(r)

    all_displacements = np.array([
        r["displacement"] for r in train
    ])
    all_durations = np.array([
        r["duration"] for r in train
    ])

    predictions = []

    for r in test:
        group = groups.get(r["phase"], [])

        if group:
            displacement = np.mean(
                [x["displacement"] for x in group],
                axis=0,
            )
            duration = np.mean([
                x["duration"] for x in group
            ])
        else:
            displacement = all_displacements.mean(axis=0)
            duration = all_durations.mean()

        predictions.append(
            np.concatenate([
                displacement,
                [np.log1p(duration)],
            ])
        )

    return np.asarray(predictions)


def main():
    records = load_records()
    scenes = sorted({r["scene"] for r in records})

    print("========== TRANSITION LEARNING DATA ==========")
    print("Records:", len(records))
    print("Scenes:", scenes)
    print("Phases:", dict(Counter(r["phase"] for r in records)))
    print("Failures:", sum(not r["success"] for r in records))
    print(
        "Support additions:",
        sum(r["supported_delta"] > 0 for r in records),
    )

    if len(scenes) < 3:
        raise RuntimeError(
            "Not enough scenes for scene-disjoint evaluation"
        )

    predictions = []

    for held_scene in scenes:
        train = [
            r for r in records if r["scene"] != held_scene
        ]
        test = [
            r for r in records if r["scene"] == held_scene
        ]

        Xtrain = np.stack([r["features"] for r in train])
        Xtest = np.stack([r["features"] for r in test])

        # Log duration allows one shared regression objective.
        Ytrain = np.stack([
            np.concatenate([
                r["displacement"],
                [np.log1p(r["duration"])],
            ])
            for r in train
        ])

        # Scale displacement to centimeters and log duration
        # to comparable numerical magnitudes.
        scale = np.array([100., 100., 100., 1.])

        learned = predict_ridge(
            fit_ridge(Xtrain, Ytrain * scale, alpha=10.0),
            Xtest,
        ) / scale

        empirical = phase_mean_predictions(train, test)

        no_motion = empirical.copy()
        no_motion[:, :3] = 0.0

        for i, r in enumerate(test):
            actual = np.concatenate([
                r["displacement"],
                [np.log1p(r["duration"])],
            ])

            for name, values in (
                ("no_motion", no_motion[i]),
                ("phase_mean", empirical[i]),
                ("visual_ridge", learned[i]),
            ):
                predicted_duration = float(
                    np.expm1(np.clip(values[3], 0, 9))
                )

                predictions.append({
                    "held_out_scene": held_scene,
                    "phase": r["phase"],
                    "source": r["path"],
                    "model": name,
                    "actual_displacement_m": (
                        r["displacement"].tolist()
                    ),
                    "predicted_displacement_m": (
                        values[:3].tolist()
                    ),
                    "displacement_error_m": float(
                        np.linalg.norm(
                            values[:3] - actual[:3]
                        )
                    ),
                    "actual_duration_steps": r["duration"],
                    "predicted_duration_steps": predicted_duration,
                    "duration_abs_error_steps": float(
                        abs(predicted_duration - r["duration"])
                    ),
                })

    print("\n========== LEAVE-ONE-SCENE-OUT ==========")

    for name in ("no_motion", "phase_mean", "visual_ridge"):
        rows = [
            r for r in predictions if r["model"] == name
        ]

        # Each held-out scene receives equal weight.
        displacement_by_scene = []
        duration_by_scene = []

        for scene in scenes:
            selected = [
                r for r in rows if r["held_out_scene"] == scene
            ]
            displacement_by_scene.append(
                np.mean([
                    r["displacement_error_m"]
                    for r in selected
                ])
            )
            duration_by_scene.append(
                np.mean([
                    r["duration_abs_error_steps"]
                    for r in selected
                ])
            )

        print(
            f"{name:>12} | "
            f"object displacement MAE="
            f"{100*np.mean(displacement_by_scene):.2f} cm | "
            f"duration MAE="
            f"{np.mean(duration_by_scene):.1f} steps"
        )

    destination = OUT / "transition_probe_predictions.json"
    destination.write_text(
        json.dumps({
            "method": "leave_one_scene_out",
            "record_count": len(records),
            "scenes": scenes,
            "predictions": predictions,
            "limitations": [
                "Small sample feasibility test only",
                "Coarse RGB features are not object-centric",
                "Proprioception is used as a research input",
                "Physical poses are offline supervision only",
                "No demonstrated counterfactual planning improvement",
            ],
        }, indent=2)
    )

    print("\n[SAVED]", destination)


if __name__ == "__main__":
    main()
