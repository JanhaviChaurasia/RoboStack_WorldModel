"""Audit pre-transport risk signals without training a classifier.

No post-action information enters the features.
Physical labels and controller outcomes are used only for evaluation.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.phase_world_model.validate_stereo_state import (
    load_calibration,
    detect_stereo,
)
from experiments.phase_world_model.goal_transport_confirmation import (
    goal_for_scene,
)


BASE = Path("experiments/phase_world_model")
DATA = BASE / "learning_data/outcome_model/transitions.jsonl"
OUT = BASE / "learning_data/transport_risk_audit.csv"


def main():
    rows = [
        json.loads(line)
        for line in DATA.read_text().splitlines()
        if line.strip()
    ]

    calibration = load_calibration()

    # Recover color identity from recorded pre-action
    # controller metadata, not physical poses.
    colors = {}

    for row in rows:
        params = row["input"]["parameters"]
        if "color" in params and "object_id" in params:
            key = (
                row["scene"],
                int(params["object_id"]),
            )
            color = str(params["color"])

            if key in colors:
                assert colors[key] == color
            colors[key] = color

    results = []

    for row in rows:
        if row["input"]["phase"] != "transport":
            continue

        scene = row["scene"]
        params = row["input"]["parameters"]
        target = int(params["object_id"])

        color = colors.get((scene, target))
        if color is None:
            raise RuntimeError(
                f"Missing color: scene={scene}, target={target}"
            )

        with np.load(
            row["input"]["initial_observation_file"],
            allow_pickle=False,
        ) as d:
            rgb = d["rgb_before"]
            wrist = np.asarray(
                d["proprio_before"], dtype=float
            ).reshape(-1)[:3]

        candidates, view_counts = detect_stereo(
            rgb, color, calibration
        )

        goal = goal_for_scene(scene)

        if candidates:
            selected = candidates[0]
            xyz = np.asarray(selected["xyz"], dtype=float)
            residual_mm = 1000 * selected["residual_m"]

            distance = float(
                np.linalg.norm(goal - xyz[:2])
            )
            hand_distance = float(
                np.linalg.norm(xyz - wrist)
            )
            z = float(xyz[2])
        else:
            residual_mm = None
            distance = None
            hand_distance = None
            z = None

        results.append({
            "scene": scene,
            "split": row["split"],
            "raw_phase": row["input"]["raw_phase"],
            "outcome": row["label"]["outcome"],
            "failure_reason": row["label"]["controller_reason"],
            "target_color": color,
            "stereo_available": int(bool(candidates)),
            "stereo_residual_mm": residual_mm,
            "candidate_count": len(candidates),
            "front_components": view_counts[0],
            "side_components": view_counts[1],
            "distance_to_goal_m": distance,
            "object_z_m": z,
            "object_to_wrist_m": hand_distance,
            "remaining_steps": row["input"]["remaining_steps"],
            "duration_steps": row["label"]["duration_steps"],
        })

    assert len(results) == 15, (
        f"Expected 15 transport records; got {len(results)}"
    )

    assert len({
        (r["scene"], r["raw_phase"])
        for r in results
    }) == len(results)

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )
        writer.writeheader()
        writer.writerows(results)

    print("========== PRE-TRANSPORT RISK AUDIT ==========")

    for r in results:
        print(
            f"scene={r['scene']} "
            f"split={r['split']:<12} "
            f"phase={r['raw_phase']:<17} "
            f"outcome={r['outcome']:<20} "
            f"residual_mm={r['stereo_residual_mm']} "
            f"candidates={r['candidate_count']} "
            f"goal_distance_m={r['distance_to_goal_m']} "
            f"hand_distance_m={r['object_to_wrist_m']} "
            f"reason={r['failure_reason']}"
        )

    print("\n========== GROUP COMPARISON ==========")

    features = (
        "stereo_residual_mm",
        "candidate_count",
        "distance_to_goal_m",
        "object_z_m",
        "object_to_wrist_m",
        "remaining_steps",
    )

    groups = defaultdict(list)

    for r in results:
        groups[r["outcome"]].append(r)

    for outcome, group in sorted(groups.items()):
        print(f"\n{outcome}: n={len(group)}")

        for feature in features:
            values = [
                float(r[feature])
                for r in group
                if r[feature] is not None
            ]

            if values:
                print(
                    f"  {feature}: "
                    f"median={np.median(values):.4f} "
                    f"range=[{min(values):.4f}, "
                    f"{max(values):.4f}] "
                    f"observed={len(values)}/{len(group)}"
                )

    print("\n[SAVED]", OUT)
    print(
        "[NOTE] Descriptive audit only; "
        "no threshold fitted and no predictor evaluated."
    )


if __name__ == "__main__":
    main()
