"""Merge validated upper-layer demonstrations with existing RGB data.

The original dataset is not modified.
Offline physical support measurements are targets only.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(
    "experiments/phase_world_model/learning_data"
)

OLD = BASE / (
    "support_transition_collection/all_attempts/"
    "rgb_physical_transitions.jsonl"
)

NEW = BASE / "upper_layer_rgb_collection/all_attempts/first_0"
OUT = BASE / (
    "upper_layer_rgb_collection/"
    "rgb_physical_transitions_combined.jsonl"
)

rows = [
    json.loads(line)
    for line in OLD.read_text().splitlines()
    if line.strip()
]

assert len(rows) == 73

added = []

for scene in (100275, 100289):
    episode = json.loads(
        (NEW / f"scene_{scene}.json").read_text()
    )
    audit = json.loads(
        (NEW / f"support_audit_{scene}.json").read_text()
    )

    assert audit["run_error"] is None

    decisions = episode["decisions"]
    layers = episode["layers"]
    transitions = audit["transitions"]

    assert len(decisions) == len(layers) == len(transitions)

    previous_ids = set()
    previous_height = 0.0

    for i, (decision, layer, physical) in enumerate(
        zip(decisions, layers, transitions), 1
    ):
        obj = int(decision["chosen_id"])
        step = int(decision["step"])

        assert obj == int(layer["object_id"])
        assert obj == int(physical["attempted_object_id"])
        assert int(layer["start_step"]) == step
        assert int(physical["step"]) == int(layer["end_step"])
        assert physical["valid"]

        rgb_path = (
            NEW / "decision_rgb" / f"scene_{scene}"
            / f"decision_layer{i}_step{step}_object{obj}.npz"
        )

        with np.load(rgb_path, allow_pickle=False) as f:
            rgb = f["rgb"]
            metadata = json.loads(f["metadata"].item())

        assert rgb.shape == (128, 256, 3)
        assert rgb.dtype == np.uint8
        assert metadata["scene"] == scene
        assert metadata["layer"] == i
        assert metadata["step"] == step
        assert metadata["chosen_id"] == obj
        assert metadata["candidate_observations"] == (
            decision["candidate_observations"]
        )

        sha = hashlib.sha256(rgb.tobytes()).hexdigest()
        assert sha == metadata["rgb_sha256"]

        candidate = next(
            c for c in decision["candidate_observations"]
            if int(c["object_id"]) == obj
        )

        after_ids = set(
            int(x) for x in physical["supported_ids_if_stopped"]
        )
        after_height = float(
            physical["stable_height_m_if_stopped"]
        )

        added_ids = after_ids - previous_ids
        lost_ids = previous_ids - after_ids

        if lost_ids:
            outcome = "support_loss"
        elif obj in added_ids:
            outcome = "successful_addition"
        else:
            outcome = "no_addition"

        row = {
            "scene": scene,
            "forced_first_object": 0,
            "layer": i,
            "decision_step": step,
            "attempted_object_id": obj,
            "rgb_path": str(rgb_path),
            "rgb_sha256": sha,
            "input": {
                "rgb_path": str(rgb_path),
                "attempted_object_id": obj,
                "candidate_color": candidate["color"],
                "observed_xyz": candidate["xyz"],
                "stereo_residual_m":
                    candidate["stereo_residual_m"],
                "size_m": candidate["size_m"],
                "candidate_observations":
                    decision["candidate_observations"],
                "provisional_stack_ids":
                    decision["provisional_stack"],
                "support_height_estimate_m":
                    decision["support_height_m"],
                "remaining_steps": decision["remaining"],
                "layer": i,
            },
            "target": {
                "before_supported_ids": sorted(previous_ids),
                "after_supported_ids": sorted(after_ids),
                "before_height_m": previous_height,
                "after_height_m": after_height,
                "height_delta_m":
                    after_height - previous_height,
                "added_ids": sorted(added_ids),
                "lost_ids": sorted(lost_ids),
                "outcome_class": outcome,
                "duration_steps": (
                    int(layer["end_step"])
                    - int(layer["start_step"])
                ),
                "pickup_completed": bool(layer["pickup"]),
                "transport_completed": bool(layer["transport"]),
                "placement_completed": bool(layer["placement"]),
                "withdrawal_completed":
                    bool(layer["withdrawal"]),
                "controller_failure": layer["failure"],
                "label_type": "hands_off_if_stop_now",
            },
        }

        added.append(row)
        previous_ids = after_ids
        previous_height = after_height

assert len(added) == 8, len(added)
assert not set(r["scene"] for r in rows) & {
    100275, 100289
}

combined = rows + added

assert len(combined) == 81

if OUT.exists():
    print("[SKIP] Combined dataset already exists:", OUT)
else:
    OUT.write_text(
        "".join(json.dumps(r) + "\n" for r in combined)
    )
    print("[SAVED]", OUT)

print("\n=== COMBINED PHYSICAL WORLD-MODEL DATA ===")
print("Total transitions:", len(combined))
print("Independent scenes:", len({
    r["scene"] for r in combined
}))

depths = {}

for r in combined:
    depth = len(r["target"]["before_supported_ids"])
    depths.setdefault(depth, Counter())
    depths[depth][r["target"]["outcome_class"]] += 1

for depth in sorted(depths):
    print(
        f"Depth {depth}:",
        dict(depths[depth]),
        "total=", sum(depths[depth].values())
    )

print("\n=== NEW UPPER-LAYER TRANSITIONS ===")

for r in added:
    if r["layer"] >= 3:
        print(
            f"scene={r['scene']}",
            f"layer={r['layer']}",
            f"object={r['attempted_object_id']}",
            f"before={r['target']['before_supported_ids']}",
            f"after={r['target']['after_supported_ids']}",
            f"outcome={r['target']['outcome_class']}"
        )
