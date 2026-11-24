"""Build action-conditioned RGB/physical-transition dataset.

Inputs contain only decision-time observations and beliefs.
Physical support labels are supervision targets, never inputs.

No simulation, model fitting, or controller execution.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection/all_attempts"
)

OUTPUT = ROOT / "rgb_physical_transitions.jsonl"
REPORT = ROOT / "rgb_physical_dataset_report.json"

SCENES = range(100290, 100300)

rows = []
censored = []
skipped = []
unexecuted = []
counts = Counter()


for scene in SCENES:
    for first in range(4):
        branch = ROOT / f"first_{first}"
        episode_path = branch / f"scene_{scene}.json"
        audit_path = branch / f"support_audit_{scene}.json"

        assert audit_path.exists(), audit_path
        audit = json.loads(audit_path.read_text())

        if not episode_path.exists():
            reason = audit.get("run_error", "")

            assert str(reason).startswith(
                "SKIPPED_UNAVAILABLE_OBJECT:"
            ), (scene, first, reason)

            assert not audit.get("transitions")

            skipped.append({
                "scene": scene,
                "forced_first_object": first,
                "reason": reason,
            })
            continue

        assert audit.get("run_error") is None

        episode = json.loads(episode_path.read_text())

        decisions = episode["decisions"]
        layers = episode["layers"]
        transitions = audit["transitions"]

        assert len(decisions) >= len(layers)
        assert len(layers) == len(transitions)

        rgb_dir = (
            branch / "decision_rgb" / f"scene_{scene}"
        )

        assert len(list(rgb_dir.glob("*.npz"))) == len(
            decisions
        )

        # Physical support is reconstructed ONLY from
        # previously measured physical targets.
        previous_ids = set()
        previous_height = 0.0
        previous_valid = True

        for index, decision in enumerate(decisions):
            layer_number = index + 1
            object_id = int(decision["chosen_id"])
            step = int(decision["step"])

            rgb_path = rgb_dir / (
                f"decision_layer{layer_number}_"
                f"step{step}_object{object_id}.npz"
            )

            assert rgb_path.exists(), rgb_path

            with np.load(rgb_path, allow_pickle=False) as f:
                rgb = f["rgb"]
                metadata = json.loads(
                    f["metadata"].item()
                )

                assert rgb.shape == (128, 256, 3)
                assert rgb.dtype == np.uint8

                assert metadata["scene"] == scene
                assert metadata["layer"] == layer_number
                assert metadata["chosen_id"] == object_id
                assert metadata["step"] == step
                assert metadata["candidate_observations"] == (
                    decision["candidate_observations"]
                )

                rgb_hash = hashlib.sha256(
                    rgb.tobytes()
                ).hexdigest()

                assert metadata["rgb_sha256"] == rgb_hash

            candidate = next(
                c for c in decision["candidate_observations"]
                if int(c["object_id"]) == object_id
            )

            common = {
                "scene": scene,
                "forced_first_object": first,
                "layer": layer_number,
                "decision_step": step,
                "attempted_object_id": object_id,
                "rgb_path": str(rgb_path),
                "rgb_sha256": rgb_hash,
            }

            if index >= len(layers):
                unexecuted.append({
                    **common,
                    "reason": episode.get("failure"),
                })
                continue

            layer = layers[index]
            physical = transitions[index]

            assert int(layer["layer"]) == layer_number
            assert int(layer["object_id"]) == object_id
            assert int(
                physical["attempted_object_id"]
            ) == object_id

            assert int(layer["start_step"]) == step
            assert int(physical["step"]) == int(
                layer["end_step"]
            )

            input_data = {
                "rgb_path": str(rgb_path),
                "attempted_object_id": object_id,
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
                "remaining_steps":
                    decision["remaining"],
                "layer": layer_number,
            }

            if not physical.get("valid", False):
                censored.append({
                    **common,
                    "reason": physical.get("skip_reason"),
                    "controller_failure":
                        physical.get("controller_failure"),
                })

                previous_valid = False
                continue

            if not previous_valid:
                # Do not invent the before-support state
                # after an unmeasurable transition.
                censored.append({
                    **common,
                    "reason": "previous_physical_state_unknown",
                })
                continue

            after_ids = set(
                int(i) for i in
                physical["supported_ids_if_stopped"]
            )
            after_height = float(
                physical["stable_height_m_if_stopped"]
            )

            added = after_ids - previous_ids
            lost = previous_ids - after_ids

            if lost:
                outcome_class = "support_loss"
            elif object_id in added:
                outcome_class = "successful_addition"
            else:
                outcome_class = "no_addition"

            target = {
                "before_supported_ids":
                    sorted(previous_ids),
                "after_supported_ids":
                    sorted(after_ids),
                "before_height_m": previous_height,
                "after_height_m": after_height,
                "height_delta_m":
                    after_height - previous_height,
                "added_ids": sorted(added),
                "lost_ids": sorted(lost),
                "outcome_class": outcome_class,
                "duration_steps":
                    int(layer["end_step"])
                    - int(layer["start_step"]),
                "pickup_completed": bool(
                    layer["pickup"]
                ),
                "transport_completed": bool(
                    layer["transport"]
                ),
                "placement_completed": bool(
                    layer["placement"]
                ),
                "withdrawal_completed": bool(
                    layer["withdrawal"]
                ),
                "controller_failure": layer["failure"],
                "label_type": "hands_off_if_stop_now",
            }

            rows.append({
                **common,
                "input": input_data,
                "target": target,
            })

            counts[outcome_class] += 1

            previous_ids = after_ids
            previous_height = after_height


assert len(skipped) == 3, skipped
assert len(unexecuted) == 3, unexecuted
assert len(censored) == 4, censored
assert len(rows) == 73, len(rows)

# Ensure scene-based splits cannot accidentally use
# different first-object branches as independent scenes.
unique_keys = {
    (
        r["scene"],
        r["forced_first_object"],
        r["layer"],
    )
    for r in rows
}
assert len(unique_keys) == len(rows)

report = {
    "scenes": sorted(set(r["scene"] for r in rows)),
    "labeled_attempts": len(rows),
    "outcomes": dict(counts),
    "censored_attempts": censored,
    "unexecuted_decisions": unexecuted,
    "unavailable_first_choices": skipped,
    "input_policy":
        "decision_time_rgb_and_observed_belief_only",
    "label_semantics":
        "counterfactual_hands_off_if_stopped_after_attempt",
    "split_group": "scene",
}

assert not OUTPUT.exists(), f"Refusing overwrite: {OUTPUT}"
assert not REPORT.exists(), f"Refusing overwrite: {REPORT}"

OUTPUT.write_text(
    "".join(json.dumps(r) + "\n" for r in rows)
)

REPORT.write_text(
    json.dumps(report, indent=2)
)

print("========== RGB PHYSICAL DATASET ==========")
print("Scenes:", len(report["scenes"]))
print("Valid transitions:", len(rows))
print("Outcome counts:", dict(counts))
print("Censored:", len(censored))
print("Unexecuted:", len(unexecuted))
print("Unavailable first choices:", len(skipped))

print("\n[SAVED]", OUTPUT)
print("[SAVED]", REPORT)
