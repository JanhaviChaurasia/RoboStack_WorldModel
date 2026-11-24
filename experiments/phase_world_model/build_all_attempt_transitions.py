"""Build state-action-outcome data from validated passive audits.

Inputs: pre-action RGB observations, planner belief, selected action.
Targets: execution outcomes and counterfactual hands-off support.

No privileged physical labels are included in model input features.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection/all_attempts"
)
OUT = ROOT / "physical_transitions_all_attempts.jsonl"

rows = []
counts = Counter()
episodes = 0

for first in range(4):
    folder = ROOT / f"first_{first}"

    for audit_path in sorted(folder.glob("support_audit_*.json")):
        audit = json.loads(audit_path.read_text())
        seed = int(audit["scene"])

        episode = json.loads(
            (folder / f"scene_{seed}.json").read_text()
        )

        assert audit["run_error"] is None
        assert len(audit["transitions"]) == len(
            episode["layers"]
        )

        episodes += 1

        by_layer = {
            int(t["layer"]): t
            for t in audit["transitions"]
        }

        previous_physical_ids = set()
        previous_physical_height = 0.0
        previous_known = True

        for index, layer in enumerate(episode["layers"]):
            decision = episode["decisions"][index]
            layer_number = int(layer["layer"])
            object_id = int(layer["object_id"])
            audit_row = by_layer[layer_number]

            assert int(decision["chosen_id"]) == object_id
            assert int(audit_row["attempted_object_id"]) == object_id

            candidate = next(
                c for c in decision["candidate_observations"]
                if int(c["object_id"]) == object_id
            )

            before_ids = (
                sorted(previous_physical_ids)
                if previous_known else None
            )
            before_height = (
                previous_physical_height
                if previous_known else None
            )

            physical_valid = (
                previous_known
                and bool(audit_row["valid"])
            )

            row = {
                "scene": seed,
                "forced_first_object": first,
                "layer": layer_number,
                "attempted_object_id": object_id,

                "input": {
                    "observed_xyz": candidate["xyz"],
                    "stereo_residual_m":
                        candidate["stereo_residual_m"],
                    "size_m": candidate["size_m"],
                    "color": candidate["color"],
                    "provisional_stack_ids":
                        decision["provisional_stack"],
                    "support_height_estimate_m":
                        decision["support_height_m"],
                    "remaining_steps":
                        decision["remaining"],
                    "layer": layer_number,
                },

                "execution_target": {
                    "pickup_completed":
                        bool(layer["pickup"]),
                    "transport_completed":
                        bool(layer["transport"]),
                    "placement_completed":
                        bool(layer["placement"]),
                    "withdrawal_completed":
                        bool(layer["withdrawal"]),
                    "controller_failure":
                        layer["failure"],
                    "phase_steps":
                        layer["phase_steps"],
                    "total_steps":
                        int(layer["end_step"])
                        - int(layer["start_step"]),
                },

                "physical_target": {
                    "valid": physical_valid,
                    "label_type":
                        "counterfactual_hands_off_if_stopped",
                    "before_supported_ids": before_ids,
                    "before_height_m": before_height,
                },

                "controller_config":
                    episode["controller_config"],
            }

            physical = row["physical_target"]

            if physical_valid:
                after_ids = set(
                    audit_row["supported_ids_if_stopped"]
                )
                after_height = float(
                    audit_row["stable_height_m_if_stopped"]
                )

                added = after_ids - previous_physical_ids
                lost = previous_physical_ids - after_ids

                if lost:
                    outcome_class = "support_loss"
                elif object_id in added:
                    outcome_class = "successful_addition"
                else:
                    outcome_class = "no_addition"

                physical.update({
                    "after_supported_ids":
                        sorted(after_ids),
                    "after_height_m": after_height,
                    "added_ids": sorted(added),
                    "lost_ids": sorted(lost),
                    "attempted_object_supported":
                        object_id in after_ids,
                    "height_delta_m":
                        after_height - previous_physical_height,
                    "outcome_class": outcome_class,
                })

                previous_physical_ids = after_ids
                previous_physical_height = after_height
                counts[outcome_class] += 1

            else:
                counts["unlabeled"] += 1
                previous_known = False

            rows.append(row)

assert episodes == 12, f"Expected 12 episodes, got {episodes}"
assert len(rows) == 35, f"Expected 35 attempts, got {len(rows)}"
assert sum(
    r["physical_target"]["valid"] for r in rows
) == 31, "Expected 31 valid physical transitions"

# Confirm all episodes use the same recorded execution configuration.
configs = {
    json.dumps(r["controller_config"], sort_keys=True)
    for r in rows
}
assert len(configs) == 1, (
    "Mixed controller configurations in training dataset"
)

OUT.write_text(
    "".join(json.dumps(r) + "\n" for r in rows)
)

print("[SAVED]", OUT)
print("Episodes:", episodes)
print("Attempted transitions:", len(rows))
print("Physical labels:", sum(
    r["physical_target"]["valid"] for r in rows
))
print("Outcome distribution:", dict(counts))
print("Scene IDs:", sorted({r["scene"] for r in rows}))

print("\n=== LABELED FAILURE TRANSITIONS ===")
for r in rows:
    target = r["physical_target"]
    execution = r["execution_target"]

    if not target["valid"]:
        continue

    if (
        execution["controller_failure"] is not None
        or target["outcome_class"] != "successful_addition"
    ):
        print(
            f"scene={r['scene']} "
            f"first={r['forced_first_object']} "
            f"layer={r['layer']} "
            f"action={r['attempted_object_id']} "
            f"before={target['before_supported_ids']} "
            f"after={target['after_supported_ids']} "
            f"delta_cm={100*target['height_delta_m']:+.3f} "
            f"class={target['outcome_class']} "
            f"failure={execution['controller_failure']}"
        )
