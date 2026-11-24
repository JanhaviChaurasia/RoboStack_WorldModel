import json
from collections import Counter
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection"
)
OUT = ROOT / "physical_transitions.jsonl"

rows = []
counts = Counter()

for first in range(4):
    folder = ROOT / f"first_{first}"

    for audit_path in sorted(folder.glob("support_audit_*.json")):
        audit = json.loads(audit_path.read_text())
        seed = int(audit["scene"])

        episode_path = folder / f"scene_{seed}.json"
        episode = json.loads(episode_path.read_text())

        # Each layer corresponds to one pre-action decision.
        decisions = episode["decisions"]
        layers = episode["layers"]

        # These are measured hands-off support states,
        # never the controller's provisional stack.
        previous_ids = set()
        previous_height = 0.0
        previous_state_known = True

        by_layer = {
            int(x["layer"]): x
            for x in audit["transitions"]
            if x["valid"]
        }

        for layer_record in layers:
            layer = int(layer_record["layer"])
            idx = layer - 1

            if idx >= len(decisions):
                raise RuntimeError(
                    f"Missing decision: {seed}/{first}/{layer}"
                )

            decision = decisions[idx]
            object_id = int(layer_record["object_id"])

            assert int(decision["chosen_id"]) == object_id

            candidates = {
                int(x["object_id"]): x
                for x in decision["candidate_observations"]
            }

            selected = candidates[object_id]
            label = by_layer.get(layer)

            # Once an outcome is unobserved, we cannot
            # infer the next physical support state.
            valid_transition = (
                previous_state_known and label is not None
            )

            row = {
                "scene": seed,
                "forced_first_object": first,
                "layer": layer,
                "attempted_object_id": object_id,
                "before_supported_ids": (
                    sorted(previous_ids)
                    if previous_state_known else None
                ),
                "before_height_m": (
                    previous_height
                    if previous_state_known else None
                ),
                "observed_xyz": selected["xyz"],
                "stereo_residual_m":
                    selected["stereo_residual_m"],
                "size_m": selected["size_m"],
                "support_height_estimate_m":
                    decision["support_height_m"],
                "remaining_steps": decision["remaining"],
                "pickup_completed":
                    bool(layer_record["pickup"]),
                "transport_completed":
                    bool(layer_record["transport"]),
                "placement_completed":
                    bool(layer_record["placement"]),
                "controller_failure":
                    layer_record["failure"],
                "phase_steps":
                    layer_record["phase_steps"],
                "physical_outcome_valid":
                    valid_transition,
                "label_type":
                    "counterfactual_hands_off_if_stopped",
            }

            if valid_transition:
                after_ids = set(
                    label["supported_ids_if_stopped"]
                )
                after_height = float(
                    label["stable_height_m_if_stopped"]
                )

                added = sorted(after_ids - previous_ids)
                lost = sorted(previous_ids - after_ids)
                delta = after_height - previous_height

                if lost:
                    outcome_class = "support_loss"
                elif object_id in added:
                    outcome_class = "successful_addition"
                else:
                    outcome_class = "no_addition"

                row.update({
                    "after_supported_ids":
                        sorted(after_ids),
                    "after_height_m": after_height,
                    "added_ids": added,
                    "lost_ids": lost,
                    "attempted_object_supported":
                        object_id in after_ids,
                    "height_delta_m": delta,
                    "outcome_class": outcome_class,
                })

                previous_ids = after_ids
                previous_height = after_height
                counts[outcome_class] += 1
            else:
                counts["unlabeled_attempts"] += 1
                # A failed placement or transport may
                # change physical support. We do not
                # silently assume the stack stayed intact.
                previous_state_known = False

            rows.append(row)

OUT.write_text(
    "".join(json.dumps(row) + "\n" for row in rows)
)

print("[SAVED]", OUT)
print("Total attempted layers:", len(rows))
print("Labeled physical transitions:",
      sum(x["physical_outcome_valid"] for x in rows))
print("Outcome classes:", dict(counts))
print("Scenes:", sorted(set(x["scene"] for x in rows)))

print("\n=== PHYSICAL TRANSITIONS ===")
for row in rows:
    if not row["physical_outcome_valid"]:
        continue
    print(
        f"scene={row['scene']} "
        f"first={row['forced_first_object']} "
        f"layer={row['layer']} "
        f"action={row['attempted_object_id']} "
        f"before={row['before_supported_ids']} "
        f"after={row['after_supported_ids']} "
        f"delta_cm={100*row['height_delta_m']:+.3f} "
        f"class={row['outcome_class']}"
    )
