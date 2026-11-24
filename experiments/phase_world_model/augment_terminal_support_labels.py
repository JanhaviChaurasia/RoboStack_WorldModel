"""Add official final support labels for terminal failed actions.

No simulation or controller execution.
Existing completed-placement fork labels are preserved.
"""
import ast
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "support_transition_collection"
)

source = ROOT / "physical_transitions.jsonl"
output = ROOT / "physical_transitions_complete.jsonl"

rows = [
    json.loads(line)
    for line in source.read_text().splitlines()
    if line.strip()
]

groups = defaultdict(list)

for row in rows:
    groups[
        (int(row["scene"]), int(row["forced_first_object"]))
    ].append(row)


def parse_ids(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return sorted(int(v) for v in value)


def apply_label(row, before, before_height, after, after_height):
    before = set(before)
    after = set(after)

    added = sorted(after - before)
    lost = sorted(before - after)

    if lost:
        outcome = "support_loss"
    elif row["attempted_object_id"] in added:
        outcome = "successful_addition"
    else:
        outcome = "no_addition"

    row.update({
        "before_supported_ids": sorted(before),
        "before_height_m": float(before_height),
        "after_supported_ids": sorted(after),
        "after_height_m": float(after_height),
        "added_ids": added,
        "lost_ids": lost,
        "attempted_object_supported":
            row["attempted_object_id"] in after,
        "height_delta_m": float(after_height - before_height),
        "outcome_class": outcome,
        "physical_outcome_valid": True,
    })


recovered = 0

for (scene, first), group in sorted(groups.items()):
    group.sort(key=lambda r: r["layer"])

    episode_path = (
        ROOT / f"first_{first}" / f"scene_{scene}.json"
    )
    episode = json.loads(episode_path.read_text())

    last = group[-1]

    # The official final outcome describes the physical
    # result of the last attempted action, including failure.
    if last["physical_outcome_valid"]:
        continue

    if len(group) == 1:
        before = []
        before_height = 0.0
    else:
        previous = group[-2]

        if not previous["physical_outcome_valid"]:
            print("[SKIP] Unknown preceding physical state:",
                  scene, first)
            continue

        before = previous["after_supported_ids"]
        before_height = previous["after_height_m"]

    final = episode["finalized_outcome"]
    after = parse_ids(final["scored_objects"])
    after_height = float(final["final_stable_height_m"])

    # Check that the last recorded attempted action is
    # also the terminal action of the episode.
    final_step = int(episode["final_step"])
    last_layer = episode["layers"][-1]

    if int(last_layer["layer"]) != int(last["layer"]):
        print("[SKIP] Last layer mismatch:", scene, first)
        continue

    if int(last_layer["end_step"]) != final_step:
        print("[SKIP] Steps after last recorded action:",
              scene, first)
        continue

    apply_label(
        last, before, before_height, after, after_height
    )

    last["label_type"] = "official_terminal_hands_off"
    last["physical_label_source"] = "finalized_outcome"

    recovered += 1

    print(
        f"[RECOVERED] scene={scene} first={first} "
        f"layer={last['layer']} "
        f"action={last['attempted_object_id']} "
        f"before={before} after={after} "
        f"delta_cm={100*last['height_delta_m']:+.3f} "
        f"class={last['outcome_class']} "
        f"failure={last['controller_failure']}"
    )

all_rows = [
    row
    for key in sorted(groups)
    for row in groups[key]
]

output.write_text(
    "".join(json.dumps(row) + "\n" for row in all_rows)
)

valid = [r for r in all_rows if r["physical_outcome_valid"]]

print("\n=== SUMMARY ===")
print("Recovered terminal labels:", recovered)
print("Attempted actions:", len(all_rows))
print("Physically labeled:", len(valid))
print("Unlabeled:", len(all_rows) - len(valid))
print("Outcome classes:",
      dict(Counter(r["outcome_class"] for r in valid)))
print("Saved:", output)
