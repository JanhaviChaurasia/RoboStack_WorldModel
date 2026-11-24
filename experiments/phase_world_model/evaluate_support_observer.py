"""Offline comparison of RGB support evidence against physical audits.

Ground-truth support labels are used ONLY for evaluation.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path("experiments/phase_world_model/learning_data")

RUNS = [
    ROOT / "visual_support_mpc_validation",
    ROOT / "visual_support_collapse_validation",
    ROOT / "physical_mpc_closed_loop_validation",
    ROOT / "integrated_mpc_independent_evaluation",
]

AUDITS = [
    ROOT / "upper_layer_rgb_collection",
    ROOT / "support_transition_collection",
]

records = []
paired = 0
unpaired = 0
ambiguous = 0

audit_index = {}

for directory in AUDITS:
    if not directory.exists():
        continue

    for path in directory.rglob("support_audit_*.json"):
        data = json.loads(path.read_text())
        scene = data.get("scene")

        if scene is not None:
            audit_index.setdefault(int(scene), []).append(
                (path, data)
            )

seen = set()

for directory in RUNS:
    if not directory.exists():
        continue

    for path in directory.rglob("scene_*.json"):
        try:
            run = json.loads(path.read_text())
        except (ValueError, OSError):
            continue

        if not isinstance(run, dict):
            continue

        scene = run.get("scene")
        layers = run.get("layers", [])

        if scene is None or not layers:
            continue

        key = (
            int(scene),
            tuple(x.get("object_id") for x in layers),
            run.get("planner_mode"),
        )

        if key in seen:
            continue

        seen.add(key)

        candidates = []

        for audit_path, audit in audit_index.get(
            int(scene), []
        ):
            transitions = audit.get("transitions", [])

            if len(transitions) < len(layers):
                continue

            # Require action-prefix agreement.
            if all(
                int(a["attempted_object_id"])
                == int(b["object_id"])
                for a, b in zip(transitions, layers)
            ):
                candidates.append(
                    (audit_path, transitions)
                )

        if len(candidates) != 1:
            if len(candidates) > 1:
                ambiguous += 1
            else:
                unpaired += 1
            continue

        _, transitions = candidates[0]

        for layer, transition in zip(
            layers, transitions
        ):
            if not transition.get("valid", False):
                continue

            observation = layer.get(
                "visual_support_observation", {}
            )

            evidence = observation.get("evidence", {})

            if not evidence:
                continue

            supported = {
                int(x) for x in transition.get(
                    "supported_ids_if_stopped", []
                )
            }

            paired += 1

            for raw_id, item in evidence.items():
                object_id = int(raw_id)
                status = item.get("status", "unknown")

                records.append({
                    "scene": scene,
                    "object": object_id,
                    "prediction": status,
                    "actually_supported":
                        object_id in supported,
                })

counts = Counter(
    (r["prediction"], r["actually_supported"])
    for r in records
)

print("\n=== SUPPORT OBSERVER VALIDATION ===")
print("Paired manipulation boundaries:", paired)
print("Unpaired runs:", unpaired)
print("Ambiguous audit matches:", ambiguous)
print("Object-level observations:", len(records))

print(
    f"\n{'RGB evidence':<30}"
    f"{'Supported':>12}"
    f"{'Unsupported':>14}"
)

for status in (
    "goal_position_observed",
    "ground_displacement_observed",
    "unknown",
):
    print(
        f"{status:<30}"
        f"{counts[status, True]:>12}"
        f"{counts[status, False]:>14}"
    )

goal_correct = counts[
    "goal_position_observed", True
]
goal_total = (
    goal_correct
    + counts["goal_position_observed", False]
)

displaced_correct = counts[
    "ground_displacement_observed", False
]
displaced_total = (
    displaced_correct
    + counts["ground_displacement_observed", True]
)

print("\nGoal-position evidence precision:",
      f"{goal_correct}/{goal_total}")

print("Displacement evidence precision:",
      f"{displaced_correct}/{displaced_total}")

print(
    "Unknown observations:",
    sum(
        count
        for (status, _), count in counts.items()
        if status == "unknown"
    ),
)

if paired == 0:
    print(
        "\n[INSUFFICIENT DATA] No synchronized "
        "visual/audit pairs found."
    )
else:
    print(
        "\n[COMPLETE] Offline evidence comparison."
    )
