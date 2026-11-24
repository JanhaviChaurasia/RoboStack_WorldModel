"""Index existing phase transitions for object-centric world-model research.

Does not train a model.
Does not execute the simulator.
Does not modify existing experiments.

Physical labels are acknowledged only where explicitly recorded.
Scene-disjoint splits and repeated-execution detection are enforced.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOTS = [
    Path("experiments/world_model_transfer"),
    Path("experiments/phase_world_model"),
]

DEFAULT_OUT = Path(
    "experiments/phase_world_model/learning_data"
)

ALIASES = {
    "rgb_before": (
        "rgb_before", "before_rgb", "initial_rgb",
        "start_rgb", "obs_before",
    ),
    "rgb_after": (
        "rgb_after", "after_rgb", "final_rgb",
        "end_rgb", "obs_after",
    ),
    "proprio_before": (
        "proprio_before", "before_proprio",
        "initial_proprio",
    ),
    "proprio_after": (
        "proprio_after", "after_proprio",
        "final_proprio",
    ),
    "actions": (
        "actions", "executed_actions", "action_sequence",
    ),
}

PHASE_NAMES = (
    "first_target_selection",
    "first_pickup",
    "first_transport",
    "first_layer_release",
    "second_target_selection",
    "second_pickup",
    "second_transport",
    "target_selection",
    "pickup",
    "clearance",
    "transport",
    "lower_to_support",
    "stationary_release",
)


def scene_from_path(path):
    text = path.as_posix()

    patterns = (
        r"scene[_-]?(\d{5,})",
        r"/scenes/(\d{5,})(?:/|$)",
        r"/(\d{5,})/phase_transitions/",
    )

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))

    return None


def phase_from_path(path):
    stem = path.stem.lower()

    for name in sorted(PHASE_NAMES, key=len, reverse=True):
        if stem == name or stem.endswith("_" + name):
            return name

    return None


def field_key(keys, aliases):
    for name in aliases:
        if name in keys:
            return name
    return None


def digest_array(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def inspect_npz(path):
    record = {
        "path": path.as_posix(),
        "scene": scene_from_path(path),
        "phase": phase_from_path(path),
        "kind": "phase_transition",
        "schema": {},
        "fields": {},
        "missing": [],
        "readable": False,
        "observation_transition": False,
        "action_conditioned_transition": False,
        "physical_state_supervision": False,
        "terminal_score_supervision": False,
        "duplicate_of": None,
    }

    try:
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)

            record["schema"] = {
                key: {
                    "shape": list(data[key].shape),
                    "dtype": str(data[key].dtype),
                }
                for key in keys
            }

            for role, aliases in ALIASES.items():
                key = field_key(keys, aliases)
                record["fields"][role] = key

                if key is None:
                    record["missing"].append(role)

            before_key = record["fields"]["rgb_before"]
            after_key = record["fields"]["rgb_after"]
            actions_key = record["fields"]["actions"]

            if before_key is not None and after_key is not None:
                before = data[before_key]
                after = data[after_key]

                record["observation_transition"] = (
                    before.ndim == 3
                    and after.ndim == 3
                    and before.shape == after.shape
                    and before.shape[-1] == 3
                )

            if actions_key is not None:
                actions = data[actions_key]
                record["action_count"] = (
                    int(actions.shape[0])
                    if actions.ndim >= 1 else 0
                )
                record["valid_action_shape"] = (
                    actions.ndim == 2
                    and actions.shape[1] == 25
                )
            else:
                record["action_count"] = None
                record["valid_action_shape"] = False

            record["action_conditioned_transition"] = (
                record["observation_transition"]
                and record["valid_action_shape"]
            )

            if record["action_conditioned_transition"]:
                fingerprint = hashlib.sha256()

                for key in (
                    before_key, after_key, actions_key
                ):
                    fingerprint.update(
                        digest_array(data[key]).encode()
                    )

                record["execution_fingerprint"] = (
                    fingerprint.hexdigest()
                )

            physical_keys = (
                "physical_before", "physical_after"
            )
            record["physical_state_supervision"] = all(
                key in keys for key in physical_keys
            )

            if record["physical_state_supervision"]:
                try:
                    physical_before = json.loads(
                        data["physical_before"].item()
                    )
                    physical_after = json.loads(
                        data["physical_after"].item()
                    )
                    assert len(
                        physical_before["object_pose"]
                    ) == len(physical_after["object_pose"]) == 4
                except Exception as exc:
                    record["physical_state_supervision"] = False
                    record["physical_label_error"] = repr(exc)

            record["readable"] = True

    except Exception as exc:
        record["read_error"] = repr(exc)

    return record


def inspect_branch_result(path):
    try:
        result = json.loads(path.read_text())
    except Exception as exc:
        return {
            "path": path.as_posix(),
            "readable": False,
            "error": repr(exc),
        }

    physical_initial = result.get("physical_initial")
    physical_after = result.get("physical_after_primitive")
    physical_final = result.get("physical_final")

    complete_physical = all(
        isinstance(x, dict) and "object_pose" in x
        for x in (
            physical_initial,
            physical_after,
            physical_final,
        )
    )

    return {
        "path": path.as_posix(),
        "scene": scene_from_path(path),
        "branch": result.get("branch"),
        "initial_step": result.get("initial_step"),
        "initial_rgb_sha256": result.get(
            "initial_rgb_sha256"
        ),
        "target_id": result.get("target_id"),
        "duration_steps": result.get(
            "branch_control_steps"
        ),
        "failure": result.get("failure"),
        "final_stable_height_m": result.get(
            "final_height_m"
        ),
        "physical_state_supervision": complete_physical,
        "physical_initial": (
            physical_initial if complete_physical else None
        ),
        "physical_after": (
            physical_after if complete_physical else None
        ),
        "physical_final": (
            physical_final if complete_physical else None
        ),
        "readable": True,
    }


def split_scenes(scenes):
    """Deterministic grouping by scene, not transition.

    No meaningful evaluation split is made with fewer than
    three independent scenes.
    """
    scenes = sorted(set(scenes))

    if len(scenes) < 3:
        return {scene: "development_only" for scene in scenes}

    def stable_hash(scene):
        return hashlib.sha256(
            f"phase-wm-scene-{scene}".encode()
        ).hexdigest()

    ordered = sorted(scenes, key=stable_hash)

    n = len(ordered)
    n_test = max(1, round(.2 * n))
    n_val = max(1, round(.2 * n))

    if n - n_test - n_val < 1:
        raise ValueError(
            "Not enough independent scenes for splitting"
        )

    split = {}

    for scene in ordered[:n_test]:
        split[scene] = "test"

    for scene in ordered[n_test:n_test + n_val]:
        split[scene] = "validation"

    for scene in ordered[n_test + n_val:]:
        split[scene] = "train"

    return split


def write_jsonl(path, records):
    with path.open("w") as f:
        for record in records:
            f.write(
                json.dumps(record, default=str) + "\n"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    phase_paths = sorted({
        p
        for root in ROOTS
        if root.exists()
        for p in root.rglob("*.npz")
        if "transitions" in p.parts
        or "phases" in p.parts
        or "phase_transitions" in p.parts
    })

    print(
        "[SCAN] Phase NPZ files:", len(phase_paths),
        flush=True,
    )

    transitions = [
        inspect_npz(path) for path in phase_paths
    ]

    # Identify repeated executions without discarding any
    # original file. Duplicates stay visible in the index.
    fingerprints = {}

    for record in transitions:
        fingerprint = record.get("execution_fingerprint")
        scene = record["scene"]

        if fingerprint is None or scene is None:
            continue

        key = (scene, fingerprint)

        if key in fingerprints:
            record["duplicate_of"] = fingerprints[key]
        else:
            fingerprints[key] = record["path"]

    result_paths = sorted({
        p
        for root in ROOTS
        if root.exists()
        for p in root.rglob("result.json")
        if "counterfactual" in p.as_posix()
        or "transport_intervention" in p.as_posix()
    })

    branches = [
        inspect_branch_result(path)
        for path in result_paths
    ]

    scenes = [
        r["scene"]
        for r in transitions + branches
        if r.get("scene") is not None
        and r.get("readable")
    ]

    split = split_scenes(scenes)

    for record in transitions + branches:
        scene = record.get("scene")
        record["split"] = (
            split.get(scene, "unassigned")
        )

    usable_transitions = [
        r for r in transitions
        if r["action_conditioned_transition"]
        and r["scene"] is not None
        and r["duplicate_of"] is None
    ]

    physical_branches = [
        r for r in branches
        if r.get("physical_state_supervision")
        and r.get("scene") is not None
    ]

    phase_counts = Counter(
        r["phase"] or "unknown"
        for r in usable_transitions
    )

    scene_counts = Counter(
        r["scene"] for r in usable_transitions
    )

    failure_counts = Counter(
        str(r["failure"])
        for r in branches
        if r.get("readable")
    )

    summary = {
        "schema_version": 1,
        "source_roots": [
            p.as_posix() for p in ROOTS
        ],
        "phase_files_total": len(transitions),
        "phase_files_readable": sum(
            r["readable"] for r in transitions
        ),
        "observation_transitions": sum(
            r["observation_transition"]
            for r in transitions
        ),
        "action_conditioned_transitions": sum(
            r["action_conditioned_transition"]
            for r in transitions
        ),
        "usable_unique_action_transitions": len(
            usable_transitions
        ),
        "unique_physical_action_transitions": sum(
            r["physical_state_supervision"]
            for r in usable_transitions
        ),
        "physical_labeled_scenes": sorted({
            r["scene"] for r in usable_transitions
            if r["physical_state_supervision"]
        }),
        "duplicate_executions": sum(
            r["duplicate_of"] is not None
            for r in transitions
        ),
        "missing_scene_identity": sum(
            r["scene"] is None
            for r in transitions
        ),
        "branch_result_files": len(branches),
        "complete_physical_branch_labels": len(
            physical_branches
        ),
        "independent_scene_count": len(split),
        "scene_splits": {
            str(k): v for k, v in split.items()
        },
        "phase_counts": dict(phase_counts),
        "scene_transition_counts": {
            str(k): v for k, v in scene_counts.items()
        },
        "failure_counts": dict(failure_counts),
        "physical_branch_scenes": sorted({
            r["scene"] for r in physical_branches
        }),
        "warnings": [
            "Offline proprioception does not automatically "
            "satisfy the Planning Track RGB-only interface.",
            "Physical labels at branch boundaries are not "
            "automatically physical labels for each phase.",
            "Metadata-assisted object association is not "
            "submission-compatible visual perception.",
            "Repeated execution records are not "
            "independent counterfactual scenes.",
            "Train/validation/test splitting is by scene.",
        ],
    }

    write_jsonl(
        args.out / "phase_index.jsonl",
        transitions,
    )
    write_jsonl(
        args.out / "branch_index.jsonl",
        branches,
    )

    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== SUPERVISION AUDIT ==========")

    for key in (
        "phase_files_total",
        "phase_files_readable",
        "observation_transitions",
        "action_conditioned_transitions",
        "usable_unique_action_transitions",
        "duplicate_executions",
        "missing_scene_identity",
        "branch_result_files",
        "complete_physical_branch_labels",
        "independent_scene_count",
    ):
        print(f"{key}: {summary[key]}")

    print("\n========== PHASE COVERAGE ==========")
    for phase, count in sorted(phase_counts.items()):
        print(f"{phase:30s} {count}")

    print("\n========== SCENE COVERAGE ==========")
    for scene, count in sorted(scene_counts.items()):
        print(
            f"{scene}: {count} transitions "
            f"split={split[scene]}"
        )

    print("\n========== BRANCH OUTCOMES ==========")
    for failure, count in sorted(failure_counts.items()):
        print(f"{failure}: {count}")

    if transitions:
        print("\n========== OBSERVED NPZ SCHEMA ==========")
        schemas = Counter(
            tuple(sorted(r["schema"].keys()))
            for r in transitions if r["readable"]
        )

        for fields, count in schemas.most_common(5):
            print(
                f"{count} files: {', '.join(fields)}"
            )

    print("\n[SAVED]", args.out / "summary.json")
    print("[SAVED]", args.out / "phase_index.jsonl")
    print("[SAVED]", args.out / "branch_index.jsonl")

    if len(usable_transitions) == 0:
        print(
            "\n[BLOCKED] No phase records satisfy the "
            "current action-conditioned schema. "
            "Inspect observed keys before modeling."
        )

    elif len(split) < 3:
        print(
            "\n[BLOCKED] Too few independent scenes "
            "for meaningful held-out evaluation."
        )

    else:
        print(
            "\n[READY FOR NEXT CHECK] "
            "Evaluate action/outcome diversity."
        )


if __name__ == "__main__":
    main()
