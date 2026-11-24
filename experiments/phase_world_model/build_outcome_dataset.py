"""Outcome-aware phase transition dataset.

Original controller and recordings are untouched.

Development scenes: 100221, 100222, 100225, 100228, 100231.
Confirmation scenes: 100164, 100223, 100226, 100227,
                     100229, 100230.

Inputs and offline labels are explicitly separated.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


BASE = Path("experiments/phase_world_model")

SOURCES = (
    BASE / "physical_training_scenes",
    BASE / "physical_label_validation/on",
    BASE / "independent_scenes",
)

DEV = {100221, 100222, 100225, 100228, 100231}
CONFIRM = {100164, 100223, 100226, 100227, 100229, 100230}

OUT = BASE / "learning_data/outcome_model"
OUT.mkdir(parents=True, exist_ok=True)

OBSERVATION_REASONS = {
    "tracking_lost",
    "raised_rgb_missing",
    "poor_reference_quality",
    "prefix_tracking_lost",
    "possible_slip",
}

PHASES = ("pickup", "transport", "release")


def canonical_phase(name):
    for phase in PHASES:
        if phase in name:
            return phase
    return None


def decode_json(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        value = value.decode()
    return json.loads(value)


def fingerprint(data):
    h = hashlib.sha256()
    for key in ("rgb_before", "rgb_after", "actions"):
        a = np.ascontiguousarray(data[key])
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def classify_outcome(meta):
    if bool(meta["success"]):
        return "completed"

    reason = str(meta.get("reason") or "unknown")

    if reason in OBSERVATION_REASONS:
        return "observation_failure"

    return "other_failure"


def process(path):
    scene = int(path.parent.parent.name)

    if scene in DEV:
        split = "development"
    elif scene in CONFIRM:
        split = "confirmation"
    else:
        raise ValueError(f"Unexpected scene: {scene}")

    with np.load(path, allow_pickle=False) as d:
        required = {
            "metadata", "rgb_before", "rgb_after",
            "proprio_before", "proprio_after", "actions",
            "physical_before", "physical_after",
        }

        if not required.issubset(d.files):
            raise RuntimeError(f"Missing fields: {path}")

        meta = decode_json(d["metadata"])
        before = decode_json(d["physical_before"])
        after = decode_json(d["physical_after"])

        actions = np.asarray(d["actions"])
        duration = int(meta["duration_steps"])

        assert actions.shape == (duration, 25), path
        assert duration == (
            int(meta["end_step"]) - int(meta["start_step"])
        )

        phase = canonical_phase(meta["phase"])
        params = meta.get("params") or {}

        # Preserve zero-step selection records separately.
        if phase is None or duration == 0:
            return None, {
                "scene": scene,
                "phase": meta["phase"],
                "duration": duration,
                "success": bool(meta["success"]),
                "reason": meta.get("reason"),
                "path": str(path),
            }

        target = params.get("object_id")

        if target is None:
            raise RuntimeError(
                f"No selected target identity: {path}"
            )

        target = int(target)

        p0 = np.asarray(
            before["object_pose"], dtype=np.float64
        )
        p1 = np.asarray(
            after["object_pose"], dtype=np.float64
        )

        assert p0.shape == p1.shape
        assert p0.ndim == 2 and p0.shape[1] >= 3
        assert 0 <= target < len(p0)

        delta = p1[target, :3] - p0[target, :3]

        support_before = set(
            map(int, before["supported_object_ids"])
        )
        support_after = set(
            map(int, after["supported_object_ids"])
        )

        inputs = {
            "phase": phase,
            "raw_phase": meta["phase"],
            "parameters": params,
            "start_step": int(meta["start_step"]),
            "remaining_steps": max(
                0, 1800 - int(meta["start_step"])
            ),
            "initial_observation_file": str(path),
            "available_observation_fields": [
                "rgb_before", "proprio_before"
            ],
            "note": (
                "The NPZ also contains after-state labels "
                "and actions. A model-input loader must read "
                "only the declared before fields."
            ),
        }

        labels = {
            "outcome": classify_outcome(meta),
            "controller_success": bool(meta["success"]),
            "controller_reason": meta.get("reason"),
            "duration_steps": duration,
            "target_displacement_m": delta.tolist(),
            "target_initial_physical_xyz_m":
                p0[target, :3].tolist(),
            "target_final_physical_xyz_m":
                p1[target, :3].tolist(),
            "target_height_change_m": float(delta[2]),
            "target_supported_before": target in support_before,
            "target_supported_after": target in support_after,
            "supported_count_delta": (
                len(support_after) - len(support_before)
            ),
            "supported_height_delta_m": float(
                after["supported_height_m"]
                - before["supported_height_m"]
            ),
            "physical_drop_verified": None,
        }

        return {
            "scene": scene,
            "split": split,
            "source": str(path),
            "fingerprint": fingerprint(d),
            "input": inputs,
            "label": labels,
        }, None


def main():
    paths = sorted({
        p for root in SOURCES if root.exists()
        for p in root.rglob("phase_transitions/*.npz")
    })

    records = []
    selection_events = []
    seen = set()
    duplicates = 0

    for path in paths:
        record, selection = process(path)

        if record is None:
            selection_events.append(selection)
            continue

        key = (record["scene"], record["fingerprint"])

        if key in seen:
            duplicates += 1
            continue

        seen.add(key)
        records.append(record)

    records.sort(
        key=lambda r: (
            r["scene"],
            r["input"]["start_step"],
            r["input"]["phase"],
        )
    )

    for r in records:
        assert r["scene"] in (
            DEV if r["split"] == "development"
            else CONFIRM
        )

    def summarize(rows):
        return {
            "count": len(rows),
            "scenes": sorted({
                r["scene"] for r in rows
            }),
            "phases": dict(Counter(
                r["input"]["phase"] for r in rows
            )),
            "outcomes": dict(Counter(
                r["label"]["outcome"] for r in rows
            )),
            "phase_outcomes": {
                phase: dict(Counter(
                    r["label"]["outcome"]
                    for r in rows
                    if r["input"]["phase"] == phase
                ))
                for phase in PHASES
            },
            "support_additions": sum(
                r["label"]["supported_count_delta"] > 0
                for r in rows
            ),
        }

    dev = [
        r for r in records
        if r["split"] == "development"
    ]

    confirmation = [
        r for r in records
        if r["split"] == "confirmation"
    ]

    assert not (
        {r["scene"] for r in dev}
        & {r["scene"] for r in confirmation}
    )

    summary = {
        "schema_version": 1,
        "development": summarize(dev),
        "confirmation": summarize(confirmation),
        "duplicate_dynamic_records": duplicates,
        "zero_step_or_other_selection_events": len(
            selection_events
        ),
        "failure_semantics": {
            "completed": "Controller returned success",
            "observation_failure": (
                "Controller reported unreliable/missing "
                "visual observation or possible slip"
            ),
            "other_failure": (
                "Controller failed for another reason"
            ),
            "physical_drop_verified": (
                "Unknown without a validated physical "
                "contact/retention label"
            ),
        },
        "cautions": [
            "Controller success is not automatically stable stacking",
            "Observation failure is not proof of a physical drop",
            "After-state physics is for offline targets only",
            "These confirmation scenes have already been inspected",
            "No model inference may read future action sequences",
        ],
    }

    with (OUT / "transitions.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with (OUT / "selection_events.jsonl").open("w") as f:
        for event in selection_events:
            f.write(json.dumps(event) + "\n")

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("========== OUTCOME-AWARE DATASET ==========")

    for name in ("development", "confirmation"):
        block = summary[name]

        print(f"\n{name.upper()}")
        print("Scenes:", block["scenes"])
        print("Transitions:", block["count"])
        print("Phases:", block["phases"])
        print("Outcomes:", block["outcomes"])

        for phase, counts in block["phase_outcomes"].items():
            print(f"  {phase}: {counts}")

    print("\nDuplicates:", duplicates)
    print("Selection events:", len(selection_events))
    print("[SAVED]", OUT / "transitions.jsonl")


if __name__ == "__main__":
    main()
