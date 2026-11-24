"""Replay transport observations with a causal hand-relative belief.

Inference uses recorded observations and wrist state only.
Privileged object poses are used exclusively for offline evaluation.

No controller actions, physics execution, or fitted thresholds.
"""

import json
from pathlib import Path

import numpy as np


BASE = Path("experiments/phase_world_model")
OUT = BASE / "learning_data/transport_belief_replay.json"


def sequences():
    a = sorted(
        (BASE / "transport_belief_data").glob(
            "*/observations/*.npz"
        )
    )
    b = sorted(
        (BASE / "observation_recorder_validation"
         / "observations").glob("*.npz")
    )
    return a + b


def xyz(value):
    return np.asarray(value, dtype=np.float64)


def run_sequence(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(d["metadata"].item())
        events = json.loads(d["events"].item())
        physical = json.loads(
            d["physical_labels"].item()
        )

    target = int(meta["target"])

    # Last observed offset between object and wrist.
    # This is updated only from existing controller
    # localization results, never physical truth.
    relative = None
    last_visible_step = None

    rows = []

    for e in events:
        step = int(e["relative_step"])
        wrist = xyz(e["wrist_xyz"])
        observed = e["selected_xyz"]

        # The terminal event has no localization attempt.
        # Do not interpret it as an observation failure.
        measured = e["event"] in (
            "clearance_check",
            "post_prefix_reference",
            "transport_tracking",
            "ground_diagnostic",
        )

        held_measurement = measured and (
            e["mode"] == "held"
        )

        if held_measurement and observed is not None:
            relative = xyz(observed) - wrist
            last_visible_step = step

        prediction = (
            wrist + relative
            if relative is not None
            else None
        )

        # Important: this is physical truth for evaluation,
        # not information available to the belief tracker.
        truth = xyz(
            physical[e["physical_label_index"]][
                "object_pose"
            ]
        )[target, :3]

        error_cm = (
            float(100 * np.linalg.norm(prediction - truth))
            if prediction is not None
            else None
        )

        if relative is None:
            state = "uninitialized"
        elif held_measurement and observed is None:
            state = "tracking_missing"
        elif (
            e["event"] == "post_prefix_reference"
            and e["selected_residual_mm"] is not None
            and e["selected_residual_mm"] > 8.0
        ):
            state = "reference_unreliable"
        else:
            state = "tracked_or_propagated"

        rows.append({
            "stage": e["event"],
            "step": step,
            "belief_state": state,
            "held_localization_attempted": bool(
                held_measurement
            ),
            "held_localization_succeeded": bool(
                held_measurement and observed is not None
            ),
            "age_since_last_visual_steps": (
                step - last_visible_step
                if last_visible_step is not None else None
            ),
            "predicted_xyz": (
                prediction.tolist()
                if prediction is not None else None
            ),
            "offline_actual_xyz": truth.tolist(),
            "offline_error_cm": error_cm,
            "stereo_residual_mm": (
                e["selected_residual_mm"]
            ),
        })

    # The latest physical label at the end of the phase.
    terminal = rows[-1]

    reference_events = [
        e for e in events
        if e["event"] == "post_prefix_reference"
    ]

    physical_assessment = "undetermined"

    if reference_events:
        ref = reference_events[0]
        ref_wrist = xyz(ref["wrist_xyz"])

        ref_truth = xyz(
            physical[ref["physical_label_index"]][
                "object_pose"
            ]
        )[target, :3]

        final = events[-1]
        final_wrist = xyz(final["wrist_xyz"])
        final_truth = xyz(
            physical[final["physical_label_index"]][
                "object_pose"
            ]
        )[target, :3]

        relative_height_change = (
            (final_truth[2] - final_wrist[2])
            - (ref_truth[2] - ref_wrist[2])
        )

        # High-confidence physical displacement
        # diagnostic only; not a contact classifier.
        if (
            final_truth[2] < 0.08
            and relative_height_change < -0.08
        ):
            physical_assessment = "strong_drop_evidence"
        elif abs(relative_height_change) < 0.02:
            physical_assessment = (
                "little_relative_height_change"
            )
        else:
            physical_assessment = (
                "retention_requires_contact_evidence"
            )

    return {
        "file": str(path),
        "controller_success": bool(
            meta["controller_success"]
        ),
        "controller_reason": meta["controller_reason"],
        "physical_assessment": physical_assessment,
        "terminal_belief_error_cm":
            terminal["offline_error_cm"],
        "events": rows,
    }


def main():
    results = [
        run_sequence(p) for p in sequences()
    ]

    print("========== BELIEF REPLAY ==========")

    for result in results:
        print("\n", Path(result["file"]).name)
        print(
            "Outcome:",
            result["controller_success"],
            result["controller_reason"]
        )
        print(
            "Offline physical assessment:",
            result["physical_assessment"]
        )

        for row in result["events"]:
            if row["belief_state"] not in (
                "tracking_missing",
                "reference_unreliable",
            ):
                continue

            print(
                f"  step={row['step']} "
                f"stage={row['stage']} "
                f"belief={row['belief_state']} "
                f"last_visual_age="
                f"{row['age_since_last_visual_steps']} "
                f"offline_error_cm="
                f"{row['offline_error_cm']}"
            )

        print(
            "Terminal belief error (cm):",
            result["terminal_belief_error_cm"]
        )

    OUT.parent.mkdir(
        parents=True, exist_ok=True
    )

    OUT.write_text(
        json.dumps(results, indent=2)
    )

    print("\n[SAVED]", OUT)


if __name__ == "__main__":
    main()
