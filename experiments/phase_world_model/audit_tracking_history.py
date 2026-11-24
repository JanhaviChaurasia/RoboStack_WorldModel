"""Retrospective transport tracking audit.

Prediction-side signals: existing RGB localization and wrist state.
Offline diagnostics: physical target pose recorded at checkpoints.

Does not train or tune a classifier.
Does not access simulation or run controller actions.
"""

import json
from pathlib import Path
import numpy as np

ROOT = Path("experiments/phase_world_model")


def load_sequences():
    paths = sorted(
        (ROOT / "transport_belief_data").glob(
            "*/observations/*.npz"
        )
    )
    paths += sorted(
        (ROOT / "observation_recorder_validation"
         / "observations").glob("*.npz")
    )
    return paths


def fmt(value, digits=2):
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def main():
    paths = load_sequences()

    if len(paths) != 8:
        print(
            f"[WARN] Expected 8 sequences; found {len(paths)}"
        )

    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(d["metadata"].item())
            events = json.loads(d["events"].item())
            physical = json.loads(
                d["physical_labels"].item()
            )

        target = int(meta["target"])
        reason = meta["controller_reason"]

        # These are existing observations. No privileged
        # values are used to select tracking checkpoints.
        checks = [
            e for e in events
            if e["event"] in (
                "clearance_check",
                "post_prefix_reference",
                "transport_tracking",
            )
        ]

        print("\n" + "=" * 70)
        print(path.parent.parent.name, path.name)
        print(
            "Outcome:",
            "SUCCESS" if meta["controller_success"]
            else "FAILURE",
            reason,
        )

        previous_visual = None
        previous_wrist = None
        reference_relative = None
        history = []

        for e in checks:
            wrist = np.asarray(
                e["wrist_xyz"], dtype=float
            )

            xyz = (
                np.asarray(e["selected_xyz"], dtype=float)
                if e["selected_xyz"] is not None
                else None
            )

            residual = e["selected_residual_mm"]

            physical_xyz = np.asarray(
                physical[e["physical_label_index"]][
                    "object_pose"
                ], dtype=float
            )[target, :3]

            # Retrospective validation only.
            physical_relative_z = (
                physical_xyz[2] - wrist[2]
            )

            if (
                e["event"] == "post_prefix_reference"
                and xyz is not None
            ):
                reference_relative = xyz - wrist

            visual_relative = (
                xyz - wrist if xyz is not None
                else None
            )

            if previous_visual is not None and xyz is not None:
                # Difference between observed object motion
                # and observed wrist motion.
                tracking_innovation_cm = float(
                    100 * np.linalg.norm(
                        (xyz - previous_visual)
                        - (wrist - previous_wrist)
                    )
                )
            else:
                tracking_innovation_cm = None

            offset_error_cm = (
                100 * np.linalg.norm(
                    visual_relative - reference_relative
                )
                if (
                    visual_relative is not None
                    and reference_relative is not None
                )
                else None
            )

            history.append({
                "stage": e["event"],
                "step": e["relative_step"],
                "visible": bool(e["localization_available"]),
                "residual_mm": residual,
                "innovation_cm": tracking_innovation_cm,
                "offset_error_cm": offset_error_cm,
                "physical_z": float(physical_xyz[2]),
                "physical_relative_z": float(
                    physical_relative_z
                ),
            })

            if xyz is not None:
                previous_visual = xyz
                previous_wrist = wrist

        for h in history:
            print(
                f"{h['step']:4d} "
                f"{h['stage']:<22} "
                f"vis={int(h['visible'])} "
                f"ray={fmt(h['residual_mm']):>6}mm "
                f"innovation={fmt(h['innovation_cm']):>6}cm "
                f"offset={fmt(h['offset_error_cm']):>6}cm "
                f"physical_z={h['physical_z']:.3f}"
            )

        last_valid = [
            h for h in history
            if h["visible"]
            and h["stage"] == "transport_tracking"
        ]

        print("\nLAST VALID TRACKING CHECKS")

        for h in last_valid[-5:]:
            print(
                f"  step={h['step']:4d} "
                f"ray={fmt(h['residual_mm'])}mm "
                f"innovation={fmt(h['innovation_cm'])}cm "
                f"offset={fmt(h['offset_error_cm'])}cm"
            )

        initial = next(
            (
                h for h in history
                if h["stage"] == "post_prefix_reference"
            ),
            None,
        )

        terminal_event = events[-1]
        terminal_physical = np.asarray(
            physical[terminal_event["physical_label_index"]][
                "object_pose"
            ], dtype=float
        )[target, :3]

        terminal_wrist = np.asarray(
            terminal_event["wrist_xyz"], dtype=float
        )

        if initial:
            height_change_cm = 100 * (
                terminal_physical[2] - initial["physical_z"]
            )
            relative_change_cm = 100 * (
                terminal_physical[2]
                - terminal_wrist[2]
                - initial["physical_relative_z"]
            )

            print(
                "\nOFFLINE PHYSICAL CHANGE FROM POST-PREFIX:"
            )
            print(
                "  World-Z change:",
                fmt(height_change_cm), "cm"
            )
            print(
                "  Hand-relative-Z change:",
                fmt(relative_change_cm), "cm"
            )

        print(
            "  Final object height:",
            fmt(100 * terminal_physical[2]), "cm"
        )

        # Save no new evaluation results; this is an
        # observational diagnostic of existing recordings.

    print("\n[COMPLETE] Tracking histories audited")


if __name__ == "__main__":
    main()
