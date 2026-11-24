"""Independent, matched evaluation of integrated stacking planners."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "integrated_mpc_independent_evaluation"
)

MODES = ("geometry", "learned_mpc", "physical_mpc")
SEEDS = tuple(range(100320, 100330))

CONTROLLER = {
    "ROBO_ADAPTIVE_STEREO": "1",
    "ROBO_TEMPORAL_SLIP_FILTER": "1",
    "ROBO_NEAR_GOAL_RELEASE": "1",
    "ROBO_TRANSPORT_PROFILE": "fast",
    "ROBO_FIRST_RELEASE_BLOCK_STEPS": "3",
    "ROBO_FAST_HANDOFF": "1",
    "ROBO_GROUND_OPENING_STEPS": "30",
    "ROBO_UPPER_RELEASE_HOLD": "5",
    "ROBO_MIN_PLACEMENT_BUDGET": "0",
    "ROBO_EXPLORE_FOURTH_LAYER": "1",
    "ROBO_VISUAL_SUPPORT_CORRECTION": "1",
    "MUJOCO_GL": "egl",
}

UNSET = (
    "ROBO_UNIFIED_PLACEMENT",
    "ROBO_HELD_TRACKING_RECOVERY",
    "ROBO_OCCLUSION_BRIDGE",
    "ROBO_EXTENDED_COMPONENT_AREA",
    "ROBO_MONO_AUDIT",
    "ROBO_FORCE_FIRST_OBJECT",
    "ROBO_DECISION_RGB_DIR",
)

WORKER = """
import sys
from pathlib import Path

from experiments.phase_world_model import four_object_mpc as m
from experiments.phase_world_model.object_conditioned_world_model import (
    training_examples,
)

m.OUT = Path(sys.argv[2])
m.OUT.mkdir(parents=True, exist_ok=True)
m.run(int(sys.argv[1]), training_examples())
"""


def paths(seed, mode):
    directory = ROOT / mode
    return (
        directory / f"scene_{seed}.json",
        directory / f"scene_{seed}.log",
    )


def read_result(seed, mode):
    output, _ = paths(seed, mode)
    if not output.exists():
        return None

    try:
        result = json.loads(output.read_text())
        outcome = result["finalized_outcome"]
        height = float(outcome["final_stable_height_m"])
        objects = int(outcome["scored_object_count"])

        # Do not count partial/corrupt results as successes.
        assert 0 <= objects <= 4
        assert height >= 0

        recorded_mode = result.get("planner_mode")
        if recorded_mode != mode:
            raise ValueError(
                f"Expected {mode}, found {recorded_mode}"
            )

        decisions = result.get("decisions", [])
        return {
            "scene": seed,
            "planner": mode,
            "status": "complete",
            "height_cm": round(100 * height, 4),
            "objects": objects,
            "four_object_success": int(objects == 4),
            "choices": "-".join(
                str(d["chosen_id"]) for d in decisions
            ),
            "failure": result.get("failure") or "",
            "stop_reason": (
                result.get("stop_decision") or {}
            ).get("reason", ""),
            "attempts": len(result.get("layers", [])),
            "visual_removals": sum(
                len(
                    layer.get(
                        "visual_support_update", {}
                    ).get("removed_by_visual_evidence", [])
                )
                for layer in result.get("layers", [])
            ),
        }

    except (ValueError, KeyError, TypeError, AssertionError) as exc:
        return {
            "scene": seed,
            "planner": mode,
            "status": f"invalid_result: {exc}",
        }


def summary():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        for mode in MODES:
            result = read_result(seed, mode)
            if result is not None:
                rows.append(result)

    fields = [
        "scene", "planner", "status", "height_cm",
        "objects", "four_object_success", "choices",
        "failure", "stop_reason", "attempts",
        "visual_removals",
    ]

    with (ROOT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== INDEPENDENT EVALUATION ===", flush=True)

    for mode in MODES:
        complete = [
            r for r in rows
            if r["planner"] == mode
            and r["status"] == "complete"
        ]

        if not complete:
            print(f"{mode:<14} No completed results")
            continue

        mean_height = sum(
            r["height_cm"] for r in complete
        ) / len(complete)

        mean_objects = sum(
            r["objects"] for r in complete
        ) / len(complete)

        successes = sum(
            r["four_object_success"] for r in complete
        )

        print(
            f"{mode:<14} "
            f"n={len(complete):2d}/10 "
            f"mean_height={mean_height:6.2f}cm "
            f"mean_objects={mean_objects:.2f} "
            f"four_stacks={successes}/{len(complete)}",
            flush=True,
        )

    print("\n=== MATCHED PLANNER DISAGREEMENTS ===")

    disagreements = 0
    compared = 0

    for seed in SEEDS:
        matched = {
            mode: read_result(seed, mode)
            for mode in MODES
        }

        if not all(
            r is not None and r["status"] == "complete"
            for r in matched.values()
        ):
            continue

        choices = {
            mode: matched[mode]["choices"]
            for mode in MODES
        }

        different = len(set(choices.values())) > 1
        compared += 1
        disagreements += int(different)

        print(
            f"{seed}: "
            + " | ".join(
                f"{mode}={choices[mode]}"
                for mode in MODES
            )
            + ("  [DIFFERENT]" if different else "")
        )

    print(
        f"\nDifferent sequences: "
        f"{disagreements}/{compared} matched scenes"
    )
    print("CSV:", ROOT / "summary.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS)
    )
    parser.add_argument(
        "--summary-only", action="store_true"
    )
    args = parser.parse_args()

    if args.summary_only:
        summary()
        return

    if any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be within 100320-100329")

    manifest = {
        "seeds": SEEDS,
        "modes": MODES,
        "controller": CONTROLLER,
        "unset": UNSET,
        "max_control_steps": 1800,
    }

    ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "experiment_config.json"

    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
            raise RuntimeError(
                "Existing experiment configuration differs"
            )
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2)
        )

    for seed in args.seeds:
        for mode in MODES:
            output, log_path = paths(seed, mode)
            output.parent.mkdir(parents=True, exist_ok=True)

            previous = read_result(seed, mode)

            if previous is not None:
                if previous["status"] != "complete":
                    print(
                        f"[INVALID] {seed} {mode}: "
                        f"{previous['status']}",
                        flush=True,
                    )
                    continue

                print(
                    f"[SKIP] {seed} {mode} "
                    f"height={previous['height_cm']:.3f}cm",
                    flush=True,
                )
                continue

            environment = os.environ.copy()

            for key in UNSET:
                environment.pop(key, None)

            environment.update(CONTROLLER)
            environment["ROBO_PLANNER_MODE"] = mode

            command = [
                sys.executable,
                "-c", WORKER,
                str(seed),
                str(output.parent),
            ]

            print(
                f"[RUN] scene={seed} planner={mode}",
                flush=True,
            )

            with log_path.open("w") as log:
                process = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

            result = read_result(seed, mode)

            if process.returncode != 0 or result is None:
                print(
                    f"[ERROR] scene={seed} mode={mode} "
                    f"returncode={process.returncode} "
                    f"log={log_path}",
                    flush=True,
                )
                continue

            if result["status"] != "complete":
                print(
                    f"[INVALID] {seed} {mode} "
                    f"{result['status']}",
                    flush=True,
                )
                continue

            print(
                f"[RESULT] scene={seed} mode={mode} "
                f"height={result['height_cm']:.3f}cm "
                f"objects={result['objects']} "
                f"choices={result['choices']} "
                f"failure={result['failure'] or 'none'}",
                flush=True,
            )

    summary()


if __name__ == "__main__":
    main()
