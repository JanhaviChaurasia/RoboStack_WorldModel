"""Matched four-object MPC evaluation with isolated outputs."""

import argparse
import json
import os
from pathlib import Path

from experiments.phase_world_model import four_object_mpc as m
from experiments.phase_world_model.object_conditioned_world_model import (
    training_examples,
)

ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "final_matched_physical_mpc"
)

MODES = ("geometry", "learned_mpc", "physical_mpc")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()

    examples = training_examples()

    for seed in args.seeds:
        for mode in MODES:
            output_dir = ROOT / mode
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / f"scene_{seed}.json"

            if output.exists():
                print(
                    f"[SKIP] Existing result: {output}",
                    flush=True,
                )
                continue

            os.environ["ROBO_PLANNER_MODE"] = mode

            # four_object_mpc.run() uses the module-level OUT.
            m.OUT = output_dir

            print(
                f"\n========== SCENE {seed} | {mode} ==========",
                flush=True,
            )

            try:
                m.run(seed, examples)
            except Exception as exc:
                print(
                    f"[ERROR] scene={seed} mode={mode}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
                continue

            if output.exists():
                result = json.loads(output.read_text())
                outcome = result["finalized_outcome"]

                print(
                    f"[MATCHED RESULT] "
                    f"scene={seed} "
                    f"mode={mode} "
                    f"height_cm="
                    f"{100*outcome['final_stable_height_m']:.3f} "
                    f"objects={outcome['scored_object_count']} "
                    f"steps={result.get('end_step')} "
                    f"failure={result.get('failure')}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
