"""Execute hybrid world-model first-object decisions.

Frozen development model, new scene seeds.
Matched evaluation against orange-first from the same snapshot.
No ground-truth outcomes used to choose actions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.candidate_audit.two_phase import snapshot
from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv, TaskConfig, find_target
)
from experiments.phase_world_model.collect_object_choice import (
    evaluate
)
from experiments.phase_world_model.hybrid_world_model import (
    ObjectState, WorldState, plan_for_object
)
from experiments.phase_world_model.object_conditioned_world_model import (
    ObjectConditionedWorldModel, training_examples
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "hybrid_world_model_execution"
)


def run(seed, model):
    output = OUT / f"scene_{seed}.json"
    if output.exists():
        print(f"[EXISTS] {seed}: {output}", flush=True)
        return

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,
            terminate_on_ground=False,
        ),
        seed,
    )

    sim = None
    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        assert sim.status == "running"
        assert int(sim.elapsed_steps) == 0

        rgb = np.asarray(sim.render(), dtype=np.uint8).copy()
        initial_state = snapshot(sim)

        choices = {}
        predictions = {}

        for color in ("orange", "purple"):
            selection = find_target(
                sim, preferred=(color,)
            )
            if selection is None:
                continue

            object_id, name, xyz, residual = selection
            xyz = tuple(float(v) for v in xyz)

            choices[color] = selection

            # Observed geometry, no privileged pose.
            obj = ObjectState(
                object_id=int(object_id),
                xyz=xyz,
                height=2.0 * xyz[2],
                status="ground",
                confidence=1.0,
            )

            state = WorldState(
                objects=(obj,),
                held_id=None,
                stack_ids=(),
                remaining_steps=1800,
            )

            forecast = model.evaluate_plan(
                state, plan_for_object(int(object_id))
            )

            predictions[color] = forecast

        if len(choices) != 2:
            print(
                f"[INELIGIBLE] scene={seed} "
                f"available={sorted(choices)}",
                flush=True,
            )
            return

        selected = max(
            ("orange", "purple"),
            key=lambda color: predictions[color][
                "expected_height_cm"
            ],
        )

        print(
            f"[WORLD MODEL] scene={seed} "
            f"orange={predictions['orange']['expected_height_cm']:.3f} "
            f"purple={predictions['purple']['expected_height_cm']:.3f} "
            f"selected={selected.upper()}",
            flush=True,
        )

        # Evaluate both from the same pre-action state.
        # The world-model decision is already locked.
        results = {}

        for color in ("orange", "purple"):
            row = evaluate(
                initial_state,
                sim.config,
                choices[color],
                seed,
                rgb,
            )
            results[color] = row

        actual = {
            color: (
                100.0 * float(
                    results[color]["finalized_outcome"][
                        "final_stable_height_m"
                    ]
                )
            )
            for color in results
        }

        selected_height = actual[selected]
        orange_height = actual["orange"]

        result = {
            "scene": seed,
            "selected": selected,
            "predictions": predictions,
            "actual_heights_cm": actual,
            "selected_height_cm": selected_height,
            "orange_baseline_cm": orange_height,
            "gain_over_orange_cm": (
                selected_height - orange_height
            ),
            "regret_cm": (
                max(actual.values()) - selected_height
            ),
            "executions": results,
            "limitations": [
                "First-placement comparison only",
                "Oracle-assisted object identification",
                "Controller uses wrist proprioception",
                "Exploratory environment with 1800-step guard",
                "Not an RGB-only submission",
            ],
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))

        print(
            f"[RESULT] scene={seed} "
            f"selected={selected.upper()} "
            f"height={selected_height:.3f}cm "
            f"orange={orange_height:.3f}cm "
            f"gain={result['gain_over_orange_cm']:+.3f}cm "
            f"regret={result['regret_cm']:.3f}cm",
            flush=True,
        )
        print("[SAVED]", output, flush=True)

    finally:
        if sim is not None:
            sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, required=True
    )
    args = parser.parse_args()

    # Training records are restricted to the established
    # 17 development scenes.
    examples = training_examples()
    assert len(examples) == 34, len(examples)

    model = ObjectConditionedWorldModel(examples)

    for seed in args.seeds:
        if seed < 100270:
            raise ValueError(
                "Use fresh scenes >= 100270 for this experiment"
            )
        run(seed, model)


if __name__ == "__main__":
    main()
