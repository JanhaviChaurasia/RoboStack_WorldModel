"""Plan from real stereo observations using the hybrid world model.

No ground-truth outcome labels used in planning.
Oracle-assisted object identity and dimensions remain
development dependencies, not final RGB-only inputs.
"""

import argparse
import numpy as np

from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
    find_target,
)
from experiments.phase_world_model.hybrid_world_model import (
    HybridWorldModel,
    WorldState,
    ObjectState,
    plan_for_object,
)


def main(seed):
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

        objects = []
        detected = []

        # Both choices are independently detected from
        # the same unchanged initial observation.
        for color in ("orange", "purple"):
            result = find_target(
                sim,
                preferred=(color,),
            )

            if result is None:
                print(f"[UNAVAILABLE] {color}")
                continue

            object_id, name, xyz, residual = result

            # Geometry from config: explicitly oracle-assisted.
            height = float(
                sim.config.objects[object_id].size[2]
            )

            objects.append(ObjectState(
                object_id=int(object_id),
                xyz=tuple(float(v) for v in xyz),
                height=height,
                status="ground",
                confidence=1.0,
            ))

            detected.append({
                "id": int(object_id),
                "color": name,
                "height_cm": height * 100.0,
                "stereo_residual_mm": residual * 1000.0,
                "xyz": np.asarray(xyz).tolist(),
            })

        if not objects:
            print("[NO FEASIBLE OBJECTS]")
            return

        state = WorldState(
            objects=tuple(objects),
            held_id=None,
            stack_ids=(),
            remaining_steps=1800 - int(sim.elapsed_steps),
        )

        model = HybridWorldModel.from_file(
            split="development"
        )

        print("\n========== OBSERVED STATE ==========")

        for obj in detected:
            print(
                obj["color"],
                "id=", obj["id"],
                "height_cm=", round(obj["height_cm"], 3),
                "residual_mm=",
                round(obj["stereo_residual_mm"], 3),
                "xyz=", np.round(obj["xyz"], 4),
            )

        predictions = []

        for obj in objects:
            result = model.evaluate_plan(
                state,
                plan_for_object(obj.object_id),
            )

            predictions.append((
                result["expected_height_cm"],
                obj.object_id,
                result,
            ))

        print("\n========== WORLD-MODEL ROLLOUTS ==========")

        for height_cm, object_id, prediction in predictions:
            print(
                "object=", object_id,
                "expected_height_cm=", round(height_cm, 3),
                "expected_remaining_steps=",
                round(
                    prediction["expected_remaining_steps"], 1
                ),
                "branches=", prediction["terminal_states"],
            )

        chosen = max(predictions, key=lambda x: x[0])

        print("\n[MODEL SELECTED OBJECT]", chosen[1])
        print(
            "[CAUTION] Current phase probabilities are "
            "object-independent; selection primarily "
            "reflects object height."
        )

    finally:
        if sim is not None:
            sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100236)
    args = parser.parse_args()
    main(args.seed)
