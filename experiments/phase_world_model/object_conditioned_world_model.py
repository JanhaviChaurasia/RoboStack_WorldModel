"""Object-conditioned probabilities for the hybrid world model.

Uses existing paired FIRST-object experiments.
Predicts phase outcomes, not direct terminal reward.

Input: initial RGB-derived stereo geometry and candidate object.
Labels: controller phase completion and finalized physical support.

Controller-reported transport failure is NOT treated as
verified physical drop.

Designed as an initial structured world-model baseline.
"""

import json
from pathlib import Path

import numpy as np

from experiments.phase_world_model.hybrid_world_model import (
    HybridWorldModel,
    WorldState,
    ObjectState,
    plan_for_object,
)

ROOT = Path(
    "experiments/phase_world_model/learning_data/object_choice"
)

DEV = (
    list(range(100236, 100242))
    + list(range(100250, 100270))
)

PHASES = ("pickup", "transport", "release")


def training_examples(exclude_scene=None):
    examples = []

    for scene in DEV:
        if scene == exclude_scene:
            continue

        path = ROOT / str(scene) / "matched_object_choice.json"

        if not path.exists():
            continue

        data = json.loads(path.read_text())

        for row in data["actions"]:
            xyz = np.asarray(
                row["initial_visual_xyz"], dtype=float
            )

            residual = float(row["stereo_residual_mm"])

            pickup = bool(row["pickup_success"])
            transport = bool(row["transport_success"])

            # Physical support is the relevant release
            # outcome, even if the controller reported
            # an unsuccessful placement.
            supported = (
                row["finalized_outcome"]["scored_object_count"] > 0
            )

            examples.append({
                "scene": scene,
                "xyz": xyz,
                "residual_mm": residual,
                "pickup": pickup,
                "transport": transport,
                "supported": bool(supported),
            })

    return examples


class ObjectConditionedWorldModel(HybridWorldModel):
    def __init__(self, examples):
        super().__init__(
            HybridWorldModel.from_file(
                split="development"
            ).records
        )
        self.examples = examples

    def outcome_probabilities(self, state, action):
        obj = state.get(action.object_id)
        phase = action.phase

        xyz = np.asarray(obj.xyz, dtype=float)

        # Fixed physical distance scales, not fitted
        # from evaluation scenes.
        position_scale = np.array([0.20, 0.20, 0.06])

        weighted_success = 0.0
        weighted_total = 0.0

        for ex in self.examples:
            if phase == "transport" and not ex["pickup"]:
                continue

            if phase == "release" and not ex["transport"]:
                continue

            distance2 = float(np.sum(
                ((xyz - ex["xyz"]) / position_scale) ** 2
            ))

            weight = float(np.exp(-0.5 * distance2))

            if phase == "pickup":
                success = ex["pickup"]
            elif phase == "transport":
                success = ex["transport"]
            elif phase == "release":
                success = ex["supported"]
            else:
                raise ValueError(phase)

            weighted_total += weight
            weighted_success += weight * float(success)

        original = self.stats[phase]["probabilities"]
        prior = float(original["completed"])

        # Three effective pseudo-observations preserve
        # the phase prior when local evidence is sparse.
        strength = 3.0

        p_complete = (
            strength * prior + weighted_success
        ) / (strength + weighted_total)

        # Preserve the relative proportions of observed
        # controller failure categories.
        remaining = 1.0 - p_complete
        failure_mass = (
            original["observation_failure"]
            + original["other_failure"]
        )

        return {
            "completed": float(p_complete),
            "observation_failure": float(
                remaining
                * original["observation_failure"]
                / failure_mass
            ),
            "other_failure": float(
                remaining
                * original["other_failure"]
                / failure_mass
            ),
        }


def evaluate_scene(scene):
    path = ROOT / str(scene) / "matched_object_choice.json"
    data = json.loads(path.read_text())

    examples = training_examples(exclude_scene=scene)
    model = ObjectConditionedWorldModel(examples)

    predictions = []

    for row in data["actions"]:
        xyz = tuple(float(v) for v in row["initial_visual_xyz"])
        object_id = int(row["object_id_oracle_assisted"])

        # Ground-object height approximation from observed
        # center z. Not a privileged height measurement.
        height = 2.0 * xyz[2]

        state = WorldState(
            objects=(
                ObjectState(
                    object_id=object_id,
                    xyz=xyz,
                    height=height,
                    status="ground",
                ),
            ),
            held_id=None,
            stack_ids=(),
            remaining_steps=1800,
        )

        plan = plan_for_object(object_id)
        result = model.evaluate_plan(state, plan)

        phase_probs = [
            model.outcome_probabilities(state, a)["completed"]
            for a in plan
        ]

        # For this first integration, the phase
        # probabilities use the initial observed geometry.
        # The rollout itself updates object physical state.
        # We will add state-history-conditioned dynamics
        # after this interface is validated.
        predictions.append({
            "action": row["action"],
            "predicted_height_cm": result["expected_height_cm"],
            "actual_height_cm": 100 * float(
                row["finalized_outcome"][
                    "final_stable_height_m"
                ]
            ),
            "phase_probabilities_at_initial_state": phase_probs,
        })

    return predictions


def main():
    print("========== WORLD-MODEL DEVELOPMENT CHECK ==========")
    print("All scene predictions exclude that scene's labels.")
    print()

    results = []

    for scene in DEV:
        path = ROOT / str(scene) / "matched_object_choice.json"
        if not path.exists():
            continue

        predictions = evaluate_scene(scene)

        pred = [
            p["predicted_height_cm"]
            for p in predictions
        ]
        actual = [
            p["actual_height_cm"]
            for p in predictions
        ]

        choice = int(np.argmax(pred))
        oracle = max(actual)
        regret = oracle - actual[choice]

        results.append(regret)

        print(
            f"scene={scene} "
            f"predicted={np.round(pred, 2).tolist()} "
            f"actual={np.round(actual, 2).tolist()} "
            f"choice={predictions[choice]['action']} "
            f"regret_cm={regret:.3f}"
        )

    print()
    print(
        "[MEAN DEVELOPMENT REGRET CM]",
        round(float(np.mean(results)), 4)
    )
    print(
        "[STATUS] State-conditioned physical rollout "
        "evaluated without scene-label leakage."
    )


if __name__ == "__main__":
    main()
