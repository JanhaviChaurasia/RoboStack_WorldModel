"""Object-ID-based receding-horizon hybrid world-model MPC.

Observe -> predict physical futures -> choose -> execute
-> update visual belief -> replan.

High-level planning horizon: next two placements.
Physical execution uses existing validated controller.

Development limitations:
  - Oracle-assisted identity and object dimensions
  - Controller-reported placement is provisionally supported
  - No recovery following failed transport yet
  - No JEPA contribution to high-level decisions yet
"""

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv, TaskConfig,
)
from experiments.phase_world_model.four_object_planner import (
    detect_all_objects,
)
from experiments.phase_world_model.hybrid_world_model import (
    WorldState, ObjectState, PhaseAction,
)
from experiments.phase_world_model.two_layer_planner import (
    AnchoredHybridWorldModel, rollout_order,
)
from experiments.phase_world_model.two_layer_mpc import (
    execute_layer,
)
from experiments.phase_world_model.object_conditioned_world_model import (
    training_examples,
)
from experiments.phase_world_model.collect_counterfactuals import (
    install_budget_guard, finalize, BudgetReached,
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "four_object_mpc"
)

OUT = type(OUT)(__import__("os").environ.get(
    "ROBO_FOUR_OBJECT_OUT", str(OUT)
))

LIMIT = 1800

# Conservative feasibility threshold, informed by
# successful fast-profile layer costs. Not a learned
# duration predictor or an absolute lower bound.
import os
MIN_PLACEMENT_BUDGET = int(
    os.environ.get("ROBO_MIN_PLACEMENT_BUDGET", "600")
)


def observed_belief(sim, observations, supported):
    objects = []

    for row in observations:
        idx = row["id"]
        height = float(sim.config.objects[idx].size[2])

        objects.append(ObjectState(
            object_id=idx,
            xyz=tuple(float(v) for v in row["xyz"]),
            height=height,
            status="ground",
        ))

    for idx in supported:
        height = float(sim.config.objects[idx].size[2])

        objects.append(ObjectState(
            object_id=idx,
            xyz=(float(sim.config.goal_x),
                 float(sim.config.goal_y),
                 0.0),
            height=height,
            status="supported",
        ))

    return WorldState(
        objects=tuple(objects),
        held_id=None,
        stack_ids=tuple(supported),
        remaining_steps=LIMIT-int(sim.elapsed_steps),
    )


def action_sequence(order):
    return [
        PhaseAction(phase, idx)
        for idx in order
        for phase in ("pickup", "transport", "release")
    ]


def choose_next(sim, supported, observations, examples):
    """Select action with the requested planner ablation.

    learned_mpc: original empirical learned-outcome MPC
    geometry: tallest-first deterministic geometric planner
    fixed_order: lowest-ID-first nonlearned control
    """
    import os

    mode = os.environ.get(
        "ROBO_PLANNER_MODE", "learned_mpc"
    )

    if mode == "learned_mpc":
        return _choose_next_learned(
            sim, supported, observations, examples
        )

    if mode == "physical_mpc":
        from experiments.phase_world_model.physical_attempt_mpc import (
            choose_physical_plans,
        )

        state = observed_belief(
            sim, observations, supported
        )
        plans = choose_physical_plans(
            state, observations
        )
        return state, plans

    if mode not in ("geometry", "fixed_order"):
        raise ValueError(f"Unknown planner mode: {mode}")

    # No learned model is constructed or evaluated here.
    state = observed_belief(
        sim, observations, supported
    )

    available = tuple(
        row["id"] for row in observations
    )
    horizon = min(2, len(available))

    plans = []

    for order in itertools.permutations(
        available, horizon
    ):
        heights_cm = [
            100.0 * float(state.get(i).height)
            for i in order
        ]

        # Ideal geometric height assumes both objects
        # can be added successfully. It is NOT a learned
        # expected outcome or calibrated probability.
        geometric_height_cm = (
            100.0 * state.stable_height()
            + sum(heights_cm)
        )

        plans.append({
            "order": order,
            "expected_height_cm": geometric_height_cm,
            "expected_steps": None,
            "geometric_heights_cm": heights_cm,
            "score_type": "ideal_geometric_upper_bound",
        })

    if mode == "geometry":
        # Deterministically prefer taller objects first.
        # Second object height breaks first-height ties.
        # IDs break remaining ties.
        plans.sort(
            key=lambda p: (
                tuple(
                    -h for h in p["geometric_heights_cm"]
                ),
                p["order"],
            )
        )
    else:
        # Deterministic control without learned or
        # geometry-dependent candidate ranking.
        plans.sort(key=lambda p: p["order"])

    return state, plans


def _choose_next_learned(sim, supported, observations, examples):
    state = observed_belief(
        sim, observations, supported
    )

    anchors = {
        row["id"]: tuple(float(v) for v in row["xyz"])
        for row in observations
    }

    model = AnchoredHybridWorldModel(
        examples, anchors
    )

    available = tuple(
        row["id"] for row in observations
    )

    horizon = min(2, len(available))
    plans = []

    for order in itertools.permutations(
        available, horizon
    ):
        forecast = rollout_order(
            model, state,
            action_sequence(order),
        )

        plans.append({
            "order": order,
            "expected_height_cm": forecast[
                "expected_height_cm"
            ],
            "expected_steps": forecast[
                "expected_control_steps"
            ],
        })

    plans.sort(
        key=lambda p: (
            -p["expected_height_cm"],
            p["expected_steps"],
            p["order"],
        )
    )

    return state, plans


def run(seed, examples):
    output = OUT / f"scene_{seed}.json"

    if output.exists():
        print("[EXISTS]", output, flush=True)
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
        install_budget_guard(sim)

        supported = []
        support_height = 0.0

        result = {
            "scene": seed,
            "decisions": [],
            "layers": [],
            "failure": None,
            "provisional_supported_ids": [],
            "planner_mode": __import__("os").environ.get(
                "ROBO_PLANNER_MODE", "learned_mpc"
            ),
            "controller_config": {
                key: __import__("os").environ.get(key)
                for key in (
                    "ROBO_ADAPTIVE_STEREO",
                    "ROBO_TEMPORAL_SLIP_FILTER",
                    "ROBO_NEAR_GOAL_RELEASE",
                    "ROBO_EXTENDED_COMPONENT_AREA",
                    "ROBO_OCCLUSION_BRIDGE",
                    "ROBO_TRANSPORT_PROFILE",
                    "ROBO_FAST_HANDOFF",
                    "ROBO_FIRST_RELEASE_BLOCK_STEPS",
                    "ROBO_GROUND_OPENING_STEPS",
                    "ROBO_UPPER_RELEASE_HOLD",
                    "ROBO_MIN_PLACEMENT_BUDGET",
                    "ROBO_EXPLORE_FOURTH_LAYER",
                )
            },
        }

        try:
            for layer_index in range(4):
                remaining = LIMIT - int(sim.elapsed_steps)

                if remaining < MIN_PLACEMENT_BUDGET:
                    result["failure"] = (
                        "insufficient_estimated_budget"
                    )
                    break

                observations = [
                    row for row in detect_all_objects(sim)
                    if row["id"] not in supported
                ]

                if not observations:
                    result["failure"] = (
                        "no_unstacked_objects_detected"
                    )
                    break

                state, plans = choose_next(
                    sim, supported,
                    observations, examples,
                )

                if not plans:
                    import os
                    if os.environ.get(
                        "ROBO_PLANNER_MODE", "learned_mpc"
                    ) == "physical_mpc":
                        result["failure"] = None
                        result["stop_decision"] = {
                            "reason": "no_budget_feasible_attempt",
                            "step": int(sim.elapsed_steps),
                            "remaining_steps": remaining,
                            "provisional_supported_ids": list(supported),
                            "provisional_height_cm":
                                100.0 * state.stable_height(),
                        }
                        print(
                            "[MPC STOP] No budget-feasible attempt",
                            f"remaining={remaining}",
                            flush=True,
                        )
                    else:
                        result["failure"] = "no_valid_plans"
                    break

                selected = plans[0]
                chosen_id = selected["order"][0]

                # Matched-action data collection only.
                # The learned model still ranks all candidates.
                import os
                forced = os.environ.get(
                    "ROBO_FORCE_FIRST_OBJECT"
                )

                if layer_index == 0 and forced is not None:
                    forced_id = int(forced)

                    matching = [
                        plan for plan in plans
                        if plan["order"][0] == forced_id
                    ]

                    if not matching:
                        raise RuntimeError(
                            f"Forced object {forced_id} is "
                            "not available"
                        )

                    selected = matching[0]
                    chosen_id = forced_id

                    print(
                        "[MATCHED ACTION]",
                        f"forced_object={forced_id}",
                        f"model_preferred={plans[0]['order'][0]}",
                        flush=True,
                    )

                current_height_cm = 100 * state.stable_height()
                expected_gain_cm = (
                    selected["expected_height_cm"]
                    - current_height_cm
                )

                decision = {
                    "step": int(sim.elapsed_steps),
                    "remaining": remaining,
                    "provisional_stack": list(supported),
                    "visible_ids": [
                        x["id"] for x in observations
                    ],
                    "top_plans": plans[:5],
                    "chosen_id": chosen_id,
                    "expected_gain_cm": expected_gain_cm,
                }

                import os
                planner_mode = os.environ.get(
                    "ROBO_PLANNER_MODE", "learned_mpc"
                )
                decision["planner_mode"] = planner_mode
                decision["forced_first_object"] = (
                    int(forced)
                    if layer_index == 0
                    and forced is not None
                    else None
                )
                decision["model_preferred_id"] = (
                    int(plans[0]["order"][0])
                )
                decision["score_semantics"] = (
                    "learned_physical_support_expected_height"
                    if planner_mode == "physical_mpc"
                    else "learned_expected_height"
                    if planner_mode == "learned_mpc"
                    else "ideal_geometric_upper_bound"
                )

                # Capture the observation available BEFORE
                # executing the selected action.
                decision["candidate_observations"] = [
                    {
                        "object_id": int(row["id"]),
                        "color": str(row["color"]),
                        "xyz": [
                            float(x) for x in row["xyz"]
                        ],
                        "stereo_residual_m": float(
                            row["residual"]
                        ),
                        "size_m": [
                            float(x) for x in
                            sim.config.objects[
                                row["id"]
                            ].size
                        ],
                    }
                    for row in observations
                ]

                decision["support_height_m"] = float(
                    support_height
                )

                decision["all_ranked_plans"] = plans

                if planner_mode == "physical_mpc":
                    from experiments.phase_world_model.physical_attempt_mpc import (
                        compare_stop_vs_attempt,
                    )
                    decision["physical_stop_comparison"] = (
                        compare_stop_vs_attempt(state, plans)
                    )

                result["decisions"].append(decision)
                # Optional passive RGB recording at the planning boundary.
                from experiments.phase_world_model.decision_rgb_recorder import (
                    record_decision_rgb,
                )

                record_decision_rgb(sim, result, decision)

                if planner_mode == "physical_mpc":
                    stop_check = decision["physical_stop_comparison"]
                    if stop_check["action"] == "stop":
                        result["stop_decision"] = {
                            **stop_check,
                            "step": int(sim.elapsed_steps),
                            "provisional_supported_ids": list(supported),
                        }
                        result["failure"] = None
                        print(
                            "[PHYSICAL MPC STOP]",
                            f"reason={stop_check['reason']}",
                            f"height_cm={stop_check['stop_height_cm']:.3f}",
                            f"remaining={remaining}",
                            flush=True,
                        )
                        break

                print(
                    f"[PLANNER {planner_mode}] layer={layer_index+1} "
                    f"stack={supported} "
                    f"visible={decision['visible_ids']} "
                    f"selected={chosen_id} "
                    f"expected_gain_cm={expected_gain_cm:.3f} "
                    f"remaining={remaining}",
                    flush=True,
                )

                if expected_gain_cm <= 0:
                    import os

                    exploratory_fourth = (
                        os.environ.get(
                            "ROBO_EXPLORE_FOURTH_LAYER", "0"
                        ) == "1"
                        and layer_index == 3
                        and len(supported) == 3
                        and len(observations) == 1
                    )

                    if not exploratory_fourth:
                        result["failure"] = (
                            "nonpositive_predicted_gain"
                        )
                        break

                    # Explicit experimental override.
                    # Do NOT relabel the model's zero gain
                    # as a positive learned prediction.
                    decision["experimental_override"] = True
                    decision["override_reason"] = (
                        "unsupported_fourth_layer_forecast"
                    )

                    print(
                        "[EXPLORATORY FOURTH]",
                        f"object={chosen_id}",
                        f"remaining={remaining}",
                        "model_gain_nonpositive=True",
                        flush=True,
                    )

                chosen = next(
                    row for row in observations
                    if row["id"] == chosen_id
                )

                choice = {
                    "object_id": chosen["id"],
                    "color": chosen["color"],
                    "xyz": chosen["xyz"],
                    "residual": chosen["residual"],
                }

                record = execute_layer(
                    sim,
                    choice,
                    layer=layer_index+1,
                    support_height=(
                        support_height
                        if supported else None
                    ),
                )

                result["layers"].append(record)

                print(
                    f"[EXECUTED] layer={layer_index+1} "
                    f"object={chosen_id} "
                    f"end_step={sim.elapsed_steps} "
                    f"failure={record['failure']}",
                    flush=True,
                )

                import os

                if os.environ.get(
                    "ROBO_VISUAL_SUPPORT_CORRECTION", "0"
                ) == "1":
                    from experiments.phase_world_model.stack_support_observer import (
                        observe_support_evidence,
                        reconcile_provisional_stack,
                    )

                    observation = observe_support_evidence(
                        sim, supported, chosen_id
                    )

                    record["visual_support_observation"] = observation

                    # Do not provisionally append a failed attempt.
                    # Existing support may nevertheless be displaced.
                    update = reconcile_provisional_stack(
                        sim,
                        supported,
                        chosen_id,
                        observation,
                    ) if not record["failure"] else None

                    if record["failure"]:
                        displaced = [
                            idx for idx in supported
                            if observation["evidence"].get(
                                idx, {}
                            ).get("status") ==
                            "ground_displacement_observed"
                        ]
                        supported = [
                            idx for idx in supported
                            if idx not in displaced
                        ]
                    else:
                        supported = update[
                            "provisional_supported_ids"
                        ]

                    support_height = sum(
                        float(sim.config.objects[idx].size[2])
                        for idx in supported
                    )

                    record["visual_support_update"] = {
                        "provisional_supported_ids": list(supported),
                        "removed_by_visual_evidence": (
                            displaced if record["failure"]
                            else update["removed_by_visual_evidence"]
                        ),
                    }

                    print(
                        "[VISUAL SUPPORT]",
                        f"stack={supported}",
                        f"evidence={observation['evidence']}",
                        flush=True,
                    )

                elif not record["failure"]:
                    # Original frozen provisional behavior.
                    supported.append(chosen_id)
                    support_height += float(
                        sim.config.objects[chosen_id].size[2]
                    )

                if record["failure"]:
                    result["failure"] = record["failure"]
                    break

        except BudgetReached as exc:
            result["failure"] = str(exc)

        result["provisional_supported_ids"] = supported
        result["final_step"] = int(sim.elapsed_steps)
        result["within_budget"] = (
            result["final_step"] <= LIMIT
        )

        # Actual stable support is measured here, after
        # the planner has stopped issuing decisions.
        result["finalized_outcome"] = finalize(sim)

        outcome = result["finalized_outcome"]

        print(
            "[FINAL]",
            f"scene={seed}",
            f"height_cm={100*outcome['final_stable_height_m']:.3f}",
            f"objects={outcome['scored_object_count']}",
            f"steps={result['final_step']}",
            f"failure={result['failure']}",
            flush=True,
        )

        OUT.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2)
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

    examples = training_examples()
    assert len(examples) == 34

    for seed in args.seeds:
        run(seed, examples)


if __name__ == "__main__":
    main()
