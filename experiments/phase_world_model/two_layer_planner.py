"""Two-layer hybrid world-model planner.

World model:
  Object-centric geometry + phase-conditioned physical transitions
  + state-conditioned stochastic outcomes + action budget.

Execution:
  Existing frozen stereo and manipulation controllers.

Evaluation:
  Matched initial-state orange->purple vs purple->orange.
  Official-style hands-off scoring, 1800-step action guard.

This is an oracle-assisted integration experiment, not yet
the RGB-only competition agent.
"""

import argparse
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import snapshot, restore
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
    find_target,
    clearance_transport,
    first_layer_release,
)
from experiments.phase_world_model.collect_counterfactuals import (
    install_budget_guard,
    finalize,
    BudgetReached,
)
from experiments.phase_world_model.hybrid_world_model import (
    WorldState,
    ObjectState,
    PhaseAction,
)
from experiments.phase_world_model.object_conditioned_world_model import (
    ObjectConditionedWorldModel,
    training_examples,
)


ROOT = Path(
    "experiments/phase_world_model/learning_data/"
    "two_layer_world_model"
)

LIMIT = 1800
COLORS = ("orange", "purple")


class AnchoredHybridWorldModel(ObjectConditionedWorldModel):
    """Preserve pre-manipulation geometry for outcome conditioning.

    The physical rollout changes object xyz. However, the current
    empirical risk model was trained on pre-pickup positions.

    Keep these separate until a properly state-conditioned
    transition dataset is available.
    """

    def __init__(self, examples, anchors):
        super().__init__(examples)
        self.anchors = anchors

    def outcome_probabilities(self, state, action):
        object_id = action.object_id

        if object_id not in self.anchors:
            raise KeyError(f"Missing geometry anchor: {object_id}")

        obj = state.get(object_id)

        anchored = replace(
            obj,
            xyz=self.anchors[object_id],
        )

        proxy_state = state.update_object(anchored)

        return super().outcome_probabilities(
            proxy_state,
            action,
        )


def make_state(sim, choices):
    objects = []

    for color in COLORS:
        object_id, _, xyz, _ = choices[color]

        height = float(
            sim.config.objects[int(object_id)].size[2]
        )

        objects.append(ObjectState(
            object_id=int(object_id),
            xyz=tuple(float(v) for v in xyz),
            height=height,
            status="ground",
            confidence=1.0,
        ))

    return WorldState(
        objects=tuple(objects),
        held_id=None,
        stack_ids=(),
        remaining_steps=LIMIT - int(sim.elapsed_steps),
    )


def actions_for_order(choices, order):
    actions = []

    for color in order:
        object_id = int(choices[color][0])

        for phase in ("pickup", "transport", "release"):
            actions.append(
                PhaseAction(phase, object_id)
            )

    return actions


def rollout_order(model, initial_state, actions):
    """Enumerate physical futures, terminating failed branches.

    Unlike the initial contract test, a failed manipulation
    cannot silently proceed to the next manipulation phase.
    """

    # probability, predicted state, still executing
    frontier = [(1.0, initial_state, True)]

    for action in actions:
        updated = []

        for probability, state, active in frontier:
            if not active:
                updated.append((probability, state, False))
                continue

            transitions = model.transition(state, action)

            if not transitions:
                # Budget exhaustion or invalid physical state.
                updated.append((probability, state, False))
                continue

            for transition in transitions:
                updated.append((
                    probability * transition.probability,
                    transition.next_state,
                    transition.outcome == "completed",
                ))

        frontier = updated

    mass = sum(p for p, _, _ in frontier)
    assert abs(mass - 1.0) < 1e-8, mass

    expected_height_cm = sum(
        p * 100.0 * state.stable_height()
        for p, state, _ in frontier
    )

    expected_steps = sum(
        p * (initial_state.remaining_steps - state.remaining_steps)
        for p, state, _ in frontier
    )

    p_two_supported = sum(
        p for p, state, _ in frontier
        if len(state.stack_ids) >= 2
    )

    return {
        "expected_height_cm": float(expected_height_cm),
        "expected_control_steps": float(expected_steps),
        "p_two_supported": float(p_two_supported),
        "terminal_branches": len(frontier),
        "probability_mass": float(mass),
    }


def choose_order(model, state, choices):
    orders = [
        ("orange", "purple"),
        ("purple", "orange"),
    ]

    forecasts = {}

    for order in orders:
        name = "_then_".join(order)

        forecast = rollout_order(
            model,
            state,
            actions_for_order(choices, order),
        )

        forecasts[name] = forecast

    selected = max(
        forecasts,
        key=lambda name: (
            forecasts[name]["expected_height_cm"],
            -forecasts[name]["expected_control_steps"],
        ),
    )

    return selected, forecasts


def execute_order(initial_snapshot, config, choices, order, seed, rgb):
    """Independent physical rollout from the common initial state."""

    sim = VariedBoxEnv(
        config=config,
        resolution=128,
    )

    try:
        restore(sim, copy.deepcopy(initial_snapshot))

        observed = np.asarray(sim.render(), dtype=np.uint8)

        if not np.array_equal(observed, rgb):
            raise RuntimeError(
                f"Initial RGB mismatch for scene {seed}, order {order}"
            )

        assert sim.status == "running"
        assert int(sim.elapsed_steps) == 0

        install_budget_guard(sim)

        result = {
            "scene": int(seed),
            "order": list(order),
            "initial_step": int(sim.elapsed_steps),
            "phases": [],
            "failure": None,
            "completed_layers": 0,
        }

        first_id = None

        try:
            for layer, color in enumerate(order):
                print(
                    f"\n[LAYER {layer+1}] {color.upper()}",
                    flush=True,
                )

                # Reobserve at the current physical state.
                # Do not reuse a stale pickup coordinate.
                selection = find_target(
                    sim,
                    exclude=() if first_id is None else (first_id,),
                    preferred=(color,),
                )

                if selection is None:
                    result["failure"] = (
                        f"layer_{layer+1}_target_not_visible"
                    )
                    break

                object_id, detected_color, xyz, residual = selection

                if detected_color != color:
                    raise RuntimeError("Unexpected target color")

                ctl = RecoveryController(
                    sim,
                    target=int(object_id),
                    color=detected_color,
                )

                phase = {
                    "layer": layer + 1,
                    "color": color,
                    "object_id": int(object_id),
                    "stereo_residual_mm": float(1000 * residual),
                    "pickup": False,
                    "transport": False,
                    "placement": False,
                    "transport_reason": None,
                    "placement_reason": None,
                    "start_step": int(sim.elapsed_steps),
                }

                result["phases"].append(phase)

                if not ctl.pickup(
                    np.asarray(xyz, dtype=float)
                ):
                    result["failure"] = (
                        f"layer_{layer+1}_pickup_failed"
                    )
                    break

                phase["pickup"] = True

                ok, reason, visual = clearance_transport(
                    sim, ctl
                )

                phase["transport"] = bool(ok)
                phase["transport_reason"] = str(reason)

                if not ok or visual is None:
                    result["failure"] = (
                        f"layer_{layer+1}_transport_failed:"
                        f"{reason}"
                    )
                    break

                if layer == 0:
                    placed = bool(
                        first_layer_release(
                            sim, ctl, int(object_id)
                        )
                    )

                    phase["placement"] = placed
                    phase["placement_reason"] = (
                        "first_layer_release"
                    )

                else:
                    # Known object dimensions remain an explicit
                    # oracle-assisted development dependency.
                    base_height = float(
                        sim.config.objects[first_id].size[2]
                    )
                    target_height = float(
                        sim.config.objects[int(object_id)].size[2]
                    )

                    rest_z = base_height + target_height / 2.0

                    placed, reason = ctl.placement(
                        np.asarray(visual, dtype=float),
                        rest_z,
                    )

                    phase["placement"] = bool(placed)
                    phase["placement_reason"] = str(reason)

                    if placed:
                        withdrawn = bool(
                            ctl.nonterminal_withdraw()
                        )

                        phase["withdrawal"] = withdrawn
                        placed = bool(placed and withdrawn)

                phase["end_step"] = int(sim.elapsed_steps)

                if not placed:
                    result["failure"] = (
                        f"layer_{layer+1}_placement_failed"
                    )
                    break

                if layer == 0:
                    # Offline scoring check. This is not used to
                    # choose actions from the world model.
                    score = sim.score(window=31)
                    physically_supported = (
                        int(object_id) in score["object_indices"]
                    )

                    phase["offline_supported_check"] = bool(
                        physically_supported
                    )

                    if not physically_supported:
                        result["failure"] = (
                            "first_layer_not_supported"
                        )
                        break

                    first_id = int(object_id)

                result["completed_layers"] += 1

        except BudgetReached as exc:
            result["failure"] = str(exc)

        result["end_step"] = int(sim.elapsed_steps)
        result["additional_steps"] = result["end_step"]
        result["within_budget"] = result["end_step"] <= LIMIT

        result["finalized_outcome"] = finalize(sim)

        return result

    finally:
        sim.close()


def run_scene(seed, examples):
    output = ROOT / f"scene_{seed}.json"

    if output.exists():
        print(f"[EXISTS] {output}", flush=True)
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

        assert int(sim.elapsed_steps) == 0

        rgb = np.asarray(sim.render(), dtype=np.uint8).copy()
        initial_snapshot = copy.deepcopy(snapshot(sim))

        choices = {}

        for color in COLORS:
            selection = find_target(
                sim, preferred=(color,)
            )

            if selection is not None:
                choices[color] = selection

        if len(choices) != 2:
            print(
                f"[INELIGIBLE] scene={seed} "
                f"available={sorted(choices)}",
                flush=True,
            )
            return

        state = make_state(sim, choices)

        anchors = {
            int(choice[0]): tuple(
                float(v) for v in choice[2]
            )
            for choice in choices.values()
        }

        model = AnchoredHybridWorldModel(
            examples,
            anchors,
        )

        selected, forecasts = choose_order(
            model,
            state,
            choices,
        )

        print(
            f"\n[WORLD MODEL] scene={seed} "
            f"selected={selected}",
            flush=True,
        )

        for name, forecast in forecasts.items():
            print(
                f"[PREDICTION] {name} "
                f"height_cm={forecast['expected_height_cm']:.3f} "
                f"steps={forecast['expected_control_steps']:.1f} "
                f"p_two={forecast['p_two_supported']:.3f}",
                flush=True,
            )

        executions = {}

        # Independently restore and score both orders.
        for name in forecasts:
            order = tuple(name.split("_then_"))

            row = execute_order(
                initial_snapshot,
                sim.config,
                choices,
                order,
                seed,
                rgb,
            )

            executions[name] = row

            outcome = row["finalized_outcome"]

            print(
                f"[EXECUTION] {name} "
                f"height_cm="
                f"{100*outcome['final_stable_height_m']:.3f} "
                f"objects={outcome['scored_object_count']} "
                f"steps={row['additional_steps']} "
                f"failure={row['failure']}",
                flush=True,
            )

        actual = {
            name: 100 * float(
                row["finalized_outcome"]["final_stable_height_m"]
            )
            for name, row in executions.items()
        }

        result = {
            "scene": seed,
            "selected": selected,
            "predictions": forecasts,
            "actual_heights_cm": actual,
            "selected_height_cm": actual[selected],
            "oracle_height_cm": max(actual.values()),
            "regret_cm": (
                max(actual.values()) - actual[selected]
            ),
            "executions": executions,
            "initial_rgb_sha256": hashlib.sha256(
                rgb.tobytes()
            ).hexdigest(),
            "limitations": [
                "Two-layer experimental planner",
                "Oracle-assisted object ID and dimensions",
                "Existing controller uses wrist proprioception",
                "Frozen phase outcome model",
                "No recovery replanning yet",
                "Exploratory horizon with 1800-step guard",
                "Not RGB-only competition submission",
            ],
        }

        ROOT.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))

        print(
            f"\n[FINAL] scene={seed} "
            f"selected={selected} "
            f"actual_height_cm={actual[selected]:.3f} "
            f"regret_cm={result['regret_cm']:.3f}",
            flush=True,
        )
        print("[SAVED]", output, flush=True)

    finally:
        if sim is not None:
            sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    examples = training_examples()
    assert len(examples) == 34, len(examples)

    for seed in args.seeds:
        if seed < 100274:
            raise ValueError(
                "Use new scenes >= 100274"
            )

        run_scene(seed, examples)


if __name__ == "__main__":
    main()
