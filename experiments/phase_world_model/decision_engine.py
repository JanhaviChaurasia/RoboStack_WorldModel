"""High-level decision engine for RoboStack recovery.

Inputs: decision-time belief, candidate recovery plans.
Outputs: predicted value, cost, feasibility and selected plan.

No simulator access. No privileged physical-state access.
No ground-truth outcome labels used during decisions.

The heuristic is a development baseline, NOT a trained world model.
"""

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path


DATA = Path(
    "experiments/phase_world_model/learning_data"
)

LIMIT = 1800

# Explicit design assumptions, not calibrated probabilities.
# Replace with scene-disjoint learned estimates later.
NOMINAL_ADDITIONAL_HEIGHT_CM = 7.0
TIME_PENALTY_CM_PER_STEP = 0.003
BUDGET_RESERVE_STEPS = 50


@dataclass(frozen=True)
class Belief:
    scene: int
    phase: str
    failure_reason: str
    remaining_steps: int
    stereo_available: bool
    stereo_candidate_count: int
    stereo_residual_mm: float | None
    last_visual_available: bool
    last_visual_stale: bool


@dataclass(frozen=True)
class Prediction:
    action: str
    feasible: bool
    reason: str
    estimated_success_probability: float
    estimated_cost_steps: int
    estimated_height_gain_cm: float
    score: float


def parse_belief(record):
    b = record["belief"]

    return Belief(
        scene=int(record["scene"]),
        phase=str(b["phase"]),
        failure_reason=str(b["failure_reason"]),
        remaining_steps=int(b["remaining_steps"]),
        stereo_available=bool(b["stereo_available"]),
        stereo_candidate_count=int(
            b["stereo_candidate_count"]
        ),
        stereo_residual_mm=(
            None
            if b["stereo_residual_mm"] is None
            else float(b["stereo_residual_mm"])
        ),
        last_visual_available=(
            b["last_visual_xyz"] is not None
        ),
        last_visual_stale=bool(
            b["last_visual_may_be_stale"]
        ),
    )


class HeuristicOutcomeModel:
    """Uncalibrated reference predictor.

    This is intentionally simple.
    The probabilities are design assumptions rather
    than estimates fitted from the two scored scenes.
    """

    def predict(self, belief, action):
        if action == "ABORT":
            return Prediction(
                action="ABORT",
                feasible=True,
                reason="stop_and_finalize",
                estimated_success_probability=1.0,
                estimated_cost_steps=0,
                estimated_height_gain_cm=0.0,
                score=0.0,
            )

        if action not in {
            "PASSIVE_REACQUIRE_AND_COMPLETE",
            "ACTIVE_REACQUIRE_AND_COMPLETE",
        }:
            raise ValueError(action)

        if not belief.phase.endswith("transport"):
            return self.infeasible(
                action, "unsupported_phase"
            )

        active = action.startswith("ACTIVE")

        if active and belief.stereo_available:
            return self.infeasible(
                action, "passive_observation_available"
            )

        if not active and not belief.stereo_available:
            return self.infeasible(
                action, "no_stereo_candidate"
            )

        # These costs cover the entire proposed plan,
        # not just the sensing primitive.
        #
        # They are planning assumptions, not guarantees.
        cost = 470 if active else 460

        if (
            belief.remaining_steps
            < cost + BUDGET_RESERVE_STEPS
        ):
            return self.infeasible(
                action, "insufficient_budget"
            )

        # Hand-written priors. Not calibrated and not
        # statistically meaningful as probabilities.
        p_success = 0.20 if active else 0.65

        # Penalize weak stereo geometry.
        if (
            not active
            and belief.stereo_residual_mm is not None
            and belief.stereo_residual_mm > 8.0
        ):
            p_success *= 0.5

        expected_height = (
            p_success * NOMINAL_ADDITIONAL_HEIGHT_CM
        )

        score = (
            expected_height
            - TIME_PENALTY_CM_PER_STEP * cost
        )

        return Prediction(
            action=action,
            feasible=True,
            reason="heuristic_prediction",
            estimated_success_probability=p_success,
            estimated_cost_steps=cost,
            estimated_height_gain_cm=expected_height,
            score=score,
        )

    @staticmethod
    def infeasible(action, reason):
        return Prediction(
            action=action,
            feasible=False,
            reason=reason,
            estimated_success_probability=0.0,
            estimated_cost_steps=0,
            estimated_height_gain_cm=0.0,
            score=float("-inf"),
        )


def candidate_actions(belief):
    """Generate complete recovery plans.

    A reacquisition primitive alone cannot be given
    the final-height reward of an entire manipulation.
    """

    actions = ["ABORT"]

    if belief.stereo_available:
        actions.append(
            "PASSIVE_REACQUIRE_AND_COMPLETE"
        )
    else:
        actions.append(
            "ACTIVE_REACQUIRE_AND_COMPLETE"
        )

    return actions


class DecisionEngine:
    def __init__(self, outcome_model):
        self.outcome_model = outcome_model

    def decide(self, belief):
        predictions = [
            self.outcome_model.predict(belief, action)
            for action in candidate_actions(belief)
        ]

        feasible = [
            p for p in predictions if p.feasible
        ]

        assert feasible, "ABORT must always be feasible"

        selected = max(
            feasible,
            key=lambda p: (p.score, -p.estimated_cost_steps),
        )

        return selected, predictions


def run_tests():
    model = HeuristicOutcomeModel()
    engine = DecisionEngine(model)

    base = Belief(
        scene=0,
        phase="first_transport",
        failure_reason="tracking_lost",
        remaining_steps=1500,
        stereo_available=False,
        stereo_candidate_count=0,
        stereo_residual_mm=None,
        last_visual_available=True,
        last_visual_stale=True,
    )

    selected, predictions = engine.decide(base)
    assert selected.feasible
    assert len(predictions) == 2

    # Must never select a recovery requiring more
    # steps than are available.
    short = Belief(
        **{
            **asdict(base),
            "remaining_steps": 20,
        }
    )
    selected, predictions = engine.decide(short)
    assert selected.action == "ABORT"
    assert not predictions[1].feasible

    # Stereo availability controls which recovery
    # primitive is considered.
    visible = Belief(
        **{
            **asdict(base),
            "stereo_available": True,
            "stereo_candidate_count": 1,
            "stereo_residual_mm": 4.0,
        }
    )
    selected, predictions = engine.decide(visible)
    assert any(
        p.action == "PASSIVE_REACQUIRE_AND_COMPLETE"
        for p in predictions
    )

    print("[TESTS PASSED] budget and action feasibility")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        type=Path,
        default=DATA / "recovery_decision_features.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA / "heuristic_decisions.json",
    )
    args = parser.parse_args()

    if args.output.exists():
        raise RuntimeError(
            f"Refusing to overwrite {args.output}"
        )

    run_tests()

    features = json.loads(args.features.read_text())
    model = HeuristicOutcomeModel()
    engine = DecisionEngine(model)

    decisions = []

    print("\n========== HEURISTIC DECISIONS ==========")

    for record in features["records"]:
        # Explicitly extract ONLY the decision-time belief.
        # Outcome labels and observed recovery gains
        # are never supplied to the decision engine.
        belief = parse_belief(record)

        selected, predictions = engine.decide(belief)

        decisions.append({
            "scene": belief.scene,
            "belief": asdict(belief),
            "selected_action": selected.action,
            "predictions": [
                {
                    **asdict(p),
                    "score": (
                        p.score if p.feasible else None
                    ),
                }
                for p in predictions
            ],
        })

        print(
            f"scene={belief.scene} "
            f"remaining={belief.remaining_steps} "
            f"stereo={belief.stereo_available} "
            f"selected={selected.action}"
        )

        for p in predictions:
            print(
                f"  {p.action}: "
                f"feasible={p.feasible} "
                f"p={p.estimated_success_probability:.2f} "
                f"cost={p.estimated_cost_steps} "
                f"score="
                f"{p.score if p.feasible else 'N/A'}"
            )

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    args.output.write_text(
        json.dumps({
            "model": "handwritten_heuristic",
            "trained": False,
            "evaluation_status": "development_only",
            "reward_unit": "stable_height_cm",
            "time_unit": "control_steps",
            "decisions": decisions,
        }, indent=2)
    )

    print("\n[SAVED]", args.output)


if __name__ == "__main__":
    main()
