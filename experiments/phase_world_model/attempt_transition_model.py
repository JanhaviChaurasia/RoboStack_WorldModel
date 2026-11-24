"""Action-conditioned physical transition model for stacking MPC.

One action represents an entire manipulation attempt.

Outcome probabilities are provided by an external predictor.
This module does not learn, assume, or infer probabilities.

No simulator access. No privileged state.
"""

from dataclasses import dataclass, replace
import math

from experiments.phase_world_model.physical_support_dynamics import (
    apply_physical_support,
)


@dataclass(frozen=True)
class AttemptOutcome:
    probability: float
    supported_ids: tuple
    duration_steps: int
    execution_result: str
    continue_planning: bool


@dataclass(frozen=True)
class AttemptTransition:
    probability: float
    next_state: object
    outcome: str
    duration_steps: int
    continue_planning: bool


class AttemptTransitionModel:
    def __init__(self, predictor):
        """
        predictor(state, object_id) -> list[AttemptOutcome]

        The predictor is responsible for estimating physical
        outcomes from information available before an action.
        """
        self.predictor = predictor

    def transition(self, state, object_id):
        object_id = int(object_id)

        known_ids = {
            obj.object_id for obj in state.objects
        }

        if object_id not in known_ids:
            raise ValueError("Unknown object")

        if object_id in state.stack_ids:
            return []

        if state.held_id is not None:
            return []

        outcomes = list(
            self.predictor(state, object_id)
        )

        if not outcomes:
            raise ValueError("Empty outcome distribution")

        total = sum(
            float(o.probability) for o in outcomes
        )

        if abs(total - 1.0) > 1e-8:
            raise ValueError(
                f"Invalid probability mass: {total}"
            )

        transitions = []

        for outcome in outcomes:
            p = float(outcome.probability)
            duration = outcome.duration_steps

            if not math.isfinite(p) or p < 0:
                raise ValueError("Invalid probability")

            if (
                not isinstance(duration, int)
                or duration < 0
            ):
                raise ValueError("Invalid duration")

            if duration > state.remaining_steps:
                # An infeasible action must not be assigned
                # an unnormalized truncated distribution.
                return []

            supported_ids = tuple(
                int(i) for i in outcome.supported_ids
            )

            next_state = apply_physical_support(
                state, supported_ids
            )

            # If the attempted object was not added,
            # its resulting physical location is unknown.
            if object_id not in supported_ids:
                obj = next_state.get(object_id)
                next_state = next_state.update_object(
                    replace(
                        obj,
                        status="uncertain",
                        confidence=obj.confidence * 0.5,
                    )
                )

            next_state = replace(
                next_state,
                remaining_steps=(
                    state.remaining_steps - duration
                ),
                observation_uncertain=(
                    state.observation_uncertain
                    or not outcome.continue_planning
                ),
            )

            transitions.append(
                AttemptTransition(
                    probability=p,
                    next_state=next_state,
                    outcome=outcome.execution_result,
                    duration_steps=duration,
                    continue_planning=(
                        outcome.continue_planning
                    ),
                )
            )

        return transitions


def rollout_attempt_order(model, initial_state, order):
    """Compute expected physical height over an attempt sequence.

    Noncontinuing branches retain their resulting physical
    state but stop attempting further actions.

    Replanning and observations are not simulated here.
    """

    frontier = [(1.0, initial_state, True)]

    for object_id in order:
        updated = []

        for probability, state, active in frontier:
            if not active:
                updated.append(
                    (probability, state, False)
                )
                continue

            transitions = model.transition(
                state, object_id
            )

            if not transitions:
                updated.append(
                    (probability, state, False)
                )
                continue

            for transition in transitions:
                updated.append((
                    probability * transition.probability,
                    transition.next_state,
                    transition.continue_planning,
                ))

        frontier = updated

    mass = sum(p for p, _, _ in frontier)

    if abs(mass - 1.0) > 1e-8:
        raise RuntimeError(
            f"Rollout probability mass: {mass}"
        )

    return {
        "expected_height_cm": float(
            sum(
                p * 100.0 * state.stable_height()
                for p, state, _ in frontier
            )
        ),
        "expected_steps": float(
            sum(
                p * (
                    initial_state.remaining_steps
                    - state.remaining_steps
                )
                for p, state, _ in frontier
            )
        ),
        "probability_mass": float(mass),
        "terminal_branches": len(frontier),
    }
