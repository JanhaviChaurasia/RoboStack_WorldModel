"""Probabilistic execution and physical-support transitions.

Experimental model adapter. No simulator access.

Pickup and transport delegate to the existing world model.

For release, procedural completion and physical support are
separate stochastic variables.

Probabilities are supplied explicitly. This module does not
fit them, infer them from privileged state, or use the old
release-success label as a procedural probability.
"""

from dataclasses import replace
import math

from experiments.phase_world_model.hybrid_world_model import (
    Transition,
)
from experiments.phase_world_model.physical_support_dynamics import (
    apply_physical_support,
)


PROCEDURES = (
    "completed",
    "observation_failure",
    "other_failure",
)


def validate_distribution(values, name):
    if not values:
        raise ValueError(f"{name}: empty distribution")

    for key, value in values.items():
        if (
            not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise ValueError(
                f"{name}: invalid probability for {key}"
            )

    total = sum(float(v) for v in values.values())

    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            f"{name}: probabilities sum to {total}"
        )


class ProbabilisticSupportModel:
    """Adapter preserving the existing world-model interface.

    procedural_distribution(state, action):
        Mapping from procedural outcome to probability.

    physical_distribution(state, action, procedural_outcome):
        Mapping from tuple of final supported IDs to probability.

    Physical distributions are conditional on the procedure outcome.
    No physical risk is multiplied twice.
    """

    def __init__(
        self,
        base_model,
        procedural_distribution,
        physical_distribution,
    ):
        self.base_model = base_model
        self.procedural_distribution = procedural_distribution
        self.physical_distribution = physical_distribution

    def transition(self, state, action):
        if action.phase != "release":
            return self.base_model.transition(
                state, action
            )

        if not self.base_model.valid(state, action):
            return []

        duration = int(
            self.base_model.stats["release"]["duration"]
        )

        if duration > state.remaining_steps:
            return []

        procedures = dict(
            self.procedural_distribution(state, action)
        )

        validate_distribution(
            procedures, "procedural release"
        )

        if set(procedures) - set(PROCEDURES):
            raise ValueError(
                "Unknown procedural outcome"
            )

        transitions = []

        for procedure, p_procedure in procedures.items():
            if p_procedure == 0:
                continue

            physical = dict(
                self.physical_distribution(
                    state, action, procedure
                )
            )

            validate_distribution(
                physical,
                f"physical after {procedure}",
            )

            for after_ids, p_physical in physical.items():
                if p_physical == 0:
                    continue

                # The support outcome is a complete predicted
                # set, not merely an add/fail boolean.
                next_state = apply_physical_support(
                    state, after_ids
                )

                objects = []

                for obj in next_state.objects:
                    if (
                        obj.object_id == action.object_id
                        and obj.object_id
                        not in next_state.stack_ids
                    ):
                        # Release was attempted, but this object
                        # is not confirmed physically supported.
                        obj = replace(
                            obj,
                            status="uncertain",
                            confidence=obj.confidence * 0.5,
                        )
                    objects.append(obj)

                next_state = replace(
                    next_state,
                    objects=tuple(objects),
                    remaining_steps=(
                        state.remaining_steps - duration
                    ),
                    observation_uncertain=(
                        state.observation_uncertain
                        or procedure != "completed"
                    ),
                )

                transitions.append(Transition(
                    probability=float(
                        p_procedure * p_physical
                    ),
                    next_state=next_state,
                    outcome=procedure,
                    duration_steps=duration,
                ))

        total = sum(
            transition.probability
            for transition in transitions
        )

        if abs(total - 1.0) > 1e-8:
            raise RuntimeError(
                f"Invalid transition probability mass: {total}"
            )

        return transitions
