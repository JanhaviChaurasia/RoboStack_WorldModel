import pytest

from experiments.phase_world_model.hybrid_world_model import (
    ObjectState,
    WorldState,
)

from experiments.phase_world_model.attempt_transition_model import (
    AttemptOutcome,
    AttemptTransitionModel,
    rollout_attempt_order,
)


def state(supported=(0,)):
    heights = (0.085, 0.055, 0.055, 0.085)

    return WorldState(
        objects=tuple(
            ObjectState(
                object_id=i,
                xyz=(0.15, 0.0, h / 2),
                height=h,
                status=(
                    "supported"
                    if i in supported else "ground"
                ),
            )
            for i, h in enumerate(heights)
        ),
        held_id=None,
        stack_ids=tuple(supported),
        remaining_steps=500,
    )


def test_expected_height():
    def predictor(s, obj):
        assert obj == 3
        return [
            AttemptOutcome(
                0.6, (0, 3), 100, "completed", True
            ),
            AttemptOutcome(
                0.3, (0,), 100, "completed", True
            ),
            AttemptOutcome(
                0.1, (), 100, "completed", True
            ),
        ]

    model = AttemptTransitionModel(predictor)

    result = rollout_attempt_order(
        model, state(), [3]
    )

    assert result["expected_height_cm"] == pytest.approx(
        12.75
    )
    assert result["expected_steps"] == pytest.approx(
        100
    )
    assert result["probability_mass"] == pytest.approx(
        1
    )


def test_failed_execution_can_collapse_stack():
    model = AttemptTransitionModel(
        lambda s, obj: [
            AttemptOutcome(
                1.0, (), 50,
                "transport_failed", False,
            )
        ]
    )

    result = model.transition(state((0,)), 3)[0]

    assert result.next_state.stack_ids == ()
    assert result.next_state.stable_height() == 0
    assert not result.continue_planning


def test_replacement_is_supported():
    model = AttemptTransitionModel(
        lambda s, obj: [
            AttemptOutcome(
                1.0, (2,), 40,
                "transport_failed", False,
            )
        ]
    )

    result = model.transition(state((1,)), 2)[0]

    assert result.next_state.stack_ids == (2,)
    assert result.next_state.stable_height() == pytest.approx(
        0.055
    )


def test_failure_stops_future_attempts():
    def predictor(s, obj):
        if obj == 3:
            return [
                AttemptOutcome(
                    1.0, (0,), 50,
                    "tracking_lost", False,
                )
            ]

        raise AssertionError(
            "Planner continued after terminal failure"
        )

    model = AttemptTransitionModel(predictor)

    result = rollout_attempt_order(
        model, state((0,)), [3, 2]
    )

    assert result["expected_height_cm"] == pytest.approx(
        8.5
    )
    assert result["expected_steps"] == pytest.approx(
        50
    )


def test_invalid_probabilities_rejected():
    model = AttemptTransitionModel(
        lambda s, obj: [
            AttemptOutcome(
                0.7, (0, 3), 20,
                "completed", True,
            )
        ]
    )

    with pytest.raises(ValueError):
        model.transition(state(), 3)


def test_insufficient_budget():
    model = AttemptTransitionModel(
        lambda s, obj: [
            AttemptOutcome(
                1.0, (0, 3), 600,
                "completed", True,
            )
        ]
    )

    assert model.transition(state(), 3) == []
