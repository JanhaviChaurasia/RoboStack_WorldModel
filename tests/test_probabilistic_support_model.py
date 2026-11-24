from types import SimpleNamespace

import pytest

from experiments.phase_world_model.hybrid_world_model import (
    ObjectState,
    WorldState,
    PhaseAction,
)
from experiments.phase_world_model.probabilistic_support_model import (
    ProbabilisticSupportModel,
)


HEIGHTS = (0.085, 0.055, 0.055, 0.085)


def make_state(supported=(0,), attempted=3):
    objects = []

    for i, height in enumerate(HEIGHTS):
        if i in supported:
            status = "supported"
        elif i == attempted:
            status = "at_goal"
        else:
            status = "ground"

        objects.append(ObjectState(
            object_id=i,
            xyz=(0.15, 0.0, height / 2),
            height=height,
            status=status,
        ))

    return WorldState(
        objects=tuple(objects),
        held_id=attempted,
        stack_ids=tuple(supported),
        remaining_steps=500,
    )


class FakeBase:
    stats = {
        "release": {"duration": 20}
    }

    def valid(self, state, action):
        return (
            action.phase == "release"
            and state.held_id == action.object_id
            and state.get(action.object_id).status
            == "at_goal"
        )

    def transition(self, state, action):
        raise AssertionError(
            "Unexpected delegated transition"
        )


def make_model(procedure, physical):
    return ProbabilisticSupportModel(
        FakeBase(),
        lambda state, action: procedure,
        lambda state, action, result: physical[result],
    )


def test_release_probability_mass():
    model = make_model(
        {
            "completed": 0.8,
            "other_failure": 0.2,
        },
        {
            "completed": {
                (0, 3): 0.7,
                (0,): 0.3,
            },
            "other_failure": {
                (0,): 0.75,
                (): 0.25,
            },
        },
    )

    transitions = model.transition(
        make_state(), PhaseAction("release", 3)
    )

    assert len(transitions) == 4
    assert sum(
        x.probability for x in transitions
    ) == pytest.approx(1.0)

    probabilities = {
        (x.outcome, x.next_state.stack_ids):
        x.probability
        for x in transitions
    }

    assert probabilities[
        ("completed", (0, 3))
    ] == pytest.approx(0.56)

    assert probabilities[
        ("completed", (0,))
    ] == pytest.approx(0.24)

    assert probabilities[
        ("other_failure", ())
    ] == pytest.approx(0.05)


def test_completed_release_can_fail_to_add():
    model = make_model(
        {"completed": 1.0},
        {"completed": {(3,): 1.0}},
    )

    result = model.transition(
        make_state((3,), attempted=0),
        PhaseAction("release", 0),
    )[0]

    assert result.outcome == "completed"
    assert result.next_state.stack_ids == (3,)
    assert result.next_state.stable_height() == pytest.approx(
        HEIGHTS[3]
    )
    assert result.next_state.held_id is None
    assert result.next_state.get(0).status == "uncertain"


def test_completed_release_can_collapse_stack():
    model = make_model(
        {"completed": 1.0},
        {"completed": {(): 1.0}},
    )

    result = model.transition(
        make_state((0, 1), attempted=3),
        PhaseAction("release", 3),
    )[0]

    assert result.outcome == "completed"
    assert result.next_state.stack_ids == ()
    assert result.next_state.stable_height() == 0


def test_failed_release_can_destroy_support():
    model = make_model(
        {"other_failure": 1.0},
        {"other_failure": {(): 1.0}},
    )

    result = model.transition(
        make_state((2,), attempted=0),
        PhaseAction("release", 0),
    )[0]

    assert result.outcome == "other_failure"
    assert result.next_state.stack_ids == ()
    assert result.next_state.observation_uncertain


def test_support_replacement():
    model = make_model(
        {"other_failure": 1.0},
        {"other_failure": {(2,): 1.0}},
    )

    result = model.transition(
        make_state((1,), attempted=2),
        PhaseAction("release", 2),
    )[0]

    assert result.next_state.stack_ids == (2,)
    assert result.next_state.stable_height() == pytest.approx(
        HEIGHTS[2]
    )


def test_budget_decreases():
    model = make_model(
        {"completed": 1.0},
        {"completed": {(0, 3): 1.0}},
    )

    result = model.transition(
        make_state(), PhaseAction("release", 3)
    )[0]

    assert result.duration_steps == 20
    assert result.next_state.remaining_steps == 480


def test_invalid_distribution_is_rejected():
    model = make_model(
        {"completed": 0.7},
        {"completed": {(0, 3): 1.0}},
    )

    with pytest.raises(ValueError):
        model.transition(
            make_state(),
            PhaseAction("release", 3),
        )
