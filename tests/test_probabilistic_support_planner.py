import pytest

from experiments.phase_world_model.hybrid_world_model import (
    ObjectState,
    WorldState,
    PhaseAction,
)

from experiments.phase_world_model.probabilistic_support_model import (
    ProbabilisticSupportModel,
)

from experiments.phase_world_model.two_layer_planner import (
    rollout_order,
)


class FakeBaseModel:
    stats = {"release": {"duration": 20}}

    def valid(self, state, action):
        return (
            action.phase == "release"
            and state.held_id == action.object_id
            and state.get(action.object_id).status == "at_goal"
        )

    def transition(self, state, action):
        raise AssertionError("Unexpected phase")


def initial_state():
    return WorldState(
        objects=(
            ObjectState(
                object_id=0,
                xyz=(0.15, 0.0, 0.0425),
                height=0.085,
                status="supported",
            ),
            ObjectState(
                object_id=3,
                xyz=(0.15, 0.0, 0.1275),
                height=0.085,
                status="at_goal",
            ),
        ),
        held_id=3,
        stack_ids=(0,),
        remaining_steps=500,
    )


def test_expected_height_with_physical_risk():
    model = ProbabilisticSupportModel(
        FakeBaseModel(),
        procedural_distribution=lambda state, action: {
            "completed": 1.0,
        },
        physical_distribution=lambda state, action, outcome: {
            (0, 3): 0.6,
            (0,): 0.3,
            (): 0.1,
        },
    )

    forecast = rollout_order(
        model,
        initial_state(),
        [PhaseAction("release", 3)],
    )

    assert forecast["expected_height_cm"] == pytest.approx(
        12.75
    )
    assert forecast["expected_control_steps"] == pytest.approx(
        20.0
    )
    assert forecast["probability_mass"] == pytest.approx(
        1.0
    )


def test_physical_risk_changes_plan_value():
    state = initial_state()
    action = [PhaseAction("release", 3)]

    safe_model = ProbabilisticSupportModel(
        FakeBaseModel(),
        lambda state, action: {"completed": 1.0},
        lambda state, action, outcome: {
            (0, 3): 0.9,
            (0,): 0.1,
        },
    )

    risky_model = ProbabilisticSupportModel(
        FakeBaseModel(),
        lambda state, action: {"completed": 1.0},
        lambda state, action, outcome: {
            (0, 3): 0.4,
            (0,): 0.3,
            (): 0.3,
        },
    )

    safe = rollout_order(safe_model, state, action)
    risky = rollout_order(risky_model, state, action)

    assert (
        safe["expected_height_cm"]
        > risky["expected_height_cm"]
    )

    print(
        f"Safe expected height: "
        f"{safe['expected_height_cm']:.3f} cm"
    )
    print(
        f"Risky expected height: "
        f"{risky['expected_height_cm']:.3f} cm"
    )


def test_failed_procedure_can_reduce_height():
    model = ProbabilisticSupportModel(
        FakeBaseModel(),
        lambda state, action: {
            "completed": 0.8,
            "other_failure": 0.2,
        },
        lambda state, action, outcome: (
            {(0,): 1.0}
            if outcome == "completed"
            else {(): 1.0}
        ),
    )

    forecast = rollout_order(
        model,
        initial_state(),
        [PhaseAction("release", 3)],
    )

    assert forecast["expected_height_cm"] == pytest.approx(
        6.8
    )
