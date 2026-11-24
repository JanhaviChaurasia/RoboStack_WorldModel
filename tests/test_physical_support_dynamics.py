from experiments.phase_world_model.hybrid_world_model import (
    WorldState,
    ObjectState,
)
from experiments.phase_world_model.physical_support_dynamics import (
    physical_outcome,
)


def make_state(supported=()):
    heights = (0.085, 0.055, 0.055, 0.085)

    return WorldState(
        objects=tuple(
            ObjectState(
                object_id=i,
                xyz=(0.15, 0.0, heights[i] / 2),
                height=heights[i],
                status=(
                    "supported" if i in supported else "ground"
                ),
            )
            for i in range(4)
        ),
        held_id=None,
        stack_ids=tuple(supported),
        remaining_steps=1000,
    )


def test_successful_addition():
    result = physical_outcome(
        make_state((0,)), 3, (0, 3)
    )

    assert result["outcome_class"] == "successful_addition"
    assert result["added_ids"] == [3]
    assert result["lost_ids"] == []
    assert result["next_state"].stack_ids == (0, 3)


def test_no_addition():
    result = physical_outcome(
        make_state((3,)), 0, (3,)
    )

    assert result["outcome_class"] == "no_addition"
    assert result["next_state"].stack_ids == (3,)


def test_complete_collapse():
    result = physical_outcome(
        make_state((1, 0)), 3, ()
    )

    assert result["outcome_class"] == "support_loss"
    assert result["lost_ids"] == [0, 1]
    assert result["next_state"].stable_height() == 0


def test_support_replacement():
    result = physical_outcome(
        make_state((1,)), 2, (2,)
    )

    assert result["outcome_class"] == "support_loss"
    assert result["added_ids"] == [2]
    assert result["lost_ids"] == [1]
    assert result["next_state"].stack_ids == (2,)


def test_support_height_can_decrease():
    result = physical_outcome(
        make_state((0, 1)), 3, (0,)
    )

    assert result["after_height_m"] < result["before_height_m"]
