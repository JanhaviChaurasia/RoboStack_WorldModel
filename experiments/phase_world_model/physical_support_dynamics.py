"""Physical support-state transitions for structured world models.

This module defines state semantics only.

It does not estimate outcome probabilities, access privileged
simulator information, or modify the executing controller.
"""

from dataclasses import replace


def apply_physical_support(state, after_supported_ids):
    """Return a physical hypothesis with the specified support set.

    Args:
        state: Existing WorldState.
        after_supported_ids: Predicted supported object identities.

    This function does not infer which objects are supported.
    A predictive world model must provide the support outcome.
    """

    after = tuple(int(i) for i in after_supported_ids)

    if len(after) != len(set(after)):
        raise ValueError("Duplicate supported object")

    known = {obj.object_id for obj in state.objects}

    if not set(after).issubset(known):
        raise ValueError("Unknown supported object")

    supported = set(after)

    objects = []

    for obj in state.objects:
        if obj.object_id in supported:
            status = "supported"
        elif obj.status == "supported":
            # Removed from support, but physical location
            # is unknown without another observation.
            status = "uncertain"
        elif state.held_id == obj.object_id:
            # Post-action hypothesis: no longer confirmed held.
            status = "uncertain"
        else:
            status = obj.status

        objects.append(replace(obj, status=status))

    return replace(
        state,
        objects=tuple(objects),
        stack_ids=after,
        held_id=None,
    )


def physical_outcome(state, attempted_id, after_supported_ids):
    """Characterize the physical change caused by an attempt."""

    before = set(state.stack_ids)
    after = set(after_supported_ids)

    added = sorted(after - before)
    lost = sorted(before - after)

    if lost:
        outcome_class = "support_loss"
    elif attempted_id in added:
        outcome_class = "successful_addition"
    else:
        outcome_class = "no_addition"

    next_state = apply_physical_support(
        state, after_supported_ids
    )

    return {
        "outcome_class": outcome_class,
        "added_ids": added,
        "lost_ids": lost,
        "attempted_object_supported": attempted_id in after,
        "before_height_m": state.stable_height(),
        "after_height_m": next_state.stable_height(),
        "next_state": next_state,
    }
