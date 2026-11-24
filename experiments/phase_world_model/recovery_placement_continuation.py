"""Continue an already recovered transport through placement.

Uses the existing visual controller.
Never uses privileged object poses for control decisions.
"""

import numpy as np

from experiments.phase_world_model.two_layer_mpc import (
    first_layer_release,
)

REFERENCE_RESIDUAL_LIMIT = 0.008


def continue_recovered_placement(
    sim,
    ctl,
    *,
    object_id,
    layer,
    transport_result,
    support_height=None,
):
    start = int(sim.elapsed_steps)

    result = {
        "placement": False,
        "withdrawal": False,
        "reason": None,
        "placement_steps": 0,
    }

    if not transport_result[0]:
        result["reason"] = "transport_not_completed"
        return result

    # Ground placement uses the existing specialized routine.
    if layer == 1:
        placed = bool(
            first_layer_release(sim, ctl, object_id)
        )

        result["placement"] = placed
        result["withdrawal"] = placed
        result["reason"] = (
            "ground_release_completed"
            if placed else "ground_release_failed"
        )

    else:
        # Do not infer support height from privileged state.
        if support_height is None:
            result["reason"] = "missing_observed_support_height"
            return result

        # Preserve the visual estimate returned by transport.
        visual = (
            transport_result[2]
            if len(transport_result) >= 3
            else None
        )

        # If the transport interface did not provide an estimate,
        # request a new visual observation.
        if visual is None:
            visual, residual = ctl.locate(mode="held")

            if (
                visual is None
                or residual is None
                or not np.isfinite(residual)
                or residual > REFERENCE_RESIDUAL_LIMIT
            ):
                result["reason"] = "no_reliable_visual_reference"
                return result

        visual = np.asarray(visual, dtype=float)

        if visual.shape != (3,) or not np.all(np.isfinite(visual)):
            result["reason"] = "invalid_visual_reference"
            return result

        object_height = float(
            sim.config.objects[object_id].size[2]
        )

        rest_z = float(support_height) + object_height / 2

        placed, reason = ctl.placement(visual, rest_z)

        result["placement"] = bool(placed)
        result["reason"] = str(reason)

        if placed:
            result["withdrawal"] = bool(
                ctl.nonterminal_withdraw()
            )

    result["placement_steps"] = int(sim.elapsed_steps) - start

    return result
