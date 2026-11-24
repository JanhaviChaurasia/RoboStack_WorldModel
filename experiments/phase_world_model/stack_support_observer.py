"""Conservative stereo evidence for physical stack-state correction.

Uses RGB stereo triangulation, not simulator object poses or scores.
Object colors/dimensions and goal geometry are development aids.

A missing detection is UNKNOWN, never evidence of collapse.
A visual position near the goal is not proof of load-bearing contact.
"""

import itertools
import numpy as np

from experiments.phase_world_model import four_object_planner as fp


def triangulated_components(sim):
    stereo = fp.stereo
    frames = sim.render()
    detections = []

    colors = sorted({
        spec.material for spec in sim.config.objects
    })

    for color in colors:
        try:
            blobs = [
                [
                    component
                    for component in stereo.components(
                        stereo.color_masks(frames[cam])[color]
                    )
                    if 15 <= component["area"] <= 1200
                ]
                for cam in range(2)
            ]
        except KeyError:
            continue

        for left, right in itertools.product(*blobs):
            try:
                rays = [
                    stereo.camera_ray(
                        sim,
                        stereo.CAMERAS[cam],
                        np.array(
                            [blob["cx"], blob["cy"]],
                            dtype=float,
                        ),
                    )[:2]
                    for cam, blob in enumerate((left, right))
                ]

                xyz, errors = stereo.triangulate(rays)
                xyz = np.asarray(xyz, dtype=float)
                residual = float(max(errors))

            except (
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
            ):
                continue

            if not np.isfinite(xyz).all():
                continue

            # Unlike ground-object detection, retain
            # upper stack observations.
            if not 0.01 <= xyz[2] <= 0.42:
                continue

            if residual > 0.005:
                continue

            detections.append({
                "color": color,
                "xyz": xyz,
                "residual_m": residual,
            })

    return detections


def observe_support_evidence(sim, supported, attempted_id):
    """Find positive evidence at goal or away on the ground.

    Does not infer absence from occlusion.
    """
    detections = triangulated_components(sim)

    goal = np.array([
        float(sim.config.goal_x),
        float(sim.config.goal_y),
    ])

    supported = list(supported)
    attempted_id = int(attempted_id)

    # Expected centers for the current ordered
    # provisional stack, including attempted placement.
    expected = {}
    height = 0.0

    for idx in supported:
        spec = sim.config.objects[idx]
        object_height = float(spec.size[2])

        expected[idx] = height + object_height / 2
        height += object_height

    if attempted_id not in expected:
        spec = sim.config.objects[attempted_id]
        expected[attempted_id] = (
            height + float(spec.size[2]) / 2
        )

    evidence = {}

    for idx, expected_z in expected.items():
        spec = sim.config.objects[idx]
        material = spec.material
        half_height = float(spec.size[2]) / 2

        matching = [
            d for d in detections
            if d["color"] == material
        ]

        at_goal = [
            d for d in matching
            if (
                np.linalg.norm(d["xyz"][:2] - goal) < 0.035
                and abs(d["xyz"][2] - expected_z) < 0.035
            )
        ]

        on_ground_away = [
            d for d in matching
            if (
                np.linalg.norm(d["xyz"][:2] - goal) > 0.09
                and abs(d["xyz"][2] - half_height) < 0.018
            )
        ]

        # Same-color objects are not safely distinguishable
        # without additional identity evidence.
        same_color_ids = [
            j for j, other in enumerate(sim.config.objects)
            if other.material == material
        ]

        unambiguous_color = len(same_color_ids) == 1

        status = "unknown"

        if unambiguous_color:
            if at_goal and not on_ground_away:
                status = "goal_position_observed"
            elif on_ground_away and not at_goal:
                status = "ground_displacement_observed"

        evidence[idx] = {
            "status": status,
            "expected_center_z_m": float(expected_z),
            "goal_matches": len(at_goal),
            "ground_matches": len(on_ground_away),
            "identity_unambiguous": unambiguous_color,
        }

    return {
        "evidence": evidence,
        "detections": [
            {
                "color": d["color"],
                "xyz": d["xyz"].tolist(),
                "residual_m": d["residual_m"],
            }
            for d in detections
        ],
    }


def reconcile_provisional_stack(
    sim, supported, attempted_id, observation
):
    """Only correct support using positive displacement evidence.

    Never label an object physically supported merely because
    its release completed. Such additions remain provisional.
    """
    corrected = list(supported)
    removed = []

    for idx in list(corrected):
        evidence = observation["evidence"].get(idx, {})
        if evidence.get("status") == "ground_displacement_observed":
            corrected.remove(idx)
            removed.append(idx)

    attempted_evidence = observation["evidence"].get(
        attempted_id, {}
    )

    # If existing support was visibly displaced, the new
    # placement cannot be assumed physically successful.
    # Preserve it as unconfirmed rather than adding it
    # to the stack belief.
    add_provisionally = (
        attempted_id not in corrected
        and not removed
        and attempted_evidence.get("status")
        != "ground_displacement_observed"
    )

    if add_provisionally:
        corrected.append(attempted_id)

    return {
        "provisional_supported_ids": corrected,
        "removed_by_visual_evidence": removed,
        "attempted_addition_provisional": add_provisionally,
        "attempted_evidence": attempted_evidence,
    }
