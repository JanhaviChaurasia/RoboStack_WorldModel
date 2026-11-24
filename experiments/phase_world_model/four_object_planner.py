"""Four-object hybrid world-model planning.

Uses:
- RGB stereo object-center measurements
- Oracle-assisted object identity and dimensions (development only)
- Existing state-conditioned hybrid physical world model
- Branching physical-state rollouts
- 1800-control-step planning budget

No simulator actions executed by this module.
No JEPA contribution to decisions yet.

This is the high-level planning interface to be integrated
with the observation-updated stacking executor.
"""

import argparse
import itertools

import numpy as np

from experiments.world_model_transfer import prepare_two_box as stereo
from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
)
from experiments.phase_world_model.hybrid_world_model import (
    ObjectState,
    WorldState,
    PhaseAction,
)
from experiments.phase_world_model.two_layer_planner import (
    AnchoredHybridWorldModel,
    rollout_order,
)
from experiments.phase_world_model.object_conditioned_world_model import (
    training_examples,
)

LIMIT = 1800


def detect_all_objects(sim):
    """Return all individually associated stereo detections.

    Physical positions come from RGB stereo.

    Object identity association uses configuration XY,
    and object dimensions remain privileged development aids.

    Same-color objects are NOT collapsed into one detection.
    """

    frames = sim.render()
    detections = []

    for color in sorted({
        spec.material for spec in sim.config.objects
    }):
        try:
            blobs = [
                [
                    d for d in stereo.components(
                        stereo.color_masks(frames[cam])[color]
                    )
                    if 15 <= d["area"] <= 400
                ]
                for cam in range(2)
            ]
        except KeyError:
            continue

        for left, right in itertools.product(
            blobs[0], blobs[1]
        ):
            try:
                rays = [
                    stereo.camera_ray(
                        sim,
                        stereo.CAMERAS[cam],
                        np.asarray(
                            [d["cx"], d["cy"]],
                            dtype=float,
                        ),
                    )[:2]
                    for cam, d in enumerate((left, right))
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

            if not .015 <= xyz[2] <= .12:
                continue

            if residual > .008:
                continue

            for idx, spec in enumerate(sim.config.objects):
                if spec.material != color:
                    continue

                xy_error = float(np.linalg.norm(
                    np.asarray(spec.xy, dtype=float)
                    - xyz[:2]
                ))

                if xy_error > .035:
                    continue

                detections.append({
                    "id": int(idx),
                    "color": color,
                    "xyz": xyz.copy(),
                    "residual": residual,
                    "xy_error": xy_error,
                    "association_cost": (
                        xy_error + 3 * residual
                    ),
                })

    # Multiple stereo pairs may identify the same object.
    # Keep only unambiguous best matches per physical ID.
    grouped = {}

    for row in detections:
        grouped.setdefault(row["id"], []).append(row)

    accepted = []

    for object_id, options in grouped.items():
        options.sort(
            key=lambda r: r["association_cost"]
        )

        if len(options) > 1:
            first, second = options[:2]

            # Distinct, similarly plausible locations
            # cannot be safely treated as one object.
            distance = np.linalg.norm(
                first["xyz"] - second["xyz"]
            )

            cost_gap = (
                second["association_cost"]
                - first["association_cost"]
            )

            if distance > .02 and cost_gap < .005:
                print(
                    f"[AMBIGUOUS ID] object={object_id}",
                    flush=True,
                )
                continue

        accepted.append(options[0])

    return sorted(accepted, key=lambda r: r["id"])


def make_belief(sim, observations):
    objects = []

    for row in observations:
        object_id = row["id"]

        # Oracle-assisted object size; must eventually
        # be replaced with visual dimension estimation.
        height = float(
            sim.config.objects[object_id].size[2]
        )

        objects.append(ObjectState(
            object_id=object_id,
            xyz=tuple(float(v) for v in row["xyz"]),
            height=height,
            status="ground",
            confidence=1.0,
        ))

    return WorldState(
        objects=tuple(objects),
        held_id=None,
        stack_ids=(),
        remaining_steps=LIMIT - int(sim.elapsed_steps),
    )


def actions_for_order(order):
    return [
        PhaseAction(phase, object_id)
        for object_id in order
        for phase in ("pickup", "transport", "release")
    ]


def plan(sim):
    observations = detect_all_objects(sim)

    print("\n========== OBJECT-CENTRIC RGB BELIEF ==========")

    for row in observations:
        height = sim.config.objects[row["id"]].size[2]

        print(
            f"[OBJECT] id={row['id']} "
            f"color={row['color']} "
            f"xyz={np.round(row['xyz'], 4).tolist()} "
            f"height_cm={100*height:.2f} "
            f"residual_mm={1000*row['residual']:.3f}",
            flush=True,
        )

    if not observations:
        print("[NO OBJECTS OBSERVED]")
        return

    state = make_belief(sim, observations)

    anchors = {
        row["id"]: tuple(float(v) for v in row["xyz"])
        for row in observations
    }

    model = AnchoredHybridWorldModel(
        training_examples(),
        anchors,
    )

    object_ids = tuple(
        obj.object_id for obj in state.objects
    )

    candidates = []

    for order in itertools.permutations(object_ids):
        result = rollout_order(
            model,
            state,
            actions_for_order(order),
        )

        candidates.append({
            "order": order,
            "height": result["expected_height_cm"],
            "steps": result["expected_control_steps"],
            "p_two": result["p_two_supported"],
        })

    candidates.sort(
        key=lambda row: (
            -row["height"],
            row["steps"],
            row["order"],
        )
    )

    print("\n========== HYBRID WORLD-MODEL PLANS ==========")
    print(
        f"[CANDIDATES] {len(candidates)} "
        f"from {len(object_ids)} visible objects",
        flush=True,
    )

    for row in candidates[:10]:
        print(
            f"[PLAN] order={row['order']} "
            f"expected_height_cm={row['height']:.3f} "
            f"expected_steps={row['steps']:.1f} "
            f"p_two={row['p_two']:.4f}",
            flush=True,
        )

    if candidates:
        best = candidates[0]

        print(
            f"\n[WORLD MODEL SELECTED] {best['order']}",
            flush=True,
        )

        print(
            "[WARNING] Phase durations are from earlier "
            "development data, not calibrated for the "
            "current fast controller.",
            flush=True,
        )
        print(
            "[WARNING] Third/fourth-layer support and "
            "failure predictions are not validated.",
            flush=True,
        )
        print(
            "[WARNING] JEPA is not yet used in "
            "this high-level action selection.",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=100275
    )
    args = parser.parse_args()

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,
            terminate_on_ground=False,
        ),
        args.seed,
    )

    sim = None

    try:
        env.reset(("init", args.seed))
        sim = env.env
        sim.resolution = 128

        plan(sim)

    finally:
        if sim is not None:
            sim.close()


if __name__ == "__main__":
    main()
