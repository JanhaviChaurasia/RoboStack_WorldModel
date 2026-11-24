"""Observation-updated two-layer hybrid world-model MPC.

The WORLD MODEL predicts distributions of physical next states
through pickup, transport and release, including time costs.

The PLANNER uses those rollouts to select the first object,
then replans continuation from the observed post-placement state.

The CONTROLLER executes existing frozen manipulation primitives.

Limitations:
- Oracle-assisted object identification and dimensions.
- Proprioception-dependent execution.
- No learned recovery policy yet.
- Two-layer research prototype, not final RGB-only submission.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
    find_target,
    clearance_transport,
    first_layer_release,
)
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.phase_world_model.collect_counterfactuals import (
    install_budget_guard,
    finalize,
    BudgetReached,
)
from experiments.phase_world_model.hybrid_world_model import (
    ObjectState,
    WorldState,
    PhaseAction,
)
from experiments.phase_world_model.two_layer_planner import (
    AnchoredHybridWorldModel,
    choose_order,
    make_state,
    rollout_order,
)
from experiments.phase_world_model.object_conditioned_world_model import (
    training_examples,
)

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "two_layer_mpc"
)

LIMIT = 1800
RESERVE = 100


def detect(sim, color, exclude=()):
    """Stereo detection with post-manipulation fallback.

    First try the existing detector. If original-position
    association rejects the object, triangulate it using
    its color and current camera observations.

    Object ID remains oracle-assisted for this prototype,
    but the grasp position comes from RGB stereo.
    """

    result = find_target(
        sim,
        exclude=exclude,
        preferred=(color,),
    )

    if result is not None:
        object_id, name, xyz, residual = result
        return {
            "object_id": int(object_id),
            "color": str(name),
            "xyz": np.asarray(xyz, dtype=float),
            "residual": float(residual),
        }

    from experiments.world_model_transfer import (
        prepare_two_box as stereo
    )

    frames = sim.render()

    detections = []

    for cam in range(2):
        mask = stereo.color_masks(frames[cam])[color]
        detections.append([
            d for d in stereo.components(mask)
            if 15 <= d["area"] <= 400
        ])

    print(
        f"[STEREO FALLBACK] color={color} "
        f"camera_blobs={[len(x) for x in detections]}",
        flush=True,
    )

    candidates = []

    for left in detections[0]:
        for right in detections[1]:
            try:
                rays = [
                    stereo.camera_ray(
                        sim,
                        stereo.CAMERAS[cam],
                        np.asarray(
                            [det["cx"], det["cy"]], dtype=float
                        ),
                    )[:2]
                    for cam, det in enumerate((left, right))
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

            # This fallback is for an object lying on the
            # ground, not for an object currently held.
            if not .015 <= xyz[2] <= .12:
                continue

            if residual > .008:
                continue

            candidates.append((residual, xyz))

    candidates.sort(key=lambda item: item[0])

    if candidates:
        print(
            f"[STEREO CANDIDATES] color={color} "
            f"step={sim.elapsed_steps} count={len(candidates)}",
            flush=True,
        )
        for rank, (res, xyz) in enumerate(candidates):
            print(
                f"  candidate={rank} "
                f"xyz={np.round(xyz, 4).tolist()} "
                f"residual_mm={1000 * res:.3f}",
                flush=True,
            )

    if not candidates:
        print(
            f"[STEREO FALLBACK] {color}: no valid "
            "triangulation",
            flush=True,
        )
        return None

    # Associate stereo detections to INDIVIDUAL objects.
    # Multiple objects sharing a color are not ambiguity.
    # Config XY is used for development identity association
    # only; the grasp target remains stereo-derived.
    matches = []

    for residual, xyz in candidates:
        for idx, spec in enumerate(sim.config.objects):
            if idx in exclude or spec.material != color:
                continue

            xy_error = float(np.linalg.norm(
                np.asarray(spec.xy, dtype=float) - xyz[:2]
            ))

            if xy_error > .035:
                continue

            matches.append((
                xy_error + 3.0 * residual,
                int(idx),
                xyz,
                float(residual),
                xy_error,
            ))

    matches.sort(key=lambda x: (x[0], x[1]))

    if not matches:
        print(
            f"[ASSOCIATION] {color}: no object-ID match",
            flush=True,
        )
        return None

    # Retain the best match for each distinct object ID.
    unique = {}

    for score, idx, xyz, residual, xy_error in matches:
        if idx not in unique:
            unique[idx] = (
                score, idx, xyz, residual, xy_error
            )

    for score, idx, xyz, residual, xy_error in unique.values():
        print(
            f"[OBJECT HYPOTHESIS] color={color} "
            f"id={idx} xyz={np.round(xyz, 4).tolist()} "
            f"xy_error_cm={xy_error * 100:.2f} "
            f"stereo_residual_mm={residual * 1000:.3f}",
            flush=True,
        )

    # Existing controller supports one detection per color.
    # This is a deterministic association choice, NOT a
    # world-model decision among same-colored objects.
    score, idx, xyz, residual, xy_error = min(
        unique.values(),
        key=lambda x: (x[0], x[1]),
    )

    print(
        f"[ASSOCIATION SELECTED] color={color} "
        f"id={idx} xy_error_cm={xy_error * 100:.2f}",
        flush=True,
    )

    return {
        "object_id": int(idx),
        "color": color,
        "xyz": np.asarray(xyz, dtype=float),
        "residual": float(residual),
    }


def make_action_sequence(object_id):
    return [
        PhaseAction("pickup", object_id),
        PhaseAction("transport", object_id),
        PhaseAction("release", object_id),
    ]


def execute_layer(sim, choice, layer, base_id=None, support_height=None):
    """Existing controller; no simulated future used as actual pose."""

    object_id = choice["object_id"]
    color = choice["color"]

    ctl = RecoveryController(
        sim, target=object_id, color=color
    )

    # Wrist clearance for the release-to-next-object handoff.
    # Use the height of the supported stack including
    # the object being placed, plus 18 cm.
    current_support = (
        0.0 if support_height is None
        else float(support_height)
    )
    object_height = float(
        sim.config.objects[object_id].size[2]
    )

    ctl.transfer_clearance_z = min(
        .70,
        max(.40, current_support + object_height + .18)
    )

    record = {
        "layer": layer,
        "object_id": object_id,
        "color": color,
        "start_step": int(sim.elapsed_steps),
        "pickup": False,
        "transport": False,
        "placement": False,
        "withdrawal": False,
        "failure": None,
        "phase_steps": {},
    }

    pickup_start = int(sim.elapsed_steps)
    if not ctl.pickup(choice["xyz"]):
        record["failure"] = "pickup_failed"
        record["end_step"] = int(sim.elapsed_steps)
        return record

    record["phase_steps"]["pickup"] = (
        int(sim.elapsed_steps) - pickup_start
    )
    record["pickup"] = True

    # Planned support geometry, used for collision-aware
    # transport. No privileged object poses are queried.
    ctl.transport_support_height = (
        float(support_height)
        if layer >= 4 and support_height is not None
        else None
    )
    ctl.transport_object_height = float(
        sim.config.objects[object_id].size[2]
    )

    transport_start = int(sim.elapsed_steps)

    import os
    shadow = None

    if os.environ.get("ROBO_JEPA_SHADOW") == "1":
        from experiments.phase_world_model.transport_jepa_shadow import (
            TransportJEPAShadow,
        )
        shadow = TransportJEPAShadow(ctl)
        ctl.transport_shadow = shadow

    try:
        ok, reason, visual = clearance_transport(sim, ctl)
    finally:
        if shadow is not None:
            shadow.close()
            ctl.transport_shadow = None

    record["phase_steps"]["transport"] = (
        int(sim.elapsed_steps) - transport_start
    )
    record["transport"] = bool(ok)
    record["transport_reason"] = str(reason)

    # Experimental transition from uncertain transport
    # into deliberate placement. Disabled by default.
    if (
        not ok
        and reason == "persistent_possible_slip"
        and visual is not None
        and layer >= 2
        and os.environ.get(
            "ROBO_NEAR_GOAL_RELEASE", "0"
        ) == "1"
        and sim.status == "running"
    ):
        base_height = (
            float(support_height)
            if support_height is not None
            else (
                float(sim.config.objects[base_id].size[2])
                if base_id is not None else None
            )
        )

        residual = getattr(
            ctl, "last_transport_visual_residual", None
        )

        estimate = np.asarray(visual, dtype=float)
        rest_z = (
            base_height + object_height / 2
            if base_height is not None else None
        )

        xy_error = float(np.linalg.norm(
            estimate[:2] - ctl.goal
        ))

        z_error = (
            float(abs(estimate[2] - rest_z))
            if rest_z is not None else float("inf")
        )

        accepted = (
            np.all(np.isfinite(estimate))
            and residual is not None
            and np.isfinite(residual)
            and residual <= .018
            and xy_error <= .025
            and z_error <= .025
        )

        record["near_goal_release_candidate"] = {
            "accepted": bool(accepted),
            "xy_error_m": xy_error,
            "rest_height_error_m": z_error,
            "stereo_residual_m": residual,
            "expected_rest_z_m": rest_z,
        }

        print(
            "[NEAR GOAL GATE]",
            f"object={object_id}",
            f"accepted={accepted}",
            f"xy_cm={100*xy_error:.2f}",
            f"z_error_cm={100*z_error:.2f}",
            f"residual_mm={1000*residual if residual is not None else None}",
            flush=True,
        )

        if accepted:
            # This is a transport-to-placement handoff,
            # not evidence of successful physical support.
            ok = True
            record["transport"] = True
            record["near_goal_transition"] = True
            record["transport_completion"] = (
                "near_goal_uncertain_contact"
            )
            print(
                "[NEAR GOAL TRANSITION]",
                f"layer={layer}",
                f"object={object_id}",
                f"step={sim.elapsed_steps}",
                flush=True,
            )

    if not ok or visual is None:
        record["failure"] = f"transport_failed:{reason}"
        record["end_step"] = int(sim.elapsed_steps)
        return record

    placement_start = int(sim.elapsed_steps)

    if layer == 1 and os.environ.get(
        "ROBO_UNIFIED_PLACEMENT", "0"
    ) != "1":
        # Original ground placement remains the fallback.
        placed = bool(
            first_layer_release(sim, ctl, object_id)
        )
        record["placement"] = placed
        record["withdrawal"] = placed
        record["phase_steps"]["placement_withdrawal"] = (
            int(sim.elapsed_steps) - placement_start
        )
    else:
        if layer == 1:
            base_height = 0.0
        elif support_height is None:
            if base_id is None:
                raise RuntimeError("Missing supporting height")
            base_height = float(
                sim.config.objects[base_id].size[2]
            )
        else:
            base_height = float(support_height)

        assert base_height >= 0.0
        object_height = float(
            sim.config.objects[object_id].size[2]
        )

        rest_z = base_height + object_height / 2

        placed, release_reason = ctl.placement(
            np.asarray(visual, dtype=float),
            rest_z,
        )

        if (
            layer == 1
            and not placed
            and release_reason == "visual_tracking_lost"
            and os.environ.get(
                "ROBO_UNIFIED_PLACEMENT", "0"
            ) == "1"
        ):
            last = getattr(
                ctl, "last_placement_estimate", None
            )

            if last is not None:
                alignment_error = float(
                    np.linalg.norm(last[:2] - ctl.goal)
                )

                if alignment_error <= .015:
                    print(
                        "[GROUND FALLBACK]",
                        "Stereo lost; resuming validated "
                        "proprioceptive lowering",
                        f"alignment_cm={100*alignment_error:.2f}",
                        flush=True,
                    )

                    placed = bool(
                        first_layer_release(
                            sim, ctl, object_id
                        )
                    )

                    record["ground_fallback"] = True

        record["placement"] = bool(placed)
        record["placement_reason"] = str(release_reason)
        record["phase_steps"]["placement"] = (
            int(sim.elapsed_steps) - placement_start
        )

        withdrawal_start = int(sim.elapsed_steps)
        if placed:
            if record.get("ground_fallback"):
                record["withdrawal"] = True
            else:
                record["withdrawal"] = bool(
                    ctl.nonterminal_withdraw()
                )

        record["phase_steps"]["withdrawal"] = (
            int(sim.elapsed_steps) - withdrawal_start
        )

    if not record["placement"] or not record["withdrawal"]:
        record["failure"] = "placement_or_withdrawal_failed"

    record["end_step"] = int(sim.elapsed_steps)
    print(
        "[PHASE TIMING]",
        f"layer={layer}",
        f"object={object_id}",
        f"steps={record['phase_steps']}",
        flush=True,
    )
    return record


def run(seed, examples):
    output = OUT / f"scene_{seed}.json"

    if output.exists():
        print("[EXISTS]", output)
        return

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,
            terminate_on_ground=False,
        ),
        seed,
    )

    sim = None

    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        install_budget_guard(sim)

        import os

        jepa_recorder = None

        if os.environ.get("ROBO_JEPA_RECORD") == "1":
            from experiments.phase_world_model.jepa_aligned_recorder import (
                JEPAAlignedRecorder,
            )

            jepa_recorder = JEPAAlignedRecorder(sim)

        initial = {}

        for color in ("orange", "purple"):
            choice = detect(sim, color)
            if choice is not None:
                initial[color] = choice

        if not initial:
            print(
                f"[NO VISIBLE TARGET] scene={seed}",
                flush=True,
            )
            return

        # Use the existing world-model state construction.
        choices_tuple = {
            c: (
                v["object_id"],
                v["color"],
                v["xyz"],
                v["residual"],
            )
            for c, v in initial.items()
        }

        state = WorldState(
            objects=tuple(
                ObjectState(
                    object_id=v["object_id"],
                    xyz=tuple(float(x) for x in v["xyz"]),
                    height=float(
                        sim.config.objects[v["object_id"]].size[2]
                    ),
                    status="ground",
                )
                for v in initial.values()
            ),
            held_id=None,
            stack_ids=(),
            remaining_steps=LIMIT - int(sim.elapsed_steps),
        )

        anchors = {
            v["object_id"]: tuple(v["xyz"])
            for v in initial.values()
        }

        model = AnchoredHybridWorldModel(
            examples, anchors
        )

        if len(initial) == 2:
            selected_order, forecasts = choose_order(
                model, state, choices_tuple
            )
            first_color, second_color = selected_order.split(
                "_then_"
            )
        else:
            first_color = next(iter(initial))
            second_color = next(
                color for color in ("orange", "purple")
                if color != first_color
            )
            selected_order = f"{first_color}_then_reobserve"

            first_forecast = rollout_order(
                model,
                state,
                make_action_sequence(
                    initial[first_color]["object_id"]
                ),
            )
            forecasts = {
                selected_order: first_forecast
            }

        print(
            "[INITIAL WORLD MODEL]",
            "selected=", selected_order,
            flush=True,
        )

        for name, forecast in forecasts.items():
            print(
                "[INITIAL FORECAST]",
                name,
                "height_cm=",
                round(forecast["expected_height_cm"], 3),
                "p_two=",
                round(forecast["p_two_supported"], 4),
                "expected_steps=",
                round(forecast["expected_control_steps"], 1),
                flush=True,
            )

        result = {
            "scene": seed,
            "initial_selected_order": selected_order,
            "initial_forecasts": forecasts,
            "layers": [],
            "replans": [],
            "failure": None,
        }

        # Execute FIRST model-selected placement.
        first = initial[first_color]

        print(
            "[EXECUTE FIRST]",
            first_color,
            flush=True,
        )

        try:
            first_result = execute_layer(
                sim, first, layer=1
            )
            result["layers"].append(first_result)

            if first_result["failure"]:
                result["failure"] = first_result["failure"]

            else:
                # Update belief using the observed successful
                # execution, NOT a sampled WM prediction.
                #
                # Actual physical support truth is retained
                # only as an offline scoring diagnostic.
                first_id = first["object_id"]

                updated_first = replace(
                    state.get(first_id),
                    status="supported",
                )

                object_height = updated_first.height

                updated_first = replace(
                    updated_first,
                    xyz=(
                        float(sim.config.goal_x),
                        float(sim.config.goal_y),
                        object_height / 2,
                    ),
                )

                state = replace(
                    state.update_object(updated_first),
                    held_id=None,
                    stack_ids=(first_id,),
                    remaining_steps=LIMIT - int(sim.elapsed_steps),
                    observation_uncertain=False,
                )

                # Fresh observation AFTER the first placement.
                observed_second = detect(
                    sim,
                    second_color,
                    exclude=(first_id,),
                )

                replan = {
                    "step": int(sim.elapsed_steps),
                    "base_object": first_id,
                    "requested_color": second_color,
                    "remaining_steps": LIMIT - int(sim.elapsed_steps),
                    "second_visible": observed_second is not None,
                    "selected_action": "STOP",
                    "forecast": None,
                }

                if observed_second is None:
                    result["failure"] = (
                        "second_target_not_visible"
                    )

                else:
                    second_id = observed_second["object_id"]

                    # Update the second object's position using
                    # the NEW stereo measurement.
                    second_xyz = tuple(
                        float(x) for x in observed_second["xyz"]
                    )

                    if any(
                        obj.object_id == second_id
                        for obj in state.objects
                    ):
                        second_obj = replace(
                            state.get(second_id),
                            xyz=second_xyz,
                            status="ground",
                        )
                        state = state.update_object(second_obj)
                    else:
                        second_obj = ObjectState(
                            object_id=second_id,
                            xyz=second_xyz,
                            height=float(
                                sim.config.objects[second_id].size[2]
                            ),
                            status="ground",
                        )
                        state = replace(
                            state,
                            objects=state.objects + (second_obj,),
                        )

                    # The risk model currently relies on
                    # pre-pickup geometry. Update the anchor
                    # using this fresh, pre-second-pickup
                    # observation, not a privileged pose.
                    model.anchors[second_id] = tuple(
                        observed_second["xyz"]
                    )

                    forecast = rollout_order(
                        model,
                        state,
                        make_action_sequence(second_id),
                    )

                    replan["forecast"] = forecast

                    current_height_cm = (
                        100 * state.stable_height()
                    )

                    predicted_gain_cm = (
                        forecast["expected_height_cm"]
                        - current_height_cm
                    )

                    replan["predicted_gain_cm"] = (
                        predicted_gain_cm
                    )

                    enough_budget = (
                        state.remaining_steps
                        >= RESERVE
                        + sum(
                            model.stats[p]["duration"]
                            for p in (
                                "pickup", "transport", "release"
                            )
                        )
                    )

                    # Model-based continuation decision:
                    # positive expected physical gain
                    # and sufficient budget.
                    if predicted_gain_cm > 0 and enough_budget:
                        replan["selected_action"] = (
                            "ATTEMPT_SECOND_LAYER"
                        )

                result["replans"].append(replan)

                print(
                    "[WORLD MODEL REPLAN]",
                    "visible=", replan["second_visible"],
                    "remaining=", replan["remaining_steps"],
                    "predicted_gain_cm=",
                    replan.get("predicted_gain_cm"),
                    "decision=", replan["selected_action"],
                    flush=True,
                )

                if (
                    replan["selected_action"]
                    == "ATTEMPT_SECOND_LAYER"
                ):
                    print(
                        "[EXECUTE SECOND]",
                        second_color,
                        flush=True,
                    )

                    second_result = execute_layer(
                        sim,
                        observed_second,
                        layer=2,
                        base_id=first_id,
                    )

                    result["layers"].append(second_result)

                    if second_result["failure"]:
                        result["failure"] = second_result["failure"]

        except BudgetReached as exc:
            result["failure"] = str(exc)

        result["final_step"] = int(sim.elapsed_steps)

        if jepa_recorder is not None:
            jepa_path = OUT / f"scene_{seed}_jepa_aligned.npz"
            jepa_recorder.save(jepa_path)
            result["jepa_recording"] = str(jepa_path)

        result["within_budget"] = (
            result["final_step"] <= LIMIT
        )

        result["finalized_outcome"] = finalize(sim)

        score = result["finalized_outcome"]

        print(
            "[FINAL]",
            "scene=", seed,
            "height_cm=",
            round(
                100 * score["final_stable_height_m"], 3
            ),
            "objects=", score["scored_object_count"],
            "steps=", result["final_step"],
            "failure=", result["failure"],
            flush=True,
        )

        result["limitations"] = [
            "World model drives initial choice and continuation decision",
            "Replanning currently occurs after each placement",
            "No recovery planning following phase failure yet",
            "Support belief follows controller completion, not RGB verification",
            "Oracle-assisted dimensions and object association",
            "Proprioception-dependent manipulation controller",
            "Exploratory environment, hard 1800-action limit",
            "Not yet RGB-only submission-compatible",
        ]

        OUT.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2))

        print("[SAVED]", output, flush=True)

    finally:
        if sim is not None:
            sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds", nargs="+", type=int, required=True
    )
    args = parser.parse_args()

    examples = training_examples()
    assert len(examples) == 34

    for seed in args.seeds:
        if seed < 100275:
            raise ValueError(
                "Use fresh scenes >= 100275"
            )
        run(seed, examples)


if __name__ == "__main__":
    main()
