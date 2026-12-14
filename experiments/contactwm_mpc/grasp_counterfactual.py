"""ContactWM grasp-and-lift counterfactual planning.

Observation-derived belief -> candidate actions ->
recursive learned prediction -> candidate selection.

Simulator measurements are strictly offline evaluation.
"""

import argparse
import contextlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import (
    scene_split,
    row_hand_parts,
)

from experiments.contactwm_mpc.release_counterfactual import (
    ARCHIVE,
    HORIZON,
    make_env,
    image,
    signature,
    imagine,
)

NAMES = (
    "nominal",
    "slow",
    "tighten",
    "tighten_more",
    "tighten_first",
)

BLOCKS = 4
STEPS = BLOCKS * 5
LIFT_THRESHOLD = 0.020
MARGIN = 0.05


def phase_name(label):
    return str(label).rsplit("/", 1)[-1]


def measure(env, mapping, target):
    """Privileged measurements for offline evaluation only."""

    physical = env.env.privileged()

    xyz = np.asarray(
        physical["object_pose"]
    )[mapping, :3].copy()

    hand = np.asarray(
        physical["object_hand_contacts"]
    )[mapping] > 0

    ground = np.asarray(
        physical["object_ground_contacts"]
    )[mapping] > 0

    table = np.asarray(
        physical["object_table_support"]
    )[mapping].astype(bool)

    graph = np.asarray(
        physical["object_support"],
        dtype=bool,
    )

    supported = (
        graph.any(axis=0)[mapping]
        | table
        | ground
    )

    parts = np.asarray(
        row_hand_parts(env.env.history[-1])[0]
    ).reshape(4)[mapping]

    return {
        "xyz": xyz.tolist(),
        "held": bool(
            hand[target] and not supported[target]
        ),
        "hand_parts": int(parts[target]),
        "supported": bool(supported[target]),
        "ground": bool(ground[target]),
    }


def outcome(start, end, target):
    """Evaluate task-relevant physical grasp outcome."""

    x0 = np.asarray(start["xyz"])
    x1 = np.asarray(end["xyz"])

    rise = float(
        x1[target, 2] - x0[target, 2]
    )

    others = [i for i in range(4) if i != target]

    disturbance = float(
        np.linalg.norm(
            x1[others] - x0[others],
            axis=-1
        ).mean()
    )

    grasped = bool(
        end["held"]
        and end["hand_parts"] >= 2
    )

    success = bool(
        grasped and rise >= LIFT_THRESHOLD
    )

    utility = (
        float(grasped)
        * np.clip(rise / LIFT_THRESHOLD, 0., 1.)
        - 0.25 * disturbance / LIFT_THRESHOLD
    )

    return {
        **end,
        "rise_m": rise,
        "disturbance_m": disturbance,
        "grasped": grasped,
        "lift_success": success,
        "utility": float(utility),
    }


def capture_scene(seed, max_anchors):
    """Run untouched controller and capture lift decisions."""

    agent = wm.StructuredOfficialAgent()
    agent.reset(episode_seed=seed)

    core = agent.core
    env = make_env(seed)

    anchors = []
    prefix = []

    mapping = None
    mapping_error = None

    tapped = None

    previous_phase = None
    close_delta = np.zeros(22)
    saw_close = False
    captured_attempt = False

    peak = 0
    stage_steps = []
    success = False
    info = {}

    original_make = core.make_environment

    def capture():
        nonlocal tapped

        detached = original_make()

        if getattr(core, "initializing", False):
            return detached

        if not hasattr(core, "policy"):
            return detached

        front = core.stream.filter

        target = getattr(core.policy, "index", None)

        if target is None:
            return detached

        target = int(target)

        if not 0 <= target < 4:
            return detached

        tapped = {
            "step": int(core.t),
            "target": target,
            "phase": str(core.policy.phase),
            "state": front.snapshot(),
            "history": np.stack(
                list(front.history)
            ).copy(),
            "ages": front.ages.copy(),
            "visible": front.visible.copy(),
            "bounds": core.physical[
                "object_bounds"
            ].copy(),
        }

        return detached

    core.make_environment = capture

    try:
        for step in range(HORIZON):

            if step % 5 == 0:

                frame = image(env)
                tapped = None

                block = agent.step(frame)

                if mapping is None and core.ready:

                    estimated = core.physical[
                        "object_pose"
                    ][:, :3]

                    actual = np.asarray(
                        env.env.privileged()["object_pose"]
                    )[:, :3]

                    distances = np.linalg.norm(
                        estimated[:, None]
                        - actual[None],
                        axis=-1,
                    )

                    rows, cols = linear_sum_assignment(
                        distances
                    )

                    assert np.array_equal(
                        rows, np.arange(4)
                    )

                    mapping = cols
                    mapping_error = distances[
                        rows, cols
                    ]

                labels = (
                    [
                        phase_name(label)
                        for label in core.records[-1]["labels"]
                    ]
                    if core.ready and core.records
                    else []
                )

                is_lift = (
                    tapped is not None
                    and len(labels) == 5
                    and all(x == "lift" for x in labels)
                    and int(core.policy.index)
                        == tapped["target"]
                )

                # Choose anchors using controller phase
                # and observed command history only.
                eligible = (
                    len(anchors) < max_anchors
                    and is_lift
                    and saw_close
                    and not captured_attempt
                    and mapping is not None
                    and step <= HORIZON - STEPS - 5
                )

                if eligible:

                    anchor = tapped.copy()

                    anchor.update(
                        nominal=block.copy(),
                        close_delta=close_delta.copy(),
                        mapping=mapping.copy(),
                        mapping_error=mapping_error.copy(),
                        prefix=np.asarray(
                            prefix,
                            dtype=np.float32
                        ).reshape(-1, 25),
                        signature=signature(env, frame),
                    )

                    # Ground truth is stored separately and
                    # never used to generate or rank candidates.
                    anchor["initial_truth"] = measure(
                        env,
                        mapping,
                        anchor["target"],
                    )

                    anchor["controller_trace"] = {}

                    assert len(anchor["prefix"]) == step

                    anchors.append(anchor)
                    captured_attempt = True

                # Recover the effective direction of the
                # calibrated finger-closing trajectory.
                # Do not assume positive action means closing.
                if tapped is not None and len(labels) == 5:

                    q = tapped["state"]["q"].copy()

                    for action, phase in zip(block, labels):

                        q_next = wm.command_update(
                            q, action[None]
                        )

                        if phase == "close":

                            if previous_phase != "close":
                                close_delta[:] = 0.
                                saw_close = True
                                captured_attempt = False

                            close_delta += (
                                q_next[3:] - q[3:]
                            )

                        previous_phase = phase
                        q = q_next

            action = block[step % 5].copy()
            prefix.append(action)

            _, _, terminated, truncated, info = env.step(
                action
            )

            peak = max(peak, int(info["placed"]))

            while len(stage_steps) < info["placed"]:
                stage_steps.append(step + 1)

            for anchor in anchors:

                relative = step + 1 - anchor["step"]

                if relative in (5, 10, 20):

                    physical = measure(
                        env,
                        anchor["mapping"],
                        anchor["target"],
                    )

                    anchor["controller_trace"][
                        str(relative)
                    ] = outcome(
                        anchor["initial_truth"],
                        physical,
                        anchor["target"],
                    )

            if terminated or truncated:
                success = bool(info["success"])
                break

        regression = {
            "max_placed": peak,
            "final_count": int(info.get("count", 0)),
            "steps": step + 1,
            "stage_steps": stage_steps,
            "success": success,
        }

        return anchors, regression

    finally:
        env.close()


def effective_path(q, sequence):
    """Actual calibrated command targets after clipping."""

    q = q.copy()
    path = []

    for action in sequence.reshape(-1, 25):
        q = wm.command_update(q, action[None])
        path.append(q.copy())

    return np.stack(path)


def generate(anchor):
    """Construct candidates using observed commands only."""

    q0 = anchor["state"]["q"]
    nominal = anchor["nominal"].copy()

    closing = anchor["close_delta"].copy()

    # Follow the calibrated grasp's own closing direction.
    # Bound additional changes for individual finger joints.
    closing[np.abs(closing) < 0.01] = 0.

    if np.max(np.abs(closing)) > 0:
        closing /= np.max(np.abs(closing))

    proposed = {}

    for name in NAMES:

        q_ref = q0.copy()
        q_alt = q0.copy()

        sequence = []

        extra = {
            "nominal": 0.,
            "slow": 0.,
            "tighten": 0.05,
            "tighten_more": 0.10,
            "tighten_first": 0.05,
        }[name]

        for t in range(BLOCKS):

            block = nominal.copy()

            # Beyond the first block, extrapolate the
            # observed lift command with fixed finger targets.
            if t > 0:
                block[:, 3:] = 0.

            adjusted = []

            for j, action in enumerate(block):

                q_ref = wm.command_update(
                    q_ref, action[None]
                )

                a = action.copy()

                if name == "slow":
                    a[2] *= 0.5

                if name == "tighten_first" and t == 0:
                    a[:3] = 0.

                if t == 0 and extra > 0:

                    desired = np.clip(
                        q_ref[3:]
                        + extra * closing * (j + 1) / 5.,
                        wm.low[3:],
                        wm.high[3:],
                    )

                    a[3:] = np.clip(
                        (desired - q_alt[3:])
                        / wm.scale[3:],
                        -1., 1.
                    )

                a = np.clip(
                    a, -1., 1.
                ).astype(np.float32)

                q_alt = wm.command_update(
                    q_alt, a[None]
                )

                adjusted.append(a)

            sequence.append(np.stack(adjusted))

        proposed[name] = np.stack(sequence)

    # Remove candidates with identical effective commands.
    result = {}
    paths = {}

    for name, sequence in proposed.items():

        path = effective_path(q0, sequence)

        if any(
            np.allclose(
                path, old,
                atol=1e-6, rtol=0
            )
            for old in paths.values()
        ):
            continue

        result[name] = sequence
        paths[name] = path

    assert "nominal" in result

    return result


def predicted_utility(anchor, prediction):

    target = anchor["target"]
    others = [i for i in range(4) if i != target]

    x0 = anchor["state"]["x"] * wm.SCALE
    x1 = np.asarray(prediction["xyz"])
    p = np.asarray(prediction["p"])

    rise = float(
        x1[target, 2] - x0[target, 2]
    )

    disturbance = float(
        np.linalg.norm(
            x1[others] - x0[others],
            axis=-1
        ).mean()
    )

    score = (
        p[target, 1]
        * np.clip(rise / LIFT_THRESHOLD, 0., 1.)
        - 0.25 * disturbance / LIFT_THRESHOLD
    )

    return {
        "score": float(score),
        "held_probability": float(p[target, 1]),
        "rise_m": rise,
        "disturbance_m": disturbance,
    }


def rigid_prediction(anchor, sequence):
    """Non-learned probability-weighted hand-following."""

    state = anchor["state"]

    q0 = state["q"]
    q1 = effective_path(q0, sequence)[-1]

    xyz = state["x"].copy() * wm.SCALE

    xyz += (
        state["p"][:, 1, None]
        * (q1[:3] - q0[:3])
    )

    return {
        "xyz": xyz.tolist(),
        "p": state["p"].tolist(),
    }


def select(scores):

    best = max(
        scores,
        key=lambda name: scores[name]["score"],
    )

    if (
        scores[best]["score"]
        - scores["nominal"]["score"]
        <= MARGIN
    ):
        return "nominal"

    return best


def run_branch(seed, anchor, sequence):
    """Replay the matched physical state and execute candidate."""

    env = make_env(seed)

    try:
        for action in anchor["prefix"]:

            _, _, terminated, truncated, _ = env.step(
                action
            )

            if terminated or truncated:
                raise RuntimeError(
                    "Prefix terminated unexpectedly"
                )

        assert (
            signature(env, image(env))
            == anchor["signature"]
        ), "Unmatched physical branch"

        initial = measure(
            env,
            anchor["mapping"],
            anchor["target"],
        )

        assert initial == anchor["initial_truth"]

        outcomes = {}

        for t, action in enumerate(
            sequence.reshape(-1, 25), 1
        ):

            _, _, terminated, truncated, _ = env.step(
                action
            )

            if terminated or truncated:
                raise RuntimeError(
                    "Unexpected candidate termination"
                )

            if t in (5, 10, 20):

                physical = measure(
                    env,
                    anchor["mapping"],
                    anchor["target"],
                )

                outcomes[str(t)] = outcome(
                    initial,
                    physical,
                    anchor["target"],
                )

        return outcomes

    finally:
        env.close()


def evaluate_anchor(seed, anchor, out):

    sequences = generate(anchor)

    models = {
        "contactwm": "temporal_action_blind_2031",
        "backbone": "frozen_v1",
    }

    scores = {
        "contactwm": {},
        "backbone": {},
        "rigid": {},
    }

    predictions = {}

    # All predictions and decisions are completed
    # before measuring alternative simulator outcomes.
    for name, sequence in sequences.items():

        predictions[name] = {}

        for model, checkpoint in models.items():

            prediction = imagine(
                anchor, sequence, checkpoint
            )

            predictions[name][model] = prediction

            scores[model][name] = predicted_utility(
                anchor, prediction["4"]
            )

        rigid = rigid_prediction(anchor, sequence)

        scores["rigid"][name] = predicted_utility(
            anchor, rigid
        )

    choices = {
        model: select(values)
        for model, values in scores.items()
    }

    branches = {}

    for name, sequence in sequences.items():

        print(
            "[BRANCH]", seed, anchor["step"], name,
            flush=True,
        )

        branches[name] = run_branch(
            seed, anchor, sequence
        )

        result = branches[name]["20"]

        print(
            "[PHYSICS]",
            "rise_mm", round(1000*result["rise_m"], 2),
            "held", result["held"],
            "parts", result["hand_parts"],
            "success", result["lift_success"],
            flush=True,
        )

    choices["nominal"] = "nominal"

    choices["oracle"] = max(
        branches,
        key=lambda name: (
            branches[name]["20"]["lift_success"],
            branches[name]["20"]["utility"],
        )
    )

    # Save raw anchor and trajectories for reproducibility.
    np.savez_compressed(
        out / f"{seed}_{anchor['step']}_anchor.npz",
        **anchor["state"],
        history=anchor["history"],
        ages=anchor["ages"],
        visible=anchor["visible"],
        bounds=anchor["bounds"],
        prefix=anchor["prefix"],
        nominal=anchor["nominal"],
        close_delta=anchor["close_delta"],
        mapping=anchor["mapping"],
        candidate_names=np.asarray(list(sequences)),
        candidate_actions=np.stack(
            list(sequences.values())
        ),
    )

    print("[CHOICES]", choices)

    for model, values in scores.items():

        print(
            "[PREDICTIONS]", model,
            {
                name: {
                    "score": round(value["score"], 4),
                    "p_held": round(
                        value["held_probability"], 4
                    ),
                    "rise_mm": round(
                        1000*value["rise_m"], 2
                    ),
                }
                for name, value in values.items()
            },
            flush=True,
        )

    return {
        "seed": seed,
        "step": anchor["step"],
        "target": anchor["target"],
        "mapping_error_m": anchor[
            "mapping_error"
        ].tolist(),
        "initial_truth": anchor["initial_truth"],
        "initial_p": anchor["state"]["p"].tolist(),
        "close_delta": anchor["close_delta"].tolist(),
        "controller_trace": anchor["controller_trace"],
        "predictions": predictions,
        "scores": scores,
        "choices": choices,
        "branches": branches,
    }


def summarize(records):

    print("\n========== GRASP PLANNING SUMMARY ==========")

    print("Anchors:", len(records))

    if not records:
        return {"anchors": 0}

    scenes = sorted({r["seed"] for r in records})

    print("Distinct scenes:", len(scenes))

    nominal_success = np.asarray([
        r["branches"]["nominal"]["20"]["lift_success"]
        for r in records
    ], dtype=int)

    metrics = {}

    def evaluate(name, selected):

        successes = np.asarray([
            x["lift_success"] for x in selected
        ], dtype=int)

        result = {
            "lift_success_rate": float(successes.mean()),
            "mean_utility": float(np.mean([
                x["utility"] for x in selected
            ])),
            "mean_rise_mm": float(1000*np.mean([
                x["rise_m"] for x in selected
            ])),
            "mean_disturbance_mm": float(1000*np.mean([
                x["disturbance_m"] for x in selected
            ])),
            "rescues": int(
                (successes > nominal_success).sum()
            ),
            "regressions": int(
                (successes < nominal_success).sum()
            ),
        }

        print(name, json.dumps(result))

        return result

    for method in (
        "nominal",
        "contactwm",
        "backbone",
        "rigid",
        "oracle",
    ):

        selected = [
            r["branches"][r["choices"][method]]["20"]
            for r in records
        ]

        metrics[method] = evaluate(method, selected)

        metrics[method]["choices"] = dict(Counter(
            r["choices"][method] for r in records
        ))

    # Actual untouched controller, not the open-loop template.
    metrics["actual_controller"] = evaluate(
        "actual_controller",
        [r["controller_trace"]["20"] for r in records],
    )

    fixed = {}

    for name in NAMES:

        selected = [
            r["branches"].get(
                name, r["branches"]["nominal"]
            )["20"]
            for r in records
        ]

        fixed[name] = evaluate(
            "fixed_" + name, selected
        )

    best_fixed = max(
        fixed,
        key=lambda name: (
            fixed[name]["lift_success_rate"],
            fixed[name]["mean_utility"],
        )
    )

    random_success = float(np.mean([
        np.mean([
            b["20"]["lift_success"]
            for b in r["branches"].values()
        ])
        for r in records
    ]))

    informative = sum(
        len({
            b["20"]["lift_success"]
            for b in r["branches"].values()
        }) > 1
        for r in records
    )

    # Compare action-dependent rankings, not merely
    # overall contact classification accuracy.
    ranking = {}

    for model in (
        "contactwm", "backbone", "rigid"
    ):

        correct = 0.
        pairs = 0

        for r in records:

            names = list(r["branches"])

            for i, a in enumerate(names):
                for b in names[:i]:

                    sa = r["branches"][a]["20"][
                        "lift_success"
                    ]
                    sb = r["branches"][b]["20"][
                        "lift_success"
                    ]

                    td = int(sa) - int(sb)

                    if td == 0:
                        continue

                    pd = (
                        r["scores"][model][a]["score"]
                        - r["scores"][model][b]["score"]
                    )

                    correct += (
                        0.5 if abs(pd) <= 1e-5
                        else float(
                            np.sign(pd) == np.sign(td)
                        )
                    )

                    pairs += 1

        ranking[model] = {
            "informative_pairs": pairs,
            "accuracy": (
                correct / pairs if pairs else None
            ),
        }

    # A direct measure of whether ContactWM recovers
    # failures of the actual closed-loop controller.
    controller_comparison = {}

    actual = np.asarray([
        r["controller_trace"]["20"]["lift_success"]
        for r in records
    ], dtype=int)

    for model in (
        "contactwm", "backbone", "rigid", "oracle"
    ):

        selected = np.asarray([
            r["branches"][r["choices"][model]]["20"][
                "lift_success"
            ]
            for r in records
        ], dtype=int)

        controller_comparison[model] = {
            "rescues": int((selected > actual).sum()),
            "regressions": int((selected < actual).sum()),
        }

    print("Informative anchors:", informative)
    print("Random success rate:", random_success)
    print("Best fixed:", best_fixed)
    print("Ranking:", ranking)

    print(
        "Comparison with actual controller:",
        controller_comparison,
    )

    return {
        "anchors": len(records),
        "distinct_scenes": len(scenes),
        "informative_anchors": informative,
        "metrics": metrics,
        "fixed": fixed,
        "best_fixed": best_fixed,
        "random_success_rate": random_success,
        "ranking": ranking,
        "controller_comparison": controller_comparison,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--scenes", type=int, default=12)
    parser.add_argument("--offset", type=int, default=36)
    parser.add_argument("--anchors", type=int, default=2)

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    args.out.mkdir(
        parents=True, exist_ok=False
    )

    wm.load_components()

    assert list(wm.CAL["joint_names"][:3]) == [
        "wrist_x", "wrist_y", "wrist_z"
    ]

    archive = json.loads(ARCHIVE.read_text())

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        args.offset:args.offset + args.scenes
    ]

    records = []

    for expected in episodes:

        seed = int(expected["scene_seed"])

        assert scene_split(seed) == "val"

        print("[CAPTURE]", seed, flush=True)

        with (
            args.out / f"{seed}_capture.log"
        ).open("w") as log:

            with contextlib.redirect_stdout(log):

                anchors, regression = capture_scene(
                    seed, args.anchors
                )

        # All instrumentation must reproduce
        # the original full-episode controller result.
        for key, value in regression.items():
            assert value == expected[key], (
                "Nominal regression mismatch",
                seed, key, value, expected[key]
            )

        print("[PASS NOMINAL REGRESSION]", seed)

        for anchor in anchors:

            if "20" not in anchor["controller_trace"]:
                print(
                    "[CENSORED ANCHOR]",
                    seed, anchor["step"]
                )
                continue

            print(
                "[ANCHOR]", seed,
                "step", anchor["step"],
                "target", anchor["target"],
                "p_held", round(
                    float(
                        anchor["state"]["p"][
                            anchor["target"], 1
                        ]
                    ), 4
                ),
                "closing_joints", int(np.sum(
                    np.abs(anchor["close_delta"]) > 0.01
                )),
                "actual_controller_success",
                anchor["controller_trace"]["20"][
                    "lift_success"
                ],
                flush=True,
            )

            records.append(
                evaluate_anchor(seed, anchor, args.out)
            )

            (args.out / "records.json").write_text(
                json.dumps(
                    records,
                    indent=2,
                    allow_nan=False,
                )
            )

    report = summarize(records)

    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print("[SAVED]", args.out)


if __name__ == "__main__":
    main()
