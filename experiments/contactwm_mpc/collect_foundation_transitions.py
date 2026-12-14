"""Goal-conditioned manipulation transition pilot.

Choose the foundation object before the first placement.
Use observation-only information for decisions.
Use simulator information solely for offline supervision
and counterfactual matching.
"""

import argparse
import contextlib
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc import grasp_correction_eval as base
from experiments.contactwm_mpc import recovery_grasp_audited as audit

ROOT = Path("experiments/contactwm_mpc/runs")

PRIOR_TRAINING = ROOT / "option_training120_v1"

SEED = 20261210

MIN_REMAINING = 800

OPTIONS = (
    "priority0",
    "priority1",
    "priority2",
    "priority3",
)


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def array(value):

    a = np.asarray(value)

    assert not a.dtype.hasobject
    assert np.isfinite(a).all()

    return a.tolist()


def stable_indices(detached):

    assert isinstance(detached, wm.ImaginedEnv)

    return list(map(
        int,
        detached.score(window=21)["object_indices"]
    ))


def retry_counts(policy):

    counts = policy.object_retries

    if hasattr(counts, "get"):

        return [
            int(counts.get(i, 0))
            for i in range(4)
        ]

    return [
        int(counts[i])
        for i in range(4)
    ]


def capture_belief(agent, policy, detached):

    """Entire available learned belief at task boundary.

    detached.privileged() is the observation-derived
    ImaginedEnv representation, not true simulator state.
    """

    assert isinstance(detached, wm.ImaginedEnv)

    assert agent is not None

    core = agent.core
    front = core.stream.filter

    snap = front.snapshot()

    estimated = detached.privileged()

    return {
        "step": int(detached.elapsed_steps),
        "observation_step": int(core.t),

        "remaining": (
            base.HORIZON
            - int(detached.elapsed_steps)
        ),

        "xyz": array(
            np.asarray(
                estimated["object_pose"]
            )[:, :3]
        ),

        "bounds": array(
            estimated["object_bounds"]
        ),

        "filter": {
            k: array(snap[k])
            for k in ("x", "p", "v", "size", "q")
        },

        "history": array(
            np.stack(list(front.history))
        ),

        "ages": array(front.ages),
        "visible": array(front.visible),

        "core_state": array(core.state),
        "core_q": array(core.q),

        "q": array(detached.targets),

        "rotation": array(detached.rotation),

        "stable": stable_indices(detached),

        "order": list(map(int, policy.order)),
        "cursor": int(policy.cursor),

        "rank": list(map(
            int, getattr(policy, "rank", [])
        )),

        "retries": int(policy.retries),
        "object_retries": retry_counts(policy),

        "phase": str(policy.phase),
        "done": bool(policy.done),
    }


def eligible(policy, detached):

    if policy.done:
        return False

    if int(policy.retries) != 0:
        return False

    if int(policy.cursor) != 0:
        return False

    if (
        base.HORIZON
        - int(detached.elapsed_steps)
        < MIN_REMAINING
    ):
        return False

    order = list(map(int, policy.order))

    if len(order) != 4:
        return False

    assert len(set(order)) == 4

    # No object has yet been placed.
    if stable_indices(detached):
        return False

    return True


def goal_descriptor(policy, detached):

    """Controller-generated physical goal and grasp.

    This records the requested subgoal, not its outcome.
    """

    assert isinstance(detached, wm.ImaginedEnv)

    return {
        "object": int(policy.index),

        "source": array(policy.source),

        "goal_xy": array(policy.goal),

        "center": array(policy.center),

        "open": array(policy.open),
        "closed": array(policy.closed),

        "clearance": float(policy.clearance),

        "support_height": (
            float(policy.support_height)
            if hasattr(policy, "support_height")
            else None
        ),

        "execution_order":
            list(map(int, policy.order)),
    }


def run_branch(seed, option):

    assert option in OPTIONS

    priority = OPTIONS.index(option)

    original_make_env = base.make_env
    original_image = base.image

    original_step = wm.StructuredOfficialAgent.step

    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action

    active_agent = None
    active_env = None

    anchor = None
    descriptor = None
    endpoint = None

    # Actual physical scoring trace.
    # Never supplied to the decision function.
    trace = [(0, 0)]

    # Independent prefix checks.
    frames = []
    physics = []
    command_blocks = []
    actions = []
    labels = []

    def tracked_make_env(*args, **kwargs):

        nonlocal active_env

        env = original_make_env(*args, **kwargs)

        active_env = env

        original_env_step = env.step

        def tracked_env_step(action):

            result = original_env_step(action)

            _, _, _, _, info = result

            trace.append((
                int(info["placed"]),
                int(info["count"]),
            ))

            return result

        env.step = tracked_env_step

        return env

    def tracked_image(env):

        frame = original_image(env)

        if anchor is None:

            frames.append(
                audit.digest(
                    frame, canonical=False
                )
            )

            physics.append(
                audit.physical_digest(env)
            )

        return frame

    def tracked_step(agent, frame, *args, **kwargs):

        nonlocal active_agent

        active_agent = agent

        result = original_step(
            agent, frame, *args, **kwargs
        )

        if anchor is None:

            command_blocks.append(
                audit.digest(result)
            )

        return result

    def tracked_action(policy, detached, t):

        nonlocal endpoint

        action, label = original_action(
            policy, detached, t
        )

        if anchor is None:

            labels.append(str(label))

            actions.append(
                audit.digest(action)
                if action is not None
                else None
            )

        elif (
            endpoint is None
            and action is None
            and int(detached.elapsed_steps)
                > anchor["belief"]["step"]
        ):

            endpoint = {
                "reason": "controller_stop",

                "belief": capture_belief(
                    active_agent,
                    policy,
                    detached,
                ),
            }

        return action, label

    def tracked_select(policy, detached):

        nonlocal anchor, descriptor, endpoint

        assert isinstance(detached, wm.ImaginedEnv)

        step = int(detached.elapsed_steps)

        # Endpoint: the next controller selection
        # following the chosen manipulation attempt.
        if anchor is not None:

            if (
                endpoint is None
                and step > anchor["belief"]["step"]
            ):

                endpoint = {
                    "reason": "next_selection",

                    "belief": capture_belief(
                        active_agent,
                        policy,
                        detached,
                    ),
                }

            return original_select(policy, detached)

        if not eligible(policy, detached):

            return original_select(policy, detached)

        # Capture BEFORE choosing or modifying a goal.
        assert active_agent is not None
        assert active_env is not None

        belief = capture_belief(
            active_agent, policy, detached
        )

        order = list(map(int, policy.order))
        cursor = int(policy.cursor)

        candidates = order[cursor:]

        assert len(candidates) == 4

        anchor = {
            "belief": belief,

            "candidates": candidates,

            "audit": {
                "physics_hashes": physics.copy(),

                "physical_anchor":
                    audit.physical_digest(
                        active_env
                    ),

                "command_blocks":
                    command_blocks.copy(),

                "actions": actions.copy(),
                "labels": labels.copy(),

                "frame_hashes": frames.copy(),
            },
        }

        selected = candidates[priority]

        # Only change the remaining object queue.
        # Preserve all previous placements and
        # the relative order of other candidates.
        if priority != 0:

            new_order = (
                order[:cursor]
                + [selected]
                + [
                    i for i in candidates
                    if i != selected
                ]
            )

            old_order = policy.order

            if isinstance(old_order, np.ndarray):

                policy.order = np.asarray(
                    new_order,
                    dtype=old_order.dtype,
                )

            elif isinstance(old_order, tuple):

                policy.order = tuple(new_order)

            else:

                policy.order = new_order

        # The existing controller computes the
        # grasp and placement goal for this object.
        result = original_select(
            policy, detached
        )

        assert int(policy.index) == selected, (
            "Selected object mismatch",
            selected,
            policy.index,
        )

        assert not policy.done

        descriptor = goal_descriptor(
            policy, detached
        )

        assert descriptor["object"] == selected

        print(
            "[GOAL SELECTED]",
            json.dumps({
                "option": option,
                "step": step,
                "target": selected,
                "candidates": candidates,
                "stable": belief["stable"],
                "order":
                    descriptor["execution_order"],
            }),
            flush=True,
        )

        return result

    base.make_env = tracked_make_env
    base.image = tracked_image

    wm.StructuredOfficialAgent.step = tracked_step

    wm.DeploymentPolicy.select = tracked_select
    wm.DeploymentPolicy.action = tracked_action

    try:

        result = base.run_episode(
            seed, "nominal"
        )

    finally:

        base.make_env = original_make_env
        base.image = original_image

        wm.StructuredOfficialAgent.step = original_step

        wm.DeploymentPolicy.select = original_select
        wm.DeploymentPolicy.action = original_action

    assert len(trace) == result["steps"] + 1

    assert max(
        p for p, c in trace
    ) == result["max_placed"]

    assert trace[-1][1] == result["final_count"]

    result["variant"] = option
    result["goal_anchor"] = anchor

    if anchor is None:

        result["transition"] = None

        return result

    assert descriptor is not None

    start = anchor["belief"]["step"]

    assert 0 <= start < result["steps"]

    if (
        endpoint is not None
        and endpoint["belief"]["step"]
            <= result["steps"]
    ):

        end = endpoint["belief"]["step"]

        successor = endpoint["belief"]

        reason = endpoint["reason"]

    else:

        end = int(result["steps"])

        successor = None

        reason = (
            "episode_success"
            if result["success"]
            else "episode_end"
        )

    assert end > start

    result["transition"] = {
        "goal": descriptor,

        "successor": successor,

        "successor_available":
            successor is not None,

        "endpoint_reason": reason,

        "start_step": start,
        "end_step": end,

        "duration_ticks": end - start,

        "initial_count": trace[start][1],

        "endpoint_count": trace[end][1],

        "local_peak": max(
            p for p, c in trace[start:end+1]
        ),

        "prefix_peak": max(
            p for p, c in trace[:start+1]
        ),

        "episode_peak": result["max_placed"],

        "episode_final": result["final_count"],

        "episode_success": result["success"],
    }

    return result


def compare(nominal, alternative):

    a = nominal["goal_anchor"]
    b = alternative["goal_anchor"]

    assert a is not None
    assert b is not None

    assert a["belief"] == b["belief"], (
        "Initial learned beliefs differ"
    )

    assert a["candidates"] == b["candidates"]

    x = a["audit"]
    y = b["audit"]

    for key in (
        "physics_hashes",
        "physical_anchor",
        "command_blocks",
        "actions",
        "labels",
    ):

        assert x[key] == y[key], (
            "Unmatched prefix", key
        )

        print("[MATCH]", key)

    assert len(x["frame_hashes"]) == len(
        y["frame_hashes"]
    )

    rgb_differences = sum(
        u != v
        for u, v in zip(
            x["frame_hashes"],
            y["frame_hashes"],
        )
    )

    print(
        "[PASS MATCHED GOAL]",
        alternative["seed"],
        alternative["variant"],
        "different_rgb_frames",
        rgb_differences,
        flush=True,
    )


def logged_run(seed, option, out):

    path = out / f"{seed}_{option}.json"

    if path.exists():

        result = base.read(path)

        assert int(result["seed"]) == seed

        assert result["variant"] == option

        assert "goal_anchor" in result

        print("[RESUME]", seed, option)

        return result

    with (
        out / f"{seed}_{option}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            result = run_branch(seed, option)

    base.write(path, result)

    tr = result["transition"]

    print(
        "[COLLECTED]",
        seed, option,

        "eligible", tr is not None,

        "target",
        tr["goal"]["object"] if tr else None,

        "duration",
        tr["duration_ticks"] if tr else None,

        "endpoint",
        tr["endpoint_count"] if tr else None,

        "peak", result["max_placed"],

        "final", result["final_count"],

        flush=True,
    )

    return result


def summarize_group(rows):

    n = len(rows)

    if not n:

        return {"scenes": 0}

    peak = np.asarray([
        [
            r[o]["max_placed"]
            for o in OPTIONS
        ]
        for r in rows
    ])

    final = np.asarray([
        [
            r[o]["final_count"]
            for o in OPTIONS
        ]
        for r in rows
    ])

    eligible = np.asarray([
        r["priority0"]["goal_anchor"]
        is not None
        for r in rows
    ])

    nominal = peak[:, 0]

    oracle_choice = np.argmax(
        peak + 0.1 * final,
        axis=1,
    )

    oracle_peak = peak[
        np.arange(n), oracle_choice
    ]

    oracle_final = final[
        np.arange(n), oracle_choice
    ]

    best = int(np.argmax(
        peak.mean(axis=0)
    ))

    rng = np.random.default_rng(SEED)

    boot = rng.integers(
        0, n, size=(10000, n)
    )

    def ci(diff):

        return np.percentile(
            diff[boot].mean(axis=1),
            [2.5, 97.5],
        ).tolist()

    metrics = {}

    for i, option in enumerate(OPTIONS):

        gain = peak[:, i] - nominal

        metrics[option] = {
            "mean_peak":
                float(peak[:, i].mean()),

            "mean_final":
                float(final[:, i].mean()),

            "peak_gain":
                float(gain.mean()),

            "peak_gain_ci95":
                ci(gain),

            "wins": int((gain > 0).sum()),

            "losses": int((gain < 0).sum()),
        }

    oracle_gain = oracle_peak - nominal

    advantage = oracle_peak - peak[:, best]

    metrics["oracle"] = {
        "mean_peak": float(oracle_peak.mean()),

        "mean_final": float(oracle_final.mean()),

        "peak_gain": float(oracle_gain.mean()),

        "peak_gain_ci95": ci(oracle_gain),

        "choices": dict(Counter(
            OPTIONS[i] for i in oracle_choice
        )),

        "improved_over_nominal":
            int((oracle_gain > 0).sum()),

        "improved_over_best_fixed":
            int((advantage > 0).sum()),
    }

    transitions = [
        r[o]["transition"]
        for r in rows
        if r["priority0"]["transition"] is not None
        for o in OPTIONS
    ]

    return {
        "scenes": n,
        "eligible": int(eligible.sum()),

        "metrics": metrics,

        "best_fixed": OPTIONS[best],

        "oracle_advantage_over_best_fixed":
            float(advantage.mean()),

        "oracle_advantage_ci95": ci(advantage),

        "informative_peak_groups":
            int((np.ptp(peak, axis=1) > 0).sum()),

        "transitions": len(transitions),

        "successor_beliefs": sum(
            t["successor_available"]
            for t in transitions
        ),

        "informative_endpoint_groups": sum(
            len({
                r[o]["transition"]["endpoint_count"]
                for o in OPTIONS
            }) > 1
            for r in rows
            if r["priority0"]["transition"] is not None
        ),

        "endpoint_reasons": dict(Counter(
            t["endpoint_reason"]
            for t in transitions
        )),
    }


def summarize(rows):

    return {
        "all_scenes": summarize_group(rows),

        "eligible_only": summarize_group([
            r for r in rows
            if r["priority0"]["goal_anchor"]
            is not None
        ]),
    }


def smoke_test(archive, out):

    # Previously evaluated validation scenes.
    # Used only for instrumentation regression,
    # never included in the training dataset.
    smoke = out / "smoke"

    smoke.mkdir(exist_ok=True)

    for expected in archive["episodes"][96:98]:

        seed = int(expected["scene_seed"])

        nominal = logged_run(
            seed, "priority0", smoke
        )

        assert nominal["goal_anchor"] is not None, (
            "Foundation smoke did not reach selection",
            seed,
        )

        assert nominal["transition"] is not None

        for key in base.REGRESSION_KEYS:

            assert nominal[key] == expected[key], (
                "Instrumentation changed nominal behavior",
                seed,
                key,
                nominal[key],
                expected[key],
            )

        print(
            "[PASS NOMINAL REGRESSION]",
            seed,
            flush=True,
        )

    print("[PASS] Instrumentation smoke test")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes", type=int, default=24
    )

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out

    out.mkdir(parents=True, exist_ok=True)

    archive = base.read(base.ARCHIVE)

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    excluded = {
        int(r["scene_seed"])
        for r in archive["episodes"]
    }

    prior = base.read(
        PRIOR_TRAINING / "protocol.json"
    )

    excluded.update(
        map(int, prior["scenes"])
    )

    goal_pilot = base.read(
        ROOT / "goal_transition_pilot24_v1"
        / "protocol.json"
    )

    excluded.update(
        map(int, goal_pilot["seeds"])
    )

    rng = np.random.default_rng(SEED)

    seeds = []

    for raw_seed in rng.permutation(
        np.arange(1, 100000)
    ):

        seed = int(raw_seed)

        if seed in excluded:
            continue

        if scene_split(seed) != "train":
            continue

        seeds.append(seed)

        if len(seeds) == args.scenes:
            break

    assert len(seeds) == args.scenes
    assert len(set(seeds)) == len(seeds)

    protocol = {
        "seeds": seeds,
        "split": "train",

        "options": list(OPTIONS),

        "trigger":
            "cursor0_retries0_empty_stack_four_candidates",

        "minimum_remaining": MIN_REMAINING,

        "horizon": base.HORIZON,

        "endpoint":
            "next_selection_controller_stop_or_episode_end",

        "goal_family":
            "establish_stack_with_selected_foundation_object",

        "continuation":
            "move_selected_to_front_preserve_relative_order",

        "script_sha256":
            file_hash(__file__),

        "audit_sha256":
            file_hash(audit.__file__),

        "harness_sha256":
            file_hash(base.__file__),

        "archive_sha256":
            file_hash(base.ARCHIVE),
    }

    protocol_path = out / "protocol.json"

    if protocol_path.exists():

        assert (
            base.read(protocol_path)
            == protocol
        )

    else:

        base.write(protocol_path, protocol)

    wm.load_components()

    smoke_test(archive, out)

    records = []

    for index, seed in enumerate(seeds):

        print(
            "\n[GOAL TRAIN SCENE]",
            index+1, "/", len(seeds),
            seed,
            flush=True,
        )

        nominal = logged_run(
            seed, "priority0", out
        )

        row = {"priority0": nominal}

        for option in OPTIONS[1:]:

            if nominal["goal_anchor"] is None:

                row[option] = {
                    **nominal,

                    "variant": option,

                    "fallback": True,
                }

                continue

            alternative = logged_run(
                seed, option, out
            )

            compare(nominal, alternative)

            row[option] = alternative

        # If eligible, verify that all three
        # options correspond to different objects.
        if nominal["transition"] is not None:

            targets = [
                row[o]["transition"]["goal"]["object"]
                for o in OPTIONS
            ]

            assert len(set(targets)) == 4

        records.append(row)

        base.write(
            out / "records.json", records
        )

        # Retain one common initial belief per
        # counterfactual group. Remove bulky audit
        # hashes from the compact training dataset.
        dataset = []

        for group in records:

            nominal = group["priority0"]

            anchor = nominal["goal_anchor"]

            dataset.append({
                "seed": nominal["seed"],

                "initial": (
                    anchor["belief"]
                    if anchor is not None
                    else None
                ),

                "candidates": (
                    anchor["candidates"]
                    if anchor is not None
                    else None
                ),

                "options": {
                    o: {
                        "transition":
                            group[o]["transition"],

                        "max_placed":
                            group[o]["max_placed"],

                        "final_count":
                            group[o]["final_count"],
                    }
                    for o in OPTIONS
                },
            })

        base.write(
            out / "dataset.json",
            dataset,
        )

        report = summarize(records)

        base.write(
            out / "partial_summary.json",
            report,
        )

        if (index+1) % 6 == 0:

            print(
                "[PILOT PROGRESS]",
                json.dumps(report),
                flush=True,
            )

    report = summarize(records)

    base.write(
        out / "summary.json",
        report,
    )

    print("\n========== GOAL TRANSITION PILOT ==========")

    print(json.dumps(report, indent=2))

    print("[SAVED]", out)


if __name__ == "__main__":
    main()
