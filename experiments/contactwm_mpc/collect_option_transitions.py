"""Collect matched recovery-option transitions.

Training-split scenes only.
Frozen ContactWM and controller.
Simulator quantities are supervision, never policy inputs.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc import grasp_correction_eval as base
from experiments.contactwm_mpc import recovery_grasp_options as options
from experiments.contactwm_mpc import recovery_grasp_audited as audit


def state_at_decision(agent, policy, detached):
    """Observation-derived state, not true simulator state."""

    assert isinstance(detached, wm.ImaginedEnv)

    core = agent.core
    front = core.stream.filter
    snap = front.snapshot()

    physical = detached.privileged()

    return {
        "step": int(detached.elapsed_steps),
        "observation_step": int(core.t),

        "xyz": np.asarray(
            physical["object_pose"]
        )[:, :3].tolist(),

        "bounds": np.asarray(
            physical["object_bounds"]
        ).tolist(),

        "q": np.asarray(detached.targets).tolist(),

        "filter": {
            k: np.asarray(snap[k]).tolist()
            for k in ("x", "p", "v", "size", "q")
        },

        "ages": np.asarray(front.ages).tolist(),
        "visible": np.asarray(front.visible).tolist(),

        "stable": list(map(
            int,
            detached.score(
                window=21
            )["object_indices"]
        )),

        "object": int(policy.index),
        "cursor": int(policy.cursor),
        "retries": int(policy.retries),
        "phase": str(policy.phase),
        "done": bool(policy.done),
    }


def collect_branch(seed, option):

    original_make_env = base.make_env
    original_step = wm.StructuredOfficialAgent.step
    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action

    active_agent = None
    initial = None
    endpoint = None

    # Index k represents the physical state
    # after exactly k executed actions.
    trace = [(0, 0)]

    def wrapped_make_env(*args, **kwargs):

        env = original_make_env(*args, **kwargs)

        original_env_step = env.step

        def tracked_step(action):

            result = original_env_step(action)

            _, _, terminated, truncated, info = result

            trace.append((
                int(info["placed"]),
                int(info.get("count", 0)),
            ))

            return result

        env.step = tracked_step

        return env

    def wrapped_step(agent, frame, *args, **kwargs):

        nonlocal active_agent

        active_agent = agent

        return original_step(
            agent, frame, *args, **kwargs
        )

    def wrapped_select(policy, detached):

        nonlocal initial, endpoint

        result = original_select(policy, detached)

        step = int(detached.elapsed_steps)

        if initial is not None:

            # End this option at the next object
            # selection, including inventory exhaustion.
            if (
                endpoint is None
                and step > initial["step"]
            ):

                endpoint = {
                    "reason": "next_selection",
                    "belief": state_at_decision(
                        active_agent, policy, detached
                    ),
                }

            return result

        if policy.done:
            return result

        # Exactly the validated intervention trigger.
        if policy.retries <= 0:
            return result

        if (
            base.HORIZON - step
            < options.MIN_REMAINING
        ):
            return result

        initial = state_at_decision(
            active_agent, policy, detached
        )

        return result

    def wrapped_action(policy, detached, t):

        nonlocal endpoint

        action, label = original_action(
            policy, detached, t
        )

        # Capture a controller stop if the attempt ends
        # without another selection.
        if (
            initial is not None
            and endpoint is None
            and action is None
            and int(detached.elapsed_steps)
                > initial["step"]
        ):

            endpoint = {
                "reason": "controller_stop",
                "belief": state_at_decision(
                    active_agent, policy, detached
                ),
            }

        return action, label

    base.make_env = wrapped_make_env
    wm.StructuredOfficialAgent.step = wrapped_step
    wm.DeploymentPolicy.select = wrapped_select
    wm.DeploymentPolicy.action = wrapped_action

    try:

        result = audit.audited_run(seed, option)

    finally:

        base.make_env = original_make_env
        wm.StructuredOfficialAgent.step = original_step
        wm.DeploymentPolicy.select = original_select
        wm.DeploymentPolicy.action = original_action

    assert len(trace) == result["steps"] + 1

    assert max(
        p for p, c in trace
    ) == result["max_placed"]

    assert trace[-1][1] == result["final_count"]

    assert (
        (result["anchor"] is None)
        == (initial is None)
    )

    if initial is None:

        result["transition"] = None

        return result

    anchor = result["anchor"]

    start = int(initial["step"])

    assert start == anchor["step"]
    assert initial["object"] == anchor["object"]

    assert 0 <= start < result["steps"]

    np.testing.assert_array_equal(
        initial["xyz"], anchor["xyz"]
    )

    np.testing.assert_array_equal(
        initial["q"], anchor["q"]
    )

    # The controller generates five commands at once.
    # It can plan a selection that is never physically
    # reached if the episode terminates inside a block.
    endpoint_executed = (
        endpoint is not None
        and endpoint["belief"]["step"]
            <= result["steps"]
    )

    if endpoint_executed:

        end = int(endpoint["belief"]["step"])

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

    # The final physical targets remain available
    # even if no successor camera belief was observed.
    result["transition"] = {
        "initial": initial,
        "option": option,

        "successor": successor,
        "successor_available": successor is not None,

        "endpoint_reason": reason,

        "start_step": start,
        "end_step": end,
        "duration_ticks": end - start,

        "remaining_before":
            base.HORIZON - start,

        "remaining_after":
            base.HORIZON - end,

        "initial_placed": trace[start][0],
        "initial_count": trace[start][1],

        "endpoint_placed": trace[end][0],
        "endpoint_count": trace[end][1],

        "prefix_peak": max(
            p for p, c in trace[:start+1]
        ),

        "local_peak": max(
            p for p, c in trace[start:end+1]
        ),

        "continuation_peak": max(
            p for p, c in trace[start:]
        ),

        "episode_peak": result["max_placed"],
        "episode_final": result["final_count"],
        "episode_success": result["success"],
    }

    return result


def logged_branch(seed, option, out):

    path = out / f"{seed}_{option}.json"

    if path.exists():

        result = base.read(path)

        assert result["seed"] == seed
        assert result["variant"] == option
        assert "transition" in result

        print("[RESUME]", seed, option)

        return result

    with (
        out / f"{seed}_{option}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            result = collect_branch(
                seed, option
            )

    base.write(path, result)

    tr = result["transition"]

    print(
        "[COLLECTED]", seed, option,
        "eligible", tr is not None,
        "duration",
        tr["duration_ticks"] if tr else None,
        "local_count",
        tr["endpoint_count"] if tr else None,
        "peak", result["max_placed"],
        "final", result["final_count"],
        flush=True,
    )

    return result


def summarize(rows, attempted, rejected):

    complete = [
        r for r in rows
        if r["nominal"]["transition"] is not None
    ]

    transitions = [
        r[o]["transition"]
        for r in complete
        for o in options.OPTIONS
    ]

    informative_peak = sum(
        len({
            r[o]["max_placed"]
            for o in options.OPTIONS
        }) > 1
        for r in complete
    )

    informative_local = sum(
        len({
            r[o]["transition"]["endpoint_count"]
            for o in options.OPTIONS
        }) > 1
        for r in complete
    )

    return {
        "attempted_scenes": attempted,
        "accepted_scenes": len(rows),
        "rejected_scenes": rejected,
        "eligible_scene_groups": len(complete),

        "option_transitions": len(transitions),

        "informative_episode_peak_groups":
            informative_peak,

        "informative_local_count_groups":
            informative_local,

        "successor_belief_available": sum(
            t["successor_available"]
            for t in transitions
        ),

        "endpoint_reasons": dict(Counter(
            t["endpoint_reason"]
            for t in transitions
        )),

        "mean_duration_ticks": (
            float(np.mean([
                t["duration_ticks"]
                for t in transitions
            ]))
            if transitions else None
        ),

        "option_counts": dict(Counter(
            t["option"] for t in transitions
        )),

        "episode_peak_histogram": dict(Counter(
            str(t["episode_peak"])
            for t in transitions
        )),

        "endpoint_count_histogram": dict(Counter(
            str(t["endpoint_count"])
            for t in transitions
        )),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes", type=int, default=120
    )

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out

    out.mkdir(parents=True, exist_ok=True)

    wm.load_components()

    archive = base.read(base.ARCHIVE)

    validation_seeds = {
        int(e["scene_seed"])
        for e in archive["episodes"]
    }

    rng = np.random.default_rng(20261208)

    seeds = []

    # Deterministic, scene-level sampling.
    # Use the repository's own split definition.
    for raw_seed in rng.permutation(
        np.arange(1, 100000)
    ):

        seed = int(raw_seed)

        if seed in validation_seeds:
            continue

        if scene_split(seed) != "train":
            continue

        seeds.append(seed)

        if len(seeds) == args.scenes:
            break

    assert len(seeds) == args.scenes
    assert len(set(seeds)) == len(seeds)

    protocol = {
        "split": "train",
        "scenes": seeds,
        "options": {
            k: list(v)
            for k, v in options.OPTIONS.items()
        },

        "horizon": base.HORIZON,

        "min_remaining":
            options.MIN_REMAINING,

        "endpoint":
            "next_selection_or_controller_stop_or_episode_end",

        "source_hashes": {
            str(p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in (
                Path(__file__),
                Path(base.__file__),
                Path(options.__file__),
                Path(audit.__file__),
            )
        },
    }

    protocol_path = out / "protocol.json"

    if protocol_path.exists():
        assert base.read(protocol_path) == protocol
    else:
        base.write(protocol_path, protocol)

    rows = []
    rejected = []

    for index, seed in enumerate(seeds):

        assert scene_split(seed) == "train"

        print(
            "\n[TRAIN SCENE]",
            index+1, "/", len(seeds),
            seed,
            flush=True,
        )

        rejection_path = out / f"{seed}_rejected.json"

        if rejection_path.exists():

            rejected.append(
                base.read(rejection_path)
            )

            continue

        nominal = logged_branch(
            seed, "nominal", out
        )

        row = {"nominal": nominal}

        if nominal["transition"] is not None:

            for option in options.OPTIONS:

                if option == "nominal":
                    continue

                alternative = logged_branch(
                    seed, option, out
                )

                try:

                    audit.compare(
                        nominal, alternative
                    )

                    assert (
                        nominal["transition"]["initial"]
                        == alternative["transition"]["initial"]
                    ), "Initial transition belief differs"

                except AssertionError as exc:

                    failure = {
                        "seed": seed,
                        "option": option,
                        "reason": str(exc),
                    }

                    base.write(
                        rejection_path, failure
                    )

                    rejected.append(failure)

                    print(
                        "[REJECTED GROUP]",
                        failure,
                        flush=True,
                    )

                    break

                row[option] = alternative

            if rejection_path.exists():
                continue

        # Keep complete matched groups only.
        rows.append(row)

        # Compact dataset: omit bulky audit hash lists,
        # which remain saved in individual branch files.
        compact = []

        for group in rows:

            compact.append({
                option: {
                    "seed": data["seed"],
                    "variant": data["variant"],
                    "anchor": data["anchor"],
                    "transition": data["transition"],
                    "max_placed": data["max_placed"],
                    "final_count": data["final_count"],
                }
                for option, data in group.items()
            })

        base.write(
            out / "dataset.json",
            compact,
        )

        report = summarize(
            rows, index+1, rejected
        )

        base.write(
            out / "partial_summary.json",
            report,
        )

        if (index+1) % 10 == 0:

            print(
                "[DATASET PROGRESS]",
                json.dumps(report),
                flush=True,
            )

    report = summarize(
        rows, len(seeds), rejected
    )

    base.write(
        out / "summary.json",
        report,
    )

    print("\n========== TRAINING DATASET SUMMARY ==========")
    print(json.dumps(report, indent=2))
    print("[SAVED]", out)


if __name__ == "__main__":
    main()
