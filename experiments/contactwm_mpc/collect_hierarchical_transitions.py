"""Hierarchical ContactWM manipulation transitions.

Preserve the validated foundation intervention.

Record all subsequent manipulation boundaries and
physical supervision at the corresponding executed tick.

Simulator information is offline supervision only.
It must never enter goal selection or belief updates.
"""

import argparse
import contextlib
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import (
    collect_foundation_transitions as foundation
)

base = foundation.base

ROOT = Path("experiments/contactwm_mpc/runs")

SEED = 20261211

OPTIONS = foundation.OPTIONS

N_TRAIN = 72
N_RESERVED = 24

OUT = ROOT / "hierarchical_transitions96_v1"


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def array(value):

    a = np.asarray(value)

    assert a.dtype.kind in "biuf"

    assert np.isfinite(a).all()

    return a.tolist()


def physical_snapshot(env):

    """Read actual simulator labels.

    Never call this function on the detached
    observation-derived ImaginedEnv.
    """

    assert not isinstance(env, wm.ImaginedEnv)

    candidates = (
        ("env.env", getattr(env, "env", None)),
        ("env", env),
    )

    available_methods = []

    for owner_name, owner in candidates:

        if owner is None:
            continue

        assert not isinstance(
            owner, wm.ImaginedEnv
        )

        available_methods.append({
            "owner": owner_name,
            "type": type(owner).__name__,
            "methods": [
                name for name in dir(owner)
                if "privileged" in name.lower()
            ],
        })

        for method_name in (
            "privileged",
            "get_privileged_state",
            "get_privileged",
        ):

            method = getattr(
                owner, method_name, None
            )

            if not callable(method):
                continue

            raw = method()

            if not isinstance(raw, dict):
                continue

            if "object_pose" not in raw:
                continue

            pose = np.asarray(
                raw["object_pose"]
            )

            assert pose.ndim == 2
            assert pose.shape[0] == 4
            assert pose.shape[1] >= 3

            fields = {}

            # Preserve raw object-level labels,
            # including support/contact relationships
            # if they are exposed by the simulator.
            for key, value in raw.items():

                if not (
                    key.startswith("object_")
                    or key in (
                        "held",
                        "supported",
                        "contact_mode",
                    )
                ):
                    continue

                a = np.asarray(value)

                if a.dtype.kind not in "biuf":
                    continue

                assert np.isfinite(a).all()

                fields[key] = array(a)

            return {
                "source": (
                    owner_name + "." + method_name
                ),

                "xyz": array(pose[:, :3]),

                "fields": fields,
            }

    raise RuntimeError(
        "No verified physical-label interface: "
        + json.dumps(available_methods)
    )


def rich_run(seed, option):

    # The original foundation runner installs its own
    # validated intervention hooks. Our wrappers only
    # observe the execution around those hooks.

    original_make_env = base.make_env
    original_step = wm.StructuredOfficialAgent.step
    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action

    active_env = None
    active_agent = None

    ticks = 0

    trace = [(0, 0)]

    boundaries = []

    requested = set()

    physical_at = {}

    def save_physical(step):

        assert int(step) == ticks

        if step in physical_at:
            return

        assert active_env is not None

        physical_at[step] = physical_snapshot(
            active_env
        )

    def request_physical(step):

        step = int(step)

        assert step >= ticks, (
            "Boundary precedes executed state",
            step, ticks,
        )

        requested.add(step)

        if step == ticks:
            save_physical(step)

    def tracked_make_env(*args, **kwargs):

        nonlocal active_env

        env = original_make_env(
            *args, **kwargs
        )

        active_env = env

        old_env_step = env.step

        def tracked_env_step(action):

            nonlocal ticks

            result = old_env_step(action)

            _, _, terminated, truncated, info = (
                result
            )

            ticks += 1

            trace.append((
                int(info["placed"]),
                int(info["count"]),
            ))

            if (
                ticks in requested
                or terminated
                or truncated
                or ticks >= base.HORIZON
                or bool(info.get("success", False))
            ):

                save_physical(ticks)

            return result

        env.step = tracked_env_step

        return env

    def tracked_agent_step(
        agent, frame, *args, **kwargs
    ):

        nonlocal active_agent

        active_agent = agent

        return original_step(
            agent, frame, *args, **kwargs
        )

    def capture(policy, detached):

        assert active_agent is not None

        assert isinstance(
            detached, wm.ImaginedEnv
        )

        belief = foundation.capture_belief(
            active_agent,
            policy,
            detached,
        )

        step = int(belief["step"])

        request_physical(step)

        return belief

    def tracked_select(policy, detached):

        belief = capture(
            policy, detached
        )

        result = original_select(
            policy, detached
        )

        goal = None

        if not policy.done:

            goal = foundation.goal_descriptor(
                policy, detached
            )

        boundaries.append({
            "step": int(belief["step"]),

            "reason": "selection",

            "belief": belief,

            "goal": goal,
        })

        return result

    def tracked_action(policy, detached, t):

        action, label = original_action(
            policy, detached, t
        )

        if action is None and boundaries:

            step = int(detached.elapsed_steps)

            # Record the first stop following
            # the most recent selection.
            if (
                step > boundaries[-1]["step"]
                and boundaries[-1]["reason"]
                    != "controller_stop"
            ):

                belief = capture(
                    policy, detached
                )

                boundaries.append({
                    "step": step,

                    "reason": "controller_stop",

                    "belief": belief,

                    "goal": None,
                })

        return action, label

    base.make_env = tracked_make_env

    wm.StructuredOfficialAgent.step = (
        tracked_agent_step
    )

    wm.DeploymentPolicy.select = (
        tracked_select
    )

    wm.DeploymentPolicy.action = (
        tracked_action
    )

    try:

        result = foundation.run_branch(
            seed, option
        )

    finally:

        base.make_env = original_make_env

        wm.StructuredOfficialAgent.step = (
            original_step
        )

        wm.DeploymentPolicy.select = (
            original_select
        )

        wm.DeploymentPolicy.action = (
            original_action
        )

    assert ticks == result["steps"]

    assert len(trace) == ticks + 1

    assert trace[-1][1] == (
        result["final_count"]
    )

    assert max(
        p for p, _ in trace
    ) == result["max_placed"]

    result["macro_transitions"] = []

    result["physical_label_schema"] = {}

    result["same_tick_boundaries"] = 0

    anchor = result["goal_anchor"]

    if anchor is None:
        return result

    first_step = int(
        anchor["belief"]["step"]
    )

    # Selection hooks can execute inside a five-action
    # block. Only retain boundaries that were actually
    # reached in the physical episode.

    events = [
        b for b in boundaries
        if first_step <= b["step"] <= ticks
    ]

    assert events

    assert events[0]["step"] == first_step

    assert events[0]["goal"] is not None

    assert events[0]["goal"]["object"] == (
        result["transition"]["goal"]["object"]
    )

    # The inner foundation wrapper changes the
    # execution queue before calling tracked_select.
    #
    # Restore the ORIGINAL common belief at the first
    # decision, so branch-specific ordering cannot leak
    # into the initial state representation.

    events[0]["belief"] = anchor["belief"]

    # Keep the last effective selection at a repeated
    # timestep. Do not create zero-duration transitions.

    compact = []

    for event in events:

        if (
            compact
            and event["step"] == compact[-1]["step"]
        ):

            result["same_tick_boundaries"] += 1

            assert event["step"] != first_step, (
                "Ambiguous first goal execution",
                seed, option,
            )

            compact[-1] = event

        else:

            if compact:

                assert event["step"] > (
                    compact[-1]["step"]
                )

            compact.append(event)

    events = compact

    for i, event in enumerate(events):

        if event["goal"] is None:
            continue

        start = int(event["step"])

        successor_event = (
            events[i+1]
            if i+1 < len(events)
            else None
        )

        end = (
            int(successor_event["step"])
            if successor_event is not None
            else ticks
        )

        if end <= start:
            continue

        assert start in physical_at

        successor = (
            successor_event["belief"]
            if successor_event is not None
            else None
        )

        physical_start = physical_at[start]

        physical_end = physical_at.get(end)

        result["macro_transitions"].append({
            "initial": event["belief"],

            "goal": event["goal"],

            "successor": successor,

            "successor_available":
                successor is not None,

            "physical_initial": physical_start,

            "physical_successor": physical_end,

            "physical_successor_available":
                physical_end is not None,

            "start_step": start,

            "end_step": end,

            "duration_ticks": end - start,

            "remaining_before":
                base.HORIZON - start,

            "remaining_after":
                base.HORIZON - end,

            "initial_count":
                trace[start][1],

            "endpoint_count":
                trace[end][1],

            "local_peak": max(
                p for p, _ in trace[start:end+1]
            ),

            "prefix_peak": max(
                p for p, _ in trace[:start+1]
            ),

            "continuation_peak": max(
                p for p, _ in trace[end:]
            ),

            "episode_peak":
                result["max_placed"],

            "episode_final":
                result["final_count"],

            "endpoint_reason": (
                successor_event["reason"]
                if successor_event is not None
                else "episode_end"
            ),

            "boundary_index": i,

            "matched_foundation":
                i == 0,
        })

    macro = result["macro_transitions"]

    assert macro

    first = macro[0]

    assert first["start_step"] == (
        result["transition"]["start_step"]
    )

    assert first["end_step"] == (
        result["transition"]["end_step"]
    ), (
        "First transition boundary mismatch",
        seed, option,
        first["end_step"],
        result["transition"]["end_step"],
    )

    assert first["endpoint_count"] == (
        result["transition"]["endpoint_count"]
    )

    assert first["goal"]["object"] == (
        result["transition"]["goal"]["object"]
    )

    assert first["physical_successor_available"]

    fields = first["physical_initial"]["fields"]

    result["physical_label_schema"] = {
        k: list(np.asarray(v).shape)
        for k, v in fields.items()
    }

    return result


def compact_branch(result):

    """Small copy for aggregate statistics."""

    tr = result["transition"]

    return {
        "seed": result["seed"],

        "max_placed":
            result["max_placed"],

        "final_count":
            result["final_count"],

        "goal_anchor": (
            {} if result["goal_anchor"] is not None
            else None
        ),

        "transition": (
            {
                k: tr[k]
                for k in (
                    "successor_available",
                    "endpoint_count",
                    "endpoint_reason",
                )
            }
            if tr is not None
            else None
        ),
    }


def logged_run(seed, option, out, reveal):

    path = out / f"{seed}_{option}.json"

    if path.exists():

        result = base.read(path)

        assert result["seed"] == seed

        assert result["variant"] == option

        assert "macro_transitions" in result

    else:

        with (
            out / f"{seed}_{option}.log"
        ).open("w") as log:

            with contextlib.redirect_stdout(log):

                result = rich_run(
                    seed, option
                )

        base.write(path, result)

    transitions = result[
        "macro_transitions"
    ]

    message = [
        "[COLLECTED]",
        seed,
        option,

        "eligible",
        result["goal_anchor"] is not None,

        "macro_transitions",
        len(transitions),

        "physical_successors",
        sum(
            t["physical_successor_available"]
            for t in transitions
        ),
    ]

    # Do not expose reserved-set outcome metrics
    # during model development.
    if reveal:

        message.extend([
            "peak", result["max_placed"],
            "final", result["final_count"],
        ])

    print(*message, flush=True)

    return result


def verify_matching(nominal, alternative):

    foundation.compare(
        nominal, alternative
    )

    a = nominal["macro_transitions"][0]

    b = alternative["macro_transitions"][0]

    assert a["initial"] == b["initial"]

    assert a["physical_initial"] == (
        b["physical_initial"]
    ), "Actual initial physical labels differ"

    assert a["initial_count"] == (
        b["initial_count"]
    )

    print("[PASS PHYSICAL LABEL MATCH]")


def summarize_index(index, train_rows):

    summary = {
        "completed_scene_groups": len(index),

        "completed_training_groups": sum(
            r["partition"] == "train"
            for r in index
        ),

        "completed_reserved_groups": sum(
            r["partition"] == "reserved"
            for r in index
        ),

        "executed_episodes": sum(
            r["executed_episodes"]
            for r in index
        ),

        "macro_transitions": sum(
            r["macro_transitions"]
            for r in index
        ),

        "physical_successors": sum(
            r["physical_successors"]
            for r in index
        ),

        "estimated_successors": sum(
            r["estimated_successors"]
            for r in index
        ),

        "matched_foundation_transitions": sum(
            r["matched_foundation_transitions"]
            for r in index
        ),

        "same_tick_boundaries": sum(
            r["same_tick_boundaries"]
            for r in index
        ),

        "training_initial_count_histogram": dict(
            sum(
                (
                    Counter(
                        r["initial_count_histogram"]
                    )
                    for r in index
                    if r["partition"] == "train"
                ),
                Counter(),
            )
        ),

        "training_endpoint_reasons": dict(
            sum(
                (
                    Counter(r["endpoint_reasons"])
                    for r in index
                    if r["partition"] == "train"
                ),
                Counter(),
            )
        ),
    }

    if train_rows:

        summary["training_foundation_oracle"] = (
            foundation.summarize(train_rows)
        )

    return summary


def pilot_diagnostic():

    print("\n========== FOUNDATION PILOT DIAGNOSTIC ==========")

    rows = base.read(
        ROOT / "foundation_transition_pilot24_v1"
        / "dataset.json"
    )

    assert len(rows) == 24

    peak = []
    final = []
    local = []

    for row in rows:

        branches = [
            row["options"][o]
            for o in OPTIONS
        ]

        tr = [
            b["transition"]
            for b in branches
        ]

        assert all(t is not None for t in tr)

        peak.append([
            b["max_placed"]
            for b in branches
        ])

        final.append([
            b["final_count"]
            for b in branches
        ])

        local.append([
            t["endpoint_count"]
            + 0.1 * t["local_peak"]
            - 0.001 * t["duration_ticks"]
            for t in tr
        ])

    peak = np.asarray(peak)

    final = np.asarray(final)

    local = np.asarray(local)

    chosen = local.argmax(axis=1)

    i = np.arange(len(rows))

    selected = peak[i, chosen]

    report = {
        "nominal_peak":
            float(peak[:, 0].mean()),

        "actual_local_selector_peak":
            float(selected.mean()),

        "actual_local_selector_final":
            float(final[i, chosen].mean()),

        "local_selector_gain":
            float(
                (selected - peak[:, 0]).mean()
            ),

        "episode_oracle_peak":
            float(peak.max(axis=1).mean()),

        "local_selector_choices": dict(Counter(
            OPTIONS[j] for j in chosen
        )),
    }

    print(json.dumps(report, indent=2))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    archive = base.read(base.ARCHIVE)

    assert archive["split"] == "val"

    assert archive["sample_seed"] == 0

    excluded = {
        int(r["scene_seed"])
        for r in archive["episodes"]
    }

    source_protocols = [
        ROOT / "option_training120_v1"
        / "protocol.json",

        ROOT / "goal_transition_pilot24_v1"
        / "protocol.json",

        ROOT / "foundation_transition_pilot24_v1"
        / "protocol.json",
    ]

    for path in source_protocols:

        p = base.read(path)

        if "seeds" in p:

            seeds = p["seeds"]

        else:

            seeds = p["scenes"]

        assert isinstance(seeds, list)

        excluded.update(
            map(int, seeds)
        )

    rng = np.random.default_rng(SEED)

    seeds = []

    for seed in rng.permutation(
        np.arange(1, 100000)
    ):

        seed = int(seed)

        if seed in excluded:
            continue

        if foundation.scene_split(seed) != "train":
            continue

        seeds.append(seed)

        if len(seeds) == (
            N_TRAIN + N_RESERVED
        ):
            break

    assert len(seeds) == (
        N_TRAIN + N_RESERVED
    )

    assert len(set(seeds)) == len(seeds)

    training_seeds = seeds[:N_TRAIN]

    reserved_seeds = seeds[N_TRAIN:]

    assert not (
        set(training_seeds)
        & set(reserved_seeds)
    )

    protocol = {
        "seed": SEED,

        "training_seeds": training_seeds,

        "reserved_seeds": reserved_seeds,

        "options": list(OPTIONS),

        "split": "train",

        "physical_labels":
            "offline_only",

        "collection":
            "matched_foundation_and_natural_continuation",

        "boundary":
            "controller_selection_or_stop",

        "script_sha256":
            digest(__file__),

        "foundation_sha256":
            digest(foundation.__file__),

        "harness_sha256":
            digest(base.__file__),

        "archive_sha256":
            digest(base.ARCHIVE),

        "source_protocol_sha256": {
            str(p): digest(p)
            for p in source_protocols
        },
    }

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():

        assert (
            base.read(protocol_path)
            == protocol
        )

    else:

        base.write(
            protocol_path, protocol
        )

    print("[PASS] Fixed scene partitions")

    pilot_diagnostic()

    wm.load_components()

    # Validate the new instrumentation on an already
    # evaluated scene. This is not training data.

    print("\n========== PHYSICAL LABEL PREFLIGHT ==========")

    smoke = OUT / "smoke"

    smoke.mkdir(exist_ok=True)

    expected = archive["episodes"][96]

    seed = int(expected["scene_seed"])

    nominal = logged_run(
        seed,
        "priority0",
        smoke,
        reveal=True,
    )

    for key in base.REGRESSION_KEYS:

        assert nominal[key] == expected[key], (
            "Instrumentation changed nominal behavior",
            key,
            nominal[key],
            expected[key],
        )

    assert nominal["macro_transitions"]

    first = nominal["macro_transitions"][0]

    assert first[
        "physical_successor_available"
    ]

    print(
        "[PHYSICAL LABEL SOURCE]",
        first["physical_initial"]["source"],
    )

    print(
        "[PHYSICAL LABEL SCHEMA]",
        json.dumps(
            nominal["physical_label_schema"],
            indent=2,
        ),
    )

    print(
        "[FIRST TRANSITION]",
        json.dumps({
            "start":
                first["start_step"],

            "end":
                first["end_step"],

            "target":
                first["goal"]["object"],

            "actual_initial_xyz":
                first["physical_initial"]["xyz"],

            "estimated_initial_xyz":
                first["initial"]["xyz"],

            "actual_successor_xyz":
                first["physical_successor"]["xyz"],

            "estimated_successor_xyz": (
                first["successor"]["xyz"]
                if first["successor"] is not None
                else None
            ),
        }, indent=2),
    )

    print("[PASS] Nominal regression")

    # Check a real alternative as well.
    alternative = logged_run(
        seed,
        "priority1",
        smoke,
        reveal=True,
    )

    verify_matching(nominal, alternative)

    print("[PASS] Physical label preflight")

    if args.preflight_only:
        return

    index = []

    train_rows = []

    for i, seed in enumerate(seeds):

        partition = (
            "train" if i < N_TRAIN
            else "reserved"
        )

        reveal = partition == "train"

        print(
            "\n[HIERARCHICAL SCENE]",
            i+1, "/", len(seeds),
            seed,
            partition,
            flush=True,
        )

        nominal = logged_run(
            seed,
            "priority0",
            OUT,
            reveal,
        )

        row = {
            "priority0":
                compact_branch(nominal)
        }

        paths = {
            "priority0":
                f"{seed}_priority0.json"
        }

        executed = [nominal]

        for option in OPTIONS[1:]:

            if nominal["goal_anchor"] is None:

                row[option] = row["priority0"]

                paths[option] = None

                continue

            alternative = logged_run(
                seed,
                option,
                OUT,
                reveal,
            )

            verify_matching(
                nominal, alternative
            )

            row[option] = compact_branch(
                alternative
            )

            executed.append(alternative)

            paths[option] = (
                f"{seed}_{option}.json"
            )

        if nominal["goal_anchor"] is not None:

            targets = [
                r["macro_transitions"][0][
                    "goal"
                ]["object"]
                for r in executed
            ]

            assert len(targets) == 4

            assert len(set(targets)) == 4

        transitions = [
            t for r in executed
            for t in r["macro_transitions"]
        ]

        item = {
            "seed": seed,

            "partition": partition,

            "paths": paths,

            "eligible":
                nominal["goal_anchor"] is not None,

            "executed_episodes": len(executed),

            "macro_transitions":
                len(transitions),

            "matched_foundation_transitions":
                sum(
                    t["matched_foundation"]
                    for t in transitions
                ),

            "physical_successors":
                sum(
                    t["physical_successor_available"]
                    for t in transitions
                ),

            "estimated_successors":
                sum(
                    t["successor_available"]
                    for t in transitions
                ),

            "same_tick_boundaries": sum(
                r["same_tick_boundaries"]
                for r in executed
            ),

            "initial_count_histogram": dict(Counter(
                str(t["initial_count"])
                for t in transitions
            )),

            "endpoint_reasons": dict(Counter(
                t["endpoint_reason"]
                for t in transitions
            )),
        }

        index.append(item)

        if reveal:
            train_rows.append(row)

        base.write(
            OUT / "index.json",
            index,
        )

        report = summarize_index(
            index, train_rows
        )

        base.write(
            OUT / "partial_summary.json",
            report,
        )

        if (i+1) % 12 == 0:

            print(
                "[COLLECTION PROGRESS]",
                json.dumps(report),
                flush=True,
            )

        del executed, nominal, transitions

        if "alternative" in locals():
            del alternative

    assert len(index) == (
        N_TRAIN + N_RESERVED
    )

    report = summarize_index(
        index, train_rows
    )

    base.write(
        OUT / "summary.json",
        report,
    )

    print("\n========== HIERARCHICAL DATASET SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
