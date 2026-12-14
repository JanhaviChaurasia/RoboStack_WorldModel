"""Matched strategy-conditioned ContactWM transitions.

Original strategy definitions preserved.
Observation-only inputs; episode outcomes are labels.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_manipulation_strategy_v1 as pilot

wm = pilot.wm
live = pilot.live
global_live = pilot.global_live

ROOT = pilot.ROOT
SOURCE = pilot.SOURCE
PILOT = ROOT / "hrwm_manipulation_strategy_v1"
OUT = ROOT / "hrwm_strategy_belief_dataset_v1"

STRATEGIES = pilot.STRATEGIES
SEED = 20261213
N_SCENES = 48

sha = pilot.sha
read = pilot.read
verify = pilot.verify

@contextlib.contextmanager
def strategy_policy(strategy, agent_ref):

    assert strategy in STRATEGIES

    old_select = wm.DeploymentPolicy.select
    old_action = wm.DeploymentPolicy.action

    state = dict(
        started=False,
        active=False,
        target=None,
        cursor=None,
        start_tick=None,
        end_tick=None,
        initial=None,
        successor=None,
        termination=None,
        events=[],
        modified_ticks=0,
        modified_phases=Counter(),
    )

    prefix = hashlib.sha256()

    def snapshot(policy, env):

        assert agent_ref["agent"] is not None
        belief = live.h.f.capture_belief(
            agent_ref["agent"], policy, env
        )

        tr = env.privileged()

        return dict(
            belief=belief,
            tick=int(env.elapsed_steps),
            target=int(policy.index),
            phase=str(policy.phase),
            cursor=int(policy.cursor),
            q=np.asarray(env.targets).tolist(),
            xyz=np.asarray(
                tr["object_pose"]
            )[:, :3].tolist(),
            bounds=np.asarray(
                tr["object_bounds"]
            ).tolist(),
            score=env.score(window=21),
        )

    def finish(policy, env, reason):

        if not state["active"]:
            return

        state["active"] = False
        state["end_tick"] = int(env.elapsed_steps)
        state["termination"] = reason

        state["successor"] = snapshot(
            policy, env
        )

        state["events"].append(dict(
            kind="strategy_finished",
            tick=state["end_tick"],
            reason=reason,
        ))

    def select(policy, env, *args, **kwargs):

        assert isinstance(env, wm.ImaginedEnv)

        if state["active"]:
            finish(policy, env, "next_selection")

        score = env.score(window=21)

        stable = list(map(
            int, score["object_indices"]
        ))

        pre_selection = None

        if not state["started"]:
            pre_selection = live.h.f.capture_belief(
                agent_ref["agent"], policy, env
            )

        result = old_select(
            policy, env, *args, **kwargs
        )

        if (
            not state["started"]
            and not policy.done
            and 1 <= len(stable) <= 2
            and int(policy.index) not in stable
            and int(env.elapsed_steps) < 1250
        ):

            state["started"] = True
            state["active"] = True
            state["target"] = int(policy.index)
            state["cursor"] = int(policy.cursor)

            state["start_tick"] = int(
                env.elapsed_steps
            )

            state["initial"] = snapshot(
                policy, env
            )

            state["pre_selection_belief"] = pre_selection

            state["prefix_sha256"] = (
                prefix.hexdigest()
            )

            state["events"].append(dict(
                kind="strategy_started",
                tick=state["start_tick"],
                target=state["target"],
                stable=stable,
            ))

        return result

    def action(policy, env, t):

        a, label = old_action(
            policy, env, t
        )

        if state["active"]:

            if (
                policy.done
                or int(policy.index)
                   != state["target"]
                or int(policy.cursor)
                   != state["cursor"]
            ):
                finish(
                    policy, env,
                    "controller_transition"
                )

        if a is None:
            return a, label

        a = np.asarray(
            a, dtype=np.float32
        ).copy()

        if not state["started"]:
            prefix.update(a.tobytes())

        if not state["active"]:
            return a, label

        phase = str(label).rsplit("/", 1)[-1]

        if phase == "failed_grasp":

            finish(
                policy, env, "failed_grasp"
            )

            return a, label

        before = a.copy()

        if strategy == "controlled_transport":

            if phase in ("lift", "transport"):
                a[:3] *= .75

        elif strategy == "reinforced_grasp":

            if phase in ("lift", "transport"):

                direction = (
                    np.asarray(policy.closed)
                    - np.asarray(policy.open)
                )

                direction /= max(
                    float(np.abs(direction).max()),
                    1e-6
                )

                a[3:] += (
                    .04 * direction
                ).astype(np.float32)

        elif strategy == "gentle_placement":

            if phase == "lower":
                a[2] *= .5

        elif strategy == "gentle_release":

            if phase == "retreat":

                wrist_scale = float(
                    env.action_scale[2]
                )

                assert wrist_scale > 0

                if a[2] > 0 and policy.age <= 20:

                    a[2] = min(
                        a[2],
                        .002 / wrist_scale
                    )

        a = np.clip(
            a, -1., 1.
        ).astype(np.float32)

        assert np.isfinite(a).all()

        if not np.array_equal(a, before):

            state["modified_ticks"] += 1

            state["modified_phases"][phase] += 1

        return a, label

    wm.DeploymentPolicy.select = select
    wm.DeploymentPolicy.action = action

    try:
        yield state

    finally:

        wm.DeploymentPolicy.select = old_select
        wm.DeploymentPolicy.action = old_action


def dump(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, sort_keys=True, indent=2)
    )
    os.replace(temporary, path)


def release_check():
    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS"
        ],
        check=True,
    )


def run(seed, strategy, models):
    original_step = wm.StructuredOfficialAgent.step
    agent_ref = {"agent": None}

    def track_agent(agent, *args, **kwargs):
        agent_ref["agent"] = agent
        return original_step(agent, *args, **kwargs)

    wm.StructuredOfficialAgent.step = track_agent

    try:
        with strategy_policy(strategy, agent_ref) as state:
            row = live.run(
                seed,
                "compact_d2",
                models,
                global_live.DEVICE,
            )
    finally:
        wm.StructuredOfficialAgent.step = original_step

    if state["active"]:
        state["termination"] = "episode_end"

    state["modified_phases"] = dict(
        state["modified_phases"]
    )

    if strategy == "nominal":
        assert state["modified_ticks"] == 0

    row["strategy"] = strategy
    row["strategy_state"] = state

    row["transition"] = None

    if state["started"]:
        initial = state["initial"]["belief"]
        successor = (
            state["successor"]["belief"]
            if state["successor"] is not None
            else None
        )

        row["transition"] = {
            "pre_selection": state["pre_selection_belief"],
            "initial": initial,
            "successor": successor,
            "target": state["target"],
            "strategy": strategy,
            "strategy_index": list(STRATEGIES).index(strategy),
            "start_tick": state["start_tick"],
            "end_tick": state["end_tick"],
            "duration_ticks": (
                state["end_tick"] - state["start_tick"]
                if state["end_tick"] is not None
                else None
            ),
            "termination": state["termination"],
            "successor_valid": successor is not None,
            "estimated_initial_count":
                state["initial"]["score"]["object_count"],
            "estimated_successor_count": (
                state["successor"]["score"]["object_count"]
                if successor is not None
                else None
            ),
            "episode_peak": int(row["peak"]),
            "episode_final": int(row["final"]),
        }

    return row


def reduced_snapshot(snapshot):
    if snapshot is None:
        return None

    return {
        k: v
        for k, v in snapshot.items()
        if k != "belief"
    }


def verify_pilot_replay(row):
    path = PILOT / (
        f'{row["seed"]}_{row["strategy"]}.json'
    )

    if not path.exists():
        return False

    archived = read(path)

    for key in ("peak", "final", "action_sha256"):
        assert row[key] == archived[key], (
            "Pilot replay mismatch",
            row["seed"], row["strategy"], key
        )

    a = archived["strategy_state"]
    b = row["strategy_state"]

    for key in (
        "started", "start_tick", "end_tick",
        "target", "cursor", "termination",
        "prefix_sha256", "modified_ticks",
        "modified_phases"
    ):
        assert a.get(key) == b.get(key), key

    for key in ("initial", "successor"):
        assert a.get(key) == reduced_snapshot(
            b.get(key)
        ), key

    return True


def validate_belief(b):
    assert np.asarray(b["xyz"]).shape == (4, 3)
    assert np.asarray(b["bounds"]).shape == (4, 2, 3)
    assert np.asarray(b["q"]).shape == (25,)
    assert np.asarray(b["filter"]["p"]).shape == (4, 3)

    x, g = global_live.scaling.v.encode(b)

    assert x.shape == (4, 20)
    assert g.shape == (28,)
    assert np.isfinite(x).all()
    assert np.isfinite(g).all()

    return x, g


def validate_group(rows):
    pilot.verify_prefix(rows)

    nominal = rows["nominal"]["transition"]

    for strategy, row in rows.items():
        t = row["transition"]

        assert (t is None) == (nominal is None)

        if t is None:
            continue

        for key in (
            "pre_selection", "initial",
            "target", "start_tick"
        ):
            assert t[key] == nominal[key], (
                strategy, key
            )

        validate_belief(t["pre_selection"])
        validate_belief(t["initial"])

        assert t["initial"]["step"] == t["start_tick"]
        assert t["initial"]["phase"] == "clear"

        if t["successor_valid"]:
            validate_belief(t["successor"])
            assert t["duration_ticks"] >= 0
            assert t["successor"]["step"] == t["end_tick"]

    return nominal is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=N_SCENES)
    args = ap.parse_args()

    assert 1 <= args.limit <= N_SCENES

    torch.set_num_threads(2)
    release_check()

    gp = read(SOURCE / "protocol.json")
    dp = read(ROOT / "hrwm_development200_v1" / "protocol.json")
    pp = read(PILOT / "protocol.json")
    ps = read(PILOT / "summary.json")

    assert ps["complete"] and ps["episodes"] == 60

    assert sha(pilot.__file__) == pp["script_sha256"]

    pool = set(gp["expanded_train"])
    evaluation = set(gp["evaluation"])
    protected = set(dp["protected_seeds"])

    first = list(pp["seeds"])

    assert len(first) == 12
    assert set(first) <= pool
    assert not pool & (evaluation | protected)

    rng = np.random.default_rng(SEED)

    extra = list(map(
        int,
        rng.choice(
            sorted(pool - set(first)),
            N_SCENES - len(first),
            replace=False,
        )
    ))

    seeds = first + extra

    # Original pilot scenes stay in training.
    # Internal validation comes from the added scenes.
    train = seeds[:36]
    validation = seeds[36:]

    assert len(set(seeds)) == N_SCENES
    assert not set(train) & set(validation)
    assert not set(seeds) & (evaluation | protected)

    hashes = dict(pp["source_hashes"])

    paths = [
        Path(__file__),
        Path(pilot.__file__),
        PILOT / "protocol.json",
        PILOT / "summary.json",
        *sorted(PILOT.glob("*.json")),
    ]

    for path in paths:
        hashes[str(path)] = sha(path)

    verify(hashes)

    protocol = {
        "source_hashes": hashes,
        "seeds": seeds,
        "strategy_train": train,
        "strategy_validation": validation,
        "strategies": list(STRATEGIES),
        "pilot_replay_seeds": first,
        "protected_overlap": 0,
        "development_evaluation_overlap": 0,
        "training": False,
        "input_boundaries": [
            "pre_selection", "post_selection"
        ],
        "output_boundary": "original_strategy_termination",
    }

    OUT.mkdir(parents=True, exist_ok=True)

    path = OUT / "protocol.json"

    if path.exists():
        assert read(path) == protocol
        print("[RESUME] Protocol verified")
    else:
        assert not any(OUT.iterdir())
        dump(path, protocol)

    print("[TRAIN SCENES]", train)
    print("[INTERNAL VALIDATION SCENES]", validation)
    print("[PASS] Protected and development evaluation overlap zero")

    completed = {}
    replayed = 0

    try:
        wm.load_components()

        models = global_live.load_models(gp)["expanded"]

        for model in models:
            model.eval()
            model.requires_grad_(False)

        for seed in seeds[:args.limit]:
            rows = {}

            print(
                "\n========== SCENE", seed, "==========",
                flush=True
            )

            for strategy in STRATEGIES:
                path = OUT / f"{seed}_{strategy}.json"

                if path.exists():
                    row = read(path)
                    assert row["seed"] == seed
                    assert row["strategy"] == strategy
                    print("[RESUME]", seed, strategy)
                else:
                    print("[RUN]", seed, strategy, flush=True)

                    with torch.inference_mode():
                        row = run(seed, strategy, models)

                    replay = verify_pilot_replay(row)

                    if seed in first:
                        assert replay

                    if row["transition"] is not None:
                        validate_belief(
                            row["transition"]["initial"]
                        )

                    dump(path, row)

                replay = verify_pilot_replay(row)

                if seed in first:
                    assert replay

                replayed += int(replay)
                rows[strategy] = row

                t = row["transition"]

                print(
                    "[RESULT]", strategy,
                    json.dumps({
                        **pilot.outcome(row),
                        "activated": t is not None,
                        "successor_valid": (
                            t["successor_valid"] if t else False
                        ),
                        "pilot_exact_replay": replay,
                    }),
                    flush=True
                )

            active = validate_group(rows)
            completed[seed] = rows

            print("[PASS] Matched full belief and action prefix")
            print("[ACTIVATED]", active)

            flat = [
                row
                for group in completed.values()
                for row in group.values()
            ]

            transitions = [
                row["transition"]
                for row in flat
                if row["transition"] is not None
            ]

            summary = {
                "complete": len(completed) == N_SCENES,
                "scenes": len(completed),
                "episodes": len(flat),
                "pilot_exact_replays": replayed,
                "activated_transitions": len(transitions),
                "valid_successors": sum(
                    t["successor_valid"] for t in transitions
                ),
                "termination_counts": dict(Counter(
                    t["termination"] for t in transitions
                )),
                "train_completed": len(
                    set(completed) & set(train)
                ),
                "validation_completed": len(
                    set(completed) & set(validation)
                ),
                "strategy_outcomes": pilot.summarize(completed),
                "protected_overlap": 0,
                "training": False,
            }

            dump(OUT / "summary.json", summary)

        print("\n========== DATASET SUMMARY ==========")
        print(json.dumps(summary, indent=2))

    finally:
        verify(hashes)
        release_check()

        print("[PASS] All original sources unchanged")
        print("[PASS] Original pilot unchanged")
        print("[PASS] Original checkpoints unchanged")
        print("[PASS] Frozen 2.82 release intact")


if __name__ == "__main__":
    main()
