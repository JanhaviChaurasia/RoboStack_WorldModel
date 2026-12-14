import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from . import hrwm_integrated_mpc_v1 as m
from . import hrwm_expanded_global_live_v1 as global_live
from . import hrwm_live_compact_eval_v1 as live

wm = m.wm

ROOT = Path("experiments/contactwm_mpc/runs")
SOURCE = ROOT / "hrwm_global_scaling_v1"
OUT = ROOT / "hrwm_manipulation_strategy_v1"

STRATEGIES = (
    "nominal",
    "controlled_transport",
    "reinforced_grasp",
    "gentle_placement",
    "gentle_release",
)

SEED = 2026121227
N_SCENES = 12


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, data):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True)
    )

    os.replace(tmp, path)


def verify(hashes):

    for path, digest in hashes.items():
        assert sha(path) == digest, path


@contextlib.contextmanager
def strategy_policy(strategy):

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

        tr = env.privileged()

        return dict(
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


def run(seed, strategy, models):

    with strategy_policy(strategy) as state:

        row = live.run(
            seed,
            "compact_d2",
            models,
            global_live.DEVICE
        )

    if state["active"]:

        # Do not fabricate a successor if the episode
        # ends before the manipulation is completed.
        state["termination"] = "episode_end"

    state["modified_phases"] = dict(
        state["modified_phases"]
    )

    if strategy == "nominal":

        assert state["modified_ticks"] == 0

    row["strategy"] = strategy
    row["strategy_state"] = state

    return row


def outcome(row):

    return dict(
        peak=int(row["peak"]),
        final=int(row["final"]),
        failed_grasps=int(
            row["result"]["controller_failed_grasps"]
        ),
        recoveries=int(
            row["result"]["recoveries"]
        ),
        steps=int(
            row["result"]["steps"]
        ),
        modified_ticks=int(
            row["strategy_state"]["modified_ticks"]
        ),
    )


def verify_prefix(rows):

    nominal = rows["nominal"]["strategy_state"]

    for strategy, row in rows.items():

        z = row["strategy_state"]

        assert z["started"] == nominal["started"]

        if nominal["started"]:

            for key in (
                "start_tick",
                "target",
                "cursor",
                "prefix_sha256",
                "initial",
            ):

                assert z[key] == nominal[key], (
                    strategy, key
                )

        if z["modified_ticks"] == 0:

            assert row["action_sha256"] == (
                rows["nominal"]["action_sha256"]
            ), strategy

            assert row["peak"] == (
                rows["nominal"]["peak"]
            )

            assert row["final"] == (
                rows["nominal"]["final"]
            )


def summarize(completed):

    seeds = sorted(completed)

    means = {}

    for strategy in STRATEGIES:

        values = [
            outcome(completed[s][strategy])
            for s in seeds
        ]

        means[strategy] = {
            k: float(np.mean([
                z[k] for z in values
            ]))
            for k in values[0]
        }

        means[strategy]["four_peak"] = sum(
            z["peak"] == 4
            for z in values
        )

        means[strategy]["four_final"] = sum(
            z["final"] == 4
            for z in values
        )

    peak_oracle = {}
    final_oracle = {}

    for seed in seeds:

        rows = completed[seed]

        peak_best = max(
            STRATEGIES,
            key=lambda a:(
                rows[a]["peak"],
                rows[a]["final"],
            )
        )

        final_best = max(
            STRATEGIES,
            key=lambda a:(
                rows[a]["final"],
                rows[a]["peak"],
            )
        )

        peak_oracle[seed] = peak_best
        final_oracle[seed] = final_best

    def oracle_report(choices):

        ds = {}

        for key in ("peak", "final"):

            d = np.asarray([
                completed[s][choices[s]][key]
                - completed[s]["nominal"][key]
                for s in seeds
            ], dtype=float)

            rng = np.random.default_rng(SEED)

            ix = rng.integers(
                len(d),
                size=(10000, len(d))
            )

            ds[key] = dict(
                gain=float(d.mean()),
                ci95=np.quantile(
                    d[ix].mean(1),
                    [.025, .975]
                ).tolist(),
                higher=int((d > 0).sum()),
                lower=int((d < 0).sum()),
                equal=int((d == 0).sum()),
            )

        ds["choices"] = dict(
            Counter(choices.values())
        )

        return ds

    informative = []

    for seed in seeds:

        rows = completed[seed]

        values = {
            a: [
                rows[a]["peak"],
                rows[a]["final"]
            ]
            for a in STRATEGIES
        }

        if len({
            tuple(z) for z in values.values()
        }) > 1:

            informative.append(seed)

        print("[OUTCOMES]", seed, values)

    return dict(
        complete=len(seeds) == N_SCENES,
        scenes=len(seeds),
        episodes=len(seeds)*len(STRATEGIES),
        means=means,
        peak_oracle=oracle_report(peak_oracle),
        final_oracle=oracle_report(final_oracle),
        informative_scenes=informative,
        activated_scenes=sum(
            completed[s]["nominal"]
                ["strategy_state"]["started"]
            for s in seeds
        ),
        training=False,
        protected_overlap=0,
        development_evaluation_overlap=0,
        limitations=[
            "Training-pool feasibility pilot.",
            "Strategies selected provisionally.",
            "Oracle is retrospective and optimistic.",
            "Not a trained manipulation planner.",
            "Snapshots are observation-derived.",
        ],
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit", type=int, default=N_SCENES
    )

    args = ap.parse_args()

    assert 1 <= args.limit <= N_SCENES

    torch.set_num_threads(2)

    gp = read(SOURCE/"protocol.json")

    dp = read(
        ROOT/"hrwm_development200_v1"
        /"protocol.json"
    )

    train = set(gp["expanded_train"])
    evaluation = set(gp["evaluation"])
    protected = set(dp["protected_seeds"])

    assert not train & evaluation
    assert not train & protected

    rng = np.random.default_rng(SEED)

    seeds = list(map(
        int,
        rng.choice(
            sorted(train),
            size=N_SCENES,
            replace=False
        )
    ))

    assert not set(seeds) & evaluation
    assert not set(seeds) & protected

    hashes = dict(gp["source_hashes"])

    for path in (
        SOURCE/"protocol.json",
        SOURCE/"rows.json",
        SOURCE/"summary.json",
        Path(m.__file__),
        Path(live.__file__),
        Path(global_live.__file__),
        Path(wm.__file__),
    ):

        hashes[str(path)] = sha(path)

    for f in range(4):

        path = SOURCE/f"fold{f}_expanded.pt"

        hashes[str(path)] = sha(path)

    verify(hashes)

    protocol = dict(
        script_sha256=sha(__file__),
        seeds=seeds,
        strategies=list(STRATEGIES),
        source_hashes=hashes,
        protected_overlap=0,
        development_evaluation_overlap=0,
    )

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    pp = OUT/"protocol.json"

    if pp.exists():

        assert read(pp) == protocol, (
            "Resume protocol mismatch"
        )

    else:

        assert not any(OUT.iterdir())

        dump(pp, protocol)

    print("[FIXED COHORT]", seeds)
    print("[STRATEGIES]", STRATEGIES)
    print("[PASS] Protected overlap zero")
    print("[PASS] Development evaluation overlap zero")

    try:

        wm.load_components()

        models = global_live.load_models(
            gp
        )["expanded"]

        for model in models:

            model.eval()
            model.requires_grad_(False)

        completed = {}

        for seed in seeds[:args.limit]:

            rows = {}

            print(
                "\n========== SCENE",
                seed,
                "=========="
            )

            for strategy in STRATEGIES:

                path = OUT/f"{seed}_{strategy}.json"

                if path.exists():

                    row = read(path)

                    assert row["seed"] == seed
                    assert row["strategy"] == strategy

                    print("[RESUME]", seed, strategy)

                else:

                    print("[RUN]", seed, strategy)

                    with torch.inference_mode():

                        row = run(
                            seed, strategy, models
                        )

                    dump(path, row)

                rows[strategy] = row

                print(
                    "[RESULT]",
                    strategy,
                    json.dumps(outcome(row))
                )

                print(
                    "[INTERVENTION]",
                    json.dumps({
                        k:row["strategy_state"].get(k)
                        for k in (
                            "started",
                            "start_tick",
                            "target",
                            "end_tick",
                            "termination",
                            "modified_ticks",
                            "modified_phases",
                        )
                    })
                )

            verify_prefix(rows)

            completed[seed] = rows

            print(
                "[PASS] Matched intervention prefix"
            )

        summary = summarize(completed)

        dump(OUT/"summary.json", summary)

        print("\n========== FINAL SUMMARY ==========")

        print(json.dumps(summary, indent=2))

    finally:

        verify(hashes)

        print("[PASS] Source hashes unchanged")
        print("[PASS] Checkpoints unchanged")
        print("[PASS] No model training")


if __name__ == "__main__":
    main()

