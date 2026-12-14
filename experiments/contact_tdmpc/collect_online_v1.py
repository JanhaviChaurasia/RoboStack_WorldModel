import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import recorder_v1 as recorder
from . import live_paired_v1 as lp
from . import paired_value_v4 as v4
from . import planner as pl

from .dataset import (
    OUT, scaling, read, sha, verify,
)

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/online_collection_v1"

SEED = 20261213
N_SCENES = 12
SMOKE_SEED = 7760

MODES = (
    "nominal",
    "greedy",
    "exploratory",
)


def dump(path, obj):
    path = Path(path)
    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(temp, path)


def scene_ids(obj):
    """
    Conservatively exclude integer IDs appearing
    in inherited protocol metadata.

    Does not open protected episode outcomes.
    """

    result = set()

    if isinstance(obj, list):
        for value in obj:

            if (
                type(value) is int
                and 0 <= value < 100000
            ):
                result.add(value)

            elif isinstance(value, (list, dict)):
                result.update(
                    scene_ids(value)
                )

    elif isinstance(obj, dict):
        for key, value in obj.items():

            if (
                key.isdigit()
                and 0 <= int(key) < 100000
            ):
                result.add(int(key))

            if isinstance(value, (list, dict)):
                result.update(
                    scene_ids(value)
                )

    return result


def select_scenes():
    gp = read(
        gl.SOURCE / "protocol.json"
    )

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    protected = set(
        map(int, dp["protected_seeds"])
    )

    excluded = (
        set(map(int, dp["seeds"]))
        | protected
        | set(map(int, gp["expanded_train"]))
        | set(map(int, gp["evaluation"]))
    )

    metadata = {}

    inherited = Path(
        "experiments/contactwm_mpc"
    )

    for path in sorted(
        inherited.rglob("protocol.json")
    ):
        protocol = read(path)

        excluded.update(
            scene_ids(protocol)
        )

        metadata[str(path)] = sha(path)

    # Restrict collection to the existing
    # development seed namespace.
    # Official evaluation is not accessed.
    pool = np.asarray([
        s for s in range(100000)
        if s not in excluded
    ])

    rng = np.random.default_rng(SEED)

    seeds = sorted(map(
        int,
        rng.choice(
            pool,
            N_SCENES,
            replace=False,
        )
    ))

    assert len(seeds) == N_SCENES
    assert not set(seeds) & excluded
    assert not set(seeds) & protected

    print("[EXCLUDED IDS]", len(excluded))
    print("[PROTECTED IDS]", len(protected))
    print("[NEW TRAINING SCENES]", seeds)

    return seeds, metadata


def make_scorer(model):

    @torch.no_grad()
    def score(b, actions):

        x, g = gl.live.v.encode(b)

        n = len(actions)

        x = torch.as_tensor(
            x, dtype=torch.float32
        ).unsqueeze(0).expand(n, -1, -1)

        g = torch.as_tensor(
            g, dtype=torch.float32
        ).unsqueeze(0).expand(n, -1)

        a = torch.as_tensor(
            actions, dtype=torch.long
        )

        z = model.encode(x, g)

        q = model.q(
            z, a
        ).softmax(-1)

        values = q @ torch.arange(
            5, dtype=torch.float32
        )

        scores = (
            values[..., 0]
            + .25 * values[..., 1]
        )

        result = (
            scores.T.cpu().numpy().mean(0)
        )

        assert result.shape == (n,)
        assert np.isfinite(result).all()

        return result

    return score


def validate(row):
    result = row["result"]
    trace = row["score_trace"]

    assert len(trace) == result["steps"] + 1

    assert trace[-1][1] == (
        result["final_count"]
    )

    assert max(p for p, c in trace) == (
        result["max_placed"]
    )

    ts = row["macro_transitions"]

    if row["no_eligible_root"]:
        assert not ts
        return

    assert ts

    for j, t in enumerate(ts):

        start = t["start_step"]
        end = t["end_step"]

        assert 0 <= start < end
        assert end <= result["steps"]

        assert t["duration_ticks"] == (
            end - start
        )

        assert t["local_peak"] == max(
            p for p, c in trace[start:end+1]
        )

        assert t["endpoint_count"] == (
            trace[end][1]
        )

        assert t["episode_peak"] == (
            result["max_placed"]
        )

        assert t["episode_final"] == (
            result["final_count"]
        )

        assert t["endpoint_reason"] in (
            "selection",
            "controller_stop",
            "episode_end",
        )

        if t["endpoint_reason"] == "episode_end":

            assert end == result["steps"]
            assert j == len(ts) - 1

        if j + 1 < len(ts):

            assert end == (
                ts[j+1]["start_step"]
            )

            assert t["successor"] == (
                ts[j+1]["initial"]
            )

    for event in row["events"]:

        behavior = event.get("behavior")

        if behavior is None:
            continue

        if behavior["eligible"]:

            a = behavior["priority"]

            assert 0 <= a < len(
                event["candidates"]
            )

            assert behavior["propensity"] > 0

            if event["goal"] is not None:

                assert event["goal"]["object"] == (
                    event["candidates"][a]
                )


def smoke(score):
    path = RESULT / "smoke_7760.json"

    ref = read(
        lp.RESULT / f"{SMOKE_SEED}.json"
    )

    if path.exists():

        row = read(path)

    else:

        print("[SMOKE] Exact V4 replay", SMOKE_SEED)

        with torch.inference_mode():

            row = recorder.run(
                SMOKE_SEED,
                "greedy",
                score,
                np.random.default_rng(SEED),
                limit=2,
            )

    validate(row)

    assert row["executed_action_sha256"] == (
        ref["action_sha256"]
    ), "Executed-action replay mismatch"

    assert row["result"]["max_placed"] == (
        ref["peak"]
    )

    assert row["result"]["final_count"] == (
        ref["final"]
    )

    assert (
        row["root_priority"],
        row["child_priority"],
    ) == (1, 1)

    # Verify reward and successor construction
    # against the original matched branch.
    index = read(
        scaling.SOURCE / "branch_index.json"
    )

    matches = []

    for entry in index:

        old_path = Path(entry["file"])
        old = read(old_path)

        if (
            old["seed"] == SMOKE_SEED
            and old["root_priority"] == 1
            and old["child_priority"] == 1
        ):
            assert sha(old_path) == (
                entry["sha256"]
            )

            matches.append(old)

    assert len(matches) == 1

    old = matches[0]

    ts = row["macro_transitions"]
    ots = old["macro_transitions"]

    assert len(ts) == len(ots)

    keys = (
        "initial",
        "goal",
        "successor",
        "start_step",
        "end_step",
        "duration_ticks",
        "initial_count",
        "endpoint_count",
        "local_peak",
        "prefix_peak",
        "continuation_peak",
        "episode_peak",
        "episode_final",
        "endpoint_reason",
    )

    for a, b in zip(ts, ots):

        for key in keys:

            assert a[key] == b[key], (
                "Recorder replay mismatch",
                key,
            )

    if not path.exists():
        dump(path, row)

    print("[PASS] Exact V4 action replay")
    print("[PASS] Archived reward labels reproduced")
    print("[PASS] Archived successor beliefs reproduced")


def metrics(row):

    behavior = [
        e["behavior"]
        for e in row["events"]
        if e.get("behavior")
        and e["behavior"]["eligible"]
    ]

    return dict(
        seed=row["seed"],
        mode=row["mode"],
        peak=row["result"]["max_placed"],
        final=row["result"]["final_count"],
        transitions=len(
            row["macro_transitions"]
        ),
        eligible_decisions=len(behavior),
        nonnominal_decisions=sum(
            b["priority"] != 0
            for b in behavior
        ),
        nongreedy_decisions=sum(
            b["priority"] != b["greedy_priority"]
            for b in behavior
        ),
        no_eligible_root=(
            row["no_eligible_root"]
        ),
        endpoints=dict(Counter(
            t["endpoint_reason"]
            for t in row["macro_transitions"]
        )),
    )


def summarize(rows):

    summary = {}

    for mode in MODES:

        rr = [
            metrics(r)
            for r in rows
            if r["mode"] == mode
        ]

        if not rr:
            continue

        summary[mode] = dict(
            episodes=len(rr),
            mean_peak=float(np.mean([
                r["peak"] for r in rr
            ])),
            mean_final=float(np.mean([
                r["final"] for r in rr
            ])),
            transitions=sum(
                r["transitions"] for r in rr
            ),
            eligible_decisions=sum(
                r["eligible_decisions"]
                for r in rr
            ),
            nonnominal_decisions=sum(
                r["nonnominal_decisions"]
                for r in rr
            ),
            nongreedy_decisions=sum(
                r["nongreedy_decisions"]
                for r in rr
            ),
            no_eligible_root=sum(
                r["no_eligible_root"]
                for r in rr
            ),
            endpoints=dict(sum(
                (
                    Counter(r["endpoints"])
                    for r in rr
                ),
                Counter(),
            )),
        )

    return dict(
        complete=len(rows) == N_SCENES * len(MODES),
        episodes=len(rows),
        total_transitions=sum(
            len(r["macro_transitions"])
            for r in rows
        ),
        policies=summary,
        records=[metrics(r) for r in rows],
    )


def main():

    torch.set_num_threads(2)

    assert read(
        v4.RESULT / "results.json"
    )["complete"]

    hashes = dict(
        read(
            v4.RESULT / "protocol.json"
        )["source_hashes"]
    )

    seeds, metadata = select_scenes()

    hashes.update(metadata)

    for path in (
        Path(__file__),
        Path(recorder.__file__),
        Path(recorder.h.__file__),
        Path(lp.__file__),
        Path(gl.live.__file__),
        OUT / "replay.npz",
        v4.RESULT / "paired.pt",
        v4.RESULT / "results.json",
        lp.RESULT / "summary.json",
        lp.RESULT / "7760.json",
    ):
        hashes[str(path)] = sha(path)

    verify(hashes)

    protocol = dict(
        seed=SEED,
        scenes=seeds,
        modes=list(MODES),
        exploration_epsilon=.35,
        intervention_limit=None,
        smoke_seed=SMOKE_SEED,
        smoke_limit=2,
        controller="frozen_contactwm",
        collection_only=True,
        training=False,
        official_evaluation=False,
        source_hashes=hashes,
    )

    RESULT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pp = RESULT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol
        print("[RESUME] Protocol verified")

    else:

        assert not any(RESULT.iterdir())

        dump(pp, protocol)

    try:

        recorder.wm.load_components()

        model = lp.load_paired()
        score = make_scorer(model)

        smoke(score)

        rows = []

        for seed in seeds:

            group = []

            for mode in MODES:

                path = RESULT / (
                    f"{seed}_{mode}.json"
                )

                if path.exists():

                    row = read(path)

                    print("[RESUME]", seed, mode)

                else:

                    print(
                        "[RUN]",
                        len(rows) + 1,
                        "/",
                        N_SCENES * len(MODES),
                        seed,
                        mode,
                        flush=True,
                    )

                    rng = np.random.default_rng(
                        np.random.SeedSequence([
                            SEED,
                            seed,
                            MODES.index(mode),
                        ])
                    )

                    with torch.inference_mode():

                        row = recorder.run(
                            seed,
                            mode,
                            score,
                            rng,
                            limit=None,
                        )

                    validate(row)

                    dump(path, row)

                assert row["seed"] == seed
                assert row["mode"] == mode

                validate(row)

                rows.append(row)
                group.append(row)

                print(
                    "[RESULT]",
                    json.dumps(metrics(row)),
                    flush=True,
                )

                dump(
                    RESULT / "summary.json",
                    summarize(rows),
                )

            # Matched initial intervention state.
            roots = [
                r["events"][0]
                for r in group
                if r["events"]
            ]

            if roots:

                assert len(roots) == len(MODES)

                for other in roots[1:]:

                    for key in (
                        "step",
                        "belief",
                        "candidates",
                        "generated_prefix",
                        "physics_frame_prefix",
                        "actual",
                    ):

                        assert roots[0][key] == (
                            other[key]
                        ), (
                            "Initial prefix mismatch",
                            seed,
                            key,
                        )

            print("[PASS MATCHED PREFIX]", seed)

        summary = summarize(rows)

        assert summary["complete"]

        dump(
            RESULT / "summary.json",
            summary,
        )

        print("\n========== COLLECTION SUMMARY ==========")

        print(json.dumps({
            k: v
            for k, v in summary.items()
            if k != "records"
        }, indent=2))

        print("[PASS] Collection complete")
        print("[PASS] No model retraining")
        print("[PASS] Independent replay archive")

    finally:

        verify(hashes)

        print("[PASS] Inherited sources unchanged")
        print("[PASS] Inherited checkpoints unchanged")
        print("[PASS] Previous experiments unchanged")


if __name__ == "__main__":
    main()
