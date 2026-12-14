"""Matched live comparison of predictive and reactive
object-selection strategies.

No new training.
No local motor corrections.
No protected evaluation scenes.
"""

import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_live_compact_eval_v1 as live

v,p,h = live.v,live.p,live.h
wm = h.wm

ROOT = v.ROOT

OUT = ROOT/"hrwm_global_decision_control_v1"

PREVIOUS = ROOT/"hrwm_global_local_grasp_v2_cohort"

DEV = torch.device("cpu")

MODES = (
    "nominal",
    "visibility",
    "geometry",
    "compact_d1",
    "compact_d2"
)

N = 12

RNG_SEED = 20261211

protected = {}


def protect(path):

    path = Path(path)

    assert path.is_file(),path

    protected[str(path)] = v.sha(path)

    return path


def save(path,obj):

    with Path(path).open("x") as f:

        json.dump(
            obj,f,indent=2,allow_nan=False
        )


def reactive_scores(b,actions,mode):

    x,g = v.encode(b)

    x = np.asarray(x,dtype=np.float64)

    assert x.shape==(4,v.D)
    assert np.isfinite(x).all()

    actions = list(map(int,actions))

    assert actions
    assert len(set(actions))==len(actions)

    stable = list(map(int,b["stable"]))

    visible = [
        bool(x[i,13]>=.5)
        for i in actions
    ]

    # Candidate zero is the nominal choice.
    # Preserve nominal priority on exact ties.

    if mode=="visibility":

        scores = np.asarray(
            visible,dtype=np.float64
        )

        distances = [None]*len(actions)

    elif mode=="geometry":

        if stable:

            # Prefer the nearest visible object
            # to the top of the current assembly.

            support = stable[-1]

            distances = [
                float(np.linalg.norm(
                    x[i,:2]-x[support,:2]
                )*100.)
                for i in actions
            ]

        else:

            # No reliable assembly reference:
            # fall back to visibility + nominal.

            distances = [
                None
                for _ in actions
            ]

        scores = []

        for vis,dist in zip(
            visible,distances
        ):

            # Visibility has strict priority.
            # Distance is only a secondary criterion.

            proximity = (
                1./(1.+dist/100.)
                if dist is not None
                else 0.
            )

            scores.append(
                2.*float(vis)+proximity
            )

        scores = np.asarray(
            scores,dtype=np.float64
        )

    else:

        raise AssertionError(mode)

    assert np.isfinite(scores).all()

    # Deterministic preference for the earlier
    # nominal ordering when scores are equal.

    scores -= (
        np.arange(len(actions))*1e-9
    )

    info = dict(
        candidates=actions,
        visible=visible,
        stable=stable,
        distance_to_support_mm=distances,
        scores=scores.tolist(),
        chosen_priority=int(
            p.pick(scores)
        )
    )

    return scores,info


def run(seed,mode,model):

    old = live.ensemble_scores

    evaluations = []

    def score(models,b,actions,depth,dev):

        if mode in (
            "visibility","geometry"
        ):

            values,info = reactive_scores(
                b,actions,mode
            )

            per = values[None].copy()

        else:

            values,per = old(
                models,b,actions,depth,dev
            )

            info = dict(
                candidates=list(
                    map(int,actions)
                ),
                scores=np.asarray(
                    values
                ).tolist(),
                chosen_priority=int(
                    p.pick(values)
                )
            )

        info["step"] = int(b["step"])
        info["depth"] = int(depth)

        evaluations.append(info)

        return values,per

    live.ensemble_scores = score

    # All nonnominal arms use the same live
    # selection hook and eligibility conditions.
    # Reactive arms replace only candidate scoring.

    actual_mode = (
        "compact_d2"
        if mode in (
            "visibility","geometry"
        )
        else mode
    )

    try:

        with torch.inference_mode():

            result = live.run(
                seed,
                actual_mode,
                [model],
                DEV
            )

    finally:

        live.ensemble_scores = old

    result["mode"] = mode
    result["candidate_evaluations"] = (
        evaluations
    )

    return result


def verify_equal(a,b):

    assert (
        a["action_sha256"]
        ==b["action_sha256"]
    ),(
        a["seed"],
        a["mode"],
        b["mode"],
        "action regression"
    )

    for k in h.base.REGRESSION_KEYS:

        assert (
            a["result"][k]
            ==b["result"][k]
        ),(
            a["seed"],
            a["mode"],
            b["mode"],k
        )


def verify_root(row):

    nominal = row["nominal"]

    keys = (
        "step",
        "observation_step",
        "remaining",
        "stable",
        "candidates",
        "belief_sha256",
        "generated_prefix",
        "executed_prefix"
    )

    for mode in MODES[1:]:

        other = row[mode]

        assert bool(
            nominal["decisions"]
        )==bool(
            other["decisions"]
        ),(
            row["seed"],
            mode,
            "root eligibility"
        )

        if nominal["decisions"]:

            a = nominal["decisions"][0]
            b = other["decisions"][0]

            for key in keys:

                assert a[key]==b[key],(
                    row["seed"],
                    mode,key
                )

        if other["interventions"]==0:

            verify_equal(
                nominal,other
            )


def summarize(rows):

    result = {}

    for mode in MODES:

        item = v.metrics(
            rows,mode,"nominal"
        )

        item.update(
            interventions=sum(
                r[mode]["interventions"]
                for r in rows
            ),
            final_four_rate=float(
                np.mean([
                    r[mode]["final"]==4
                    for r in rows
                ])
            ),
            mean_planning_s=float(
                np.mean([
                    r[mode]["planning_s"]
                    for r in rows
                ])
            )
        )

        result[mode] = item

    comparisons = {}

    for baseline in (
        "visibility",
        "geometry",
        "compact_d1"
    ):

        comparisons[
            "compact_d2_minus_"+baseline
        ] = v.metrics(
            rows,"compact_d2",baseline
        )

    result["comparisons"] = comparisons

    result["scenes"] = len(rows)

    return result


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    protocol = v.read(protect(
        live.SOURCE/"protocol.json"
    ))

    previous = v.read(protect(
        PREVIOUS/"rows.json"
    ))

    folds = protocol["folds"]

    fitted = set(map(
        int,sum(folds,[])
    ))

    excluded = {
        int(r["seed"])
        for r in previous
    }

    cfg = v.read(protect(v.CFG))
    original = v.read(protect(v.PROTO))

    forbidden = (
        set(map(
            int,cfg["macro_validation"]
        ))
        |set(map(
            int,original["reserved_seeds"]
        ))
    )

    assert len(fitted)==46
    assert len(excluded)==8

    pool = sorted(
        fitted-excluded-forbidden
    )

    assert len(pool)==38

    rng = np.random.default_rng(
        RNG_SEED
    )

    seeds = sorted(map(
        int,
        rng.choice(
            pool,N,replace=False
        )
    ))

    assert not set(seeds)&forbidden
    assert not set(seeds)&excluded

    assert all(
        h.f.scene_split(s)=="train"
        for s in seeds
    )

    for path in (
        __file__,
        live.__file__,
        p.__file__,
        v.__file__,
        h.__file__,
        wm.__file__,
        PREVIOUS/"summary.json"
    ):

        protect(path)

    assert (
        protocol["script_sha256"]
        ==v.sha(p.__file__)
    )

    assert (
        protocol["base_sha256"]
        ==v.sha(v.__file__)
    )

    models = {}

    for fold in range(4):

        path = protect(
            live.SOURCE/
            f"fold{fold}_compact1.pt"
        )

        ck = torch.load(
            path,
            map_location=DEV,
            weights_only=True
        )

        model = p.Model(
            "compact1"
        ).to(DEV)

        model.load_state_dict(
            ck["state_dict"],
            strict=True
        )

        models[fold] = model.eval()

    OUT.mkdir(exist_ok=False)

    save(
        OUT/"protocol.json",
        dict(
            seeds=seeds,
            eligible_pool=pool,
            excluded_recent_scenes=sorted(
                excluded
            ),
            sampling_seed=RNG_SEED,
            modes=list(MODES),
            folds=folds,
            source_hashes=protected,
            no_training=True,
            no_local_interventions=True,
            protected_scene_overlap=0,
            checkpoint_selection=(
                "scene_disjoint_fold"
            ),
            development_only=True,
            geometry_rule=(
                "visibility first; "
                "nearest planar distance "
                "to estimated top assembly object"
            ),
            expected_episodes=N*len(MODES)
        )
    )

    print(
        "[PROTOCOL] Scenes:",
        seeds,
        flush=True
    )

    wm.load_components()

    rows = []

    try:

        for seed in seeds:

            fold, = [
                i for i,scenes
                in enumerate(folds)
                if seed in scenes
            ]

            row = {"seed":seed}

            print(
                "\n========== SCENE",
                seed,"FOLD",fold,
                "==========",
                flush=True
            )

            for mode in MODES:

                path = OUT/f"{seed}_{mode}.json"

                with path.with_suffix(
                    ".log"
                ).open("x") as log:

                    with contextlib.redirect_stdout(log):

                        result = run(
                            seed,mode,
                            models[fold]
                        )

                save(path,result)

                row[mode] = result

                print(json.dumps(dict(
                    mode=mode,
                    peak=result["peak"],
                    final=result["final"],
                    interventions=result[
                        "interventions"
                    ],
                    planning_s=result[
                        "planning_s"
                    ]
                )),flush=True)

                for event in result[
                    "candidate_evaluations"
                ]:

                    print(
                        "[DECISION]",
                        json.dumps(event),
                        flush=True
                    )

            verify_root(row)

            if not rows:

                with (
                    OUT/"nominal_regression.log"
                ).open("x") as log:

                    with contextlib.redirect_stdout(log):

                        ref,hash_ = h.baseline(seed)

                assert (
                    hash_
                    ==row["nominal"][
                        "action_sha256"
                    ]
                )

                for k in h.base.REGRESSION_KEYS:

                    assert (
                        ref[k]
                        ==row["nominal"][
                            "result"
                        ][k]
                    )

                print(
                    "[PASS] Exact nominal regression",
                    flush=True
                )

            rows.append(row)

            save(
                OUT/f"completed_{seed}.json",
                row
            )

            save(
                OUT/f"summary_{len(rows):02d}.json",
                summarize(rows)
            )

            print(
                "[PASS] Matched decision boundary",
                flush=True
            )

            print(
                "[PASS SCENE]",
                len(rows),"/",len(seeds),
                flush=True
            )

        report = summarize(rows)

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",report)

        print("\n========== FINAL RESULTS ==========")

        print(json.dumps(
            report,indent=2
        ))

        print("\n========== PER-SCENE ==========")

        for row in rows:

            print(json.dumps(dict(
                seed=row["seed"],
                **{
                    mode:{
                        "peak":row[mode]["peak"],
                        "final":row[mode]["final"],
                        "changes":row[mode][
                            "interventions"
                        ]
                    }
                    for mode in MODES
                }
            )))

    finally:

        for path,digest in protected.items():

            assert v.sha(
                Path(path)
            )==digest,path

        print(
            "[PASS] Existing artifacts unchanged"
        )

    print("[PASS] No new training")
    print("[PASS] No local corrections")
    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":

    main()
