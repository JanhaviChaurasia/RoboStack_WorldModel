"""Test refreshed two-step planning without changing
the global decision budget or any learned model."""

import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_global_decision_control_v1 as audit

live = audit.live
v,p,h = live.v,live.p,live.h
wm = h.wm

ROOT = v.ROOT

SOURCE = ROOT/"hrwm_global_decision_control_v1"
OUT = ROOT/"hrwm_refreshed_horizon_v1"

SEEDS = (52968,82188,391,97853)

DEV = torch.device("cpu")

protected = {}


def protect(path):

    path = Path(path)

    assert path.is_file(),path

    protected[str(path)] = v.sha(path)

    return path


def save(path,obj):

    with Path(path).open("x") as f:

        json.dump(
            obj,f,indent=2,
            allow_nan=False
        )


def run(seed,model):

    original_score = live.ensemble_scores

    original_select = wm.DeploymentPolicy.select

    original_step = wm.StructuredOfficialAgent.step

    runtime = dict(
        agent=None,
        score_calls=0,
        evaluations=[],
        selection_boundaries=[]
    )

    def agent_step(agent,*args,**kwargs):

        runtime["agent"] = agent

        return original_step(
            agent,*args,**kwargs
        )

    def observe_selection(policy,detached):

        # This hook runs immediately before the
        # existing controller selects its target.
        #
        # Earlier selections may already have been
        # reordered by the global planning hook.
        #
        # Capture observations only; do not modify
        # any later controller decisions.

        assert isinstance(
            detached,wm.ImaginedEnv
        )

        b = h.f.capture_belief(
            runtime["agent"],
            policy,
            detached
        )

        order = list(map(int,b["order"]))
        cursor = int(b["cursor"])

        stable = list(
            map(int,b["stable"])
        )

        candidates = h.choices(
            b,h.CHILD_MIN
        )

        x,g = v.encode(b)

        item = dict(
            tick=int(b["step"]),
            observation_tick=int(
                b["observation_step"]
            ),
            remaining=int(
                b["remaining"]
            ),
            stable=stable,
            order=order,
            cursor=cursor,
            suffix=order[cursor:],
            candidates=list(
                map(int,candidates)
            ),
            object_retries=list(
                map(int,b["object_retries"])
            ),
            visible=(
                np.asarray(x)[:,13]>=.5
            ).tolist(),
            held_probability=(
                np.asarray(x)[:,7]
            ).tolist(),
            phase=str(b["phase"]),
            root_eligible=bool(
                h.root_ok(b)
            )
        )

        result = original_select(
            policy,detached
        )

        item["controller_stop"] = bool(
            policy.done
        )

        item["selected"] = (
            None
            if policy.done
            else int(
                h.f.goal_descriptor(
                    policy,detached
                )["object"]
            )
        )

        runtime[
            "selection_boundaries"
        ].append(item)

        return result

    def score(models,b,actions,depth,dev):

        runtime["score_calls"] += 1

        # The first decision is already D2.
        # Preserve its original predictions exactly.

        if depth==2:

            values,per = original_score(
                models,b,actions,2,dev
            )

            runtime["evaluations"].append(
                dict(
                    tick=int(b["step"]),
                    original_depth=2,
                    executed_depth=2,
                    candidates=list(
                        map(int,actions)
                    ),
                    d2_values=(
                        np.asarray(values)
                        .tolist()
                    ),
                    selected_priority=int(
                        p.pick(values)
                    )
                )
            )

            return values,per

        assert depth==1

        # At the second eligible decision:
        # evaluate the original D1 and the
        # refreshed D2 from the same belief.

        d1,per1 = original_score(
            models,b,actions,1,dev
        )

        d2,per2 = original_score(
            models,b,actions,2,dev
        )

        i1 = int(p.pick(d1))
        i2 = int(p.pick(d2))

        actions = list(map(int,actions))

        runtime["evaluations"].append(
            dict(
                tick=int(b["step"]),
                remaining=int(
                    b["remaining"]
                ),
                stable=list(
                    map(int,b["stable"])
                ),
                original_depth=1,
                executed_depth=2,
                candidates=actions,
                d1_values=(
                    np.asarray(d1).tolist()
                ),
                d2_values=(
                    np.asarray(d2).tolist()
                ),
                d1_priority=i1,
                d2_priority=i2,
                d1_target=actions[i1],
                d2_target=actions[i2],
                selection_changed=(
                    i1!=i2
                )
            )
        )

        return d2,per2

    wm.StructuredOfficialAgent.step = (
        agent_step
    )

    wm.DeploymentPolicy.select = (
        observe_selection
    )

    live.ensemble_scores = score

    try:

        with torch.inference_mode():

            result = live.run(
                seed,
                "compact_d2",
                [model],
                DEV
            )

    finally:

        live.ensemble_scores = (
            original_score
        )

        wm.DeploymentPolicy.select = (
            original_select
        )

        wm.StructuredOfficialAgent.step = (
            original_step
        )

    result["mode"] = "refreshed_d2"

    result["horizon_evaluations"] = (
        runtime["evaluations"]
    )

    result["selection_boundaries"] = (
        runtime["selection_boundaries"]
    )

    return result


def verify_prefix(reference,result):

    old = reference["decisions"]
    new = result["decisions"]

    assert len(old)==len(new)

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

    # All states and commands before the
    # second decision must remain identical.

    for j,(a,b) in enumerate(
        zip(old,new)
    ):

        for key in keys:

            assert a[key]==b[key],(
                result["seed"],j,key
            )

        if j==0:

            for key in (
                "priority",
                "target",
                "values"
            ):

                assert a.get(key)==b.get(key),(
                    result["seed"],j,key
                )

    print(
        "[PASS] Exact common decision prefixes",
        flush=True
    )


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    protocol = v.read(protect(
        SOURCE/"protocol.json"
    ))

    reference = {
        int(r["seed"]):r
        for r in v.read(protect(
            SOURCE/"rows.json"
        ))
    }

    protect(SOURCE/"summary.json")

    for name,digest in protocol[
        "source_hashes"
    ].items():

        assert v.sha(Path(name))==digest,name

        protect(name)

    for path in (
        __file__,
        live.__file__,
        audit.__file__,
        wm.__file__,
        h.__file__,
        p.__file__,
        v.__file__
    ):

        protect(path)

    cfg = v.read(protect(v.CFG))
    original = v.read(protect(v.PROTO))

    forbidden = (
        set(cfg["macro_validation"])
        |set(original["reserved_seeds"])
    )

    assert not set(SEEDS)&forbidden

    assert all(
        h.f.scene_split(s)=="train"
        for s in SEEDS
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

        model = p.Model("compact1")

        model.load_state_dict(
            ck["state_dict"],
            strict=True
        )

        models[fold] = model.eval()

    wm.load_components()

    OUT.mkdir(exist_ok=False)

    save(
        OUT/"protocol.json",
        dict(
            seeds=list(SEEDS),
            source_hashes=protected,
            first_decision_depth=2,
            second_decision_depth=2,
            decision_budget=2,
            model_unchanged=True,
            objective_unchanged=True,
            low_level_controller_unchanged=True,
            later_selection_observation_only=True,
            no_training=True,
            development_only=True
        )
    )

    rows = []

    try:

        for seed in SEEDS:

            print(
                "\n========== SCENE",
                seed,"==========",
                flush=True
            )

            fold, = [
                i for i,scenes in enumerate(
                    protocol["folds"]
                )
                if seed in scenes
            ]

            with (
                OUT/f"{seed}.log"
            ).open("x") as log:

                with contextlib.redirect_stdout(log):

                    result = run(
                        seed,
                        models[fold]
                    )

            save(
                OUT/f"{seed}_result.json",
                result
            )

            old = reference[seed]

            verify_prefix(
                old["compact_d2"],
                result
            )

            original_targets = [
                d.get("target")
                for d in old[
                    "compact_d2"
                ]["decisions"]
            ]

            new_targets = [
                d.get("target")
                for d in result["decisions"]
            ]

            # If both selected targets remain
            # identical, the complete trajectory
            # must remain identical.

            if original_targets==new_targets:

                audit.verify_equal(
                    old["compact_d2"],
                    result
                )

                print(
                    "[PASS] Unchanged-decision "
                    "exact trajectory regression"
                )

            print("\n--- Horizon comparison ---")

            for event in result[
                "horizon_evaluations"
            ]:

                print(json.dumps(event))

            print("\n--- Actual task outcomes ---")

            row = dict(
                seed=seed,
                nominal=old["nominal"],
                compact_d1=old["compact_d1"],
                compact_d2=old["compact_d2"],
                refreshed_d2=result
            )

            for mode in (
                "nominal",
                "compact_d1",
                "compact_d2",
                "refreshed_d2"
            ):

                r = row[mode]

                print(json.dumps(dict(
                    mode=mode,
                    peak=r["peak"],
                    final=r["final"],
                    steps=r["result"]["steps"],
                    targets=[
                        d.get("target")
                        for d in r["decisions"]
                    ],
                    failed_grasps=r["result"].get(
                        "controller_failed_grasps"
                    ),
                    recoveries=r["result"].get(
                        "recoveries"
                    )
                )))

            last = (
                result["decisions"][-1]["step"]
                if result["decisions"]
                else -1
            )

            print(
                "\n--- Later selection boundaries ---"
            )

            for event in result[
                "selection_boundaries"
            ]:

                if event["tick"]<=last:
                    continue

                event = dict(event)

                event[
                    "learned_budget_exhausted"
                ] = (
                    len(result["decisions"])>=2
                )

                print(json.dumps(event))

            print(
                "\n--- Saved recovery diagnostics ---"
            )

            for mode in (
                "compact_d2",
                "refreshed_d2"
            ):

                r = row[mode]["result"]

                print(json.dumps(dict(
                    mode=mode,
                    failed_grasp_events=r.get(
                        "failed_grasp_events"
                    ),
                    recovery_steps=r.get(
                        "recovery_steps"
                    ),
                    event_counts=r.get(
                        "event_counts"
                    )
                )))

            rows.append(row)

            save(
                OUT/f"completed_{seed}.json",
                row
            )

            print(
                "[PASS SCENE]",
                len(rows),"/",len(SEEDS),
                flush=True
            )

        report = {
            mode:v.metrics(
                rows,mode,"nominal"
            )
            for mode in (
                "nominal",
                "compact_d1",
                "compact_d2",
                "refreshed_d2"
            )
        }

        report[
            "refreshed_minus_original_d2"
        ] = v.metrics(
            rows,
            "refreshed_d2",
            "compact_d2"
        )

        print("\n========== FINAL RESULTS ==========")

        print(json.dumps(
            report,indent=2
        ))

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",report)

    finally:

        for path,digest in protected.items():

            assert v.sha(
                Path(path)
            )==digest,path

        print(
            "[PASS] Existing artifacts unchanged"
        )

    print("[PASS] Four targeted episodes")
    print("[PASS] No new training")
    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":

    main()
