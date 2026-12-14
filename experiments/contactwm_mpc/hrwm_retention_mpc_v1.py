"""Trajectory-level contact-retention MPC.

Inherit the existing integrated and selective MPC implementations.

No retraining, new data, privileged planner inputs, or modifications
to frozen controller sources.

All comparison arms share the terminal-hold correction.
"""

import argparse
import contextlib
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_integrated_mpc_v1 as m
from . import hrwm_selective_mpc_v1 as s
from . import hrwm_safe_withdrawal_v1 as w

ROOT = Path("experiments/contactwm_mpc/runs")

OUT = ROOT/"hrwm_retention_mpc_v1"

SEEDS = (
    73715, 7760, 43011, 107,
    49234, 32458, 39551, 44005,
    16656, 28452, 70978, 94110,
)

ARMS = (
    "global",
    "analytical",
    "learned",
    "retention",
)

MIN_GAIN = .02
MIN_AGREEMENT = 3
MAX_ENDPOINT_LOSS = .01
MAX_EXTRA_GOAL_MM = 10.
MAX_EXTRA_ASSEMBLY_MM = 2.


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def verify(hashes):

    for path,digest in hashes.items():

        assert sha(path)==digest,path


@torch.no_grad()
def retention_prediction(
    models,x,g,motors,q_path
):

    # Preserve the original predictor's
    # endpoint outputs while retaining its
    # previously discarded intermediate states.

    def tensor(a):

        return torch.as_tensor(
            a,
            dtype=torch.float32,
            device=m.DEV
        )

    n,h=motors.shape[:2]

    assert h>=m.MIN_BLOCKS
    assert len(models)==4

    xx0=tensor(
        np.repeat(x[None],n,axis=0)
    )

    gg0=tensor(
        np.repeat(g[None],n,axis=0)
    )

    actions=tensor(
        motors.reshape(n,h,125)
    )

    commanded=tensor(q_path)

    positions=[]
    held=[]
    physical=[]
    held_paths=[]
    position_paths=[]

    for model in models:

        xx=xx0.clone()
        gg=gg0.clone()

        trajectory_held=[]
        trajectory_position=[]

        for j in range(h):

            o=model(
                xx,
                gg,
                actions[:,j]
            )

            xx=o["y"]

            gg=torch.cat([
                commanded[:,j],
                o["z"][:,25:]
            ],dim=-1)

            trajectory_held.append(
                xx[:,:,7]
            )

            trajectory_position.append(
                xx[:,:,:3]
            )

        positions.append(
            xx[:,:,:3].cpu().numpy()
        )

        held.append(
            xx[:,:,7].cpu().numpy()
        )

        physical.append(
            o["physical"].cpu().numpy()
        )

        held_paths.append(
            torch.stack(
                trajectory_held,
                dim=1
            ).cpu().numpy()
        )

        position_paths.append(
            torch.stack(
                trajectory_position,
                dim=1
            ).cpu().numpy()
        )

    result=dict(
        position=np.mean(positions,axis=0),
        held=np.mean(held,axis=0),
        physical=np.mean(physical,axis=0),
        position_std=np.std(positions,axis=0),
        held_paths=np.stack(held_paths),
        position_paths=np.stack(position_paths),
    )

    assert result["held_paths"].shape==(
        4,n,h,4
    )

    assert result["position_paths"].shape==(
        4,n,h,4,3
    )

    assert all(
        np.isfinite(a).all()
        for a in result.values()
    )

    assert np.min(
        result["held_paths"]
    )>=-1e-6

    assert np.max(
        result["held_paths"]
    )<=1.+1e-6

    np.testing.assert_allclose(
        result["held"],
        result["held_paths"][:,:,-1].mean(axis=0),
        atol=1e-7,
        rtol=0
    )

    return result


@contextlib.contextmanager
def retention_objective():

    original_prediction=m.learned_prediction
    original_utility=m.utility

    stats=Counter()

    audit=[]

    first_checked=False

    def predict(
        models,x,g,motors,q_path
    ):

        nonlocal first_checked

        result=retention_prediction(
            models,x,g,motors,q_path
        )

        # Ensure the new instrumentation
        # does not change original predictions.
        if not first_checked:

            with torch.no_grad():

                reference=original_prediction(
                    models,x,g,motors,q_path
                )

            for key in (
                "position",
                "held",
                "physical",
                "position_std",
            ):

                np.testing.assert_allclose(
                    result[key],
                    reference[key],
                    atol=1e-6,
                    rtol=0,
                    err_msg=key
                )

            first_checked=True

            stats["predictor_equivalence_pass"]+=1

        return result

    def utility(
        prediction,x,goal,target,
        members,motors,phase
    ):

        assert phase=="lift"

        original_scores,details=original_utility(
            prediction,x,goal,target,
            members,motors,phase
        )

        # Shape: ensemble, candidate, horizon.
        p=prediction["held_paths"][:,:,:,target]

        assert p.shape[0]==4

        # Time-average retention for every
        # ensemble member and candidate.
        retention=p.mean(axis=2)

        # Paired comparison inside each model.
        delta=retention-retention[:,:1]

        gain=delta.mean(axis=0)

        agreement=(delta>0).sum(axis=0)

        endpoint=p[:,:,-1].mean(axis=0)

        endpoint_delta=endpoint-endpoint[0]

        goal_error=np.asarray(
            details["goal_error_mm"],
            dtype=float
        )

        extra_goal=goal_error-goal_error[0]

        # Assembly disturbance across the
        # entire predicted trajectory.
        # Positions are normalized by .1 m.
        paths=prediction["position_paths"]

        if members:

            displacements=(
                paths[:,:,:,members,:]
                -x[None,None,None,members,:3]
            )*100.

            disturbance=np.linalg.norm(
                displacements,
                axis=-1
            ).max(axis=(2,3)).mean(axis=0)

        else:

            disturbance=np.zeros(
                len(motors),
                dtype=float
            )

        extra_disturbance=(
            disturbance-disturbance[0]
        )

        distinct=np.asarray([
            not np.array_equal(a[0],motors[0,0])
            for a in motors
        ],dtype=bool)

        feasible=(
            (gain>=MIN_GAIN)
            &(agreement>=MIN_AGREEMENT)
            &(endpoint_delta>=-MAX_ENDPOINT_LOSS)
            &(extra_goal<=MAX_EXTRA_GOAL_MM)
            &(extra_disturbance<=MAX_EXTRA_ASSEMBLY_MM)
            &distinct
        )

        feasible[0]=False

        # Preserve original plan() and
        # its nominal fallback semantics.
        #
        # Scores are scaled by 100 solely
        # to accommodate its existing .5
        # utility margin. A qualifying gain
        # of .02 gives a score of at least 2.
        #
        # Nonqualifying alternatives cannot
        # beat the nominal score of zero.
        scores=np.full(
            len(motors),
            -1.,
            dtype=float
        )

        scores[0]=0.

        scores[feasible]=100.*gain[feasible]

        assert m.MARGIN<100.*MIN_GAIN

        selected=int(np.argmax(scores))

        stats["evaluated_plans"]+=1

        stats["alternative_candidates"]+=(
            len(motors)-1
        )

        stats["feasible_candidates"]+=int(
            feasible.sum()
        )

        if selected:

            stats["retention_interventions"]+=1

        else:

            stats["nominal_fallbacks"]+=1

        for i in range(1,len(motors)):

            if gain[i]<MIN_GAIN:

                stats["reject_small_gain"]+=1

            if agreement[i]<MIN_AGREEMENT:

                stats["reject_disagreement"]+=1

            if endpoint_delta[i]<-MAX_ENDPOINT_LOSS:

                stats["reject_endpoint_loss"]+=1

            if extra_goal[i]>MAX_EXTRA_GOAL_MM:

                stats["reject_goal_regression"]+=1

            if extra_disturbance[i]>MAX_EXTRA_ASSEMBLY_MM:

                stats["reject_assembly_risk"]+=1

            if not distinct[i]:

                stats["reject_identical_first_block"]+=1

        details.update(
            retention=retention.mean(axis=0).tolist(),
            retention_gain=gain.tolist(),
            retention_gain_by_member=delta.tolist(),
            ensemble_agreement=agreement.tolist(),
            endpoint_held_delta=endpoint_delta.tolist(),
            extra_goal_error_mm=extra_goal.tolist(),
            trajectory_assembly_mm=disturbance.tolist(),
            extra_assembly_mm=extra_disturbance.tolist(),
            feasible=feasible.tolist(),
            original_utility=original_scores.tolist(),
            held_trajectory_by_member=p.tolist(),
        )

        audit.append(dict(
            selected_index=selected,
            selected_gain=float(gain[selected]),
            selected_agreement=int(
                agreement[selected]
            ),
            nominal_retention=float(
                retention[:,0].mean()
            ),
            selected_retention=float(
                retention[:,selected].mean()
            ),
            max_alternative_gain=float(
                gain[1:].max()
            ),
            feasible_candidates=int(
                feasible.sum()
            ),
        ))

        return scores,details

    m.learned_prediction=predict
    m.utility=utility

    try:

        yield stats,audit

    finally:

        m.learned_prediction=original_prediction
        m.utility=original_utility


def run(seed,arm,gm,lm):

    # Identical execution correction in all arms.
    # Universal gentle retreat remains disabled.
    with w.corrections(
        terminal_hold=True,
        gentle_retreat=False
    ) as correction_state:

        counters,events=correction_state

        if arm=="global":

            row=m.run(
                seed,"global",gm,lm
            )

        elif arm=="analytical":

            row=s.run(
                seed,
                "selective_analytical",
                gm,lm
            )

        elif arm=="learned":

            row=s.run(
                seed,
                "selective_learned",
                gm,lm
            )

        elif arm=="retention":

            with retention_objective() as state:

                stats,audit=state

                row=s.run(
                    seed,
                    "selective_learned",
                    gm,lm
                )

            assert stats[
                "retention_interventions"
            ]==row["local_interventions"]

            assert len(audit)==row["local_plans"]

            if audit:

                assert stats[
                    "predictor_equivalence_pass"
                ]==1

            row["retention_stats"]=dict(stats)

            row["retention_audit"]=audit

            # Confirm actual selected candidates
            # satisfy the new decision rule.
            for event in row["local_events"]:

                i=event["candidates"].index(
                    event["selected"]
                )

                if i==0:
                    continue

                d=event["details"]

                assert d["feasible"][i]

                assert (
                    d["retention_gain"][i]
                    >=MIN_GAIN
                )

                assert (
                    d["ensemble_agreement"][i]
                    >=MIN_AGREEMENT
                )

        else:

            raise AssertionError(arm)

    row["comparison_arm"]=arm

    row["correction_counts"]=dict(counters)

    row["correction_events"]=events

    assert row["verified_local_commands"]==(
        5*row["local_plans"]
    )

    return row


def metrics(row):

    result=row["result"]

    return dict(
        peak=row["peak"],
        final=row["final"],
        peak_final_gap=row["peak"]-row["final"],
        failed_grasps=result[
            "controller_failed_grasps"
        ],
        recoveries=result["recoveries"],
    )


def paired(a,b):

    a=np.asarray(a,dtype=float)
    b=np.asarray(b,dtype=float)

    d=a-b

    rng=np.random.default_rng(20261212)

    idx=rng.integers(
        0,len(d),
        size=(10000,len(d))
    )

    lo,hi=np.quantile(
        d[idx].mean(axis=1),
        [.025,.975]
    )

    return dict(
        delta=float(d.mean()),
        ci95=[float(lo),float(hi)],
        scenes=len(d),
        higher=int((d>0).sum()),
        lower=int((d<0).sum()),
        equal=int((d==0).sum()),
    )


def summarize(rows,seeds):

    means={}

    for arm in ARMS:

        group=[
            rows[seed,arm]
            for seed in seeds
        ]

        result=dict(
            episodes=len(group)
        )

        for key in metrics(group[0]):

            result[key]=float(np.mean([
                metrics(row)[key]
                for row in group
            ]))

        result["four_peak"]=sum(
            row["peak"]==4
            for row in group
        )

        result["four_final"]=sum(
            row["final"]==4
            for row in group
        )

        result["plans"]=sum(
            row["local_plans"]
            for row in group
        )

        result["interventions"]=sum(
            row["local_interventions"]
            for row in group
        )

        result["local_planning_s"]=float(
            np.mean([
                row["local_planning_s"]
                for row in group
            ])
        )

        choices=Counter()

        retention_stats=Counter()

        for row in group:

            choices.update(
                row["local_choices"]
            )

            retention_stats.update(
                row.get("retention_stats",{})
            )

        result["choices"]=dict(choices)

        result["retention_stats"]=dict(
            retention_stats
        )

        means[arm]=result

    comparisons={}

    for a,b in (
        ("retention","global"),
        ("retention","learned"),
        ("retention","analytical"),
        ("learned","global"),
        ("analytical","global"),
    ):

        comparisons[f"{a}_vs_{b}"]={

            key:paired(
                [
                    metrics(rows[seed,a])[key]
                    for seed in seeds
                ],
                [
                    metrics(rows[seed,b])[key]
                    for seed in seeds
                ]
            )

            for key in metrics(
                rows[seeds[0],a]
            )
        }

    return dict(
        scenes=len(seeds),
        means=means,
        paired=comparisons,
        scene_results=[
            dict(
                seed=seed,
                outcomes={
                    arm:[
                        rows[seed,arm]["peak"],
                        rows[seed,arm]["final"]
                    ]
                    for arm in ARMS
                }
            )
            for seed in seeds
        ],
    )


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--max-scenes",
        type=int,
        default=12
    )

    args=ap.parse_args()

    assert 1<=args.max_scenes<=12

    m.release_check()

    torch.set_num_threads(2)

    wp=ROOT/"hrwm_safe_withdrawal_v1/protocol.json"
    ws=ROOT/"hrwm_safe_withdrawal_v1/summary.json"

    summary=read(ws)

    assert summary["complete"]
    assert summary["episodes"]==30

    hashes=dict(
        read(wp)["source_hashes"]
    )

    verify(hashes)

    for path in (
        wp,
        ws,
        Path(m.__file__),
        Path(s.__file__),
        Path(w.__file__),
        Path(__file__),
    ):

        hashes[str(path)]=sha(path)

    # Ensure all completed withdrawal results
    # remain preserved throughout this experiment.
    for path in ws.parent.glob("*.json"):

        hashes[str(path)]=sha(path)

    verify(hashes)

    m.wm.load_components()

    gm,lm,gp,lp=m.load_models()

    protected=set(read(
        ROOT/"hrwm_development200_v1/protocol.json"
    )["protected_seeds"])

    assert not set(SEEDS)&(
        protected
        |set(gp["expanded_train"])
        |set(lp["expanded_train"])
        |set(lp["local_validation"])
    )

    assert set(SEEDS)<=set(gp["evaluation"])

    assert len(SEEDS)==len(set(SEEDS))

    protocol=dict(
        seeds=list(SEEDS),
        arms=list(ARMS),
        min_retention_gain=MIN_GAIN,
        min_ensemble_agreement=MIN_AGREEMENT,
        max_endpoint_loss=MAX_ENDPOINT_LOSS,
        max_extra_goal_mm=MAX_EXTRA_GOAL_MM,
        max_extra_assembly_mm=MAX_EXTRA_ASSEMBLY_MM,
        terminal_hold=True,
        gentle_retreat=False,
        training=False,
        source_hashes=hashes,
        development_only=True,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    pp=OUT/"protocol.json"

    if pp.exists():

        assert read(pp)==protocol

    else:

        assert not any(OUT.iterdir())

        m.save(pp,protocol)

    print("[PASS] Original sources verified")

    print("[PASS] All model checkpoints verified")

    print("[PASS] Protected overlap zero")

    print("[PASS] Training overlap zero")

    print("[FIXED COHORT]",SEEDS)

    print("[ARMS]",ARMS)

    print("[MINIMUM RETENTION GAIN]",MIN_GAIN)

    print("[ENSEMBLE AGREEMENT]",MIN_AGREEMENT)

    rows={}

    for j,seed in enumerate(
        SEEDS[:args.max_scenes]
    ):

        print(
            f"\n========== SCENE "
            f"{j+1}/12 {seed} ==========",
            flush=True
        )

        for arm in ARMS:

            path=OUT/f"{seed}_{arm}.json"

            if path.exists():

                row=read(path)

                assert row["seed"]==seed

                assert row["comparison_arm"]==arm

                print("[RESUME]",seed,arm)

            else:

                print(
                    "[RUN]",seed,arm,
                    flush=True
                )

                with (
                    OUT/f"{seed}_{arm}.log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(
                        log
                    ):

                        row=run(
                            seed,arm,gm,lm
                        )

                m.save(path,row)

            rows[seed,arm]=row

            print(
                "[RESULT]",
                seed,
                arm,
                json.dumps(metrics(row)),
                "plans",
                row["local_plans"],
                "interventions",
                row["local_interventions"],
                flush=True
            )

            if arm=="retention":

                print(
                    "[RETENTION STATS]",
                    json.dumps(
                        row["retention_stats"]
                    ),
                    flush=True
                )

                print(
                    "[CHOICES]",
                    row["local_choices"],
                    flush=True
                )

        partial=summarize(
            rows,SEEDS[:j+1]
        )

        m.save(
            OUT/"partial_summary.json",
            partial
        )

        print("[RUNNING MEANS]")

        for arm,result in partial[
            "means"
        ].items():

            print(
                arm,
                "peak",round(result["peak"],3),
                "final",round(result["final"],3),
                "failed_grasps",
                round(result["failed_grasps"],3),
                "interventions",
                result["interventions"],
                flush=True
            )

    verify(hashes)

    m.release_check()

    final=summarize(
        rows,
        SEEDS[:args.max_scenes]
    )

    final.update(
        complete=args.max_scenes==12,
        training=False,
        dataset_collection=False,
        models_unchanged=True,
        protected_overlap=0,
        training_overlap=0,
        original_results_preserved=True,
        limitations=[
            "Reused development cohort.",
            "Retention is predicted belief occupancy, "
            "not calibrated grasp survival probability.",
            "Decision thresholds are provisional.",
            "Terminal hold is an experimental correction.",
        ]
    )

    m.save(
        OUT/"summary.json",
        final
    )

    print("\n========== RETENTION SUMMARY ==========")

    print(
        json.dumps(final,indent=2),
        flush=True
    )

    print("[PASS] All source hashes unchanged")

    print("[PASS] All model checkpoints unchanged")

    print("[PASS] Original results preserved")

    print("[PASS] No training")

    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":

    try:

        main()

    finally:

        m.release_check()
