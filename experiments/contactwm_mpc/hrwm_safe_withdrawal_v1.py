"""Independent withdrawal corrections for hierarchical ContactWM.

Preserve original controller sources and all trained models.

A: stationary terminal hold when forced parking interrupts manipulation.
B: gentle initial vertical retreat.
AB: both corrections.

Physical simulator data are recorded for evaluation only.
"""

import argparse
import contextlib
import hashlib
import json
import os

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_assembly_failure_replay_v1 as replay

s = replay.s
m = replay.m
wm = replay.wm

ROOT = Path("experiments/contactwm_mpc/runs")
SOURCE = ROOT/"hrwm_assembly_failure_replay_v1"
OUT = ROOT/"hrwm_safe_withdrawal_v1"

SEEDS = (
    32458,
    3415,
    8628,
    32701,
    9409,
)

BACKENDS = (
    "global",
    "selective_learned",
)

VARIANTS = {
    "terminal_hold": (True, False),
    "gentle_retreat": (False, True),
    "combined": (True, True),
}

RETREAT_SPEED = .002
RETREAT_DISTANCE = .040

FORCED_PARK_START = 1750

ACTIVE_PHASES = {
    "close",
    "lift",
    "transport",
    "lower",
    "release",
}

STRIDE = 5


def read(p):
    return json.loads(Path(p).read_text())


def save(p,obj):
    m.save(p,obj)


def verify(hashes):

    for path,digest in hashes.items():
        assert m.sha(path)==digest,path


def inventory():

    previous=read(SOURCE/"protocol.json")
    summary=read(SOURCE/"summary.json")

    assert summary["complete"]
    assert summary["episodes"]==10

    hashes=dict(previous["source_hashes"])

    verify(hashes)

    references={}

    for seed in SEEDS:

        for backend in BACKENDS:

            path=SOURCE/f"{seed}_{backend}.json"

            row=read(path)

            assert row["replay_audit"]["outcome_match"]

            assert "action_sha256" in (
                row["replay_audit"]["checked_action_hashes"]
            )

            references[seed,backend]=row

            hashes[str(path)]=m.sha(path)

            trace=SOURCE/f"{seed}_{backend}_trace.json"

            assert m.sha(trace)==row[
                "physical_trace_sha256"
            ]

            hashes[str(trace)]=m.sha(trace)

            actions=Path(
                row["replay_audit"]["actions_file"]
            )

            assert m.sha(actions)==row[
                "replay_audit"
            ]["actions_file_sha256"]

            hashes[str(actions)]=m.sha(actions)

    for path in (
        SOURCE/"summary.json",
        SOURCE/"protocol.json",
        Path(__file__),
    ):

        hashes[str(path)]=m.sha(path)

    verify(hashes)

    print("[PASS] All original physical replays verified")
    print("[PASS] All original action hashes verified")
    print("[PASS] Original source and checkpoint hashes verified")

    return references,hashes


@contextlib.contextmanager
def corrections(terminal_hold,gentle_retreat):

    original_park=(
        wm.ObservationOnlyStackingAgent.park_action
    )

    original_action=wm.DeploymentPolicy.action

    counters=Counter()

    events=[]

    # Keep retreat state on the actual controller,
    # not in a shared dictionary keyed by scene.
    attr="_hrwm_gentle_retreat_v1"

    def park(core,q):

        q=np.asarray(q,dtype=float)

        assert q.shape==(25,)
        assert np.isfinite(q).all()

        policy=core.policy

        eligible=(
            terminal_hold
            and int(core.t)>=FORCED_PARK_START
            and not policy.done
            and str(policy.phase) in ACTIVE_PHASES
        )

        if eligible:

            counters["terminal_hold_ticks"]+=1

            if counters["terminal_hold_ticks"]==1:

                events.append(dict(
                    kind="terminal_hold_start",
                    tick=int(core.t),
                    phase=str(policy.phase),
                    target=int(policy.index),
                    commanded_q=q.tolist(),
                ))

            # Keep wrist and fingers stationary.
            # Zero means zero commanded increment,
            # NOT zero absolute joint configuration.
            return np.zeros(25,dtype=np.float32)

        return original_park(core,q)


    def action(policy,env,t):

        a,label=original_action(policy,env,t)

        if a is None or not gentle_retreat:
            return a,label

        phase=str(label).rsplit("/",1)[-1]

        if phase!="retreat":

            if hasattr(policy,attr):
                delattr(policy,attr)

            return a,label

        assert isinstance(env,wm.ImaginedEnv)

        q=np.asarray(env.targets,dtype=float)

        scale=np.asarray(
            env.action_scale,dtype=float
        )

        assert q.shape==scale.shape==(25,)
        assert scale[2]>0

        if not hasattr(policy,attr):

            setattr(policy,attr,float(q[2]))

            counters["retreat_entries"]+=1

            events.append(dict(
                kind="gentle_retreat_start",
                tick=int(t),
                target=int(policy.index),
                initial_z_m=float(q[2]),
            ))

        start_z=float(getattr(policy,attr))

        travelled=float(q[2]-start_z)

        if travelled>=RETREAT_DISTANCE-1e-8:
            return a,label

        result=np.asarray(
            a,dtype=np.float32
        ).copy()

        assert result.shape==(25,)

        original_dz=float(result[2]*scale[2])

        if original_dz<=0:
            return a,label

        limit=min(
            RETREAT_SPEED,
            max(0.,RETREAT_DISTANCE-travelled)
        )

        corrected_dz=min(original_dz,limit)

        result[2]=np.float32(
            corrected_dz/scale[2]
        )

        if corrected_dz<original_dz-1e-8:

            counters["retreat_modified_ticks"]+=1

            counters["retreat_distance_reduction_um"]+=(
                round(
                    (original_dz-corrected_dz)*1e6
                )
            )

        # Only positive vertical displacement changes.
        # Keep lateral commands and finger commands intact.
        assert np.array_equal(
            result[:2],
            np.asarray(a)[:2]
        )

        assert np.array_equal(
            result[3:],
            np.asarray(a)[3:]
        )

        assert np.isfinite(result).all()
        assert np.max(np.abs(result))<=1.00001

        return result,label


    wm.ObservationOnlyStackingAgent.park_action=park
    wm.DeploymentPolicy.action=action

    try:

        yield counters,events

    finally:

        wm.ObservationOnlyStackingAgent.park_action=(
            original_park
        )

        wm.DeploymentPolicy.action=original_action


def run(seed,backend,variant,gm,lm):

    terminal_hold,gentle_retreat=VARIANTS[variant]

    # This recorder is the verified recorder
    # from the ten exact physical replays.
    with replay.physical_recorder() as rec:

        with corrections(
            terminal_hold,
            gentle_retreat
        ) as state:

            counters,events=state

            if backend=="global":

                row=m.run(
                    seed,"global",gm,lm
                )

            else:

                row=s.run(
                    seed,
                    "selective_learned",
                    gm,lm
                )

    assert rec["tick"]==row["result"]["steps"]

    assert len(rec["actions"])==rec["tick"]

    physical=replay.event_summary(rec["trace"])

    row["backend"]=backend
    row["variant"]=variant

    row["correction_counts"]=dict(counters)
    row["correction_events"]=events
    row["physical_summary"]=physical

    return row,rec


def compact(row):

    physical=row["physical_summary"]

    counts=physical["event_counts"]

    return dict(
        peak=row["peak"],
        final=row["final"],
        failed_grasps=row["result"][
            "controller_failed_grasps"
        ],
        recoveries=row["result"]["recoveries"],
        steps=row["result"]["steps"],
        support_acquisitions=counts.get(
            "object_support_acquired",0
        ),
        support_losses=counts.get(
            "object_support_lost",0
        ),
        support_loss_phases=dict(Counter(
            z["phase"]
            for z in physical["support_losses"]
        )),
        final_support_edges=int(
            np.asarray(
                physical["final_physical_support"],
                dtype=bool
            ).sum()
        ),
        corrections=row.get(
            "correction_counts",{}
        ),
    )


def audit_prefix(row,rec,reference):

    old_path=Path(
        reference["replay_audit"]["actions_file"]
    )

    with np.load(old_path) as data:

        old=np.asarray(
            data["executed_actions"],
            dtype=np.float32
        )

    new=np.asarray(
        rec["actions"],dtype=np.float32
    )

    n=min(len(old),len(new))

    different=np.flatnonzero(
        np.any(
            old[:n]!=new[:n],
            axis=1
        )
    )

    first=(
        int(different[0])
        if len(different)
        else None
    )

    events=row["correction_events"]

    changed=row["correction_counts"]

    modified=(
        changed.get("terminal_hold_ticks",0)
        +changed.get("retreat_modified_ticks",0)
    )

    if modified==0:

        assert len(old)==len(new)
        assert first is None

        assert (
            row["peak"],row["final"]
        )==(
            reference["peak"],reference["final"]
        )

    elif events and first is not None:

        earliest=min(
            e["tick"] for e in events
        )

        assert first>=earliest,(
            first,earliest
        )

    return dict(
        first_changed_action_tick=first,
        common_prefix_ticks=(
            n if first is None else first
        ),
        reference_ticks=len(old),
        new_ticks=len(new),
        modified_command_count=modified,
    )


def report(seed,backend,variant,row,reference):

    before=compact(reference)
    after=compact(row)

    print(
        "[RESULT]",
        seed,backend,variant,
        "peak/final",
        row["peak"],row["final"],
        flush=True
    )

    print(
        "[REFERENCE]",
        json.dumps(before),
        flush=True
    )

    print(
        "[CORRECTED]",
        json.dumps(after),
        flush=True
    )

    print(
        "[PREFIX AUDIT]",
        json.dumps(row["prefix_audit"]),
        flush=True
    )

    print(
        "[SUPPORT LOSSES]",
        json.dumps([
            dict(
                tick=e["tick"],
                edge=e["index"],
                phase=e["phase"],
                target=e["target"],
            )
            for e in row[
                "physical_summary"
            ]["support_losses"]
        ]),
        flush=True
    )

    print(
        "[CORRECTION EVENTS]",
        json.dumps(
            row["correction_events"]
        ),
        flush=True
    )


def summarize(completed,references):

    results={}

    for backend in BACKENDS:

        results[backend]={}

        for variant in VARIANTS:

            pairs=[
                (row,references[seed,backend])

                for (seed,b,v),row
                in completed.items()

                if b==backend and v==variant
            ]

            if not pairs:
                continue

            result={
                "episodes":len(pairs)
            }

            for key in (
                "peak",
                "final",
                "failed_grasps",
                "recoveries",
                "support_losses",
                "final_support_edges",
            ):

                before=[
                    compact(r)[key]
                    for _,r in pairs
                ]

                after=[
                    compact(r)[key]
                    for r,_ in pairs
                ]

                result[key]=dict(
                    reference_mean=float(
                        np.mean(before)
                    ),
                    corrected_mean=float(
                        np.mean(after)
                    ),
                    delta=float(
                        np.mean(
                            np.asarray(after)
                            -np.asarray(before)
                        )
                    ),
                    higher=sum(
                        a>b for a,b
                        in zip(after,before)
                    ),
                    lower=sum(
                        a<b for a,b
                        in zip(after,before)
                    ),
                    equal=sum(
                        a==b for a,b
                        in zip(after,before)
                    ),
                )

            results[backend][variant]=result

    return results


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--max-scenes",
        type=int,
        default=5
    )

    args=ap.parse_args()

    assert 1<=args.max_scenes<=5

    m.release_check()

    torch.set_num_threads(2)

    references,hashes=inventory()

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

    protocol=dict(
        seeds=list(SEEDS),
        backends=list(BACKENDS),
        variants={
            k:list(v)
            for k,v in VARIANTS.items()
        },
        forced_park_start=FORCED_PARK_START,
        retreat_speed_m_per_tick=RETREAT_SPEED,
        gentle_retreat_distance_m=RETREAT_DISTANCE,
        source_hashes=hashes,
        diagnostic_only=True,
        training=False,
        model_changes=False,
        privileged_planner_input=False,
    )

    OUT.mkdir(parents=True,exist_ok=True)

    pp=OUT/"protocol.json"

    if pp.exists():

        assert read(pp)==protocol

    else:

        assert not any(OUT.iterdir())

        save(pp,protocol)

    print("[FIXED SCENES]",SEEDS)

    print(
        "[RETREAT LIMIT]",
        RETREAT_SPEED*1000,
        "mm/tick"
    )

    print(
        "[GENTLE DISTANCE]",
        RETREAT_DISTANCE*1000,
        "mm"
    )

    print("[PASS] Protected overlap zero")
    print("[PASS] Training overlap zero")
    print("[PASS] Models unchanged")

    completed={}

    for seed in SEEDS[:args.max_scenes]:

        print(
            "\n========== SCENE",
            seed,
            "==========",
            flush=True
        )

        for backend in BACKENDS:

            reference=references[seed,backend]

            for variant in VARIANTS:

                stem=f"{seed}_{backend}_{variant}"

                path=OUT/f"{stem}.json"

                trace_path=OUT/f"{stem}_trace.json"

                action_path=OUT/f"{stem}_actions.npz"

                if path.exists():

                    row=read(path)

                    assert row["seed"]==seed
                    assert row["backend"]==backend
                    assert row["variant"]==variant

                    assert m.sha(trace_path)==row[
                        "trace_sha256"
                    ]

                    assert m.sha(action_path)==row[
                        "actions_sha256"
                    ]

                    print(
                        "[RESUME]",
                        seed,backend,variant,
                        flush=True
                    )

                else:

                    assert not trace_path.exists()
                    assert not action_path.exists()

                    print(
                        "[RUN]",
                        seed,backend,variant,
                        flush=True
                    )

                    with (
                        OUT/f"{stem}.log"
                    ).open("w") as log:

                        with contextlib.redirect_stdout(log):

                            row,rec=run(
                                seed,
                                backend,
                                variant,
                                gm,lm
                            )

                    row["prefix_audit"]=audit_prefix(
                        row,rec,reference
                    )

                    save(
                        trace_path,
                        dict(
                            physical_trace=rec["trace"],
                            controller_blocks=rec[
                                "controller_blocks"
                            ],
                        )
                    )

                    np.savez_compressed(
                        action_path,
                        executed_actions=np.asarray(
                            rec["actions"],
                            dtype=np.float32
                        )
                    )

                    row["trace_sha256"]=m.sha(
                        trace_path
                    )

                    row["actions_sha256"]=m.sha(
                        action_path
                    )

                    save(path,row)

                completed[
                    seed,backend,variant
                ]=row

                report(
                    seed,backend,variant,
                    row,reference
                )

        save(
            OUT/"partial_summary.json",
            summarize(
                completed,references
            )
        )

    verify(hashes)

    m.release_check()

    summary=dict(
        complete=args.max_scenes==5,
        episodes=len(completed),
        expected_episodes=30,
        diagnostic_only=True,
        means=summarize(
            completed,references
        ),
        scene_results=[
            dict(
                seed=seed,
                backend=backend,
                variant=variant,
                reference=compact(
                    references[seed,backend]
                ),
                corrected=compact(row),
            )

            for (seed,backend,variant),row
            in completed.items()
        ],
        training=False,
        models_unchanged=True,
        source_hashes_verified=True,
        protected_overlap=0,
        limitations=[
            "Outcome-selected diagnostic scenes.",
            "Terminal hold does not complete placement.",
            "Retreat parameters are provisional.",
            "No physical information enters control.",
            "No changes to local MPC objective.",
        ]
    )

    save(OUT/"summary.json",summary)

    print("\n========== CORRECTION SUMMARY ==========")

    print(json.dumps(summary,indent=2))

    print("[PASS] All original results preserved")
    print("[PASS] All model checkpoints unchanged")
    print("[PASS] All source hashes verified")
    print("[PASS] No training")
    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":

    try:
        main()
    finally:
        m.release_check()
