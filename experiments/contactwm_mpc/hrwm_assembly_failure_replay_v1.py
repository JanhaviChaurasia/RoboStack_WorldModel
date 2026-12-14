"""Physical failure diagnosis of frozen hierarchical ContactWM.

Replay existing global and selective learned controllers.

Physical simulator observations are evaluation-only.
No modification of deployment policies or trained weights.
"""

import contextlib
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_selective_mpc_v1 as s
from . import hrwm_cross_scale_bridge_v3 as bridge

m = s.m
wm = m.wm
base = m.base

ROOT = Path("experiments/contactwm_mpc/runs")

PILOT = ROOT / "hrwm_selective_mpc_v1"
EXTENSION = ROOT / "hrwm_selective_mpc_extension_v1"

OUT = ROOT / "hrwm_assembly_failure_replay_v1"

SEEDS = (
    32701,
    32458,
    3415,
    8628,
    9409,
)

ARMS = ("global", "selective_learned")

STRIDE = 5

# Require persistent contact changes before
# reporting an established relationship.
#
# Three consecutive five-tick samples.
PERSISTENCE = 3


def read(p):
    return json.loads(Path(p).read_text())


def save(p, obj):
    m.save(p, obj)


def jsonify(obj):

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, dict):
        return {
            str(k): jsonify(v)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [jsonify(v) for v in obj]

    return obj


def inventory():

    references = {}

    hashes = {}

    for source in (PILOT, EXTENSION):

        summary = read(source/"summary.json")
        protocol = read(source/"protocol.json")

        assert summary["complete"]

        for path, digest in protocol["source_hashes"].items():

            assert m.sha(path) == digest, path

            if path in hashes:
                assert hashes[path] == digest

            hashes[path] = digest

        for name in (
            "summary.json",
            "protocol.json",
            "rows.json",
        ):

            path = source/name
            hashes[str(path)] = m.sha(path)

        for row in read(source/"rows.json"):

            seed = int(row["seed"])
            mode = row["mode"]

            if seed not in SEEDS:
                continue

            if mode not in ARMS:
                continue

            key = (seed, mode)

            assert key not in references

            references[key] = row

    expected = {
        (seed, arm)
        for seed in SEEDS
        for arm in ARMS
    }

    assert set(references) == expected

    for path in (
        Path(__file__),
        Path(bridge.__file__),
        Path(m.__file__),
        Path(s.__file__),
    ):
        hashes[str(path)] = m.sha(path)

    print("[PASS] Archived diagnostic references verified")
    print("[PASS] Original experiment hashes verified")

    return references, hashes


def snapshot(env):

    # Reuse the exact physical recording interface
    # from the previously verified bridge collector.
    #
    # These fields are never passed to either planner.

    raw = bridge.h.rich.physical_snapshot(env)

    assert "fields" in raw

    fields = raw["fields"]

    required = (
        "object_pose",
        "object_velocity",
        "object_bounds",
        "object_support",
        "object_table_support",
        "object_hand_contacts",
        "object_ground_contacts",
        "object_hand_normal_force",
    )

    assert all(k in fields for k in required)

    result = {
        k: np.asarray(fields[k]).copy()
        for k in required
    }

    assert result["object_pose"].shape[0] == 4

    assert result["object_support"].shape == (4,4)

    for k, value in result.items():
        assert np.isfinite(value).all(), k

    return result


def object_flags(a):

    a = np.asarray(a)

    assert a.shape[0] == 4

    return (
        a.reshape(4,-1) > 0
    ).any(axis=1)


def contact_state(fields):

    hand = object_flags(
        fields["object_hand_contacts"]
    )

    table = object_flags(
        fields["object_table_support"]
    )

    ground = object_flags(
        fields["object_ground_contacts"]
    )

    edge = np.asarray(
        fields["object_support"],
        dtype=bool
    )

    # Convention inherited from ImaginedEnv:
    # incoming support is reduced over axis zero.
    supported = edge.any(axis=0)

    held = (
        hand
        & ~table
        & ~ground
        & ~supported
    )

    return held,table,ground,edge


@contextlib.contextmanager
def physical_recorder():

    original_make = base.make_env
    original_step = wm.StructuredOfficialAgent.step

    state = dict(
        tick=0,
        agent=None,
        labels=[],
        block=None,
        trace=[],
        actions=[],
        controller_blocks=[],
        last_label=None,
    )

    def record(env, label):

        fields = snapshot(env)

        held, table, ground, edge = contact_state(
            fields
        )

        row = dict(
            tick=int(state["tick"]),
            label=str(label),
            phase=str(label).rsplit("/",1)[-1],
            fields=jsonify(fields),
            held=held.tolist(),
            table=table.tolist(),
            ground=ground.tolist(),
            support=edge.tolist(),
        )

        agent = state["agent"]

        if agent is not None:

            core = agent.core

            if getattr(core,"ready",False):

                policy = core.policy

                row["controller_phase"] = str(
                    policy.phase
                )

                row["controller_target"] = (
                    int(policy.index)
                    if policy.index is not None
                    else None
                )

                row["commanded_q"] = (
                    np.asarray(core.q).tolist()
                )

        state["trace"].append(row)

    def make_hook(*args,**kwargs):

        env = original_make(*args,**kwargs)

        original_env_step = env.step

        assert state["tick"] == 0

        record(env,"initial")

        def env_step(action,*args,**kwargs):

            a = np.asarray(
                action,dtype=np.float32
            ).copy()

            assert a.shape == (25,)

            tick = state["tick"]

            block_index = tick % STRIDE

            if state["block"] is not None:

                np.testing.assert_allclose(
                    a,
                    state["block"][block_index],
                    atol=1e-6,
                    rtol=0
                )

            labels = state["labels"]

            label = (
                labels[block_index]
                if block_index < len(labels)
                else "unknown"
            )

            # Actual simulator execution happens
            # before recording its physical effects.
            result = original_env_step(
                action,*args,**kwargs
            )

            state["actions"].append(a.copy())

            state["tick"] += 1

            phase_changed = (
                label != state["last_label"]
            )

            if (
                state["tick"] % STRIDE == 0
                or phase_changed
            ):
                record(env,label)

            state["last_label"] = label

            return result

        env.step = env_step

        return env

    def step_hook(agent,frame,*args,**kwargs):

        state["agent"] = agent

        block = original_step(
            agent,frame,*args,**kwargs
        )

        block = np.asarray(
            block,dtype=np.float32
        ).copy()

        assert block.shape == (5,25)

        state["block"] = block

        core = agent.core

        if getattr(core,"ready",False):

            row = core.records[-1]

            labels = list(
                map(str,row["labels"])
            )

            assert len(labels)==STRIDE

            state["controller_blocks"].append(
                jsonify(row)
            )

        else:
            labels = ["home"] * STRIDE

        state["labels"] = labels

        return block

    base.make_env = make_hook
    wm.StructuredOfficialAgent.step = step_hook

    try:
        yield state

    finally:

        base.make_env = original_make

        wm.StructuredOfficialAgent.step = (
            original_step
        )


def replay(seed,arm,gm,lm,reference):

    with physical_recorder() as rec:

        if arm=="global":

            row = m.run(
                seed,"global",gm,lm
            )

        else:

            row = s.run(
                seed,
                "selective_learned",
                gm,lm
            )

    actual = (
        int(row["peak"]),
        int(row["final"]),
    )

    expected = (
        int(reference["peak"]),
        int(reference["final"]),
    )

    assert actual == expected, (
        "Replay outcome mismatch",
        seed,arm,actual,expected
    )

    assert rec["tick"] == row["result"]["steps"]

    assert len(rec["actions"]) == rec["tick"]

    checked = []

    for key in (
        "action_sha256",
        "action_hash",
    ):

        if key in reference and key in row:

            assert row[key] == reference[key],(
                "Replay action hash mismatch",
                seed,arm,key
            )

            checked.append(key)

    # Also verify the controller's reported events
    # against the archived execution, where present.

    for key in (
        "controller_failed_grasps",
        "recoveries",
        "steps",
        "event_counts",
        "phase_ticks",
    ):

        old = reference.get("result",{})
        new = row["result"]

        if key in old and key in new:

            assert old[key] == new[key],(
                seed,arm,key,
                old[key],new[key]
            )

    row["replay_audit"] = dict(
        outcome_match=True,
        checked_action_hashes=checked,
        physical_samples=len(rec["trace"]),
        executed_ticks=rec["tick"],
    )

    actions = np.stack(rec["actions"])

    path = OUT/f"{seed}_{arm}_actions.npz"

    assert not path.exists()

    np.savez_compressed(
        path,
        executed_actions=actions
    )

    row["replay_audit"]["actions_file"] = str(path)

    row["replay_audit"]["actions_file_sha256"] = (
        m.sha(path)
    )

    return row,rec["trace"],rec["controller_blocks"]


def event_summary(trace):

    # Use uniformly spaced samples for persistent
    # contact analysis. Phase-boundary samples
    # remain available in the raw trace.

    samples = [
        z for z in trace
        if z["tick"] % STRIDE == 0
    ]

    assert len(samples)>PERSISTENCE

    ticks = np.asarray([
        z["tick"] for z in samples
    ])

    xyz = np.asarray([
        z["fields"]["object_pose"]
        for z in samples
    ])[:,:,:3]

    held = np.asarray([
        z["held"] for z in samples
    ],dtype=bool)

    table = np.asarray([
        z["table"] for z in samples
    ],dtype=bool)

    ground = np.asarray([
        z["ground"] for z in samples
    ],dtype=bool)

    edge = np.asarray([
        z["support"] for z in samples
    ],dtype=bool)

    events = []

    def transitions(series,kind,index):

        previous = bool(series[0])

        pending = previous
        run = 0

        for j in range(1,len(series)):

            value = bool(series[j])

            if value != pending:
                pending = value
                run = 1

            else:
                run += 1

            if (
                pending != previous
                and run >= PERSISTENCE
            ):

                onset = j-PERSISTENCE+1

                entry = samples[onset]

                events.append(dict(
                    kind=kind,
                    index=index,
                    event=(
                        "acquired" if pending
                        else "lost"
                    ),
                    tick=int(ticks[onset]),
                    confirmed_tick=int(ticks[j]),
                    phase=entry["phase"],
                    target=entry.get(
                        "controller_target"
                    ),
                    xyz_mm=(
                        xyz[onset]*1000
                    ).tolist(),
                ))

                previous = pending

    for i in range(4):

        transitions(
            held[:,i],"held",i
        )

        transitions(
            table[:,i],"table",i
        )

        transitions(
            ground[:,i],"ground",i
        )

        for j in range(4):

            if i==j:
                continue

            transitions(
                edge[:,i,j],
                "object_support",
                [i,j]
            )

    events.sort(
        key=lambda e:e["tick"]
    )

    # Measure movement of an object that was
    # supported by another object at the
    # previous sampled boundary.

    disturbances = []

    for j in range(1,len(samples)):

        prior_members = np.flatnonzero(
            edge[j-1].any(axis=0)
        )

        if not len(prior_members):
            continue

        for i in prior_members:

            distance = float(
                np.linalg.norm(
                    xyz[j,i]-xyz[j-1,i]
                )*1000
            )

            disturbances.append(dict(
                tick=int(ticks[j]),
                phase=samples[j]["phase"],
                object=int(i),
                displacement_mm=distance,
                target=samples[j].get(
                    "controller_target"
                ),
            ))

    disturbances.sort(
        key=lambda e:e["displacement_mm"],
        reverse=True
    )

    return dict(
        events=events,
        event_counts=dict(Counter(
            f'{e["kind"]}_{e["event"]}'
            for e in events
        )),
        support_losses=[
            e for e in events
            if e["kind"]=="object_support"
            and e["event"]=="lost"
        ],
        support_acquisitions=[
            e for e in events
            if e["kind"]=="object_support"
            and e["event"]=="acquired"
        ],
        largest_supported_displacements=(
            disturbances[:10]
        ),
        final_physical_held=held[-1].tolist(),
        final_physical_support=edge[-1].tolist(),
        final_physical_table=table[-1].tolist(),
        final_physical_ground=ground[-1].tolist(),
    )


def nearest_plan(events,tick):

    before=[
        e for e in events
        if e["tick"]<tick
    ]

    if not before:
        return None

    e=max(
        before,key=lambda z:z["tick"]
    )

    j=e["candidates"].index(
        e["selected"]
    )

    return dict(
        tick=e["tick"],
        ticks_before=tick-e["tick"],
        phase=e["phase"],
        target=e["target"],
        selected=e["selected"],
        predicted_held=e["details"]["held"][j],
        nominal_held=e["details"]["held"][0],
        initial_held=e.get(
            "initial_held_probability"
        ),
        predicted_utility_gain=e["gain"],
        assembly_members=e["members"],
    )


def report(seed,arm,row,physical):

    print(
        "\n[OUTCOME]",
        seed,arm,
        "peak/final",
        row["peak"],row["final"],
        "failed_grasps",
        row["result"]["controller_failed_grasps"],
        "recoveries",
        row["result"]["recoveries"],
        "steps",
        row["result"]["steps"],
    )

    print(
        "[REPLAY AUDIT]",
        json.dumps(row["replay_audit"])
    )

    print(
        "[PHYSICAL EVENT COUNTS]",
        json.dumps(physical["event_counts"])
    )

    for event in physical["events"]:

        if event["kind"] not in (
            "held","object_support"
        ):
            continue

        compact={
            k:v for k,v in event.items()
            if k!="xyz_mm"
        }

        compact["preceding_plan"] = nearest_plan(
            row["local_events"],
            event["tick"]
        )

        print(
            "[PHYSICAL EVENT]",
            json.dumps(compact)
        )

    print(
        "[LARGEST SUPPORTED MOVEMENTS]",
        json.dumps(
            physical[
                "largest_supported_displacements"
            ][:5]
        )
    )

    print(
        "[FINAL PHYSICAL SUPPORT]",
        json.dumps(
            physical["final_physical_support"]
        )
    )


def main():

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
        | set(gp["expanded_train"])
        | set(lp["expanded_train"])
        | set(lp["local_validation"])
    )

    assert set(SEEDS)<=set(gp["evaluation"])

    protocol=dict(
        seeds=list(SEEDS),
        arms=list(ARMS),
        persistence_samples=PERSISTENCE,
        physical_sample_stride=STRIDE,
        source_hashes=hashes,
        diagnostic_only=True,
        training=False,
        privileged_planner_input=False,
    )

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    pp=OUT/"protocol.json"

    if pp.exists():
        assert read(pp)==protocol

    else:
        assert not any(OUT.iterdir())
        save(pp,protocol)

    print("[FIXED DIAGNOSTIC SCENES]",SEEDS)
    print("[PROTECTED OVERLAP] 0")
    print("[TRAINING OVERLAP] 0")

    completed=[]

    for seed in SEEDS:

        print(
            "\n========== SCENE",
            seed,"==========",
            flush=True
        )

        for arm in ARMS:

            path=OUT/f"{seed}_{arm}.json"
            trace_path=OUT/f"{seed}_{arm}_trace.json"

            if path.exists():

                row=read(path)

                assert trace_path.exists()

                assert row[
                    "physical_trace_sha256"
                ]==m.sha(trace_path)

                physical=row["physical_summary"]

                print("[RESUME]",seed,arm)

            else:

                print(
                    "[REPLAY]",seed,arm,
                    flush=True
                )

                with (
                    OUT/f"{seed}_{arm}.log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(log):

                        row,trace,blocks=replay(
                            seed,arm,gm,lm,
                            references[(seed,arm)]
                        )

                physical=event_summary(trace)

                save(
                    trace_path,
                    dict(
                        physical_trace=trace,
                        controller_blocks=blocks,
                    )
                )

                row["physical_trace_sha256"]=(
                    m.sha(trace_path)
                )

                row["physical_summary"]=physical

                save(path,row)

            report(
                seed,arm,row,physical
            )

            completed.append(dict(
                seed=seed,
                arm=arm,
                peak=row["peak"],
                final=row["final"],
                replay_audit=row["replay_audit"],
                physical=physical,
            ))

    for path,digest in hashes.items():
        assert m.sha(path)==digest,path

    m.release_check()

    save(
        OUT/"summary.json",
        dict(
            complete=True,
            diagnostic_only=True,
            episodes=len(completed),
            results=completed,
            training=False,
            models_unchanged=True,
        )
    )

    print("\n========== REPLAY COMPLETE ==========")
    print("[EPISODES]",len(completed))

    print("[PASS] All archived outcomes reproduced")
    print("[PASS] Physical traces recorded")
    print("[PASS] All original results preserved")
    print("[PASS] All model hashes unchanged")
    print("[PASS] No privileged input to planner")
    print("[PASS] No training")
    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":

    try:
        main()
    finally:
        m.release_check()
