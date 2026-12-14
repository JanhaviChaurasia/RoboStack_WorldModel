"""Hierarchical ContactWM: first integrated motor MPC pilot.

Frozen global and local models.
Observation-only candidate generation.
Controller-preserving receding-horizon execution.
No training or dataset collection.
"""

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_live_compact_eval_v1 as live
from . import hrwm_expanded_global_live_v1 as global_live
from . import hrwm_fine_repair_v1 as fine
from . import hrwm_cross_scale_train_v1 as c
from . import tower_preserving_mpc_v1 as previous

from assignment.training.planning import structured_agent as wm

v = c.v
base = live.h.base

ROOT = Path("experiments/contactwm_mpc/runs")
GLOBAL = ROOT / "hrwm_global_scaling_v1"
LOCAL = ROOT / "hrwm_expanded_fine_v1"
OUT = ROOT / "hrwm_integrated_mpc_v1"

BLOCK = 5
MAX_BLOCKS = 8
MIN_BLOCKS = 2

PHASES = ("lift", "transport")

MODES = (
    "nominal",
    "global",
    "analytical",
    "learned",
)

SEED = 2026121221
N_SCENES = 12

MARGIN = .5

HOLD_WEIGHT = 30.
ASSEMBLY_WEIGHT = 2.
EFFORT_WEIGHT = .5

DEV = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


class EndImagination(Exception):
    pass


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for b in iter(
            lambda: f.read(8*1024**2), b""
        ):
            h.update(b)

    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)

    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2, sort_keys=True)
    )

    os.replace(tmp, path)


def release_check():
    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS"
        ],
        check=True
    )


def load_models():

    gp = read(GLOBAL/"protocol.json")
    lp = read(LOCAL/"protocol.json")

    ls = read(LOCAL/"summary.json")

    assert ls["complete"]
    assert ls["trained_models"] == 12

    global_models = global_live.load_models(
        gp
    )["expanded"]

    assert len(global_models) == 4

    dummy = {
        "x": torch.zeros(2,4,v.D),
        "g": torch.zeros(2,v.G),
        "z": torch.zeros(2,v.G),
        "motor": torch.zeros(2,125),
    }

    models = []

    for fold in range(4):

        cp = LOCAL/f"fold{fold}_expanded_exact_q.pt"
        rp = LOCAL/f"fold{fold}_expanded_exact_q.json"

        assert sha(cp) == read(
            rp
        )["checkpoint_sha256"]

        m = fine.Fine(
            dummy,
            torch.arange(2),
            masked=False
        ).to(DEV)

        m.load_state_dict(
            torch.load(
                cp,
                map_location=DEV,
                weights_only=True
            ),
            strict=True
        )

        m.eval()

        for parameter in m.parameters():
            parameter.requires_grad_(False)

        models.append(m)

    for m in global_models:
        m.eval()
        for parameter in m.parameters():
            parameter.requires_grad_(False)

    print("[PASS] Expanded global ensemble loaded")
    print("[PASS] Expanded exact-q local ensemble loaded")

    return global_models, models, gp, lp


def belief(core):

    front = core.stream.filter
    snap = front.snapshot()

    a = {
        "obs_tick": np.asarray([core.t]),
        "visible": np.asarray(front.visible)[None],
        "ages": np.asarray(front.ages)[None],
    }

    for k in ("x","p","v","size","q"):

        a["filter_"+k] = np.asarray(
            snap[k]
        )[None]

    x, g = c.observed(a,0)

    assert x.shape == (4,v.D)
    assert g.shape == (v.G,)

    assert np.isfinite(x).all()
    assert np.isfinite(g).all()

    return x,g


def options(x,target):

    # Same candidate generator for both MPC arms.

    result = [
        dict(name="nominal", speed=1., grip=0.),
        dict(name="slow", speed=.60, grip=0.),
        dict(name="fast", speed=1.25, grip=0.),
    ]

    held = float(x[target,7])

    # Reinforcement only when held confidence
    # is neither extremely low nor very high.
    if .10 <= held <= .90:

        result.extend([
            dict(
                name="reinforce",
                speed=1.,
                grip=.04
            ),
            dict(
                name="slow_reinforce",
                speed=.60,
                grip=.04
            ),
        ])

    return result


def transform(policy, action, option):

    a = np.asarray(
        action, dtype=np.float32
    ).copy()

    assert a.shape == (25,)

    if option["name"] == "nominal":
        return a

    # Preserve nominal motion direction.
    # Scaling changes trajectory speed, not
    # the controller's selected destination.
    a[:3] *= option["speed"]

    if option["grip"]:

        direction = (
            np.asarray(policy.closed)
            - np.asarray(policy.open)
        )

        assert direction.shape == (22,)

        direction = direction / max(
            float(np.abs(direction).max()),
            1e-6
        )

        a[3:] += (
            option["grip"] * direction
        ).astype(np.float32)

    a = np.clip(a,-1.,1.).astype(np.float32)

    assert np.isfinite(a).all()

    return a


@contextlib.contextmanager
def isolated_imagination():

    # The frozen controller has module-level
    # guard state, in addition to policy fields.
    #
    # Replace it temporarily with an independent
    # copy during candidate generation.

    real_guard = wm.guard
    real_runtime = wm.runtime

    real_select = wm.DeploymentPolicy.select

    guard_before = copy.deepcopy(real_guard)

    def forbidden_select(*args,**kwargs):

        # Local trajectories must not trigger
        # global object selection in imagination.

        raise EndImagination()

    wm.guard = copy.deepcopy(real_guard)

    # Captured visual features are read-only
    # in the inherited action hook. Preserve
    # their references; isolate the mapping.
    wm.runtime = dict(real_runtime)

    wm.DeploymentPolicy.select = forbidden_select

    try:
        yield

    finally:

        wm.guard = real_guard
        wm.runtime = real_runtime

        wm.DeploymentPolicy.select = real_select

        # No candidate may change the actual
        # failed-lift guard's contents.
        #
        # Serialization uses the inherited
        # fingerprint utility.
        assert previous.fingerprint(
            wm.guard
        ) == previous.fingerprint(
            guard_before
        )


def candidate(
    policy, detached, option,
    tick, original_action
):

    phase = str(policy.phase)
    target = int(policy.index)

    q_before = detached.targets.copy()

    # Reuse the previously established controller
    # cloning interface.
    # Preserve concrete controller inheritance.
    shadow = copy.deepcopy(policy)

    assert type(shadow) is type(policy)
    assert isinstance(shadow, wm.DeploymentPolicy)
    assert shadow is not policy
    assert shadow.__dict__ is not policy.__dict__


    assert shadow is not policy

    env = copy.deepcopy(detached)

    assert env is not detached

    commands = []

    with isolated_imagination():

        # Ignore informational prints produced by
        # hypothetical controller transitions.
        with contextlib.redirect_stdout(
            io.StringIO()
        ):

            for j in range(
                MAX_BLOCKS*BLOCK
            ):

                if (
                    shadow.done
                    or str(shadow.phase)!=phase
                    or int(shadow.index)!=target
                ):
                    break

                try:

                    a,label = original_action(
                        shadow,env,tick+j
                    )

                except EndImagination:
                    break

                label_phase = str(
                    label
                ).rsplit("/",1)[-1]

                if (
                    a is None
                    or label_phase!=phase
                    or str(shadow.phase)!=phase
                    or int(shadow.index)!=target
                ):
                    break

                a = transform(
                    shadow,a,option
                )

                commands.append(a.copy())

                env.advance(a)

    # Prove real commanded state was not advanced
    # by generation of an imagined trajectory.
    np.testing.assert_array_equal(
        detached.targets,q_before
    )

    assert str(policy.phase)==phase
    assert int(policy.index)==target

    n = len(commands)//BLOCK

    if not n:
        return np.empty(
            (0,BLOCK,25),np.float32
        )

    return np.stack(
        commands[:n*BLOCK]
    ).reshape(n,BLOCK,25)


def command_paths(g,motors):

    # Deterministic commanded q at every future
    # block boundary, computed from candidate
    # actions rather than archived successors.

    q = np.repeat(
        g[None,:25].astype(np.float64),
        len(motors),
        axis=0
    )

    result = []

    for j in range(motors.shape[1]):

        q = np.stack([
            wm.command_update(q[i],motors[i,j])

            for i in range(len(q))
        ])

        result.append(q.copy())

    return np.stack(result,axis=1)


def analytical_prediction(x,g,q_path):

    delta = (
        q_path[:,-1,:3]
        - g[None,:3]
    )

    # Held-probability-weighted rigid motion.
    # This analytical baseline does not predict
    # changing contact probabilities.

    held = x[:,7]

    pos = (
        x[None,:,:3]
        + held[None,:,None]
          * delta[:,None,:]/.1
    )

    return dict(
        position=pos,
        held=np.repeat(
            held[None],
            len(q_path),
            axis=0
        ),
    )


@torch.inference_mode()
def learned_prediction(
    models,x,g,motors,q_path
):

    def tensor(a):
        return torch.as_tensor(
            a,
            dtype=torch.float32,
            device=DEV
        )

    n,h = motors.shape[:2]

    xx0 = tensor(
        np.repeat(x[None],n,axis=0)
    )

    gg0 = tensor(
        np.repeat(g[None],n,axis=0)
    )

    actions = tensor(
        motors.reshape(n,h,125)
    )

    commanded = tensor(q_path)

    positions = []
    held = []
    physical = []

    for model in models:

        xx,gg = xx0.clone(),gg0.clone()

        for j in range(h):

            o = model(
                xx,gg,actions[:,j]
            )

            xx = o["y"]

            # Exact commanded q propagation.
            gg = torch.cat([
                commanded[:,j],
                o["z"][:,25:]
            ],dim=-1)

        positions.append(
            xx[:,:,:3].cpu().numpy()
        )

        held.append(
            xx[:,:,7].cpu().numpy()
        )

        physical.append(
            o["physical"].cpu().numpy()
        )

    result = dict(
        position=np.mean(positions,axis=0),
        held=np.mean(held,axis=0),
        physical=np.mean(physical,axis=0),
        position_std=np.std(
            positions,axis=0
        ),
    )

    assert all(
        np.isfinite(z).all()
        for z in result.values()
    )

    return result


def goal_position(
    policy, phase, x,g,q_path,target
):

    initial = x[target,:3].astype(
        np.float64
    ).copy()

    goal = initial.copy()

    # Use the nominal controller's imagined
    # wrist progress to define the finite-horizon
    # reachable lift reference.

    nominal_delta = (
        q_path[0,-1,:3]-g[:3]
    )/.1

    if phase=="lift":

        goal[2] += max(
            0.,float(nominal_delta[2])
        )

    elif phase=="transport":

        desired = np.asarray(
            policy.goal,
            dtype=np.float64
        ).reshape(-1)

        assert len(desired)>=2
        assert np.isfinite(desired[:2]).all()

        # Policy goal is in meters;
        # local model position is normalized by .1m.
        goal[:2] = desired[:2]/.1

        goal[2] += nominal_delta[2]

    else:
        raise AssertionError(phase)

    return goal


def utility(
    prediction,x,goal,target,
    members,motors,phase
):

    pos = prediction["position"]
    held = prediction["held"]

    d = (
        pos[:,target,:]-goal[None]
    )*100

    # The task-specific geometry is identical
    # for analytical and learned prediction.
    if phase=="transport":

        d[:,2] *= .5

    goal_error = np.linalg.norm(
        d,axis=-1
    )

    grasp_cost = HOLD_WEIGHT * (
        1.-held[:,target]
    )

    if members:

        displacement = (
            pos[:,members,:]
            - x[None,members,:3]
        )*100

        assembly_cost = ASSEMBLY_WEIGHT * (
            np.linalg.norm(
                displacement,axis=-1
            ).max(axis=1)
        )

    else:

        assembly_cost = np.zeros(
            len(motors)
        )

    effort_cost = EFFORT_WEIGHT * (
        np.abs(
            motors-motors[:1]
        ).mean(axis=(1,2,3))
    )

    score = -(
        goal_error
        + grasp_cost
        + assembly_cost
        + effort_cost
    )

    assert np.isfinite(score).all()

    return score,dict(
        goal_error_mm=goal_error.tolist(),
        held=held[:,target].tolist(),
        grasp_cost=grasp_cost.tolist(),
        assembly_cost=assembly_cost.tolist(),
        effort_cost=effort_cost.tolist(),
    )


def plan(
    policy,detached,core,
    mode,models,tick,
    original_action
):

    phase = str(policy.phase)
    target = int(policy.index)

    x,g = belief(core)

    np.testing.assert_allclose(
        g[:25],
        detached.targets,
        atol=1e-6,
        rtol=0
    )

    if float(x[target,7])<.10:

        return None,"held_too_low"

    members = sorted(
        int(i)
        for i in detached.score(
            window=21
        )["object_indices"]
        if int(i)!=target
    )

    all_options = options(x,target)

    candidates = []

    kept = []

    for option in all_options:

        motors = candidate(
            policy,detached,option,
            tick,original_action
        )

        if len(motors)<MIN_BLOCKS:

            if option["name"]=="nominal":
                return None,"short_nominal"

            continue

        candidates.append(motors)
        kept.append(option)

    if len(candidates)<2:
        return None,"insufficient_candidates"

    assert kept[0]["name"]=="nominal"

    # Equal comparison horizon. Stop before
    # the earliest candidate phase transition.
    horizon = min(
        len(a) for a in candidates
    )

    motors = np.stack([
        a[:horizon] for a in candidates
    ])

    distinct_first = len({
        a[0].tobytes()
        for a in motors
    })

    if distinct_first<2:
        return None,"identical_first_blocks"

    q_path = command_paths(g,motors)

    goal = goal_position(
        policy,phase,x,g,q_path,target
    )

    if mode=="analytical":

        pred = analytical_prediction(
            x,g,q_path
        )

    elif mode=="learned":

        pred = learned_prediction(
            models,x,g,motors,q_path
        )

    else:
        raise AssertionError(mode)

    values,details = utility(
        pred,x,goal,target,
        members,motors,phase
    )

    # Do not select a candidate that differs
    # only after the currently committed block.
    eligible = [
        i for i in range(len(motors))
        if i==0 or not np.array_equal(
            motors[i,0],motors[0,0]
        )
    ]

    best = max(
        eligible,key=lambda i:values[i]
    )

    if values[best]-values[0]<=MARGIN:

        best=0

    report = dict(
        tick=int(tick),
        phase=phase,
        target=target,
        members=members,
        horizon_ticks=int(horizon*BLOCK),
        candidates=[
            a["name"] for a in kept
        ],
        scores=values.tolist(),
        selected=kept[best]["name"],
        gain=float(
            values[best]-values[0]
        ),
        unique_first_blocks=distinct_first,
        goal_mm=(goal*100).tolist(),
        initial_object_mm=(
            x[target,:3]*100
        ).tolist(),
        details=details,
        max_candidate_wrist_separation_mm=float(
            np.linalg.norm(
                q_path[:,-1,:3]
                - q_path[:1,-1,:3],
                axis=-1
            ).max()*1000
        ),
        selected_block=motors[
            best,0
        ].tolist(),
    )

    if mode=="learned":

        report["ensemble_position_std_mm"] = (
            pred["position_std"][:,target]
            *100
        ).tolist()

        # Record the physical readout for
        # inspection. Do not silently use it
        # as a better-calibrated state estimate.

        report["predicted_physical_mm"] = (
            pred["physical"][:,target]
            *100
        ).tolist()

    return dict(
        option=kept[best],
        block=motors[best,0].copy(),
        phase=phase,
        target=target,
        report=report
    ),None


@contextlib.contextmanager
def local_policy(mode,models):

    original_step = wm.StructuredOfficialAgent.step
    original_action = wm.DeploymentPolicy.action

    state = dict(
        agent=None,
        commitment=None,
        offset=0,
        gates=Counter(),
        events=[],
        planning_s=0.,
        verified_commands=0,
    )

    def step(agent,*args,**kwargs):

        if state["commitment"] is not None:

            assert state["offset"]==BLOCK

        state["agent"]=agent
        state["commitment"]=None
        state["offset"]=0

        return original_step(
            agent,*args,**kwargs
        )

    def action(policy,detached,t):

        t=int(t)

        if mode not in (
            "analytical","learned"
        ):

            return original_action(
                policy,detached,t
            )

        if t%BLOCK==0:

            assert state["commitment"] is None

            eligible = (
                not policy.done
                and str(policy.phase) in PHASES
                and t+MAX_BLOCKS*BLOCK+50
                    < base.HORIZON
            )

            if eligible:

                state["gates"][
                    "phase_opportunity"
                ]+=1

                agent=state["agent"]

                assert agent is not None

                core=agent.core

                assert core.t==t

                assert isinstance(
                    detached,wm.ImaginedEnv
                )

                front=core.stream.filter

                if len(front.history)==8:

                    start=time.perf_counter()

                    selected,reason=plan(
                        policy,detached,core,
                        mode,models,t,
                        original_action
                    )

                    state["planning_s"]+=(
                        time.perf_counter()-start
                    )

                    if selected is not None:

                        state["commitment"]=selected
                        state["offset"]=0

                        state["events"].append(
                            selected["report"]
                        )

                        state["gates"]["planned"]+=1

                    else:

                        state["gates"][reason]+=1

                else:

                    state["gates"][
                        "history_unavailable"
                    ]+=1

        # The real controller must still execute
        # its ordinary action-generation logic.
        # Its age, transitions and recovery state
        # therefore continue to evolve normally.

        a,label=original_action(
            policy,detached,t
        )

        selected=state["commitment"]

        if selected is None:
            return a,label

        assert a is not None

        assert str(policy.phase)==(
            selected["phase"]
        )

        assert int(policy.index)==(
            selected["target"]
        )

        phase=str(label).rsplit("/",1)[-1]

        assert phase==selected["phase"]

        j=state["offset"]

        assert 0<=j<BLOCK

        result=transform(
            policy,a,selected["option"]
        )

        # Candidate generation must reproduce
        # exactly the committed live control path.

        np.testing.assert_allclose(
            result,
            selected["block"][j],
            atol=1e-6,
            rtol=0,
            err_msg=(
                f"Planned/live mismatch "
                f"at {t}, candidate "
                f"{selected['option']['name']}"
            )
        )

        state["offset"]+=1
        state["verified_commands"]+=1

        return result,label

    wm.StructuredOfficialAgent.step=step
    wm.DeploymentPolicy.action=action

    try:

        yield state

    finally:

        wm.StructuredOfficialAgent.step=(
            original_step
        )

        wm.DeploymentPolicy.action=(
            original_action
        )


def run(seed,mode,global_models,local_models):

    use_global=mode!="nominal"

    global_mode=(
        "compact_d2"
        if use_global
        else "nominal"
    )

    with local_policy(
        mode,local_models
    ) as state:

        row=live.run(
            seed,global_mode,
            global_models,
            global_live.DEVICE
        )

    assert state["verified_commands"]==(
        BLOCK*len(state["events"])
    )

    row["mode"]=mode

    row["global_interventions"]=(
        row["interventions"]
    )

    row["local_plans"]=len(
        state["events"]
    )

    row["local_interventions"]=sum(
        e["selected"]!="nominal"
        for e in state["events"]
    )

    row["local_planning_s"]=float(
        state["planning_s"]
    )

    row["verified_local_commands"]=(
        state["verified_commands"]
    )

    row["local_gates"]=dict(
        state["gates"]
    )

    row["local_choices"]=dict(Counter(
        e["selected"]
        for e in state["events"]
    ))

    row["local_events"]=state["events"]

    return row


def summarize(rows):

    grouped={}

    for row in rows:

        grouped.setdefault(
            int(row["seed"]),{}
        )[row["mode"]]=row

    result=dict(
        scenes=len(grouped),
        means={},
        paired={}
    )

    complete=[
        z for z in grouped.values()
        if all(m in z for m in MODES)
    ]

    for mode in MODES:

        rr=[
            r[mode] for r in grouped.values()
            if mode in r
        ]

        if not rr:
            continue

        metrics={
            "episodes":len(rr),
            "peak":float(np.mean([
                r["peak"] for r in rr
            ])),
            "final":float(np.mean([
                r["final"] for r in rr
            ])),
            "four_peak":sum(
                r["peak"]==4 for r in rr
            ),
            "four_final":sum(
                r["final"]==4 for r in rr
            ),
            "local_plans":sum(
                r["local_plans"] for r in rr
            ),
            "local_interventions":sum(
                r["local_interventions"]
                for r in rr
            ),
            "local_planning_s_mean":float(
                np.mean([
                    r["local_planning_s"]
                    for r in rr
                ])
            ),
        }

        for key in (
            "controller_failed_grasps",
            "recoveries",
            "agent_s",
        ):

            if all(
                key in r["result"]
                for r in rr
            ):

                metrics[key]=float(np.mean([
                    r["result"][key]
                    for r in rr
                ]))

        choices=Counter()

        horizons=[]

        separations=[]

        for r in rr:

            choices.update(
                r["local_choices"]
            )

            horizons.extend(
                e["horizon_ticks"]
                for e in r["local_events"]
            )

            separations.extend(
                e[
                    "max_candidate_wrist_separation_mm"
                ]
                for e in r["local_events"]
            )

        metrics["candidate_choices"]=dict(
            choices
        )

        if horizons:

            metrics["mean_horizon_ticks"]=float(
                np.mean(horizons)
            )

            metrics[
                "mean_candidate_separation_mm"
            ]=float(np.mean(separations))

        result["means"][mode]=metrics

    for a,b in (
        ("global","nominal"),
        ("analytical","global"),
        ("learned","analytical"),
        ("learned","global"),
        ("learned","nominal"),
    ):

        if not complete:
            continue

        comparisons={}

        for k in ("peak","final"):

            aa=[r[a][k] for r in complete]
            bb=[r[b][k] for r in complete]

            comparisons[k]=fine.paired(
                aa,bb
            )

            comparisons[k].update(
                wins=sum(
                    x>y for x,y in zip(aa,bb)
                ),
                losses=sum(
                    x<y for x,y in zip(aa,bb)
                ),
                ties=sum(
                    x==y for x,y in zip(aa,bb)
                ),
            )

        result["paired"][
            a+"_vs_"+b
        ]=comparisons

    result["complete_paired_scenes"]=len(
        complete
    )

    return result


def main():

    ap=argparse.ArgumentParser()

    ap.add_argument(
        "--max-scenes",
        type=int,
        default=N_SCENES
    )

    args=ap.parse_args()

    assert 1<=args.max_scenes<=N_SCENES

    release_check()

    torch.set_num_threads(2)

    wm.load_components()

    (
        global_models,
        local_models,
        gp,lp
    )=load_models()

    # Use the existing previously live-tested
    # global development evaluation cohort.
    #
    # Do not use protected macro-validation
    # or reserved final-evaluation scenes.

    population=sorted(
        map(int,gp["evaluation"])
    )

    assert len(population)==40

    local_train=set(
        lp["expanded_train"]
    )

    local_valid=set(
        lp["local_validation"]
    )

    global_train=set(
        gp["expanded_train"]
    )

    protected=set(read(
        ROOT/"hrwm_development200_v1/protocol.json"
    )["protected_seeds"])

    assert not set(population)&(
        local_train
        |local_valid
        |global_train
        |protected
    )

    rng=np.random.default_rng(SEED)

    seeds=list(map(
        int,
        rng.choice(
            population,
            N_SCENES,
            replace=False
        )
    ))

    files=[
        Path(__file__),
        Path(wm.__file__),
        Path(live.__file__),
        Path(previous.__file__),
        Path(global_live.__file__),
        Path(fine.__file__),
        Path(c.__file__),
        GLOBAL/"protocol.json",
        LOCAL/"protocol.json",
        LOCAL/"summary.json",
    ]

    files.extend(
        sorted(GLOBAL.glob("*.pt"))
    )

    files.extend(
        sorted(LOCAL.glob("*.pt"))
    )

    hashes={
        str(p):sha(p) for p in files
    }

    protocol=dict(
        seeds=seeds,
        modes=list(MODES),
        phases=list(PHASES),
        maximum_horizon_ticks=MAX_BLOCKS*BLOCK,
        minimum_horizon_ticks=MIN_BLOCKS*BLOCK,
        commitment_ticks=BLOCK,
        margin=MARGIN,
        hold_weight=HOLD_WEIGHT,
        assembly_weight=ASSEMBLY_WEIGHT,
        effort_weight=EFFORT_WEIGHT,
        source_hashes=hashes,
        training=False,
        dataset_collection=False,
        development_only=True,
        cohort=(
            "Previously evaluated global "
            "development scenes"
        )
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    pp=OUT/"protocol.json"

    if pp.exists():

        assert read(pp)==protocol,(
            "Resume protocol mismatch"
        )

    else:

        assert not any(OUT.iterdir())

        save(pp,protocol)

    print("[DEVICE]",DEV)
    print("[FIXED COHORT]",seeds)
    print("[PROTECTED OVERLAP] 0")
    print("[TRAINING OVERLAP] 0")

    rows=[]

    for i,seed in enumerate(
        seeds[:args.max_scenes],1
    ):

        print(
            "\n========== SCENE",
            i,"/",N_SCENES,
            seed,"==========",
            flush=True
        )

        for mode in MODES:

            path=OUT/f"{seed}_{mode}.json"

            if path.exists():

                row=read(path)

                assert row["seed"]==seed
                assert row["mode"]==mode

                label="RESUME"

            else:

                print(
                    "[RUN]",seed,mode,
                    flush=True
                )

                with (
                    OUT/f"{seed}_{mode}.log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(
                        log
                    ):

                        row=run(
                            seed,mode,
                            global_models,
                            local_models
                        )

                save(path,row)

                label="RESULT"

            rows.append(row)

            print(
                f"[{label}]",
                seed,mode,
                "peak/final",
                row["peak"],row["final"],
                "plans",
                row["local_plans"],
                "changed",
                row["local_interventions"],
                "planning_s",
                round(
                    row["local_planning_s"],3
                ),
                "choices",
                row["local_choices"],
                flush=True
            )

            print(
                "[GATES]",
                row["local_gates"],
                flush=True
            )

        save(OUT/"rows.json",rows)

        partial=summarize(rows)

        save(
            OUT/"partial_summary.json",
            partial
        )

        print(
            "[PROGRESS]",
            json.dumps(
                partial["means"]
            ),
            flush=True
        )

    for path,digest in hashes.items():
        assert sha(path)==digest,path

    release_check()

    report=summarize(rows)

    report.update(
        complete=(
            args.max_scenes==N_SCENES
        ),
        training=False,
        dataset_collection=False,
        protected_overlap=0,
        training_overlap=0,
        models_unchanged=True,
        limitations=[
            "Development pilot, not final held-out test.",
            "Local planning only in lift and transport.",
            "Rollout horizon shortened at phase boundaries.",
            "Learned objective uses predicted object belief.",
            "Physical head recorded separately.",
            "Candidate generation uses imagined rigid feedback.",
        ]
    )

    save(OUT/"summary.json",report)

    print("\n========== SUMMARY ==========")
    print(json.dumps(report,indent=2))

    print("[PASS] Source model checkpoints unchanged")
    print("[PASS] Protected evaluation excluded")
    print("[PASS] No training")
    print("[PASS] Frozen 2.82 release intact")


if __name__=="__main__":

    try:

        main()

    finally:

        release_check()
