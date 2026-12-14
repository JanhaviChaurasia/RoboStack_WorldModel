"""
Simple final-placement alternatives.

No new learned models.
No changes to frozen ContactWM source.
No privileged physical state used in interventions.
"""

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from . import lowering_counterfactual as runner
from . import hrwm_branch_compositional_v1 as v


ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT / "hrwm_simple_final_placement_v1"

ARMS = (
    "nominal",
    "assembly_aware",
    "slow_retreat",
    "combined"
)

N_SCENES = 12

MAX_OFFSET = .010
MIN_GAIN = .001
RETREAT_SCALE = .50

SEED = 20261211


def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(
            data, f,
            indent=2,
            allow_nan=False
        )


def manifest():

    protected = {}

    for directory in (
        ROOT/"hrwm_augmented_structured_v1",
        ROOT/"hrwm_boundary_belief_correction_v1",
        ROOT/"hrwm_assembly_readout_v1",
        ROOT/"hrwm_assembly_decision_v1",
        ROOT/"final_placement_completion_v1"
    ):

        for p in directory.rglob("*"):

            if p.is_file():
                protected[str(p)] = sha(p)

    for module in (wm, runner, v):

        p = Path(module.__file__)
        protected[str(p)] = sha(p)

    return protected


def verify(protected):

    assert all(
        sha(p) == h
        for p,h in protected.items()
    )


def support_margin(centers, sizes):

    """
    Approximate static support margin.

    Assumptions:
        equal object masses;
        axis-aligned bounding rectangles;
        vertical load transmission.

    No physical guarantee is implied.
    """

    margins = []

    for i in range(len(centers)-1):

        lower = centers[i]
        upper = centers[i+1]

        lo = np.maximum(
            lower-sizes[i]/2,
            upper-sizes[i+1]/2
        )

        hi = np.minimum(
            lower+sizes[i]/2,
            upper+sizes[i+1]/2
        )

        com = centers[i+1:].mean(0)

        margin = np.min(
            np.r_[com-lo,hi-com]
        )

        margins.append(float(margin))

    return min(margins)


def placement_goal(policy, env):

    # The policy must receive ContactWM's detached
    # observation-only environment.
    assert isinstance(env, wm.ImaginedEnv), (
        type(env).__name__
    )

    score = env.score(window=21)

    members = [
        int(i)
        for i in score["object_indices"]
    ]

    if len(members) != 3:
        return None

    target = int(policy.index)

    if target in members:
        return None

    # Despite its method name, this is the
    # ESTIMATED physical state of ImaginedEnv.
    belief = env.privileged()

    xyz = np.asarray(
        belief["object_pose"],
        dtype=float
    )[:,:3]

    bounds = np.asarray(
        belief["object_bounds"],
        dtype=float
    )

    assert xyz.shape == (4,3)
    assert bounds.shape == (4,2,3)

    if not (
        np.isfinite(xyz).all()
        and np.isfinite(bounds).all()
    ):
        return None

    sizes = bounds[:,1]-bounds[:,0]

    if np.any(sizes <= 0):
        return None

    # Bottom-to-top estimated assembly.
    members.sort(
        key=lambda i: xyz[i,2]
    )

    graph = np.asarray(
        belief["object_support"],
        dtype=bool
    )

    # Avoid using an ambiguous or disconnected
    # estimated stack as a physical prior.
    if not all(
        graph[i,j]
        for i,j in zip(
            members[:-1],
            members[1:]
        )
    ):
        return None

    nominal = np.asarray(
        policy.goal,dtype=float
    ).copy()

    assert nominal.shape == (2,)

    order = members+[target]

    xy = xyz[order,:2].copy()
    widths = sizes[order,:2].copy()

    xy[-1] = nominal

    baseline = support_margin(
        xy,widths
    )

    best = nominal.copy()
    best_margin = baseline

    for dx in np.linspace(
        -MAX_OFFSET,MAX_OFFSET,9
    ):

        for dy in np.linspace(
            -MAX_OFFSET,MAX_OFFSET,9
        ):

            offset = np.array([dx,dy])

            if np.linalg.norm(offset) > MAX_OFFSET+1e-9:
                continue

            candidate = nominal+offset

            test = xy.copy()
            test[-1] = candidate

            margin = support_margin(
                test,widths
            )

            if margin > best_margin+1e-9:

                best = candidate.copy()
                best_margin = margin

    if best_margin-baseline < MIN_GAIN:

        best = nominal.copy()
        best_margin = baseline

    return dict(
        target=target,
        members=members,
        nominal=nominal.tolist(),
        goal=best.tolist(),
        offset_mm=(
            1000*(best-nominal)
        ).tolist(),
        baseline_margin_mm=1000*baseline,
        proposed_margin_mm=1000*best_margin,
        estimated_xyz=xyz.tolist()
    )


@contextlib.contextmanager
def intervention(arm):

    assert arm in ARMS

    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action

    events = []
    telemetry = dict(
        eligible_selections=0,
        placement_changes=0,
        retreat_commands_changed=0
    )

    active = {}

    def select_hook(policy,env):

        result = original_select(policy,env)

        active[id(policy)] = False

        if policy.done:
            return result

        assert isinstance(
            env,wm.ImaginedEnv
        )

        members = env.score(
            window=21
        )["object_indices"]

        eligible = (
            len(members)==3
            and int(policy.index)
                not in members
        )

        if not eligible:
            return result

        telemetry[
            "eligible_selections"
        ] += 1

        active[id(policy)] = True

        event = dict(
            step=int(env.elapsed_steps),
            target=int(policy.index),
            arm=arm
        )

        if arm in (
            "assembly_aware","combined"
        ):

            proposal = placement_goal(
                policy,env
            )

            if proposal is not None:

                event.update(proposal)

                offset = np.asarray(
                    proposal["offset_mm"]
                )

                if np.linalg.norm(offset)>1e-6:

                    policy.goal = np.asarray(
                        proposal["goal"],
                        dtype=float
                    )

                    telemetry[
                        "placement_changes"
                    ] += 1

        events.append(event)

        return result

    def action_hook(policy,env,t):

        phase_before = str(policy.phase)

        action,label = original_action(
            policy,env,t
        )

        if action is None:
            return action,label

        if (
            arm in (
                "slow_retreat","combined"
            )
            and active.get(
                id(policy),False
            )
            and phase_before=="retreat"
            and str(policy.phase)=="retreat"
        ):

            old = np.asarray(action).copy()

            action = old.copy()

            # Slow only wrist translation.
            # Finger commands are unchanged.
            action[:3] *= RETREAT_SCALE

            if not np.array_equal(
                action,old
            ):

                telemetry[
                    "retreat_commands_changed"
                ] += 1

        return action,label

    wm.DeploymentPolicy.select = select_hook
    wm.DeploymentPolicy.action = action_hook

    try:

        yield telemetry,events

    finally:

        wm.DeploymentPolicy.select = (
            original_select
        )

        wm.DeploymentPolicy.action = (
            original_action
        )


def run(seed,arm,directory):

    directory.mkdir(
        parents=True,
        exist_ok=False
    )

    with intervention(arm) as (
        telemetry,events
    ):

        # Reuse the existing nominal full-episode
        # runner. Its original XY motor-offset
        # interventions are NOT activated.
        result = runner.logged_run(
            seed,"nominal",directory
        )

    assert isinstance(result,dict)

    for key in (
        "max_placed",
        "final_count",
        "steps"
    ):
        assert key in result,key

    row = dict(
        seed=int(seed),
        arm=arm,
        peak=int(result["max_placed"]),
        final=int(result["final_count"]),
        steps=int(result["steps"]),
        telemetry=telemetry,
        events=events
    )

    save(directory/"result.json",row)

    print(
        "[RESULT]",
        json.dumps(row),
        flush=True
    )

    return row


def paired(rows,left,right,key):

    delta = np.asarray([
        r[left][key]-r[right][key]
        for r in rows
    ],dtype=float)

    rng = np.random.default_rng(SEED)

    boot = delta[
        rng.integers(
            len(delta),
            size=(10000,len(delta))
        )
    ].mean(1)

    return dict(
        delta=float(delta.mean()),
        ci95=np.quantile(
            boot,[.025,.975]
        ).tolist(),
        wins=int((delta>0).sum()),
        losses=int((delta<0).sum()),
        ties=int((delta==0).sum())
    )


def main():

    assert not OUT.exists()

    protected = manifest()
    verify(protected)

    records,trees,seq,pairs,seeds = v.load()

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    candidates = sorted(
        int(seed) for seed in seeds
        if scene_split(int(seed))=="train"
        and int(seed) not in forbidden
    )

    assert len(candidates)>=N_SCENES

    rng = np.random.default_rng(SEED)

    # Random development subset, without selecting
    # scenes based on previous task outcomes.
    selected = rng.choice(
        candidates,
        size=N_SCENES,
        replace=False
    ).tolist()

    selected = [
        int(seed) for seed in selected
    ]

    assert not set(selected)&forbidden

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    save(OUT/"protocol.json",dict(
        selected_seeds=selected,
        arms=list(ARMS),
        max_offset_mm=MAX_OFFSET*1000,
        minimum_margin_gain_mm=MIN_GAIN*1000,
        retreat_scale=RETREAT_SCALE,
        selection_seed=SEED,
        training_runs=0,
        development_only=True,
        source_hashes=protected
    ))

    print("[SCENES]",selected)
    print("[PASS] Protected scene overlap: 0")

    wm.load_components()

    rows = []

    try:

        for seed in selected:

            row = {"seed":seed}

            nominal = run(
                seed,
                "nominal",
                OUT/str(seed)/"nominal"
            )

            expected = trees[seed][0,0]

            # Require the established nominal task
            # outcome before testing alternatives.
            assert (
                nominal["peak"]
                == expected["peak"]
            ),(
                seed,"peak",
                nominal,expected
            )

            assert (
                nominal["final"]
                == expected["final"]
            ),(
                seed,"final",
                nominal,expected
            )

            print(
                "[PASS NOMINAL REGRESSION]",
                seed,
                flush=True
            )

            row["nominal"] = nominal

            for arm in ARMS[1:]:

                row[arm] = run(
                    seed,
                    arm,
                    OUT/str(seed)/arm
                )

            rows.append(row)

            save(
                OUT/f"completed_{seed}.json",
                row
            )

        summaries = {}

        print(
            "\n========== TASK RESULTS =========="
        )

        for arm in ARMS:

            rs = [r[arm] for r in rows]

            result = dict(
                scenes=len(rs),
                peak=float(np.mean([
                    r["peak"] for r in rs
                ])),
                final=float(np.mean([
                    r["final"] for r in rs
                ])),
                four_peak=int(sum(
                    r["peak"]==4 for r in rs
                )),
                four_final=int(sum(
                    r["final"]==4 for r in rs
                )),
                eligible_episodes=int(sum(
                    r["telemetry"][
                        "eligible_selections"
                    ]>0 for r in rs
                )),
                placement_changed_episodes=int(sum(
                    r["telemetry"][
                        "placement_changes"
                    ]>0 for r in rs
                )),
                retreat_changed_episodes=int(sum(
                    r["telemetry"][
                        "retreat_commands_changed"
                    ]>0 for r in rs
                ))
            )

            summaries[arm]=result

            print(
                arm,
                json.dumps(result)
            )

        comparisons = {}

        print(
            "\n========== PAIRED EFFECTS =========="
        )

        for arm in ARMS[1:]:

            comparisons[arm] = {
                key:paired(
                    rows,arm,"nominal",key
                )
                for key in ("peak","final")
            }

            print(
                arm,
                json.dumps(
                    comparisons[arm]
                )
            )

        print(
            "\n========== SCENE OUTCOMES =========="
        )

        for r in rows:

            print(
                r["seed"],
                {
                    arm:[
                        r[arm]["peak"],
                        r[arm]["final"]
                    ]
                    for arm in ARMS
                }
            )

        oracle_final = float(np.mean([
            max(
                r[arm]["final"]
                for arm in ARMS
            )
            for r in rows
        ]))

        best_fixed = max(
            ARMS,
            key=lambda arm:
                summaries[arm]["final"]
        )

        oracle_headroom = (
            oracle_final
            -summaries[best_fixed]["final"]
        )

        report = dict(
            results=summaries,
            comparisons=comparisons,
            best_fixed=best_fixed,
            oracle_final=oracle_final,
            oracle_headroom_over_best_fixed=(
                oracle_headroom
            ),
            simulator_runs=len(rows)*len(ARMS),
            training_runs=0,
            protected_scene_overlap=0,
            limitations=[
                "Small reused development subset.",
                "Nominal regression checks task outcomes, not complete motor-prefix identity.",
                "Intervention eligibility uses estimated, not physical, three-box count.",
                "Equal-mass axis-aligned static stability approximation.",
                "Retreat command scaling does not explicitly extend phase duration.",
                "Interventions can activate again on retries.",
                "Fixed controller modifications, not learned predictive action selection.",
                "No independent generalization evaluation."
            ]
        )

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",report)

        print(
            "\n========== DECISION HEADROOM =========="
        )

        print("[BEST FIXED]",best_fixed)
        print("[ORACLE FINAL]",oracle_final)
        print(
            "[ORACLE ADVANTAGE OVER FIXED]",
            oracle_headroom
        )

        print("[SAVED]",OUT/"summary.json")

    finally:

        verify(protected)

        print(
            "[PASS] Existing artifacts unchanged"
        )


if __name__=="__main__":
    main()
