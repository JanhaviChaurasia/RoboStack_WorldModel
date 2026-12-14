import contextlib
import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_live_compact_eval_v1 as live

v,p,h = live.v,live.p,live.h
wm = h.wm

OUT = v.ROOT/"hrwm_global_local_grasp_v3"

DEV = torch.device("cpu")

# Previously used development scenes, not
# protected validation or reserved scenes.
SEEDS = (
    18855,32719,46244,66037,
    78257,85355,4408,27065
)

MODES = (
    "nominal",
    "global",
    "local",
    "combined",
    "combined_masked",
    "combined_fixed"
)

MODEL = "temporal_action_blind_2031"

EXTRA = 0.25
BLOCK = 5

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


def imagine(front,motors):

    state = {
        k:np.asarray(value).copy()
        for k,value in front.snapshot().items()
    }

    history = np.stack(
        list(front.history)
    ).astype(np.float32)

    ages = np.asarray(front.ages).copy()

    assert history.shape == (8,4,164)
    assert state["x"].shape == (4,3)
    assert state["p"].shape == (4,3)
    assert state["q"].shape == (25,)

    start = state["x"].copy()

    with torch.inference_mode():

        for block in motors:

            block = np.asarray(
                block,dtype=np.float32
            ).reshape(5,25)

            nq = wm.command_update(
                state["q"],block
            )

            delta = (
                (nq[:3]-state["q"][:3])
                /wm.SCALE
            ).astype(np.float32)

            nx,np_ = wm.transition(
                MODEL,
                state["x"][None],
                state["p"][None],
                state["v"][None],
                state["size"][None],
                state["q"][None],
                block[None],
                delta[None],
                history[None]
            )

            x = np.asarray(
                nx[0],dtype=np.float32
            )

            prob = wm.normalize_prob(np_[0])

            state["v"] = x-state["x"]
            state["x"] = x
            state["p"] = prob
            state["q"] = nq

            ages += 1

            local = np.concatenate([
                state["x"],
                state["p"],
                state["v"],
                state["size"],
                np.zeros((4,1)),
                np.minimum(
                    ages[:,None],40
                )/40.
            ],axis=-1)

            glob = np.concatenate([
                state["q"],
                block.reshape(125)
            ])

            token = np.concatenate([
                local,
                np.repeat(
                    glob[None],4,axis=0
                )
            ],axis=-1).astype(np.float32)

            assert token.shape==(4,164)

            history = np.concatenate([
                history[1:],
                token[None]
            ],axis=0)

    assert np.isfinite(state["x"]).all()
    assert np.isfinite(state["p"]).all()

    return dict(
        x=state["x"],
        p=state["p"],
        displacement=state["x"]-start,
        q=state["q"]
    )


def score(pred,target,members):

    # Contact retention is the primary local
    # objective. Rise is useful progress.
    # Disturbance of existing assembly members
    # is penalized.

    held = float(pred["p"][target,1])

    rise = float(
        pred["displacement"][target,2]
    )

    disturbance = (
        float(np.linalg.norm(
            pred["displacement"][members],
            axis=-1
        ).max())
        if members else 0.
    )

    # Position units are normalized by 0.1 m.
    utility = (
        held
        +.25*rise
        -.5*disturbance
    )

    return utility,dict(
        held=held,
        rise_mm=rise*100,
        assembly_motion_mm=disturbance*100
    )


@contextlib.contextmanager
def local_policy(mode):

    original_step = wm.StructuredOfficialAgent.step
    original_action = wm.DeploymentPolicy.action

    runtime = dict(
        agent=None,
        frame_calls=0,
        previous_label=None,
        last_close=None,
        lift_attempted=False,
        correction=None,
        events=[],
        labels={},
        gates={},
        committed=None,
        committed_index=0
    )


    def gate(name):
        runtime["gates"][name] = (
            runtime["gates"].get(name,0)+1
        )

    def step(agent,frame,*args,**kwargs):


        runtime["agent"] = agent
        if runtime["committed"] is not None:
            assert runtime["committed_index"] == BLOCK
        runtime["committed"] = None
        runtime["committed_index"] = 0
        runtime["frame_calls"] = 0
        runtime["correction"] = None

        return original_step(
            agent,frame,*args,**kwargs
        )

    def action(policy,detached,t):

        a,label = original_action(
            policy,detached,t
        )

        runtime["frame_calls"] += 1

        label = str(label)
        phase = label.rsplit("/",1)[-1]

        runtime["labels"][label] = (
            runtime["labels"].get(label,0)+1
        )

        previous = runtime["previous_label"]
        runtime["previous_label"] = phase


        if runtime["committed"] is not None:

            j = runtime["committed_index"]

            assert 1 <= j < BLOCK
            assert a is not None

            result = runtime["committed"][j].copy()

            runtime["committed_index"] += 1

            gate("committed_tick")

            return result,label

        if a is None:
            return a,label

        nominal = np.asarray(
            a,dtype=np.float32
        ).copy()

        assert nominal.shape==(25,)

        if phase=="close":

            fingers = nominal[3:].copy()

            if np.max(np.abs(fingers))>1e-5:
                runtime["last_close"] = fingers

            runtime["lift_attempted"] = False

        elif phase!="lift":

            runtime["lift_attempted"] = False

            if phase not in ("close","lift"):
                runtime["last_close"] = None

        active = mode in (
            "local","combined",
            "combined_masked",
            "combined_fixed"
        )

        if not active or phase!="lift":
            return a,label


        gate("lift_calls")

        if runtime["correction"] is not None:
            gate("continued_correction")


            result = nominal.copy()

            result[3:] = np.clip(
                result[3:]
                +runtime["correction"],
                -1.,1.
            )

            return result,label

        if runtime["frame_calls"]!=1:
            gate("not_first_frame_call")
            return a,label

        if runtime["lift_attempted"]:
            gate("already_attempted")
            return a,label

        runtime["lift_attempted"] = True

        close = runtime["last_close"]

        if close is None:
            gate("missing_closing_command")
            return a,label

        agent = runtime["agent"]

        assert agent is not None
        assert isinstance(
            detached,wm.ImaginedEnv
        )

        core = agent.core
        front = core.stream.filter

        target = int(policy.index)

        assert 0<=target<4

        if len(front.history)!=8:
            gate("history_not_ready")
            return a,label

        # The local policy uses only the
        # observation-derived belief.
        members = [
            int(i)
            for i in wm.base_score(
                core,31
            )["object_indices"]
            if int(i)!=target
        ]

        held_before = float(front.p[target,1])

        # Restrict the pilot to uncertain grasps.
        # Do not reinforce highly certain grasps.
        if not .10<=held_before<=.90:
            gate("held_probability_outside_gate")
            return a,label

        correction = EXTRA*close

        alternative = nominal.copy()

        alternative[3:] = np.clip(
            alternative[3:]+correction,
            -1.,1.
        )

        if np.array_equal(
            nominal,alternative
        ):
            gate("identical_candidate")
            return a,label

        gate("eligible")

        # Approximate hypothetical controller
        # actions, not recorded future actions.
        motors = [
            np.repeat(
                nominal[None],BLOCK,axis=0
            )[None],
            np.repeat(
                alternative[None],BLOCK,axis=0
            )[None]
        ]

        pred0 = imagine(front,motors[0])
        u0,info0 = score(
            pred0,target,members
        )

        if mode=="combined_masked":

            # Remove candidate distinction from
            # the predictive decision interface.
            pred1 = imagine(front,motors[0])

        else:

            pred1 = imagine(front,motors[1])

        u1,info1 = score(
            pred1,target,members
        )

        if mode=="combined_masked":

            assert u0==u1
            assert np.array_equal(
                pred0["x"],pred1["x"]
            )
            assert np.array_equal(
                pred0["p"],pred1["p"]
            )

        changed = (
            mode=="combined_fixed"
            or u1>u0+1e-6
        )

        runtime["events"].append(dict(
            tick=int(core.t),
            target=target,
            previous_label=previous,
            held_before=held_before,
            assembly_members=members,
            nominal_utility=u0,
            alternative_utility=u1,
            nominal_prediction=info0,
            alternative_prediction=info1,
            reinforced=bool(changed),
            correction=correction.tolist()
        ))

        chosen = np.asarray(
            motors[int(changed)],
            dtype=np.float32
        ).reshape(BLOCK,25).copy()

        runtime["events"][-1]["selected_block"] = (
            chosen.tolist()
        )

        runtime["committed"] = chosen
        runtime["committed_index"] = 1

        gate("committed_block")

        return chosen[0].copy(),label

    wm.StructuredOfficialAgent.step = step
    wm.DeploymentPolicy.action = action

    try:

        yield runtime

    finally:

        wm.StructuredOfficialAgent.step = (
            original_step
        )

        wm.DeploymentPolicy.action = (
            original_action
        )


def run(seed,mode,models):

    use_global = mode in (
        "global",
        "combined",
        "combined_masked",
        "combined_fixed"
    )

    global_mode = (
        "compact_d2" if use_global
        else "nominal"
    )

    with local_policy(mode) as runtime:

        result = live.run(
            seed,global_mode,models,DEV
        )

    result["mode"] = mode

    result["global_interventions"] = (
        result["interventions"]
    )

    result["local_events"] = (
        runtime["events"]
    )

    result["local_opportunities"] = len(
        runtime["events"]
    )

    result["local_interventions"] = sum(
        e["reinforced"]
        for e in runtime["events"]
    )

    result["eligibility_gates"] = runtime["gates"]

    result["controller_labels"] = (
        runtime["labels"]
    )

    return result


def verify_equal(a,b):

    assert a["action_sha256"]==b["action_sha256"],(
        a["seed"],a["mode"],b["mode"],
        "command mismatch"
    )

    for k in h.base.REGRESSION_KEYS:

        assert a["result"][k]==b["result"][k],(
            a["seed"],a["mode"],b["mode"],k
        )


def summarize(rows):

    report = {}

    for mode in MODES:

        report[mode] = v.metrics(
            rows,mode,"nominal"
        )

        report[mode].update(
            global_interventions=sum(
                r[mode]["global_interventions"]
                for r in rows
            ),
            local_opportunities=sum(
                r[mode]["local_opportunities"]
                for r in rows
            ),
            local_interventions=sum(
                r[mode]["local_interventions"]
                for r in rows
            )
        )

    comparisons = {
        "combined_minus_global":(
            "combined","global"
        ),
        "combined_minus_local":(
            "combined","local"
        ),
        "combined_minus_masked":(
            "combined","combined_masked"
        ),
        "combined_minus_fixed":(
            "combined","combined_fixed"
        )
    }

    report["comparisons"] = {
        name:v.metrics(rows,left,right)
        for name,(left,right)
        in comparisons.items()
    }

    return report


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    protocol = v.read(protect(
        live.SOURCE/"protocol.json"
    ))

    folds = protocol["folds"]

    cfg = v.read(protect(v.CFG))
    original = v.read(protect(v.PROTO))

    forbidden = (
        set(cfg["macro_validation"])
        |set(original["reserved_seeds"])
    )

    assert not set(SEEDS)&forbidden
    assert set(SEEDS)<=set(sum(folds,[]))

    assert all(
        h.f.scene_split(s)=="train"
        for s in SEEDS
    )

    protect(live.__file__)
    protect(p.__file__)
    protect(v.__file__)
    protect(wm.__file__)

    print("[PASS] Protected scene overlap: 0")

    models = {}

    for fold in range(4):

        path = protect(
            live.SOURCE/
            f"fold{fold}_compact1.pt"
        )

        ck = torch.load(
            path,map_location=DEV,
            weights_only=True
        )

        m = p.Model(
            "compact1"
        ).to(DEV)

        m.load_state_dict(
            ck["state_dict"],strict=True
        )

        models[fold] = m.eval()

    wm.load_components()

    OUT.mkdir(exist_ok=False)

    save(OUT/"protocol.json",dict(
        seeds=list(SEEDS),
        modes=list(MODES),
        folds=folds,
        model=MODEL,
        extra_closure=EXTRA,
        held_probability_range=[.10,.90],
        local_horizon_ticks=BLOCK,
        approximate_repeated_current_action=True,
        global_checkpoint_selection=(
            "scene-disjoint fold"
        ),
        source_hashes=protected,
        no_training=True
    ))

    rows = []

    try:

        for seed in SEEDS:

            fold, = [
                i for i,f in enumerate(folds)
                if seed in f
            ]

            row = {"seed":seed}

            for mode in MODES:

                path = OUT/f"{seed}_{mode}.json"

                with path.with_suffix(
                    ".log"
                ).open("x") as log:

                    with contextlib.redirect_stdout(log):

                        result = run(
                            seed,mode,
                            [models[fold]]
                        )

                save(path,result)

                row[mode] = result

                print(json.dumps(dict(
                    seed=seed,
                    mode=mode,
                    peak=result["peak"],
                    final=result["final"],
                    global_changes=result[
                        "global_interventions"
                    ],
                    local_opportunities=result[
                        "local_opportunities"
                    ],
                    local_changes=result[
                        "local_interventions"
                    ]
                )),flush=True)

            verify_equal(
                row["global"],
                row["combined_masked"]
            )

            if not row["local"][
                "local_interventions"
            ]:

                verify_equal(
                    row["nominal"],
                    row["local"]
                )

            if not row["combined"][
                "local_interventions"
            ]:

                verify_equal(
                    row["global"],
                    row["combined"]
                )

            if not rows:

                with (
                    OUT/"nominal_regression.log"
                ).open("x") as log:

                    with contextlib.redirect_stdout(log):

                        ref,hash_ = h.baseline(seed)

                assert hash_==row["nominal"][
                    "action_sha256"
                ]

                for k in h.base.REGRESSION_KEYS:

                    assert ref[k]==row["nominal"][
                        "result"
                    ][k]

                print(
                    "[PASS] Exact nominal regression",
                    flush=True
                )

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

        report = summarize(rows)

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",report)

        print("\n========== RESULTS ==========")
        print(json.dumps(report,indent=2))

        print("\n========== LOCAL DECISIONS ==========")

        for row in rows:

            for mode in (
                "local","combined",
                "combined_fixed"
            ):

                for event in row[mode]["local_events"]:

                    print(json.dumps(dict(
                        seed=row["seed"],
                        mode=mode,
                        **event
                    )))

        print("[PASS] No new training")
        print("[SAVED]",OUT/"summary.json")

    finally:

        for path,digest in protected.items():

            assert v.sha(path)==digest,path

        print("[PASS] Existing artifacts unchanged")


if __name__=="__main__":

    raise SystemExit("Use the V3 pilot harness")
