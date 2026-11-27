from pathlib import Path
import ast
import json
import hashlib
import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

DATA = (
    ROOT/"contact_mode_dataset_v2"
    /"20261127T030109Z"
)

MODEL = (
    ROOT/"contact_mode_world_model_v1"
    /"20261127T031534Z"
)

VISUAL = (
    ROOT/"contact_conditioned_wm_v1"
    /"20261127T011954Z"/"run.py"
)

METHODS = (
    "analytical",
    "contact_hybrid",
    "contact_learned",
    "mode_independent",
    "contact_no_action",
)

VAL = {
    82746,87982,84401,85377,
    86049,89127,85990,84674,
}

SCALE = .10
MODE_FUSION = .70

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()

def save(name,value):
    (OUT/name).write_text(
        json.dumps(value,indent=2)
    )

# ============================================================
# 1. LOAD EXISTING FROZEN COMPONENTS
# ============================================================

checkpoints = [
    MODEL/f"{m}.pt"
    for m in METHODS
    if m != "analytical"
]

archives = sorted(
    (DATA/"validation").rglob(
        "full_stack_trajectory.npz"
    )
)

assert len(archives)==24

protected = {
    p:sha(p)
    for p in [
        VISUAL,
        MODEL/"train.py",
        *checkpoints,
        *archives,
    ]
}

# Reuse only the definition/loading prefix of the
# previously verified visual benchmark.
tree = ast.parse(VISUAL.read_text())
prefix = []

for node in tree.body:

    if isinstance(node,ast.Assign) and any(
        isinstance(t,ast.Name)
        and t.id=="archive_files"
        for t in node.targets
    ):
        break

    prefix.append(node)

else:
    raise RuntimeError(
        "Frozen visual source boundary not found"
    )

visual = {
    "__file__":str(VISUAL),
    "__name__":"frozen_visual_components",
}

exec(
    compile(
        ast.Module(
            body=prefix,
            type_ignores=[],
        ),
        str(VISUAL),
        "exec",
    ),
    visual,
)

required = (
    "StreamingFilter",
    "detect_frame",
    "associate_predictive",
    "head",
    "camera_env",
    "FUSION",
)

assert all(k in visual for k in required), [
    k for k in required if k not in visual
]

detect_frame = visual["detect_frame"]
associate = visual["associate_predictive"]
head = visual["head"]
StreamingFilter = visual["StreamingFilter"]

FUSION = float(visual["FUSION"])

camera = visual["camera_env"]

static = {
    "action_scale":np.asarray(
        camera.action_scale,dtype=np.float64
    ).copy(),
    "action_low":np.asarray(
        camera.low,dtype=np.float64
    ).copy(),
    "action_high":np.asarray(
        camera.high,dtype=np.float64
    ).copy(),
}

scale = static["action_scale"]
low = static["action_low"]
high = static["action_high"]

assert scale.shape==(25,)
assert low.shape==(25,)
assert high.shape==(25,)

print("[PASS] Frozen visual components loaded")
print("[FUSION]",FUSION)
print("[MODE FUSION]",MODE_FUSION)

# Load model class without executing its training script.
model_tree = ast.parse(
    (MODEL/"train.py").read_text()
)

definitions = [
    node for node in model_tree.body
    if (
        isinstance(node,ast.ClassDef)
        and node.name=="ContactWorldModel"
    )
    or (
        isinstance(node,ast.FunctionDef)
        and node.name=="average_precision"
    )
]

assert len(definitions)==2

model_ns = {
    "torch":torch,
    "nn":nn,
    "np":np,
}

exec(
    compile(
        ast.Module(
            body=definitions,
            type_ignores=[],
        ),
        str(MODEL/"train.py"),
        "exec",
    ),
    model_ns,
)

ContactWorldModel = model_ns["ContactWorldModel"]
average_precision = model_ns["average_precision"]

torch.set_num_threads(2)

models = {}
normalization = None

for method in METHODS:

    if method=="analytical":
        continue

    checkpoint = torch.load(
        MODEL/f"{method}.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["method"]==method
    assert checkpoint["position_scale"]==SCALE

    if normalization is None:

        normalization = (
            checkpoint["q_mean"],
            checkpoint["q_std"],
        )

        model_ns["QMEAN"] = normalization[0]
        model_ns["QSTD"] = normalization[1]

    else:

        assert torch.equal(
            normalization[0],checkpoint["q_mean"]
        )

        assert torch.equal(
            normalization[1],checkpoint["q_std"]
        )

    model = ContactWorldModel(method)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.requires_grad_(False)

    models[method] = model

    print(
        "[FROZEN CONTACT MODEL]",
        method,
        "epoch",checkpoint["epoch"],
        flush=True,
    )

# ============================================================
# 2. DATA CONTRACT AND MATCHED STARTS
# ============================================================

episodes = {}

for path in archives:

    scene = int(path.parent.parent.name)
    variant = path.parent.name

    with np.load(path,allow_pickle=False) as d:

        step = d["step"].reshape(-1)
        n = len(step)

        x = d["object_pose"][:,:,:3]
        mode = d["contact_mode"].astype(np.int64)
        q = d["commanded_targets"].astype(np.float64)
        a = d["actions"][:n-1].astype(np.float32)
        phase = d["phase"].astype(str)

        assert x.shape==(n,4,3)
        assert mode.shape==(n,4)
        assert q.shape==(n,25)
        assert a.shape==(n-1,5,25)
        assert len(phase)==n
        assert step[0]==0
        assert np.all(np.diff(step)==5)

        assert np.array_equal(
            d["held"].astype(bool),
            mode==1,
        )

        assert np.array_equal(
            d["supported"].astype(bool)
            & ~d["held"].astype(bool),
            mode==0,
        )

        episodes[(scene,variant)] = {
            "scene":scene,
            "variant":variant,
            "path":path,
            "step":step,
            "x":x,
            "mode":mode,
            "q":q,
            "a":a,
            "phase":phase,
        }

assert {k[0] for k in episodes}==VAL

pairs = []
needed = {s:set() for s in VAL}

for (scene,variant),e in episodes.items():

    if variant=="nominal":
        continue

    base = episodes[(scene,"nominal")]

    n = min(len(base["a"]),len(e["a"]))

    changed = np.flatnonzero(
        np.max(
            np.abs(base["a"][:n]-e["a"][:n]),
            axis=(1,2),
        )>1e-7
    )

    assert len(changed)

    k = int(changed[0])

    assert k+8 < min(
        len(base["x"]),len(e["x"])
    )

    assert np.allclose(
        base["x"][k],
        e["x"][k],
        atol=1e-6,
        rtol=0,
    )

    assert np.array_equal(
        base["mode"][k],e["mode"][k]
    )

    assert np.allclose(
        base["q"][k],e["q"][k],
        atol=1e-6,
        rtol=0,
    )

    pairs.append((scene,variant,k))
    needed[scene].add(k)

assert len(pairs)==16

print("[PASS] 24 validation archives")
print("[PASS] 16 matched physical starts")

def frames_for(e):

    with np.load(
        e["path"],allow_pickle=False
    ) as d:
        frames = d["frames"]

    n = len(e["x"])

    if frames.shape==(n,2,128,128,3):

        frames = np.concatenate(
            [frames[:,0],frames[:,1]],
            axis=2,
        )

    assert frames.shape==(n,128,256,3)
    assert frames.dtype==np.uint8

    return frames

def command_update(q,block):

    q = np.asarray(
        q,dtype=np.float64
    ).copy()

    for a in block:

        q = np.clip(
            q+scale*np.clip(a,-1,1),
            low,
            high,
        )

    return q

# Independently validate exact command recurrence.
for e in episodes.values():

    q = e["q"][0].copy()

    for i,block in enumerate(e["a"]):

        q = command_update(q,block)

        assert np.max(
            np.abs(q-e["q"][i+1])
        )<=1e-6

print("[PASS] Command recurrences independently verified")

# ============================================================
# 3. CONTACT BELIEF REPRESENTATION
# ============================================================

def normalize_prob(p):

    p = np.clip(
        np.asarray(p,dtype=np.float32),
        0.,1.,
    )

    return p/p.sum(-1,keepdims=True).clip(1e-8)

def observation_modes(state):
    """
    Map existing frozen observation-head outputs to
    mutually exclusive contact probabilities.

    Ground truth is NOT an input.
    """

    held = np.clip(state[36:40],0.,1.)

    table = np.clip(state[40:44],0.,1.)
    ground = np.clip(state[44:48],0.,1.)

    incoming = np.zeros(4,dtype=np.float32)

    cursor = 52

    for lower in range(4):
        for upper in range(4):

            if lower==upper:
                continue

            incoming[upper] = max(
                incoming[upper],
                float(state[cursor]),
            )

            cursor += 1

    assert cursor==64

    support = np.maximum.reduce([
        table,ground,incoming
    ]).clip(0.,1.)

    p = np.stack([
        (1-held)*support,
        held,
        (1-held)*(1-support),
    ],axis=-1)

    return normalize_prob(p)

@torch.inference_mode()
def predict(method,x,p,v,size,q,block,q_next):

    # x, v and size are already normalized by SCALE.
    delta = (
        (q_next[:3]-q[:3])/SCALE
    ).astype(np.float32)

    if method=="analytical":

        nx = x+p[:,1,None]*delta[None]

        return nx.astype(np.float32),p.copy()

    args = [
        x,p,v,size,q,
        block.reshape(125),
        delta,
    ]

    tensors = [
        torch.from_numpy(
            np.asarray(a,dtype=np.float32)[None]
        )
        for a in args
    ]

    nx,np_,_ = models[method](*tensors)

    nx = nx[0].cpu().numpy().copy()
    np_ = np_[0].cpu().numpy().copy()

    assert np.isfinite(nx).all()
    assert np.isfinite(np_).all()

    return nx,normalize_prob(np_)

# ============================================================
# 4. SHARED VISUAL FILTER
# ============================================================

class VisualContactFilter:

    def __init__(
        self,method,initial,stream,q
    ):

        self.method = method

        self.state = initial["posterior"].copy()

        self.x = self.state[:12].reshape(4,3).copy()

        self.p = observation_modes(self.state)

        self.v = np.zeros((4,3),dtype=np.float32)

        self.bounds = (
            stream.initial_bounds.copy()
        )

        self.size = (
            self.bounds.reshape(4,2,3).sum(1)
        ).astype(np.float32)

        assert np.all(self.size>0)

        self.colors = list(stream.colors)
        self.ages = stream.ages.copy()

        self.q = np.asarray(q).copy()

        self.visible = initial["visible"].copy()

    def snapshot(self):

        return {
            k:getattr(self,k).copy()
            for k in ("x","p","v","size","q")
        }

    @torch.inference_mode()
    def advance(self,block,candidates):

        q_next = command_update(self.q,block)

        prior_x,prior_p = predict(
            self.method,
            self.x,
            self.p,
            self.v,
            self.size,
            self.q,
            block,
            q_next,
        )

        prior_xyz = prior_x*SCALE

        matched = associate(
            prior_xyz,
            candidates,
            self.colors,
            self.ages,
        )

        xyz = prior_xyz.copy()
        visible = np.zeros(4,dtype=bool)

        residual = np.full(
            4,.02,dtype=np.float32
        )

        for i,candidate in enumerate(matched):

            if candidate is None:

                self.ages[i] += 1
                continue

            xyz[i] = candidate["xyz"]

            visible[i] = True
            residual[i] = candidate["residual"]
            self.ages[i] = 0

            if (
                self.colors[i] is None
                and residual[i]<=.008
                and np.linalg.norm(
                    xyz[i]-prior_xyz[i]
                )<=.025
            ):
                self.colors[i] = candidate["color"]

        q_normalized = (
            2*(q_next-low)/(high-low)-1
        ).astype(np.float32)

        displacement = (
            xyz/SCALE-self.x
        )

        features = np.concatenate([
            xyz/SCALE,
            displacement,
            self.bounds,
            visible[:,None].astype(float),
            np.minimum(
                self.ages[:,None],40
            )/40.,
            residual[:,None]/.02,
            np.repeat(
                q_normalized[None],4,axis=0
            ),
            np.repeat(
                block.mean(0)[None],4,axis=0
            ),
        ],axis=1).astype(np.float32)

        assert features.shape==(4,65)

        observation = head(
            torch.from_numpy(features[None])
        )

        obs = (
            observation[0].detach().cpu().numpy()
        )

        assert obs.shape==(64,)

        # All variants receive the same measurement rule.
        # Only the predictive dynamics differ.
        w = FUSION*visible[:,None].astype(np.float32)

        new_x = (
            w*obs[:12].reshape(4,3)
            +(1-w)*prior_x
        )

        measured_p = observation_modes(obs)

        # Missing observations cannot directly overwrite
        # the predicted contact-mode belief.
        wc = (
            MODE_FUSION
            *visible[:,None].astype(np.float32)
        )

        new_p = normalize_prob(
            wc*measured_p
            +(1-wc)*prior_p
        )

        self.v = new_x-self.x
        self.x = new_x.astype(np.float32)
        self.p = new_p
        self.q = q_next
        self.visible = visible

        return {
            "prior_x":prior_x.copy(),
            "prior_p":prior_p.copy(),
            "x":self.x.copy(),
            "p":self.p.copy(),
            "visible":visible.copy(),
        }

# ============================================================
# 5. VISUAL REPLAY
# ============================================================

snapshots = {}
frame_prefix = {}
replays = {m:[] for m in METHODS}

ordered = sorted(
    episodes.values(),
    key=lambda e:(
        e["variant"]!="nominal",
        e["scene"],
        e["variant"],
    ),
)

@torch.inference_mode()
def replay(e):

    scene = e["scene"]
    variant = e["variant"]

    frames = frames_for(e)

    # Confirm exact RGB prefixes for the counterfactual
    # experiments, not just simulator poses.
    if variant=="nominal":

        for k in needed[scene]:

            frame_prefix[(scene,k)] = (
                hashlib.sha256(
                    frames[:k+1].tobytes()
                ).hexdigest()
            )

    else:

        k = next(
            k for s,v,k in pairs
            if s==scene and v==variant
        )

        digest = hashlib.sha256(
            frames[:k+1].tobytes()
        ).hexdigest()

        assert digest==frame_prefix[(scene,k)], (
            "Counterfactual RGB prefix mismatch",
            scene,variant,k,
        )

    candidates = detect_frame(frames[0])

    initializer = StreamingFilter("analytical")

    initial = initializer.initialize(
        frames[0],
        e["q"][0],
        static,
        candidates,
    )

    filters = {
        m:VisualContactFilter(
            m,initial,initializer,e["q"][0]
        )
        for m in METHODS
    }

    rows = {
        m:[] for m in METHODS
    }

    for t in range(len(frames)):

        if t:

            candidates = detect_frame(frames[t])

            for method,filt in filters.items():

                row = filt.advance(
                    e["a"][t-1],
                    candidates,
                )

                assert np.max(
                    np.abs(filt.q-e["q"][t])
                )<=1e-6

                rows[method].append(row)

        else:

            for method,filt in filters.items():

                rows[method].append({
                    "prior_x":filt.x.copy(),
                    "prior_p":filt.p.copy(),
                    "x":filt.x.copy(),
                    "p":filt.p.copy(),
                    "visible":filt.visible.copy(),
                })

        if (
            variant=="nominal"
            and t in needed[scene]
        ):

            for method,filt in filters.items():

                snapshots[
                    (scene,t,method)
                ] = filt.snapshot()

    # Physical labels are first used here for metrics,
    # after all belief predictions have been generated.
    for method in METHODS:

        records = rows[method]

        arr = {
            k:np.stack([r[k] for r in records])
            for k in records[0]
        }

        folder = (
            OUT/"predictions"/method
            /str(scene)/variant
        )

        folder.mkdir(
            parents=True,exist_ok=True
        )

        np.savez_compressed(
            folder/"belief.npz",
            **arr,
            truth_xyz=e["x"],
            truth_mode=e["mode"],
            step=e["step"],
        )

        held = e["mode"]==1

        err = np.linalg.norm(
            arr["x"]*SCALE-e["x"],
            axis=-1,
        )*100

        prior_err = np.linalg.norm(
            arr["prior_x"]*SCALE-e["x"],
            axis=-1,
        )*100

        # Diagnostic labels only. No phase information
        # is used by any model or visual update.
        transport_or_lift = np.isin(
            e["phase"],["lift","transport"]
        )

        initially_held = held[:-1]

        local_test = (
            initially_held
            & transport_or_lift[:-1,None]
            & transport_or_lift[1:,None]
        )

        lost = ~held[1:]

        loss_score = (
            1-arr["prior_p"][1:,:,1]
        )

        replays[method].append({
            "scene":scene,
            "variant":variant,
            "err":err,
            "prior_err":prior_err,
            "held":held,
            "visible":arr["visible"],
            "p":arr["p"],
            "mode":e["mode"],
            "exit_truth":lost[initially_held],
            "exit_score":loss_score[initially_held],
            "local_exit_truth":lost[local_test],
            "local_exit_score":loss_score[local_test],
        })

        print(
            "[EPISODE]",
            scene,variant,method,
            "held_cm",
            round(float(err[held].mean()),4)
            if held.any() else None,
            "visibility",
            round(float(arr["visible"].mean()),4),
            flush=True,
        )

print("\n========== VISUAL REPLAY ==========")

for i,e in enumerate(ordered,1):

    replay(e)

    print(
        "[PROGRESS]",i,"/",len(ordered),
        flush=True,
    )

# ============================================================
# 6. VISUAL FILTER METRICS
# ============================================================

report = {}

for method,rows in replays.items():

    def join(key):
        return np.concatenate([r[key] for r in rows])

    err = join("err")
    prior_err = join("prior_err")
    held = join("held")
    visible = join("visible")
    p = join("p")
    mode = join("mode")

    occluded_held = held & ~visible

    y = join("exit_truth")
    s = join("exit_score")

    ly = join("local_exit_truth")
    ls = join("local_exit_score")

    f1 = {}

    for c in range(3):

        pred = p.argmax(-1)

        tp = ((mode==c)&(pred==c)).sum()
        fp = ((mode!=c)&(pred==c)).sum()
        fn = ((mode==c)&(pred!=c)).sum()

        denom = 2*tp+fp+fn

        f1[str(c)] = (
            float(2*tp/denom)
            if denom else None
        )

    scene_held = {}

    for scene in sorted(VAL):

        samples = [
            r["err"][r["held"]]
            for r in rows
            if r["scene"]==scene
        ]

        samples = np.concatenate(samples)

        scene_held[str(scene)] = float(
            samples.mean()
        )

    report[method] = {
        "episodes":len(rows),
        "xyz_cm":float(err.mean()),
        "held_xyz_cm":float(err[held].mean()),
        "scene_macro_held_xyz_cm":float(
            np.mean(list(scene_held.values()))
        ),
        "held_prior_xyz_cm":float(
            prior_err[held].mean()
        ),
        "occluded_held_xyz_cm":(
            float(err[occluded_held].mean())
            if occluded_held.any() else None
        ),
        "occluded_held_samples":int(
            occluded_held.sum()
        ),
        "visibility":float(visible.mean()),
        "mode_f1":f1,
        "held_brier":float(
            ((p[:,:,1]-held)**2).mean()
        ),
        "held_exit_examples":int(y.sum()),
        "held_exit_prevalence":float(y.mean()),
        "held_exit_ap":average_precision(y,s),
        "held_exit_brier":float(
            ((s-y)**2).mean()
        ),
        "lift_transport_exit_examples":int(
            ly.sum()
        ),
        "lift_transport_test_samples":len(ly),
        "lift_transport_exit_ap":(
            average_precision(ly,ls)
            if len(ly) else None
        ),
        "lift_transport_exit_brier":(
            float(((ls-ly)**2).mean())
            if len(ly) else None
        ),
        "per_scene_held_xyz_cm":scene_held,
    }

save("visual_report.json",report)

print("\n========== VISUAL FILTER RESULTS ==========")

for method,row in report.items():
    print("[FILTER]",method,json.dumps(row))

# ============================================================
# 7. VISUAL-STATE COUNTERFACTUAL PREDICTION
# ============================================================

def imagine(method,snapshot,actions):

    x = snapshot["x"].copy()
    p = snapshot["p"].copy()
    v = snapshot["v"].copy()

    size = snapshot["size"].copy()
    q = snapshot["q"].copy()

    q_initial = q.copy()

    xs,ps = [],[]

    for block in actions:

        q_next = command_update(q,block)

        # Match the trained no-action contract:
        # future commands must not encode the
        # counterfactual action sequence.
        model_q = (
            q_initial
            if method=="contact_no_action"
            else q
        )

        nx,np_ = predict(
            method,x,p,v,size,
            model_q,block,q_next,
        )

        v = nx-x
        x,p = nx,np_
        q = q_next

        xs.append(x.copy())
        ps.append(p.copy())

    return np.stack(xs),np.stack(ps)

counterfactual = {m:[] for m in METHODS}

for scene,variant,k in pairs:

    base = episodes[(scene,"nominal")]
    other = episodes[(scene,variant)]

    for method in METHODS:

        # Both branches use EXACTLY the same visual belief.
        # No future image or physical state enters imagination.
        snapshot = snapshots[(scene,k,method)]

        xa,pa = imagine(
            method,snapshot,
            base["a"][k:k+8],
        )

        xb,pb = imagine(
            method,snapshot,
            other["a"][k:k+8],
        )

        if method=="contact_no_action":

            assert np.max(
                np.abs(xa-xb)
            )<1e-6

            assert np.max(
                np.abs(pa-pb)
            )<1e-6

        for h in (1,4,8):

            actual_dx = (
                other["x"][k+h]
                -base["x"][k+h]
            )

            predicted_dx = (
                xb[h-1]-xa[h-1]
            )*SCALE

            actual_dm = (
                np.eye(3)[other["mode"][k+h]]
                -np.eye(3)[base["mode"][k+h]]
            )

            predicted_dm = pb[h-1]-pa[h-1]

            row = {
                "scene":scene,
                "variant":variant,
                "horizon":h,
                "position_effect_error_cm":float(
                    np.linalg.norm(
                        predicted_dx-actual_dx,
                        axis=-1,
                    ).mean()*100
                ),
                "actual_position_effect_cm":float(
                    np.linalg.norm(
                        actual_dx,axis=-1
                    ).mean()*100
                ),
                "predicted_position_effect_cm":float(
                    np.linalg.norm(
                        predicted_dx,axis=-1
                    ).mean()*100
                ),
                "contact_effect_error":float(
                    np.abs(
                        predicted_dm-actual_dm
                    ).mean()
                ),
                "initial_visual_xyz_error_cm":float(
                    np.linalg.norm(
                        snapshot["x"]*SCALE
                        -base["x"][k],
                        axis=-1,
                    ).mean()*100
                ),
            }

            counterfactual[method].append(row)

save(
    "counterfactual_results.json",
    counterfactual,
)

cf_summary = {}

print("\n========== VISUAL COUNTERFACTUAL RESULTS ==========")

for method,rows in counterfactual.items():

    cf_summary[method] = {}

    for h in (1,4,8):

        group = [
            r for r in rows
            if r["horizon"]==h
        ]

        assert len(group)==16

        result = {
            key:float(np.mean([
                r[key] for r in group
            ]))
            for key in (
                "position_effect_error_cm",
                "actual_position_effect_cm",
                "predicted_position_effect_cm",
                "contact_effect_error",
                "initial_visual_xyz_error_cm",
            )
        }

        cf_summary[method][str(h)] = result

        print(
            "[COUNTERFACTUAL]",
            method,h,json.dumps(result),
        )

save(
    "counterfactual_summary.json",
    cf_summary,
)

# ============================================================
# 8. DECISION METRICS
# ============================================================

print("\n========== HYBRID TRANSFER CHECK ==========")

hybrid = report["contact_hybrid"]

comparisons = {}

for baseline in (
    "analytical",
    "contact_learned",
    "mode_independent",
    "contact_no_action",
):

    b = report[baseline]

    gains = []

    for scene in sorted(VAL):

        key = str(scene)

        gains.append(
            b["per_scene_held_xyz_cm"][key]
            -hybrid["per_scene_held_xyz_cm"][key]
        )

    gains = np.asarray(gains)

    hcf = cf_summary["contact_hybrid"]["8"]
    bcf = cf_summary[baseline]["8"]

    comparisons[baseline] = {
        "held_xyz_improvement_cm":float(
            b["held_xyz_cm"]
            -hybrid["held_xyz_cm"]
        ),
        "scene_macro_held_improvement_cm":float(
            gains.mean()
        ),
        "held_xyz_scene_wins":int(
            (gains>.01).sum()
        ),
        "held_xyz_scene_losses":int(
            (gains<-.01).sum()
        ),
        "held_xyz_scene_ties":int(
            (np.abs(gains)<=.01).sum()
        ),
        "counterfactual_4s_improvement_cm":float(
            bcf["position_effect_error_cm"]
            -hcf["position_effect_error_cm"]
        ),
    }

    print(
        "[COMPARISON]",
        baseline,
        json.dumps(comparisons[baseline]),
    )

save("comparisons.json",comparisons)

save("protocol.json",{
    "dataset":str(DATA),
    "model_source":str(MODEL),
    "visual_source":str(VISUAL),
    "methods":METHODS,
    "validation_scenes":sorted(VAL),
    "episodes":24,
    "matched_pairs":16,
    "mode_fusion":MODE_FUSION,
    "xyz_fusion":FUSION,
    "reacquisition_enabled":False,
    "future_observation_during_imagination":False,
    "physical_labels_used_for_metrics_only":True,
    "recorded_initial_command_used":True,
    "development_validation":True,
    "new_training":False,
    "new_controller_rollouts":False,
})

integrity = all(
    sha(p)==digest
    for p,digest in protected.items()
)

assert integrity

camera.close()

print("\n[PASS] All RGB prefix checks")
print("[PASS] No-action counterfactual invariance")
print("[PASS] Protected inputs unchanged")
print("[NEW TRAINING RUNS] 0")
print("[NEW CONTROLLER ROLLOUTS] 0")
print("[RESULTS]",OUT)

