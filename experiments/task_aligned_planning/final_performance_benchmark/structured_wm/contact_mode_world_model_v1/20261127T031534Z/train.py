from pathlib import Path
import json
import re
import hashlib
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "contact_mode_dataset_v2" / "20261127T030109Z"

SEED = 2027
EPOCHS = 18
BATCH = 256
HORIZON = 4
SCALE = .10

TRAIN = {
    80832,84155,85256,89989,82017,82862,
    82342,88432,89639,89906,86641,83005,
    87691,85082,89442,80539,82989,87581,
    87087,80625,81820,89865,81152,87813
}

VAL = {
    82746,87982,84401,85377,
    86049,89127,85990,84674
}

VARIANTS = (
    "nominal",
    "suppressed_closure",
    "lift_opening",
    "transport_opening",
    "lowering_perturbation",
)

METHODS = (
    "contact_hybrid",
    "contact_learned",
    "mode_independent",
    "contact_no_action",
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("[DEVICE]", DEVICE, flush=True)

assert TRAIN.isdisjoint(VAL)
assert DATA.is_dir(), DATA

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()

# ============================================================
# 1. DATA CONTRACT
# ============================================================

def read_key(d, names):
    for name in names:
        if name in d.files:
            return np.asarray(d[name])
    raise KeyError({
        "required_one_of": names,
        "available": d.files,
    })

def read_aligned(d, names, tick_names, steps):
    for name in names:
        if name in d.files:
            a = np.asarray(d[name])
            if len(a) == len(steps):
                return a

    a = read_key(d, tick_names)

    ts = read_key(
        d,
        ("tick_step", "tick_steps", "control_steps")
    ).reshape(-1)

    assert len(ts) == len(a)

    idx = np.searchsorted(ts, steps)

    assert np.all(idx < len(ts))
    assert np.array_equal(ts[idx], steps)

    return a[idx]

archives = []

for p in sorted(DATA.rglob("*.npz")):
    with np.load(p, allow_pickle=False) as d:
        if (
            "actions" in d.files
            or "block_actions" in d.files
            or "executed_actions" in d.files
        ):
            archives.append(p)

assert len(archives) == 96, (
    "Expected exactly 96 trajectory archives",
    len(archives),
)

protected = {str(p): sha(p) for p in archives}

episodes = []

print("\n========== ARCHIVE SCHEMA ==========")

for path in archives:

    scene_matches = set(
        int(x) for x in re.findall(
            r"(?<!\d)\d{5}(?!\d)",
            str(path.relative_to(DATA))
        )
    ) & (TRAIN | VAL)

    assert len(scene_matches) == 1, path
    scene = next(iter(scene_matches))

    variants = [
        v for v in VARIANTS
        if v in str(path.relative_to(DATA))
    ]

    assert len(variants) == 1, path
    variant = variants[0]

    with np.load(path, allow_pickle=False) as d:

        if not episodes:
            print("[FIRST ARCHIVE]", path)
            print("[KEYS]", d.files)

        step = read_key(
            d,
            (
                "step",
                "steps",
                "rgb_steps",
                "observation_steps",
            )
        ).reshape(-1).astype(np.int64)

        n = len(step)

        assert step[0] == 0
        assert np.all(np.diff(step) == 5)

        pose = read_aligned(
            d,
            ("object_pose",),
            ("tick_object_pose",),
            step,
        )

        mode = read_aligned(
            d,
            ("contact_mode", "contact_modes"),
            ("tick_contact_mode", "tick_contact_modes"),
            step,
        )

        q = read_aligned(
            d,
            ("commanded_targets", "targets"),
            ("tick_commanded_targets", "tick_targets"),
            step,
        )

        bounds = read_aligned(
            d,
            ("object_bounds",),
            ("tick_object_bounds",),
            step,
        )

        a = read_key(
            d,
            (
                "actions",
                "block_actions",
                "executed_actions",
            )
        )

        assert pose.shape == (n,4,7), pose.shape
        assert mode.shape == (n,4), mode.shape
        assert q.shape == (n,25), q.shape
        assert bounds.shape == (n,4,2,3), bounds.shape

        assert a.shape in (
            (n-1,5,25),
            (n,5,25),
        ), a.shape

        assert np.isin(mode, [0,1,2]).all()

        # Validate contact labels when corresponding
        # physical fields are available.
        if "held" in d.files:
            held = np.asarray(d["held"])
            if held.shape == mode.shape:
                assert np.array_equal(
                    held.astype(bool), mode == 1
                ), "Held/contact-mode mismatch"

        a = a[:n-1].astype(np.float32)

        assert np.isfinite(a).all()
        assert np.max(np.abs(a)) <= 1.00001
        assert np.isfinite(pose).all()
        assert np.isfinite(q).all()

        x = pose[:,:,:3].astype(np.float32)/SCALE

        # Geometry available at episode initialization.
        # No future geometry is supplied to the model.
        size = (
            bounds[0,:,1] - bounds[0,:,0]
        ).astype(np.float32)/SCALE

        assert (size > 0).all()

        episodes.append({
            "scene": scene,
            "variant": variant,
            "split": "train" if scene in TRAIN else "val",
            "x": x,
            "mode": mode.astype(np.int64),
            "q": q.astype(np.float32),
            "a": a.reshape(n-1,125),
            "size": size,
            "step": step,
        })

train = [e for e in episodes if e["split"] == "train"]
val = [e for e in episodes if e["split"] == "val"]

assert len(train) == 72
assert len(val) == 24

assert {e["scene"] for e in train} == TRAIN
assert {e["scene"] for e in val} == VAL

assert len({
    (e["scene"],e["variant"]) for e in episodes
}) == 96

assert sum(len(e["a"]) for e in episodes) == 30644

q_train = np.concatenate([e["q"] for e in train])

QMEAN = torch.tensor(
    q_train.mean(0), device=DEVICE
)

QSTD = torch.tensor(
    np.maximum(q_train.std(0), .01),
    device=DEVICE
)

for name, group in (("train",train),("val",val)):
    matrix = np.zeros((3,3),dtype=np.int64)

    for e in group:
        np.add.at(
            matrix,
            (
                e["mode"][:-1].ravel(),
                e["mode"][1:].ravel()
            ),
            1,
        )

    print("[MODE TRANSITIONS]",name)
    print(matrix)

print("[PASS] All 96 archives validated")
print("[PASS] Scene-disjoint splits")
print("[PASS] Action-block alignment")

write_json(OUT/"protocol.json",{
    "dataset": str(DATA),
    "train_scenes": sorted(TRAIN),
    "validation_scenes": sorted(VAL),
    "methods": METHODS,
    "epochs": EPOCHS,
    "batch_size": BATCH,
    "training_horizon": HORIZON,
    "mode_definition": {
        "0": "supported",
        "1": "held",
        "2": "neither",
    },
    "physical_state_supervision": True,
    "visual_deployment_claim": False,
    "command_inputs": (
        "Recorded command trajectory reconstructed "
        "from executed actions by the validated collector"
    ),
})

# ============================================================
# 2. RECURRENT TRAINING WINDOWS
# ============================================================

def pack(spec, h):
    result = {
        k: [] for k in (
            "x","mode","q","a","v","size","scene"
        )
    }

    for e, starts in spec:
        starts = np.asarray(starts,dtype=np.int64)

        if not len(starts):
            continue

        idx = starts[:,None]+np.arange(h+1)[None]

        assert idx.max() < len(e["x"])

        previous = np.maximum(starts-1,0)

        result["x"].append(e["x"][idx])
        result["mode"].append(e["mode"][idx])
        result["q"].append(e["q"][idx])
        result["a"].append(e["a"][idx[:,:-1]])

        result["v"].append(
            e["x"][starts]-e["x"][previous]
        )

        result["size"].append(
            np.repeat(e["size"][None],len(starts),axis=0)
        )

        result["scene"].append(
            np.full(len(starts),e["scene"])
        )

    return {
        k: torch.from_numpy(np.concatenate(v))
        for k,v in result.items()
    }

def windows(group,h,stride=1):
    return pack([
        (e,np.arange(0,len(e["x"])-h,stride))
        for e in group
    ],h)

def get_batch(data,idx):
    return {
        k: v[idx].to(DEVICE)
        for k,v in data.items()
    }

training = windows(train,HORIZON)

validation = {
    h: windows(val,h)
    for h in (1,4,8)
}

print("[TRAIN WINDOWS]",len(training["x"]))

# ============================================================
# 3. CONTACT-CONDITIONED WORLD MODEL
# ============================================================

class ContactWorldModel(nn.Module):

    def __init__(self,method):
        super().__init__()

        self.method = method

        self.encoder = nn.Sequential(
            nn.Linear(12,64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64,64),
            nn.SiLU(),
        )

        self.trunk = nn.Sequential(
            nn.Linear(128+25+125+3,192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192,192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )

        # 3 current modes x 3 successor modes
        self.transition_head = nn.Linear(192,9)

        # Three mode-conditioned XYZ displacements
        self.motion_head = nn.Linear(192,9)

        nn.init.zeros_(self.motion_head.weight)
        nn.init.zeros_(self.motion_head.bias)

    def forward(self,x,p,v,size,q,a,delta):

        local = self.encoder(
            torch.cat([x,p,v,size],dim=-1)
        )

        context = local.mean(1,keepdim=True).expand(
            -1,4,-1
        )

        if self.method == "contact_no_action":
            a = torch.zeros_like(a)
            delta = torch.zeros_like(delta)

        command = (q-QMEAN)/QSTD

        u = torch.cat([command,a,delta],dim=-1)
        u = u[:,None].expand(-1,4,-1)

        h = self.trunk(
            torch.cat([local,context,u],dim=-1)
        )

        transition = self.transition_head(h).reshape(
            -1,4,3,3
        ).softmax(-1)

        next_p = torch.einsum(
            "boi,boij->boj",p,transition
        )

        residual = self.motion_head(h).reshape(
            -1,4,3,3
        )

        if self.method == "mode_independent":
            motion = residual[:,:,:1].expand(-1,-1,3,-1)
        elif self.method in (
            "contact_hybrid",
            "contact_no_action",
        ):
            anchor = torch.zeros_like(residual)
            anchor[:,:,1,:] = delta[:,None,:]
            motion = anchor+residual
        else:
            motion = residual

        expert_positions = x[:,:,None,:]+motion

        next_x = (
            next_p[:,:,:,None]*expert_positions
        ).sum(2)

        return next_x,next_p,expert_positions

# ============================================================
# 4. MULTI-STEP ROLLOUT AND LOSS
# ============================================================

def rollout(model,method,b,h,training_loss=False):

    x = b["x"][:,0]
    p = F.one_hot(
        b["mode"][:,0],3
    ).float()

    v = b["v"]

    predictions_x = []
    predictions_p = []
    losses = []

    for t in range(h):

        q = b["q"][:,t]

        delta = (
            b["q"][:,t+1,:3]
            -b["q"][:,t,:3]
        )/SCALE

        if method == "contact_no_action":
            # Do not supply future command progression
            # as an indirect action input.
            q = b["q"][:,0]

        if method == "analytical":
            nx = x+p[:,:,1,None]*delta[:,None,:]
            np_ = p
            experts = None
        else:
            nx,np_,experts = model(
                x,p,v,b["size"],q,b["a"][:,t],delta
            )

        if training_loss:

            target_x = b["x"][:,t+1]
            target_m = b["mode"][:,t+1]
            old_m = b["mode"][:,t]

            changed = target_m != old_m

            held_loss = (
                (old_m == 1) & (target_m != 1)
            )

            weight = (
                1.
                +3.*changed.float()
                +3.*held_loss.float()
            )

            nll = -torch.log(
                np_.gather(
                    -1,target_m[...,None]
                ).squeeze(-1).clamp_min(1e-7)
            )

            contact_loss = (
                weight*nll
            ).mean()

            position_loss = F.smooth_l1_loss(
                nx,target_x,beta=.05
            )

            selected_expert = experts.gather(
                2,
                target_m[:,:,None,None].expand(
                    -1,-1,1,3
                )
            ).squeeze(2)

            expert_loss = F.smooth_l1_loss(
                selected_expert,target_x,beta=.05
            )

            losses.append(
                position_loss
                +.3*contact_loss
                +.5*expert_loss
            )

        predictions_x.append(nx)
        predictions_p.append(np_)

        v = nx-x
        x,p = nx,np_

    result = (
        torch.stack(predictions_x,dim=1),
        torch.stack(predictions_p,dim=1),
    )

    if training_loss:
        return result,torch.stack(losses).mean()

    return result

# ============================================================
# 5. EVALUATION
# ============================================================

def average_precision(y,s):

    y = np.asarray(y,dtype=bool)
    s = np.asarray(s)

    if not y.sum():
        return None

    order = np.argsort(-s,kind="stable")

    y,s = y[order],s[order]

    # Evaluate at distinct probability thresholds,
    # avoiding arbitrary ordering of tied predictions.
    end = np.flatnonzero(
        np.r_[s[1:] != s[:-1],True]
    )

    tp = np.cumsum(y)[end]
    recall = tp/y.sum()
    precision = tp/(end+1)

    return float(np.sum(
        np.diff(np.r_[0.,recall])*precision
    ))

def macro_f1(y,p):

    result = {}

    for c in range(3):
        tp = ((y==c)&(p==c)).sum()
        fp = ((y!=c)&(p==c)).sum()
        fn = ((y==c)&(p!=c)).sum()

        denom = 2*tp+fp+fn

        result[str(c)] = (
            float(2*tp/denom) if denom else None
        )

    return result

@torch.inference_mode()
def evaluate(model,method,data,h):

    if model is not None:
        model.eval()

    xs,ps = [],[]

    for start in range(0,len(data["x"]),BATCH):

        b = get_batch(
            data,slice(start,start+BATCH)
        )

        x,p = rollout(model,method,b,h)

        xs.append(x[:,-1].cpu().numpy())
        ps.append(p[:,-1].cpu().numpy())

    x = np.concatenate(xs)
    p = np.concatenate(ps)

    truth = data["x"][:,h].numpy()
    mode = data["mode"][:,h].numpy()
    initial_mode = data["mode"][:,0].numpy()

    error = (
        np.linalg.norm(x-truth,axis=-1)
        *SCALE*100
    )

    held = mode == 1

    initially_held = initial_mode == 1

    loss_truth = (
        mode[initially_held] != 1
    )

    loss_score = (
        1-p[:,:,1][initially_held]
    )

    onehot = np.eye(3)[mode]

    mode_nll = -np.log(
        np.take_along_axis(
            p,mode[...,None],axis=-1
        ).clip(1e-7,1)
    ).mean()

    f1 = macro_f1(mode,p.argmax(-1))

    scene = data["scene"].numpy()

    per_scene = {
        str(s): float(error[scene==s].mean())
        for s in np.unique(scene)
    }

    return {
        "horizon_blocks":h,
        "windows":len(x),
        "xyz_error_cm":float(error.mean()),
        "scene_macro_xyz_error_cm":float(
            np.mean(list(per_scene.values()))
        ),
        "held_xyz_error_cm":float(error[held].mean()),
        "mode_f1":f1,
        "mode_macro_f1":float(
            np.mean([z for z in f1.values() if z is not None])
        ),
        "mode_nll":float(mode_nll),
        "mode_brier":float(
            ((p-onehot)**2).sum(-1).mean()
        ),
        "held_endpoint_exit_examples":int(loss_truth.sum()),
        "held_endpoint_exit_prevalence":float(
            loss_truth.mean()
        ),
        "held_endpoint_exit_ap":average_precision(
            loss_truth,loss_score
        ),
        "held_endpoint_exit_brier":float(
            ((loss_score-loss_truth)**2).mean()
        ),
        "per_scene_xyz_error_cm":per_scene,
    }

# ============================================================
# 6. TRAIN ALL MATCHED MODELS
# ============================================================

reports = {}
trained = {}

for method in METHODS:

    print("\n========== TRAIN",method,"==========")

    seed_all()

    model = ContactWorldModel(method).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    best_score = float("inf")
    best_path = OUT/f"{method}.pt"

    history = []

    for epoch in range(1,EPOCHS+1):

        model.train()

        order = torch.randperm(len(training["x"]))
        epoch_losses = []

        for idx in order.split(BATCH):

            b = get_batch(training,idx)

            _,loss = rollout(
                model,method,b,HORIZON,
                training_loss=True
            )

            assert torch.isfinite(loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),1.
            )

            optimizer.step()

            epoch_losses.append(float(loss.detach()))

        metrics = evaluate(
            model,method,validation[4],4
        )

        # Same development selection rule for all models.
        score = (
            metrics["held_xyz_error_cm"]
            +metrics["xyz_error_cm"]
            +2*metrics["mode_nll"]
        )

        row = {
            "epoch":epoch,
            "training_loss":float(np.mean(epoch_losses)),
            "validation_score":score,
            "validation":metrics,
        }

        history.append(row)

        print(
            "[EPOCH]",
            method,
            epoch,
            "loss",round(row["training_loss"],5),
            "xyz_cm",round(metrics["xyz_error_cm"],4),
            "held_cm",round(metrics["held_xyz_error_cm"],4),
            "mode_f1",round(metrics["mode_macro_f1"],4),
            "exit_ap",metrics["held_endpoint_exit_ap"],
            flush=True,
        )

        if score < best_score:

            best_score = score

            torch.save({
                "method":method,
                "epoch":epoch,
                "model":model.state_dict(),
                "q_mean":QMEAN.cpu(),
                "q_std":QSTD.cpu(),
                "position_scale":SCALE,
            },best_path)

        write_json(
            OUT/f"{method}_history.json",history
        )

    checkpoint = torch.load(
        best_path,map_location=DEVICE
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    trained[method] = model

    reports[method] = {
        str(h):evaluate(
            model,method,validation[h],h
        )
        for h in (1,4,8)
    }

    write_json(OUT/"report.json",reports)

reports["analytical"] = {
    str(h):evaluate(
        None,"analytical",validation[h],h
    )
    for h in (1,4,8)
}

write_json(OUT/"report.json",reports)

# ============================================================
# 7. SAME-STATE COUNTERFACTUAL EVALUATION
# ============================================================

lookup = {
    (e["scene"],e["variant"]):e for e in val
}

pairs = []

for e in val:

    if e["variant"] == "nominal":
        continue

    base = lookup[(e["scene"],"nominal")]

    n = min(len(base["a"]),len(e["a"]))

    difference = np.max(
        np.abs(base["a"][:n]-e["a"][:n]),
        axis=1
    )

    changed = np.flatnonzero(difference>1e-7)

    assert len(changed), (
        "No changed action block",e["scene"],e["variant"]
    )

    k = int(changed[0])

    assert np.allclose(
        base["x"][k],e["x"][k],atol=1e-6,rtol=0
    )

    assert np.array_equal(
        base["mode"][k],e["mode"][k]
    )

    assert np.allclose(
        base["q"][k],e["q"][k],atol=1e-6,rtol=0
    )

    if k:
        assert np.allclose(
            base["x"][k-1],e["x"][k-1],
            atol=1e-6,rtol=0
        )

    assert np.array_equal(
        base["size"],e["size"]
    )

    assert k+8 < min(
        len(base["x"]),len(e["x"])
    )

    pairs.append((base,e,k))

assert len(pairs)==16

print("[PASS] 16 matched counterfactual starts")

counterfactual = {}

with torch.inference_mode():

    for method in (*METHODS,"analytical"):

        model = trained.get(method)
        rows = []

        for base,e,k in pairs:

            data = pack([
                (base,[k]),
                (e,[k]),
            ],8)

            b = get_batch(data,slice(None))

            x,p = rollout(model,method,b,8)

            x,p = x.cpu().numpy(),p.cpu().numpy()

            for h in (1,4,8):

                actual_dx = (
                    e["x"][k+h]-base["x"][k+h]
                )

                predicted_dx = x[1,h-1]-x[0,h-1]

                actual_dm = (
                    np.eye(3)[e["mode"][k+h]]
                    -np.eye(3)[base["mode"][k+h]]
                )

                predicted_dm = p[1,h-1]-p[0,h-1]

                rows.append({
                    "scene":e["scene"],
                    "variant":e["variant"],
                    "horizon":h,
                    "position_effect_error_cm":float(
                        np.linalg.norm(
                            predicted_dx-actual_dx,axis=-1
                        ).mean()*SCALE*100
                    ),
                    "actual_position_effect_cm":float(
                        np.linalg.norm(
                            actual_dx,axis=-1
                        ).mean()*SCALE*100
                    ),
                    "predicted_position_effect_cm":float(
                        np.linalg.norm(
                            predicted_dx,axis=-1
                        ).mean()*SCALE*100
                    ),
                    "contact_effect_error":float(
                        np.abs(
                            predicted_dm-actual_dm
                        ).mean()
                    ),
                    "predicted_contact_effect":float(
                        np.abs(predicted_dm).mean()
                    ),
                    "actual_contact_effect":float(
                        np.abs(actual_dm).mean()
                    ),
                })

        counterfactual[method] = rows

write_json(
    OUT/"counterfactual_results.json",
    counterfactual
)

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n========== FINAL MODEL COMPARISON ==========")

for method,metrics in reports.items():
    print("\n[METHOD]",method)

    for h in (1,4,8):

        m = metrics[str(h)]

        print(
            "[ROLLOUT]",
            h,
            "xyz_cm",round(m["xyz_error_cm"],4),
            "held_cm",round(m["held_xyz_error_cm"],4),
            "mode_f1",round(m["mode_macro_f1"],4),
            "exit_AP",m["held_endpoint_exit_ap"],
            "exit_Brier",round(
                m["held_endpoint_exit_brier"],5
            ),
        )

cf_summary = {}

print("\n========== COUNTERFACTUAL COMPARISON ==========")

for method,rows in counterfactual.items():

    cf_summary[method] = {}

    for h in (1,4,8):

        selected = [
            r for r in rows if r["horizon"]==h
        ]

        summary = {
            k:float(np.mean([r[k] for r in selected]))
            for k in (
                "position_effect_error_cm",
                "actual_position_effect_cm",
                "predicted_position_effect_cm",
                "contact_effect_error",
                "predicted_contact_effect",
                "actual_contact_effect",
            )
        }

        cf_summary[method][str(h)] = summary

        print(
            "[COUNTERFACTUAL]",
            method,h,json.dumps(summary)
        )

write_json(
    OUT/"counterfactual_summary.json",
    cf_summary
)

integrity = all(
    sha(Path(p))==digest
    for p,digest in protected.items()
)

assert integrity

print("\n[PASS] Original trajectory archives unchanged")
print("[TRAINED MODELS]",len(trained))
print("[NEW SIMULATOR ROLLOUTS] 0")
print("[RESULTS]",OUT)

