import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.contactwm_mpc import \
    hrwm_branch_compositional_v1 as v


ROOT = Path("experiments/contactwm_mpc/runs")

SOURCE = ROOT / "hrwm_successor_integrity_v1"

FOLDS = ROOT / "hrwm_branch_compositional_v1"

OUT = ROOT / "hrwm_boundary_belief_correction_v1"

MODES = ("endpoint", "transition")

EPOCHS = 60
BATCH = 64
WIDTH = 64
LR = 8e-4
SEED = 20261211

PERMS = torch.as_tensor(
    list(itertools.permutations(range(4))),
    dtype=torch.long
)

DEVICE = torch.device("cpu")


def write(path, obj):

    with path.open("x") as f:
        json.dump(
            obj, f,
            indent=2,
            allow_nan=False
        )


def prepare():

    audit = v.read(SOURCE / "summary.json")

    protected = dict(audit["source_hashes"])

    for path in (
        SOURCE / "summary.json",
        SOURCE / "successors.json",
        FOLDS / "protocol.json",
        Path(v.__file__),
        v.DATA / "branch_index.json",
        v.DATA / "protocol.json",
        v.CFG,
        v.PROTO
    ):
        protected[str(path)] = v.sha(path)

    assert all(
        v.sha(p) == h
        for p,h in protected.items()
    )

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(proto["reserved_seeds"])
    )

    records, trees, seq, pairs, seeds = v.load()

    assert len(seeds) == 46
    assert len(records) == 1026
    assert not set(seeds) & forbidden

    folds = [
        list(map(int, f))
        for f in v.read(
            FOLDS / "protocol.json"
        )["folds"]
    ]

    flat = sum(folds, [])

    assert len(flat) == len(set(flat)) == 46
    assert set(flat) == set(seeds)

    successor_audit = {
        int(r["id"]): r
        for r in v.read(
            SOURCE / "successors.json"
        )
    }

    ids = [
        i for i,r in enumerate(records)
        if bool(r["valid"])
    ]

    assert len(ids) == 817
    assert set(ids) == set(successor_audit)

    data = []

    for i in ids:

        r = records[i]

        x = np.asarray(
            r["x"], np.float32
        )

        y = np.asarray(
            r["y"], np.float32
        )

        g = np.asarray(
            r["g"], np.float32
        )

        z = np.asarray(
            r["z"], np.float32
        )

        physical = np.asarray(
            r["physical"], np.float32
        )

        assert x.shape == y.shape == (4,20)
        assert g.shape == z.shape == (28,)
        assert physical.shape == (4,3)

        assert np.isin(
            y[:,13], [0,1]
        ).all()

        assert all(
            np.isfinite(a).all()
            for a in (x,y,g,z,physical)
        )

        assert 0 <= int(r["a"]) < 4

        # Existing representation uses 0.1m units.
        # 1 normalized position unit = 100mm.
        xx = y[:,:3] * 100
        pp = physical * 100

        dist = np.linalg.norm(
            xx[:,None,:] - pp[None,:,:],
            axis=-1
        )

        original_error = min(
            sum(dist[j,p[j]] for j in range(4))/4
            for p in itertools.permutations(range(4))
        )

        assert abs(
            original_error
            - successor_audit[i]["mean_set_error_mm"]
        ) < 0.002, (
            "Position-unit regression failed", i
        )

        data.append(dict(
            id=i,
            seed=int(r["seed"]),
            x=x,
            y=y,
            g=g,
            z=z,
            a=int(r["a"]),
            physical=physical
        ))

    print(
        "[DATA]",len(data),
        "valid manipulation-boundary transitions",
        flush=True
    )

    print(
        "[PASS] Existing position-error regression",
        flush=True
    )

    print(
        "[PASS] Scene-disjoint folds verified",
        flush=True
    )

    print(
        "[PASS] Protected scene overlap: 0",
        flush=True
    )

    return data, folds, protected


def mlp(d,w,out):

    return nn.Sequential(
        nn.Linear(d,w),
        nn.LayerNorm(w),
        nn.SiLU(),
        nn.Linear(w,out)
    )


class BoundaryCorrection(nn.Module):

    def __init__(self, mode, w=WIDTH):

        super().__init__()

        assert mode in MODES
        self.mode = mode

        # Current state: 20 features.
        # Previous state: 20 features.
        # State change: 20 features.
        # Selected object indicator: 1 feature.

        self.node = mlp(61,w,w)

        # Global current state, previous state,
        # and change in global state.

        self.global_enc = mlp(84,w,w)

        # Object pair message:
        # two encoded nodes + relative position
        # + size-based geometric overlap proxy.

        self.edge = mlp(2*w+6,w,w)

        self.rel = mlp(2*w,w,w)

        self.scene = mlp(4*w,w,w)

        self.delta = mlp(2*w,w,3)

        # Initially reproduce ContactWM exactly.

        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self,x,g,y,z,a):

        n = len(y)

        action = F.one_hot(
            a,num_classes=4
        ).float()[...,None]

        if self.mode == "endpoint":

            old = torch.zeros_like(x)
            change = torch.zeros_like(x)

            old_global = torch.zeros_like(g)
            global_change = torch.zeros_like(g)

            action = torch.zeros_like(action)

        else:

            old = x
            change = y-x

            old_global = g
            global_change = z-g

        h = self.node(
            torch.cat([
                y,old,change,action
            ],dim=-1)
        )

        global_h = self.global_enc(
            torch.cat([
                z,old_global,global_change
            ],dim=-1)
        )

        hi = h[:,:,None,:].expand(
            -1,-1,4,-1
        )

        hj = h[:,None,:,:].expand(
            -1,4,-1,-1
        )

        relative = (
            y[:,None,:,:3]
            - y[:,:,None,:3]
        )

        overlap = (
            (
                y[:,:,None,3:6]
                + y[:,None,:,3:6]
            )/2
            - relative.abs()
        )

        message = self.edge(
            torch.cat([
                hi,hj,relative,overlap
            ],dim=-1)
        )

        mask = (
            1-torch.eye(
                4,device=y.device
            )
        )[None,:,:,None]

        h = self.rel(
            torch.cat([
                h,
                (message*mask).sum(2)/3
            ],dim=-1)
        )

        stable = y[:,:,12:13]

        assembly = (
            (h*stable).sum(1)
            / stable.sum(1).clamp_min(1)
        )

        scene = self.scene(
            torch.cat([
                h.mean(1),
                h.amax(1),
                assembly,
                global_h
            ],dim=-1)
        )

        delta = self.delta(
            torch.cat([
                h,
                scene[:,None,:].expand(
                    -1,4,-1
                )
            ],dim=-1)
        )

        invisible = (
            y[:,:,13:14] < .5
        )

        # Hard preservation of visible positions.
        # No learned modification of visible objects.

        corrected = torch.where(
            invisible,
            y[:,:,:3]+delta,
            y[:,:,:3]
        )

        return corrected


def make_batch(data, ids):

    keys = (
        "x","g","y","z",
        "a","physical"
    )

    return {
        k:torch.as_tensor(
            np.stack([
                data[i][k] for i in ids
            ]),
            dtype=(
                torch.long if k=="a"
                else torch.float32
            ),
            device=DEVICE
        )
        for k in keys
    }


def forward(model,b):

    return model(
        b["x"],b["g"],
        b["y"],b["z"],b["a"]
    )


def assignment_errors(pred,target):

    # One-to-one physical position-set matching.
    # Unlike Chamfer matching, every target is used
    # exactly once.

    p = PERMS.to(pred.device)

    targets = target[:,p,:]

    distances = torch.linalg.vector_norm(
        pred[:,None,:,:]-targets,
        dim=-1
    )

    chosen = distances.sum(-1).argmin(-1)

    return distances[
        torch.arange(
            len(pred),device=pred.device
        ),
        chosen
    ]


def objective(pred,b):

    err = assignment_errors(
        pred,b["physical"]
    )

    # All-object set loss.
    # Physical positions appear only as targets.

    return F.smooth_l1_loss(
        err,
        torch.zeros_like(err),
        beta=.1
    )


def fit(data,train,mode,fold):

    torch.manual_seed(SEED+fold)

    rng = np.random.default_rng(
        SEED+fold
    )

    model = BoundaryCorrection(mode).to(DEVICE)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )

    train_ids = [
        i for i,r in enumerate(data)
        if r["seed"] in train
    ]

    # Fully visible endpoints require no correction.
    # Keep them in evaluation but exclude them from
    # optimizer batches because their gradients are zero.

    active = [
        i for i in train_ids
        if np.any(data[i]["y"][:,13]<.5)
    ]

    assert active

    b = make_batch(data,active[:BATCH])

    with torch.no_grad():

        out = forward(model,b)

        assert torch.equal(
            out,b["y"][:,:,:3]
        )

    print(
        "[PASS] Zero-initialized correction",
        fold,mode,
        flush=True
    )

    for ep in range(EPOCHS):

        model.train()
        losses = []

        shuffled = rng.permutation(active)

        for start in range(
            0,len(shuffled),BATCH
        ):

            ids = shuffled[
                start:start+BATCH
            ]

            b = make_batch(data,ids)

            pred = forward(model,b)

            assert torch.isfinite(pred).all()

            loss = objective(pred,b)

            assert torch.isfinite(loss)

            opt.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),5
            )

            opt.step()

            losses.append(float(loss.detach()))

        if ep==0 or (ep+1)%10==0:

            print(
                "[EPOCH]",
                fold,mode,ep+1,
                "loss",
                round(float(np.mean(losses)),6),
                flush=True
            )

    print(
        "[TRAIN]",fold,mode,
        "scenes",len(train),
        "records",len(train_ids),
        "correction_examples",len(active),
        flush=True
    )

    return model.eval()


def evaluate(data,held,model=None):

    rows = []

    ids = [
        i for i,r in enumerate(data)
        if r["seed"] in held
    ]

    with torch.no_grad():

        for start in range(0,len(ids),BATCH):

            batch_ids = ids[start:start+BATCH]
            b = make_batch(data,batch_ids)

            pred = (
                b["y"][:,:,:3]
                if model is None
                else forward(model,b)
            )

            visible = b["y"][:,:,13]>.5

            assert torch.equal(
                pred[visible],
                b["y"][:,:,:3][visible]
            ), "Visible positions changed"

            errors = assignment_errors(
                pred,b["physical"]
            ).cpu().numpy()*100

            motion = torch.linalg.vector_norm(
                pred-b["y"][:,:,:3],
                dim=-1
            ).cpu().numpy()*100

            predicted = (
                pred.cpu().numpy()*100
            )

            visibility = visible.cpu().numpy()

            for j,i in enumerate(batch_ids):

                r = data[i]
                e = errors[j]
                vis = visibility[j]

                invisible = ~vis

                rows.append(dict(
                    id=r["id"],
                    seed=r["seed"],
                    invisible_count=int(
                        invisible.sum()
                    ),
                    all_mm=float(e.mean()),
                    max_mm=float(e.max()),
                    invisible_mm=(
                        float(e[invisible].mean())
                        if invisible.any()
                        else None
                    ),
                    visible_mm=(
                        float(e[vis].mean())
                        if vis.any()
                        else None
                    ),
                    invisible_correction_mm=(
                        float(motion[j,invisible].mean())
                        if invisible.any()
                        else None
                    ),
                    max_visible_correction_mm=(
                        float(motion[j,vis].max())
                        if vis.any()
                        else 0.
                    ),
                    corrected_xyz_mm=(
                        predicted[j].tolist()
                    )
                ))

    return rows


def scene_means(rows,key):

    grouped = defaultdict(list)

    for r in rows:

        if r[key] is not None:

            grouped[r["seed"]].append(
                r[key]
            )

    return {
        s:float(np.mean(values))
        for s,values in grouped.items()
    }


def compare(left,right,key):

    a = scene_means(left,key)
    b = scene_means(right,key)

    assert set(a)==set(b)

    seeds = sorted(a)

    d = np.asarray([
        a[s]-b[s] for s in seeds
    ])

    rng = np.random.default_rng(SEED)

    boot = d[
        rng.integers(
            len(d),
            size=(20000,len(d))
        )
    ].mean(1)

    return dict(
        left=float(np.mean([
            a[s] for s in seeds
        ])),
        right=float(np.mean([
            b[s] for s in seeds
        ])),
        delta=float(d.mean()),
        ci95=np.quantile(
            boot,[.025,.975]
        ).tolist(),
        scenes=len(seeds),
        improved=int((d<0).sum()),
        harmed=int((d>0).sum())
    )


def summarize(rows):

    result = {}

    for key in (
        "all_mm",
        "max_mm",
        "invisible_mm",
        "visible_mm",
        "invisible_correction_mm"
    ):

        a = scene_means(rows,key)

        result[key] = (
            float(np.mean(list(a.values())))
            if a else None
        )

    result.update(
        transitions=len(rows),
        scenes=len({
            r["seed"] for r in rows
        }),
        invisible_transitions=sum(
            r["invisible_count"]>0
            for r in rows
        ),
        max_visible_correction_mm=max(
            r["max_visible_correction_mm"]
            for r in rows
        )
    )

    return result


def main():

    torch.set_num_threads(2)

    assert not OUT.exists()

    data,folds,protected = prepare()

    OUT.mkdir(parents=True,exist_ok=False)

    write(OUT/"protocol.json",dict(
        modes=list(MODES),
        folds=folds,
        epochs=EPOCHS,
        batch_size=BATCH,
        width=WIDTH,
        seed=SEED,
        learning_rate=LR,
        device=str(DEVICE),
        position_unit_mm=100,
        script_sha256=v.sha(__file__),
        source_hashes=protected,
        training_scope="development_only",
        frozen_contactwm=True,
        visible_position_hard_constraint=True,
        target="physical_position_set",
        matching="one_to_one_minimum_distance",
        simulator_runs=0
    ))

    rows = {
        "frozen":[],
        "endpoint":[],
        "transition":[]
    }

    seeds = {
        r["seed"] for r in data
    }

    for fold,hold in enumerate(folds):

        held = set(hold)
        train = seeds-held

        assert not train&held

        base = evaluate(data,held)

        rows["frozen"].extend(base)

        for mode in MODES:

            model = fit(
                data,train,mode,fold
            )

            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    mode=mode,
                    width=WIDTH,
                    fold=fold,
                    training_seeds=sorted(train),
                    heldout_seeds=sorted(held)
                ),
                OUT/f"fold{fold}_{mode}.pt"
            )

            corrected = evaluate(
                data,held,model
            )

            rows[mode].extend(corrected)

            assert len(corrected)==len(base)

            assert {
                r["id"] for r in corrected
            } == {
                r["id"] for r in base
            }

            print(
                "[FOLD RESULT]",
                fold,mode,
                json.dumps(
                    summarize(corrected)
                ),
                flush=True
            )

        print(
            "[PASS FOLD]",fold,
            "train",len(train),
            "held",len(held),
            flush=True
        )

    for mode,rs in rows.items():

        assert len(rs)==817

        assert len({
            r["id"] for r in rs
        })==817

        assert max(
            r["max_visible_correction_mm"]
            for r in rs
        )==0

    summaries = {
        mode:summarize(rs)
        for mode,rs in rows.items()
    }

    print(
        "\n========== BELIEF CORRECTION RESULTS =========="
    )

    for mode,value in summaries.items():

        print(
            mode,
            json.dumps(value,indent=2)
        )

    comparisons = {}

    for left,right in (
        ("endpoint","frozen"),
        ("transition","frozen"),
        ("transition","endpoint")
    ):

        key = f"{left}_vs_{right}"

        comparisons[key] = {
            m:compare(
                rows[left],rows[right],m
            )
            for m in (
                "all_mm",
                "max_mm",
                "invisible_mm",
                "visible_mm"
            )
        }

        print(
            "\n[PAIRED]",
            key,
            json.dumps(
                comparisons[key],
                indent=2
            )
        )

    # Fully visible versus occluded-state retention.

    strata = {}

    print(
        "\n========== OCCLUSION STRATA =========="
    )

    for n in range(5):

        selected = {
            mode:[
                r for r in rs
                if r["invisible_count"]==n
            ]
            for mode,rs in rows.items()
        }

        if not selected["frozen"]:
            continue

        strata[str(n)] = {
            mode:summarize(rs)
            for mode,rs in selected.items()
        }

        print(
            "invisible_objects",n,
            json.dumps(
                strata[str(n)]
            )
        )

    print(
        "\n========== COMPONENT ACCEPTANCE =========="
    )

    gates = {}

    for mode in MODES:

        c = comparisons[
            f"{mode}_vs_frozen"
        ]

        gates[mode] = dict(
            invisible_improvement=(
                c["invisible_mm"]["ci95"][1]<0
            ),
            total_improvement=(
                c["all_mm"]["ci95"][1]<0
            ),
            maximum_error_not_increased=(
                c["max_mm"]["delta"]<=0
            ),
            visible_positions_exact=True
        )

        gates[mode]["component_pass"] = all(
            gates[mode].values()
        )

        print(
            mode,
            json.dumps(gates[mode])
        )

    context_effect = comparisons[
        "transition_vs_endpoint"
    ]["invisible_mm"]

    print(
        "[TRANSITION CONTEXT CONTRIBUTION]",
        json.dumps(context_effect)
    )

    assert all(
        v.sha(p)==h
        for p,h in protected.items()
    )

    write(OUT/"rows.json",rows)

    write(OUT/"summary.json",dict(
        results=summaries,
        paired_comparisons=comparisons,
        occlusion_strata=strata,
        component_gates=gates,
        transition_context_effect=context_effect,
        training_runs=8,
        simulator_runs=0,
        protected_scene_overlap=0,
        existing_artifacts_unchanged=True,
        limitations=[
            "Reused development scenes with scene-disjoint cross-fitting.",
            "Pointwise scene-bootstrap intervals conditional on fitted models.",
            "Physical supervision uses unordered position sets.",
            "Position matching is not certified persistent object identity.",
            "Visible coordinates are unchanged, but matching can change assigned error.",
            "The correction operates after executing a manipulation.",
            "The correction does not yet modify assembly membership or contact probabilities.",
            "No imagined successor or live controller integration.",
            "No demonstrated improvement in stacking performance yet."
        ]
    ))

    print(
        "\n========== COMPLETE =========="
    )

    print("[PASS] Visible positions unchanged")
    print("[PASS] Existing artifacts unchanged")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Protected scene overlap: 0")

    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":
    main()
