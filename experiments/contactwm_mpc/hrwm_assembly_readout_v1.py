"""
Assembly-state readout on top of frozen ContactWM
and frozen boundary position correction models.

No changes to controller, fine-scale dynamics,
hierarchical models, or existing checkpoints.
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hrwm_branch_compositional_v1 as v
from . import hrwm_boundary_belief_correction_v1 as bc

ROOT = Path("experiments/contactwm_mpc/runs")
SOURCE = ROOT / "hrwm_boundary_belief_correction_v1"
OUT = ROOT / "hrwm_assembly_readout_v1"

MODES = ("raw", "endpoint", "transition")
EPOCHS = 60
BATCH = 64
WIDTH = 64
SEED = 20261211
DEV = torch.device("cpu")


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def mlp(d, w, out):
    return nn.Sequential(
        nn.Linear(d,w),
        nn.LayerNorm(w),
        nn.SiLU(),
        nn.Linear(w,out)
    )


class AssemblyReadout(nn.Module):

    def __init__(self, w=WIDTH):
        super().__init__()

        # Existing 20-dimensional object belief,
        # plus corrected xyz and displacement.
        self.node = mlp(26,w,w)

        # Pairwise geometry derived from the
        # supplied position representation.
        self.edge = mlp(2*w+6,w,w)

        self.rel = mlp(2*w,w,w)
        self.global_enc = mlp(28,w,w)

        self.head = nn.Sequential(
            nn.Linear(4*w,w),
            nn.LayerNorm(w),
            nn.SiLU(),
            nn.Linear(w,5)
        )

    def forward(self, y, z, pos):

        h = self.node(torch.cat([
            y,
            pos,
            pos-y[:,:,:3]
        ],dim=-1))

        hi = h[:,:,None,:].expand(-1,-1,4,-1)
        hj = h[:,None,:,:].expand(-1,4,-1,-1)

        relative = (
            pos[:,None,:,:]
            - pos[:,:,None,:]
        )

        overlap = (
            (
                y[:,:,None,3:6]
                + y[:,None,:,3:6]
            )/2
            - relative.abs()
        )

        messages = self.edge(torch.cat([
            hi,hj,relative,overlap
        ],dim=-1))

        mask = (
            1-torch.eye(4,device=y.device)
        )[None,:,:,None]

        h = self.rel(torch.cat([
            h,
            (messages*mask).sum(2)/3
        ],dim=-1))

        stable = y[:,:,12:13]

        assembly = (
            (h*stable).sum(1)
            / stable.sum(1).clamp_min(1)
        )

        return self.head(torch.cat([
            h.mean(1),
            h.amax(1),
            assembly,
            self.global_enc(z)
        ],dim=-1))


def prepare():

    source_summary = v.read(SOURCE/"summary.json")
    protocol = v.read(SOURCE/"protocol.json")

    assert source_summary["component_gates"][
        "transition"
    ]["component_pass"]

    assert source_summary["component_gates"][
        "endpoint"
    ]["component_pass"]

    protected = dict(protocol["source_hashes"])

    for p in SOURCE.iterdir():
        if p.is_file():
            protected[str(p)] = v.sha(p)

    for p in (
        Path(bc.__file__),
        Path(v.__file__)
    ):
        protected[str(p)] = v.sha(p)

    assert all(
        v.sha(p)==h
        for p,h in protected.items()
    )

    data, folds, previous_protected = bc.prepare()

    protected.update(previous_protected)

    records, trees, seq, pairs, seeds = v.load()

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(proto["reserved_seeds"])
    )

    assert not set(seeds)&forbidden

    assert folds == protocol["folds"]

    for row in data:

        r = records[row["id"]]

        assert row["seed"] == r["seed"]

        row["count"] = int(r["count"])

        assert 0 <= row["count"] <= 4

    assert len(data)==817

    return data, folds, protected


def load_correction(fold,mode,train,held):

    path = SOURCE/f"fold{fold}_{mode}.pt"

    checkpoint = torch.load(
        path,
        map_location=DEV,
        weights_only=True
    )

    assert checkpoint["fold"]==fold
    assert checkpoint["mode"]==mode

    assert set(
        checkpoint["training_seeds"]
    )==train

    assert set(
        checkpoint["heldout_seeds"]
    )==held

    assert not train&held

    model = bc.BoundaryCorrection(
        mode,
        w=checkpoint["width"]
    ).to(DEV)

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    model.eval()

    for param in model.parameters():
        param.requires_grad_(False)

    return model


@torch.no_grad()
def positions(data,mode,model):

    result = []

    for start in range(0,len(data),BATCH):

        ids = list(range(
            start,
            min(start+BATCH,len(data))
        ))

        b = bc.make_batch(data,ids)

        if mode=="raw":
            pos = b["y"][:,:,:3]
        else:
            pos = bc.forward(model,b)

        visible = b["y"][:,:,13]>.5

        assert torch.equal(
            pos[visible],
            b["y"][:,:,:3][visible]
        )

        assert torch.isfinite(pos).all()

        result.append(pos.detach().cpu())

    return torch.cat(result,dim=0)


def batch(data,pos,ids):

    b = bc.make_batch(data,ids)

    b["pos"] = pos[
        torch.as_tensor(ids,dtype=torch.long)
    ].to(DEV)

    b["count"] = torch.as_tensor(
        [data[i]["count"] for i in ids],
        device=DEV,
        dtype=torch.long
    )

    return b


def fit(data,pos,train,mode,fold):

    torch.manual_seed(SEED+fold)

    rng = np.random.default_rng(SEED+fold)

    model = AssemblyReadout().to(DEV)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=8e-4,
        weight_decay=1e-3
    )

    ids = np.asarray([
        i for i,r in enumerate(data)
        if r["seed"] in train
    ])

    assert len(ids)>0

    for ep in range(EPOCHS):

        model.train()
        shuffled = rng.permutation(ids)

        losses = []

        for start in range(0,len(ids),BATCH):

            ix = shuffled[start:start+BATCH]

            b = batch(data,pos,ix)

            logits = model(
                b["y"],b["z"],b["pos"]
            )

            loss = F.cross_entropy(
                logits,b["count"]
            )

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
                "[EPOCH]",fold,mode,ep+1,
                round(float(np.mean(losses)),6),
                flush=True
            )

    return model.eval()


@torch.no_grad()
def evaluate(data,pos,held,model=None):

    ids = [
        i for i,r in enumerate(data)
        if r["seed"] in held
    ]

    rows = []

    values = np.arange(5,dtype=float)

    for start in range(0,len(ids),BATCH):

        ix = ids[start:start+BATCH]

        b = batch(data,pos,ix)

        if model is None:

            stable_count = (
                b["y"][:,:,12].sum(1)
                .round().long()
            )

            probs = F.one_hot(
                stable_count,5
            ).float()

        else:

            probs = model(
                b["y"],b["z"],b["pos"]
            ).softmax(-1)

        probs = probs.cpu().numpy()

        assert np.isfinite(probs).all()

        for j,i in enumerate(ix):

            r = data[i]
            p = probs[j].astype(float)

            target = int(r["count"])
            predicted = int(p.argmax())

            expected = float(p@values)

            onehot = np.eye(5)[target]

            rows.append(dict(
                id=r["id"],
                seed=r["seed"],
                true_count=target,
                original_count=int(
                    r["y"][:,12].sum()
                ),
                invisible_count=int(
                    (r["y"][:,13]<.5).sum()
                ),
                predicted_count=predicted,
                expected_count=expected,
                probabilities=p.tolist(),
                disagreement=float(
                    predicted!=target
                ),
                undercount=float(
                    predicted<target
                ),
                overcount=float(
                    predicted>target
                ),
                mae=float(
                    abs(predicted-target)
                ),
                expected_mae=float(
                    abs(expected-target)
                ),
                brier=float(
                    np.square(p-onehot).sum()
                )
            ))

    return rows


METRICS = (
    "disagreement",
    "undercount",
    "overcount",
    "mae",
    "expected_mae",
    "brier"
)


def scene_means(rows,key):

    result = defaultdict(list)

    for r in rows:
        result[r["seed"]].append(r[key])

    return {
        s:float(np.mean(a))
        for s,a in result.items()
    }


def summarize(rows):

    out = {}

    for key in METRICS:

        a = scene_means(rows,key)

        out[key] = float(
            np.mean(list(a.values()))
        )

    out["transitions"] = len(rows)
    out["scenes"] = len({
        r["seed"] for r in rows
    })

    return out


def paired(left,right,key):

    a = scene_means(left,key)
    b = scene_means(right,key)

    assert set(a)==set(b)

    seeds = sorted(a)

    delta = np.asarray([
        a[s]-b[s] for s in seeds
    ])

    rng = np.random.default_rng(SEED)

    samples = delta[
        rng.integers(
            len(delta),
            size=(20000,len(delta))
        )
    ].mean(1)

    return dict(
        left=float(np.mean([
            a[s] for s in seeds
        ])),
        right=float(np.mean([
            b[s] for s in seeds
        ])),
        delta=float(delta.mean()),
        ci95=np.quantile(
            samples,[.025,.975]
        ).tolist(),
        improved=int((delta<-1e-8).sum()),
        harmed=int((delta>1e-8).sum()),
        scenes=len(seeds)
    )


def confusion(rows):

    matrix = np.zeros((5,5),int)

    for r in rows:

        matrix[
            r["true_count"],
            r["predicted_count"]
        ] += 1

    return matrix.tolist()


def main():

    torch.set_num_threads(2)

    assert not OUT.exists()

    data,folds,protected = prepare()

    seeds = {r["seed"] for r in data}

    saved_correction_rows = v.read(
        SOURCE/"rows.json"
    )

    saved = {
        mode:{
            r["id"]:r
            for r in saved_correction_rows[mode]
        }
        for mode in ("endpoint","transition")
    }

    OUT.mkdir(parents=True,exist_ok=False)

    save(OUT/"protocol.json",dict(
        folds=folds,
        modes=list(MODES),
        epochs=EPOCHS,
        batch_size=BATCH,
        width=WIDTH,
        seed=SEED,
        source_hashes=protected,
        script_sha256=v.sha(__file__),
        correction_frozen=True,
        target="official_endpoint_count",
        training_scope="development_only",
        simulation=False
    ))

    rows = {
        "nominal":[],
        "raw":[],
        "endpoint":[],
        "transition":[]
    }

    for fold,held_list in enumerate(folds):

        held = set(held_list)
        train = seeds-held

        assert not train&held

        raw = positions(data,"raw",None)

        rows["nominal"].extend(
            evaluate(data,raw,held)
        )

        for mode in MODES:

            if mode=="raw":

                pos = raw

            else:

                correction = load_correction(
                    fold,mode,train,held
                )

                pos = positions(
                    data,mode,correction
                )

                # Verify that the frozen checkpoint
                # reproduces previously saved held-out
                # correction outputs.

                for i,r in enumerate(data):

                    if r["seed"] not in held:
                        continue

                    expected = np.asarray(
                        saved[mode][r["id"]][
                            "corrected_xyz_mm"
                        ]
                    )

                    np.testing.assert_allclose(
                        pos[i].numpy()*100,
                        expected,
                        atol=.02,
                        rtol=0
                    )

                print(
                    "[PASS] Frozen correction regression",
                    fold,mode,
                    flush=True
                )

            readout = fit(
                data,pos,train,mode,fold
            )

            torch.save(
                dict(
                    state_dict=readout.state_dict(),
                    mode=mode,
                    fold=fold,
                    width=WIDTH,
                    training_seeds=sorted(train),
                    heldout_seeds=sorted(held)
                ),
                OUT/f"fold{fold}_{mode}.pt"
            )

            result = evaluate(
                data,pos,held,readout
            )

            rows[mode].extend(result)

            print(
                "[FOLD RESULT]",fold,mode,
                json.dumps(summarize(result)),
                flush=True
            )

        print("[PASS FOLD]",fold,flush=True)

    for mode,rs in rows.items():

        assert len(rs)==817

        assert len({
            r["id"] for r in rs
        })==817

    # Exact transition-level nominal baseline
    # agreement with the prior integrity audit.

    nominal_disagreement = float(np.mean([
        r["disagreement"]
        for r in rows["nominal"]
    ]))

    audit = v.read(
        ROOT/"hrwm_successor_integrity_v1"
        /"summary.json"
    )

    np.testing.assert_allclose(
        nominal_disagreement,
        audit["overall_integrity"][
            "count_disagreement"
        ],
        atol=1e-10,
        rtol=0
    )

    print("[PASS] Original count-disagreement regression")

    print("\n========== ASSEMBLY READOUT ==========")

    summaries = {}

    for mode,rs in rows.items():

        summaries[mode] = summarize(rs)

        print(
            mode,
            json.dumps(summaries[mode],indent=2)
        )

    comparisons = {}

    for left,right in (
        ("raw","nominal"),
        ("endpoint","raw"),
        ("transition","raw"),
        ("transition","endpoint"),
        ("transition","nominal")
    ):

        key = f"{left}_vs_{right}"

        comparisons[key] = {
            metric:paired(
                rows[left],rows[right],metric
            )
            for metric in METRICS
        }

        print(
            "\n[PAIRED]",key,
            json.dumps(
                comparisons[key],
                indent=2
            )
        )

    print("\n========== COUNT CONFUSION MATRICES ==========")
    print("Rows = physical count; columns = predicted count")

    confusions = {}

    for mode,rs in rows.items():

        confusions[mode] = confusion(rs)

        print(
            "\n",mode,
            "\n",
            np.asarray(confusions[mode])
        )

    print("\n========== PHYSICAL COUNT STRATA ==========")

    strata = {}

    for n in range(5):

        selected = {
            mode:[
                r for r in rs
                if r["true_count"]==n
            ]
            for mode,rs in rows.items()
        }

        if not selected["nominal"]:
            continue

        strata[str(n)] = {
            mode:summarize(rs)
            for mode,rs in selected.items()
        }

        print(
            "count",n,
            json.dumps(strata[str(n)])
        )

    print("\n========== VISIBILITY STRATA ==========")

    visibility = {}

    for n in range(5):

        selected = {
            mode:[
                r for r in rs
                if r["invisible_count"]==n
            ]
            for mode,rs in rows.items()
        }

        if not selected["nominal"]:
            continue

        visibility[str(n)] = {
            mode:summarize(rs)
            for mode,rs in selected.items()
        }

        print(
            "invisible",n,
            json.dumps(visibility[str(n)])
        )

    print("\n========== COMPONENT ACCEPTANCE ==========")

    gates = {}

    for mode in MODES:

        d = paired(
            rows[mode],rows["nominal"],
            "disagreement"
        )

        m = paired(
            rows[mode],rows["nominal"],
            "mae"
        )

        under = paired(
            rows[mode],rows["nominal"],
            "undercount"
        )

        over = paired(
            rows[mode],rows["nominal"],
            "overcount"
        )

        gates[mode] = dict(
            disagreement_improved=(
                d["ci95"][1]<0
            ),
            count_mae_improved=(
                m["ci95"][1]<0
            ),
            undercount_reduced=(
                under["delta"]<0
            ),
            overcount_increase_at_most_2pp=(
                over["delta"]<=.02
            )
        )

        gates[mode]["component_pass"] = all(
            gates[mode].values()
        )

        print(
            mode,
            json.dumps(gates[mode])
        )

    correction_contribution = paired(
        rows["transition"],
        rows["raw"],
        "disagreement"
    )

    print(
        "[CORRECTED GEOMETRY CONTRIBUTION]",
        json.dumps(correction_contribution)
    )

    assert all(
        v.sha(p)==h
        for p,h in protected.items()
    )

    save(OUT/"rows.json",rows)

    save(OUT/"summary.json",dict(
        results=summaries,
        paired_comparisons=comparisons,
        count_confusions=confusions,
        physical_count_strata=strata,
        visibility_strata=visibility,
        component_gates=gates,
        correction_contribution=correction_contribution,
        training_runs=12,
        simulator_runs=0,
        correction_retrained=False,
        controller_modified=False,
        protected_scene_overlap=0,
        limitations=[
            "Repeated development dataset.",
            "Scene-disjoint outer evaluation.",
            "Correction checkpoints are trained on the same training scenes as the readout.",
            "Corrected training features are therefore in-sample with respect to correction training.",
            "Held-out correction and readout predictions both exclude the held-out scenes.",
            "No persistent physical identity certification.",
            "Official count labels need not correspond exactly to controller membership semantics.",
            "Count readout is not an individual membership estimator.",
            "Observed successor states only.",
            "No live task improvement established."
        ]
    ))

    print("\n========== COMPLETE ==========")
    print("[PASS] Correction checkpoints unchanged")
    print("[PASS] Existing artifacts unchanged")
    print("[PASS] Controller unchanged")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Protected scene overlap: 0")
    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":
    main()
