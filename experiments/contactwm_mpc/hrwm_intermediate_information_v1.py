import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_event_readout_v1 as e

v = e.v

ROOT = Path("experiments/contactwm_mpc/runs")
DATA = ROOT/"hrwm_physical_event_dataset_v1"
OUT = ROOT/"hrwm_intermediate_information_v1"

BRIDGES = (
    ROOT/"hrwm_cross_scale_bridge46_v1",
    ROOT/"hrwm_cross_scale_bridge8_v3",
)

LANDMARK = 100

LABELS = (
    "target_placed_after_acquisition",
    "support_lost_at_endpoint",
)

MODES = (
    "initial",
    "updated",
    "temporal",
)

L2 = 0.02

cache = {}


def load_archive(name):

    if name in cache:
        return cache[name]

    paths = [
        d/name for d in BRIDGES
        if (d/name).is_file()
    ]

    assert len(paths)==1,(name,paths)

    path = e.protect(paths[0])

    with np.load(
        path,allow_pickle=False
    ) as f:

        arrays = {
            k:f[k].copy()
            for k in (
                "obs_tick",
                "filter_x",
                "filter_p",
                "filter_v",
                "filter_size",
                "visible",
                "ages",
            )
        }

    ticks = arrays["obs_tick"].reshape(-1)
    n = len(ticks)

    assert np.all(np.diff(ticks)>0)

    for k in (
        "filter_x",
        "filter_p",
        "filter_v",
        "filter_size",
    ):

        assert arrays[k].shape==(n,4,3),(
            name,k,arrays[k].shape
        )

    for k in ("visible","ages"):

        assert arrays[k].size==n*4,(
            name,k,arrays[k].shape
        )

        arrays[k] = arrays[k].reshape(n,4)

    arrays["obs_tick"] = ticks

    for k,a in arrays.items():

        assert np.isfinite(a).all(),(
            name,k
        )

    cache[name] = arrays

    return arrays


def observation_index(data,tick):

    ticks = data["obs_tick"]

    i = int(np.searchsorted(
        ticks,tick,side="right"
    ))-1

    if i<0:
        return None

    gap = int(tick-ticks[i])

    if gap>5:
        return None

    assert gap>=0

    return i


def feature(data,i,target):

    x = data["filter_x"][i]
    p = data["filter_p"][i]
    vel = data["filter_v"][i]
    size = data["filter_size"][i]

    visible = data["visible"][i]
    age = data["ages"][i]

    other = np.arange(4)!=target

    distances = np.linalg.norm(
        x[other]-x[target],
        axis=1
    )

    # Only recorded deployable belief features.
    # No physical object coordinates or contacts.

    return np.asarray([
        *x[target],
        *p[target],
        *size[target],
        np.linalg.norm(vel[target]),
        float(visible[target]),
        float(age[target]),
        visible.sum(),
        *p.mean(axis=0),
        *p[other].max(axis=0),
        distances.min(),
        distances.mean(),
        np.linalg.norm(
            vel[other],axis=1
        ).max(),
    ],dtype=np.float32)


def fit(
    features,y,mask,train,held
):

    mean = features[train].mean(0)

    std = np.maximum(
        features[train].std(0),
        1e-4
    )

    xx = torch.tensor(
        np.clip(
            (features-mean)/std,
            -5.,5.
        ),
        dtype=torch.float32
    )

    yy = torch.tensor(
        y,dtype=torch.float32
    )

    mm = torch.tensor(
        mask,dtype=torch.float32
    )

    assert np.all(
        mask[train].sum(axis=0)>0
    )

    model = nn.Linear(
        features.shape[1],
        len(LABELS)
    )

    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)

    opt = torch.optim.LBFGS(
        model.parameters(),
        lr=1.,
        max_iter=100,
        line_search_fn="strong_wolfe"
    )

    def closure():

        opt.zero_grad()

        raw = F.binary_cross_entropy_with_logits(
            model(xx[train]),
            yy[train],
            reduction="none"
        )

        per_head = (
            (raw*mm[train]).sum(0)
            /mm[train].sum(0).clamp_min(1.)
        )

        loss = (
            per_head.mean()
            +L2*model.weight.square().sum()
            /len(LABELS)
        )

        loss.backward()

        return loss

    opt.step(closure)

    with torch.inference_mode():

        pred = model(
            xx[held]
        ).sigmoid().numpy()

    assert np.isfinite(pred).all()

    return pred,dict(
        state_dict=model.state_dict(),
        mean=torch.tensor(mean),
        std=torch.tensor(std),
        feature_width=features.shape[1],
        labels=list(LABELS),
        l2=L2
    )


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    e.protect(e.__file__)
    e.protect(v.__file__)
    e.protect(v.DATA/"branch_index.json")

    records,trees,seq,pairs,seeds = v.load()

    assert len(records)==1026
    assert len(seeds)==46

    events = e.read(
        DATA/"events.json"
    )

    folds = e.read(
        DATA/"protocol.json"
    )["folds"]

    assert folds==e.read(
        e.BASE/"protocol.json"
    )["folds"]

    assert set(sum(folds,[]))==set(seeds)

    cfg = e.read(v.CFG)
    proto = e.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    assert not set(seeds)&forbidden

    e.protect(
        ROOT/"hrwm_event_linear_probe_v1"
        /"summary.json"
    )

    print("[PASS] Protected scene overlap: 0")

    samples = []
    initial = []
    updated = []

    missing = []
    short = 0

    for event in events:

        edge = int(event["edge_id"])

        r = records[edge]

        assert event["seed"]==r["seed"]

        t0 = int(event["start_tick"])
        t1 = int(event["end_tick"])

        landmark = t0+LANDMARK

        # Evaluate only manipulations that are
        # still ongoing at the landmark.
        if t1<=landmark:

            short += 1
            continue

        data = load_archive(
            event["archive"]
        )

        a = observation_index(data,t0)
        b = observation_index(data,landmark)

        if a is None or b is None:

            missing.append(edge)
            continue

        assert b>a

        target = int(r["a"])

        assert target==event[
            "target_visual_slot"
        ]

        f0 = feature(data,a,target)
        f1 = feature(data,b,target)

        # Add the same initial macro-level
        # information to every arm.

        static = np.asarray([
            r["x"][target,15],
            r["x"][:,12].sum(),
            r["g"][25],
            r["g"][26],
        ],dtype=np.float32)

        initial.append(
            np.concatenate([f0,static])
        )

        updated.append(
            np.concatenate([f1,static])
        )

        label = [
            event["labels"][k]
            for k in LABELS
        ]

        samples.append(dict(
            edge_id=edge,
            seed=int(r["seed"]),
            target=target,
            start_tick=t0,
            landmark_tick=landmark,
            initial_observation_tick=int(
                data["obs_tick"][a]
            ),
            landmark_observation_tick=int(
                data["obs_tick"][b]
            ),
            labels=[
                float(x)
                if x is not None else 0.
                for x in label
            ],
            mask=[
                x is not None
                for x in label
            ]
        ))

    initial = np.stack(initial)
    updated = np.stack(updated)

    assert initial.shape==updated.shape

    zeros = np.zeros_like(initial)

    features = dict(
        initial=np.concatenate([
            initial,zeros,zeros
        ],axis=1),

        updated=np.concatenate([
            updated,zeros,zeros
        ],axis=1),

        temporal=np.concatenate([
            initial,updated,updated-initial
        ],axis=1),
    )

    y = np.asarray([
        r["labels"] for r in samples
    ],dtype=np.float32)

    mask = np.asarray([
        r["mask"] for r in samples
    ],dtype=bool)

    scene_ids = np.asarray([
        r["seed"] for r in samples
    ])

    print("[COVERAGE]",len(samples))
    print("[SHORT INTERVALS EXCLUDED]",short)
    print("[MISSING OBSERVATIONS]",len(missing))
    print("[SCENES]",len(set(scene_ids)))

    for k,label in enumerate(LABELS):

        print(
            "[LABEL]",
            label,
            "available",int(mask[:,k].sum()),
            "positive",int(
                y[mask[:,k],k].sum()
            )
        )

    assert len(samples)>0

    OUT.mkdir(exist_ok=False)

    rows = {}

    for fold,held_seeds in enumerate(folds):

        held = np.flatnonzero(
            np.isin(scene_ids,held_seeds)
        )

        train = np.flatnonzero(
            ~np.isin(scene_ids,held_seeds)
        )

        assert not (
            set(scene_ids[train])
            &set(scene_ids[held])
        )

        predictions = {}

        for mode in MODES:

            p,ck = fit(
                features[mode],
                y,mask,train,held
            )

            predictions[mode] = p

            ck.update(
                fold=fold,
                mode=mode,
                training_seeds=sorted(
                    set(map(int,scene_ids[train]))
                ),
                heldout_seeds=sorted(
                    set(map(int,scene_ids[held]))
                ),
                landmark_ticks=LANDMARK
            )

            torch.save(
                ck,
                OUT/f"fold{fold}_{mode}.pt"
            )

        for j,i in enumerate(held):

            i = int(i)

            assert i not in rows

            rows[i] = dict(
                **samples[i],
                fold=fold,
                predictions={
                    mode:p[j].tolist()
                    for mode,p in predictions.items()
                }
            )

        print("[PASS FOLD]",fold)

    assert len(rows)==len(samples)

    result = [
        rows[i] for i in sorted(rows)
    ]

    summary = {}

    for k,label in enumerate(LABELS):

        valid = [
            r for r in result
            if r["mask"][k]
        ]

        truth = [
            r["labels"][k]
            for r in valid
        ]

        report = dict(
            available=len(valid),
            positives=int(sum(truth)),
            models={},
            comparisons={}
        )

        for mode in MODES:

            p = [
                r["predictions"][mode][k]
                for r in valid
            ]

            report["models"][mode] = dict(
                brier=e.scene_stat(
                    valid,
                    lambda r:e.brier(r,mode,k)
                ),
                auroc=e.auc(truth,p),
                average_precision=e.average_precision(
                    truth,p
                )
            )

        for left,right in (
            ("updated","initial"),
            ("temporal","initial"),
            ("temporal","updated"),
        ):

            report["comparisons"][
                left+"_minus_"+right
            ] = e.scene_stat(
                valid,
                lambda r:(
                    e.brier(r,left,k)
                    -e.brier(r,right,k)
                )
            )

        summary[label] = report

        print(
            "\n[EVENT]",label,
            json.dumps(report,indent=2)
        )

    print(
        "\n========== RECOVERY CASES =========="
    )

    recovery = e.read(
        e.RECOVERY/"rows.json"
    )

    by_edge = {
        r["edge_id"]:r
        for r in result
    }

    for pair in recovery:

        if not pair["physically_verified"]:
            continue

        for arm in ("retry","switch"):

            edge = int(pair[arm+"_edge"])

            if edge not in by_edge:

                print(
                    "[NOT ELIGIBLE]",
                    pair["seed"],arm
                )
                continue

            r = by_edge[edge]

            print(json.dumps(dict(
                seed=r["seed"],
                arm=arm,
                edge_id=edge,
                truth=[
                    z if m else None
                    for z,m in zip(
                        r["labels"],r["mask"]
                    )
                ],
                prediction=r["predictions"]
            )))

    for path,h in e.protected.items():

        assert v.sha(path)==h,path

    e.save(
        OUT/"rows.json",
        result
    )

    e.save(
        OUT/"summary.json",
        dict(
            events=summary,
            landmark_ticks=LANDMARK,
            intervals=len(samples),
            excluded_short_intervals=short,
            missing_observation_edges=missing,
            scenes=len(set(scene_ids)),
            protected_scene_overlap=0,
            simulator_runs=0,
            world_model_training_runs=0,
            readout_training_runs=12,
            limitations=[
                "Observed intermediate beliefs, not imagined predictions.",
                "Conditional on manipulation continuing past the landmark.",
                "Labels describe endpoint events relative to the original selection state.",
                "Some endpoint-event precursors may already have occurred at the landmark.",
                "No claim of improved initial action selection.",
                "Target-specific label validity depends on physical identity confidence.",
                "Development-only scene-disjoint evaluation.",
                "Temporal arm has more active features despite equal parameter counts."
            ]
        )
    )

    e.save(
        OUT/"protocol.json",
        dict(
            folds=folds,
            labels=list(LABELS),
            modes=list(MODES),
            landmark_ticks=LANDMARK,
            l2=L2,
            source_hashes=e.protected,
            no_physical_model_inputs=True
        )
    )

    print("\n========== COMPLETE ==========")
    print("[PASS] Existing artifacts unchanged")
    print("[PASS] No simulator runs")
    print("[PASS] No world-model training")
    print("[SAVED]",OUT/"summary.json")


if __name__=="__main__":

    main()
