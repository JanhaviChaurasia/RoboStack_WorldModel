import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_branch_compositional_v1 as v
from . import hrwm_structured_contact_v1 as s

ROOT = Path("experiments/contactwm_mpc/runs")
BASE = ROOT/"hrwm_structured_contact_v1"
DATA = ROOT/"hrwm_physical_event_dataset_v1"
RECOVERY = ROOT/"hrwm_recovery_prediction_v1"

OUT = ROOT/"hrwm_event_readout_v1"

DEV = torch.device("cpu")

SEED = 20261211
WIDTH = 64
EPOCHS = 60
BATCH = 64
LR = 8e-4
WD = 1e-3

LABELS = (
    "any_object_acquired",
    "target_acquired",
    "placement_given_acquisition",
    "support_lost_at_endpoint",
)

MODES = (
    "visibility",
    "direct",
    "contactwm",
    "masked_contactwm",
)

protected = {}


def protect(path):

    p = Path(path)

    assert p.is_file(),p

    protected[str(p)] = v.sha(p)

    return p


def read(path):

    return v.read(protect(path))


def save(path,obj):

    with Path(path).open("x") as f:

        json.dump(
            obj,f,
            indent=2,
            allow_nan=False
        )


def labels(event):

    e = event["labels"]

    # Learn placement conditional on acquisition.
    # A failed acquisition is not a negative
    # example of post-acquisition placement.

    placement = (
        e["target_placed_after_acquisition"]
        if e["target_acquired"] is True
        else None
    )

    values = [
        e["any_object_acquired"],
        e["target_acquired"],
        placement,
        e["support_lost_at_endpoint"]
    ]

    valid = np.asarray([
        x is not None for x in values
    ],dtype=bool)

    y = np.asarray([
        float(x) if x is not None else 0.
        for x in values
    ],dtype=np.float32)

    return y,valid


def observation_features(r):

    x = np.asarray(
        r["x"],dtype=np.float32
    )

    g = np.asarray(
        r["g"],dtype=np.float32
    )

    a = int(r["a"])

    assert x.shape==(4,20)
    assert g.shape==(28,)
    assert 0<=a<4

    onehot = np.eye(
        4,dtype=np.float32
    )[a]

    return np.concatenate([
        x.reshape(-1),
        g,
        onehot
    ])


def future_features(o):

    # These are model predictions only.
    # Never use the recorded successor here.

    features = []

    for key in (
        "y","z","graph",
        "peak","count","duration"
    ):

        value = np.asarray(
            o[key],dtype=np.float32
        )

        assert np.isfinite(value).all(),key

        features.append(
            value.reshape(-1)
        )

    return np.concatenate(features)


def load_backbone(fold,mode):

    path = protect(
        BASE/f"fold{fold}_{mode}.pt"
    )

    model = s.Model(
        mode,w=64
    ).to(DEV)

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEV,
            weights_only=True
        ),
        strict=True
    )

    model.eval()

    for p in model.parameters():

        p.requires_grad_(False)

    return model


def predicted_features(model,records):

    result = []

    with torch.inference_mode():

        for r in records:

            o = s.predict(
                model,
                r["x"],
                r["g"],
                [int(r["a"])],
                DEV
            )[0]

            result.append(
                future_features(o)
            )

    return np.stack(result)


class Readout(nn.Module):

    def __init__(self,d):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d,WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH,WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH,len(LABELS))
        )

    def forward(self,x):

        return self.net(x)


def fit_visibility(
    visible,y,mask,train,held
):

    # Smoothed empirical probabilities from
    # training scenes, stratified by visibility.

    result = np.empty(
        (len(held),len(LABELS)),
        dtype=np.float32
    )

    rates = {}

    for flag in (False,True):

        rates[str(flag)] = []

        for k in range(len(LABELS)):

            chosen = train[
                (visible[train]==flag)
                &mask[train,k]
            ]

            if len(chosen)==0:

                chosen = train[
                    mask[train,k]
                ]

            assert len(chosen)>0

            pos = y[chosen,k].sum()

            probability = float(
                (pos+1.)/(len(chosen)+2.)
            )

            result[
                visible[held]==flag,k
            ] = probability

            rates[str(flag)].append(
                probability
            )

    return result,rates


def fit_model(
    features,y,mask,train,held,fold
):

    torch.manual_seed(SEED+fold)

    mean = features[train].mean(axis=0)

    std = features[train].std(axis=0)

    std = np.maximum(
        std,1e-4
    )

    xx = torch.as_tensor(
        (features-mean)/std,
        dtype=torch.float32,
        device=DEV
    )

    yy = torch.as_tensor(
        y,dtype=torch.float32,
        device=DEV
    )

    mm = torch.as_tensor(
        mask,dtype=torch.float32,
        device=DEV
    )

    model = Readout(
        features.shape[1]
    ).to(DEV)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    rng = np.random.default_rng(
        SEED+fold
    )

    for epoch in range(EPOCHS):

        model.train()

        ids = rng.permutation(train)

        losses = []

        for offset in range(
            0,len(ids),BATCH
        ):

            ix = ids[offset:offset+BATCH]

            logits = model(xx[ix])

            raw = F.binary_cross_entropy_with_logits(
                logits,yy[ix],
                reduction="none"
            )

            count = mm[ix].sum(dim=0)

            available = count>0

            assert available.any()

            per_head = (
                (raw*mm[ix]).sum(dim=0)
                /count.clamp_min(1.)
            )

            loss = per_head[
                available
            ].mean()

            opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),5.
            )

            opt.step()

            losses.append(
                float(loss.detach())
            )

        if epoch in (0,29,59):

            print(
                "[TRAIN]",
                "fold",fold,
                "epoch",epoch+1,
                "loss",float(np.mean(losses)),
                flush=True
            )

    model.eval()

    with torch.inference_mode():

        probability = torch.sigmoid(
            model(xx[held])
        ).cpu().numpy()

    assert np.isfinite(
        probability
    ).all()

    checkpoint = dict(
        state_dict=model.state_dict(),
        mean=torch.as_tensor(mean),
        std=torch.as_tensor(std),
        input_width=int(features.shape[1]),
        hidden_width=WIDTH
    )

    return probability,checkpoint


def scene_stat(rows,fn):

    groups = defaultdict(list)

    for r in rows:

        groups[r["seed"]].append(
            float(fn(r))
        )

    if not groups:

        return None

    vals = np.asarray([
        np.mean(groups[k])
        for k in sorted(groups)
    ])

    rng = np.random.default_rng(SEED)

    boot = vals[
        rng.integers(
            len(vals),
            size=(10000,len(vals))
        )
    ].mean(axis=1)

    return dict(
        mean=float(vals.mean()),
        ci95=np.quantile(
            boot,[.025,.975]
        ).tolist(),
        scenes=len(vals)
    )


def auc(y,p):

    y = np.asarray(y,dtype=bool)
    p = np.asarray(p,dtype=float)

    pos = p[y]
    neg = p[~y]

    if not len(pos) or not len(neg):

        return None

    return float(
        (
            (pos[:,None]>neg[None,:])
            +.5*(pos[:,None]==neg[None,:])
        ).mean()
    )


def average_precision(y,p):

    y = np.asarray(y,dtype=bool)
    p = np.asarray(p,dtype=float)

    if not y.any():

        return None

    # Handle tied probabilities as a group.

    thresholds = np.unique(p)[::-1]

    tp_previous = 0
    ap = 0.

    for threshold in thresholds:

        selected = p>=threshold

        tp = int(
            (selected&y).sum()
        )

        precision = tp/int(selected.sum())

        recall_increment = (
            tp-tp_previous
        )/int(y.sum())

        ap += precision*recall_increment

        tp_previous = tp

    return float(ap)


def brier(r,mode,k):

    return (
        r["predictions"][mode][k]
        -r["labels"][k]
    )**2


def summarize(rows):

    result = {}

    for k,name in enumerate(LABELS):

        valid = [
            r for r in rows
            if r["mask"][k]
        ]

        if not valid:

            result[name] = dict(
                available=0
            )

            continue

        y = np.asarray([
            r["labels"][k]
            for r in valid
        ])

        result[name] = dict(
            available=len(valid),
            positives=int(y.sum()),
            prevalence=float(y.mean()),
            models={},
            comparisons={}
        )

        for mode in MODES:

            p = np.asarray([
                r["predictions"][mode][k]
                for r in valid
            ])

            loss = -(
                y*np.log(
                    np.clip(p,1e-7,1.)
                )
                +(1-y)*np.log(
                    np.clip(1-p,1e-7,1.)
                )
            )

            result[name]["models"][mode] = dict(
                brier=scene_stat(
                    valid,
                    lambda r:brier(r,mode,k)
                ),
                pooled_auroc=auc(y,p),
                pooled_average_precision=(
                    average_precision(y,p)
                ),
                pooled_log_loss=float(
                    loss.mean()
                ),
                mean_probability=float(
                    p.mean()
                )
            )

        for left,right in (
            ("direct","visibility"),
            ("contactwm","direct"),
            ("contactwm","masked_contactwm"),
            ("masked_contactwm","direct")
        ):

            result[name]["comparisons"][
                left+"_minus_"+right
            ] = scene_stat(
                valid,
                lambda r:(
                    brier(r,left,k)
                    -brier(r,right,k)
                )
            )

    return result


def pair_rank(rows_by_id,pairs,mode,k):

    result = []

    for pair in pairs:

        a = rows_by_id[
            int(pair["retry_edge"])
        ]

        b = rows_by_id[
            int(pair["switch_edge"])
        ]

        if not (
            a["mask"][k]
            and b["mask"][k]
        ):

            continue

        real = (
            b["labels"][k]
            -a["labels"][k]
        )

        if abs(real)<1e-8:

            continue

        pred = (
            b["predictions"][mode][k]
            -a["predictions"][mode][k]
        )

        correct = (
            .5 if abs(pred)<1e-7
            else float(
                np.sign(pred)==np.sign(real)
            )
        )

        result.append(dict(
            seed=a["seed"],
            correct=correct
        ))

    return dict(
        informative_pairs=len(result),
        accuracy=scene_stat(
            result,
            lambda r:r["correct"]
        )
    )


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    protect(v.__file__)
    protect(s.__file__)
    protect(v.DATA/"branch_index.json")

    records,trees,seq,old_pairs,seeds = v.load()

    assert len(records)==1026
    assert len(seeds)==46

    events = read(DATA/"events.json")

    protocol = read(DATA/"protocol.json")

    folds = protocol["folds"]

    assert folds==read(
        BASE/"protocol.json"
    )["folds"]

    universe = set(map(int,seeds))

    flat = sum(folds,[])

    assert len(flat)==len(set(flat))==46
    assert set(flat)==universe

    cfg = read(v.CFG)
    proto = read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        |set(proto["reserved_seeds"])
    )

    assert not universe&forbidden

    print("[PASS] Protected scene overlap: 0")

    by_id = {
        int(r["edge_id"]):r
        for r in events
    }

    assert set(by_id)==set(
        range(len(records))
    )

    scene_ids = np.asarray([
        int(r["seed"])
        for r in records
    ])

    visible = np.asarray([
        bool(
            r["x"][int(r["a"]),13]>=.5
        )
        for r in records
    ])

    for i,r in enumerate(records):

        event = by_id[i]

        assert int(event["seed"])==int(r["seed"])

        assert (
            event["target_visual_slot"]
            ==int(r["a"])
        )

        assert (
            event["identity"]["visible"]
            ==bool(visible[i])
        )

    targets = [
        labels(by_id[i])
        for i in range(len(records))
    ]

    y = np.stack([
        a for a,b in targets
    ])

    mask = np.stack([
        b for a,b in targets
    ])

    observation = np.stack([
        observation_features(r)
        for r in records
    ])

    assert np.isfinite(
        observation
    ).all()

    for k,name in enumerate(LABELS):

        print(
            "[LABEL]",
            name,
            "available",int(mask[:,k].sum()),
            "positive",int(
                y[mask[:,k],k].sum()
            )
        )

    recovery_pairs = read(
        RECOVERY/"rows.json"
    )

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    rows = {}

    try:

        for fold,held_scenes in enumerate(folds):

            held_scenes = set(held_scenes)
            train_scenes = universe-held_scenes

            assert not (
                train_scenes&held_scenes
            )

            train = np.flatnonzero(
                np.isin(
                    scene_ids,
                    list(train_scenes)
                )
            )

            held = np.flatnonzero(
                np.isin(
                    scene_ids,
                    list(held_scenes)
                )
            )

            assert len(train)+len(held)==len(records)

            print(
                "\n========== FOLD",
                fold,"=========="
            )

            print(
                "[SPLIT]",
                len(train_scenes),
                "training scenes",
                len(held_scenes),
                "heldout scenes"
            )

            model = load_backbone(
                fold,"structured"
            )

            masked = load_backbone(
                fold,"masked"
            )

            print(
                "[INFERENCE] Frozen predicted successors"
            )

            future = predicted_features(
                model,records
            )

            future_masked = predicted_features(
                masked,records
            )

            assert future.shape==future_masked.shape

            assert np.isfinite(future).all()
            assert np.isfinite(future_masked).all()

            features = dict(
                direct=np.concatenate([
                    observation,
                    np.zeros_like(future)
                ],axis=1),

                contactwm=np.concatenate([
                    observation,
                    future
                ],axis=1),

                masked_contactwm=np.concatenate([
                    observation,
                    future_masked
                ],axis=1)
            )

            widths = {
                value.shape[1]
                for value in features.values()
            }

            assert len(widths)==1

            input_width = next(iter(widths))

            param_count = sum(
                p.numel()
                for p in Readout(
                    input_width
                ).parameters()
            )

            print(
                "[MATCHED HEAD PARAMETERS]",
                param_count
            )

            probs = {}

            probs["visibility"],rates = (
                fit_visibility(
                    visible,y,mask,
                    train,held
                )
            )

            save(
                OUT/f"fold{fold}_visibility.json",
                rates
            )

            for mode in (
                "direct",
                "contactwm",
                "masked_contactwm"
            ):

                print(
                    "[FIT]",fold,mode,
                    flush=True
                )

                probability,checkpoint = (
                    fit_model(
                        features[mode],
                        y,mask,
                        train,held,fold
                    )
                )

                probs[mode] = probability

                checkpoint.update(
                    mode=mode,
                    fold=fold,
                    labels=list(LABELS),
                    training_seeds=sorted(
                        train_scenes
                    ),
                    heldout_seeds=sorted(
                        held_scenes
                    ),
                    epochs=EPOCHS,
                    parameters=param_count
                )

                path = (
                    OUT/f"fold{fold}_{mode}.pt"
                )

                assert not path.exists()

                torch.save(
                    checkpoint,path
                )

            for j,i in enumerate(held):

                i = int(i)

                assert i not in rows

                rows[i] = dict(
                    edge_id=i,
                    seed=int(scene_ids[i]),
                    fold=fold,
                    visible=bool(visible[i]),
                    labels=y[i].tolist(),
                    mask=mask[i].tolist(),
                    predictions={
                        mode:probs[mode][j].tolist()
                        for mode in MODES
                    }
                )

            del model,masked

            print(
                "[PASS FOLD]",
                fold,
                "heldout intervals",len(held)
            )

            save(
                OUT/f"fold{fold}_heldout.json",
                [
                    rows[int(i)]
                    for i in held
                ]
            )

        assert len(rows)==1026

        result = [
            rows[i] for i in sorted(rows)
        ]

        summary = dict(
            all=summarize(result),
            visible=summarize([
                r for r in result
                if r["visible"]
            ]),
            invisible=summarize([
                r for r in result
                if not r["visible"]
            ]),
            recovery_pair_rankings={},
            scene_disjoint=True,
            training_runs=12,
            simulator_runs=0,
            protected_scene_overlap=0
        )

        print(
            "\n========== ALL HELDOUT EVENTS =========="
        )

        for name,report in (
            summary["all"].items()
        ):

            print(
                "[EVENT]",name,
                json.dumps(report)
            )

        print(
            "\n========== MATCHED RECOVERY EFFECTS =========="
        )

        for k,name in enumerate(LABELS):

            summary[
                "recovery_pair_rankings"
            ][name] = {
                mode:pair_rank(
                    rows,recovery_pairs,
                    mode,k
                )
                for mode in MODES
            }

            print(
                "[RECOVERY RANK]",
                name,
                json.dumps(
                    summary[
                        "recovery_pair_rankings"
                    ][name]
                )
            )

        print(
            "\n========== VERIFIED RECOVERY CASES =========="
        )

        for pair in recovery_pairs:

            if not pair[
                "physically_verified"
            ]:

                continue

            a = rows[
                int(pair["retry_edge"])
            ]

            b = rows[
                int(pair["switch_edge"])
            ]

            print(json.dumps(dict(
                seed=a["seed"],
                label_order=list(LABELS),
                retry_labels=[
                    val if valid else None
                    for val,valid in zip(
                        a["labels"],
                        a["mask"]
                    )
                ],
                switch_labels=[
                    val if valid else None
                    for val,valid in zip(
                        b["labels"],
                        b["mask"]
                    )
                ],
                retry_predictions=(
                    a["predictions"]
                ),
                switch_predictions=(
                    b["predictions"]
                )
            )))

        for path,h in protected.items():

            assert v.sha(path)==h,path

        summary["limitations"] = [
            "Only 46 development scenes.",
            "Frozen backbone evaluated out of scene on each outer heldout fold.",
            "Backbone features for readout training scenes are in-sample backbone predictions.",
            "Strictly matched readout parameter counts do not imply identical effective capacity.",
            "Visibility baseline uses smoothed training-fold empirical probabilities.",
            "Placement head is conditional on confident target acquisition.",
            "Support loss head is evaluated only when initial physical support edges exist.",
            "Physical label masks are supervision and evaluation metadata only.",
            "Support loss labels do not guarantee goal tower collapse.",
            "Recovery pairs are retrospectively selected.",
            "Event prediction is not evidence of improved closed-loop planning."
        ]

        save(OUT/"rows.json",result)

        save(
            OUT/"protocol.json",
            dict(
                folds=folds,
                modes=list(MODES),
                labels=list(LABELS),
                width=WIDTH,
                epochs=EPOCHS,
                batch=BATCH,
                lr=LR,
                weight_decay=WD,
                backbone_frozen=True,
                source_hashes=protected,
                no_physical_model_inputs=True
            )
        )

        save(OUT/"summary.json",summary)

        print("\n========== COMPLETE ==========")

        print("[PASS] 1026 heldout predictions")
        print("[PASS] Scene-disjoint readouts")
        print("[PASS] No simulator runs")
        print("[PASS] Frozen backbone weights unchanged")
        print("[SAVED]",OUT/"summary.json")

    finally:

        for path,h in protected.items():

            assert v.sha(path)==h,path

        print("[PASS] Existing artifacts unchanged")


if __name__=="__main__":

    main()
