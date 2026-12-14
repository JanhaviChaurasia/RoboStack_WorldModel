import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_intermediate_information_v1 as old
from . import hrwm_event_readout_v1 as e

v = e.v

ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT/"hrwm_contact_landmark_v1"

THRESHOLD = .5
CONSECUTIVE = 2
HELD_CHANNEL = 1

MODES = (
    "initial",
    "contact_landmark",
    "temporal"
)

LABELS = old.LABELS


def landmark(data,t0,t1,target):

    ticks = data["obs_tick"]

    p = data["filter_p"][:,target,HELD_CHANNEL]

    assert np.all(p >= -1e-5)
    assert np.all(p <= 1.+1e-5)

    eligible = np.flatnonzero(
        (ticks >= t0)
        &(ticks < t1)
    )

    # Require a newly observed acquisition-like
    # transition rather than an already-held state.

    if len(eligible)<CONSECUTIVE+1:
        return None,"insufficient_observations"

    if p[eligible[0]] >= THRESHOLD:
        return None,"already_held"

    streak = 0

    for i in eligible:

        if p[i] >= THRESHOLD:
            streak += 1
        else:
            streak = 0

        if streak >= CONSECUTIVE:
            return int(i),"triggered"

    return None,"no_trigger"


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    for module in (old,e,v):
        e.protect(module.__file__)

    e.protect(v.DATA/"branch_index.json")

    records,trees,seq,pairs,seeds = v.load()

    assert len(records)==1026
    assert len(seeds)==46

    events = e.read(
        e.DATA/"events.json"
    )

    folds = e.read(
        e.DATA/"protocol.json"
    )["folds"]

    assert folds == e.read(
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

    for name in (
        "hrwm_event_linear_probe_v1",
        "hrwm_intermediate_information_v1",
        "hrwm_physical_event_dataset_v1",
        "hrwm_recovery_prediction_v1"
    ):
        e.protect(ROOT/name/"summary.json")

    print("[PASS] Protected scene overlap: 0")

    initial = []
    updated = []
    samples = []
    audit = []

    for event in events:

        edge = int(event["edge_id"])
        r = records[edge]

        t0 = int(event["start_tick"])
        t1 = int(event["end_tick"])

        target = int(r["a"])

        assert target==event[
            "target_visual_slot"
        ]

        data = old.load_archive(
            event["archive"]
        )

        a = old.observation_index(
            data,t0
        )

        b,status = landmark(
            data,t0,t1,target
        )

        identity = event["identity"]

        confident = bool(
            identity["confident"]
        )

        physical_first = None

        if confident:

            obj = int(
                identity["target_id"]
            )

            physical_first = event[
                "physical"
            ]["first_acquisition_tick"][obj]

        trigger_tick = (
            int(data["obs_tick"][b])
            if b is not None else None
        )

        row = dict(
            edge_id=edge,
            seed=int(r["seed"]),
            status=status,
            start_tick=t0,
            end_tick=t1,
            trigger_tick=trigger_tick,
            identity_confident=confident,
            target_acquired=event["labels"][
                "target_acquired"
            ],
            physical_first_acquisition_tick=(
                physical_first
            ),
            any_object_acquired=event["labels"][
                "any_object_acquired"
            ]
        )

        if (
            trigger_tick is not None
            and physical_first is not None
        ):

            row["trigger_minus_physical_ticks"] = (
                trigger_tick-physical_first
            )

        audit.append(row)

        if a is None or b is None:
            continue

        assert b>a

        f0 = old.feature(data,a,target)
        f1 = old.feature(data,b,target)

        static = np.asarray([
            r["x"][target,15],
            r["x"][:,12].sum(),
            r["g"][25],
            r["g"][26]
        ],dtype=np.float32)

        # Both arms receive identical initial
        # macro-level context.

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
            trigger_tick=trigger_tick,
            elapsed_ticks=trigger_tick-t0,
            remaining_interval_ticks=t1-trigger_tick,
            labels=[
                float(x) if x is not None else 0.
                for x in label
            ],
            mask=[
                x is not None
                for x in label
            ]
        ))

    print("\n========== CONTACT TRIGGER ==========")

    from collections import Counter

    coverage = Counter(
        r["status"] for r in audit
    )

    print("[COVERAGE]",dict(coverage))

    known = [
        r for r in audit
        if r["target_acquired"] is not None
        and r["status"] in (
            "triggered","no_trigger"
        )
    ]

    tp = sum(
        r["status"]=="triggered"
        and r["target_acquired"]
        for r in known
    )

    fp = sum(
        r["status"]=="triggered"
        and not r["target_acquired"]
        for r in known
    )

    fn = sum(
        r["status"]=="no_trigger"
        and r["target_acquired"]
        for r in known
    )

    tn = sum(
        r["status"]=="no_trigger"
        and not r["target_acquired"]
        for r in known
    )

    timing = [
        r["trigger_minus_physical_ticks"]
        for r in audit
        if "trigger_minus_physical_ticks" in r
    ]

    trigger_report = dict(
        coverage=dict(coverage),
        confident_identity_confusion=dict(
            tp=tp,fp=fp,fn=fn,tn=tn
        ),
        precision=tp/max(tp+fp,1),
        recall=tp/max(tp+fn,1),
        timing_samples=len(timing),
        timing_quantiles_ticks=(
            np.quantile(
                timing,[0,.1,.5,.9,1.]
            ).tolist()
            if timing else None
        )
    )

    print(json.dumps(
        trigger_report,indent=2
    ))

    assert len(samples)>0

    initial = np.stack(initial)
    updated = np.stack(updated)

    assert initial.shape==updated.shape

    zeros = np.zeros_like(initial)

    features = dict(
        initial=np.concatenate([
            initial,zeros,zeros
        ],axis=1),

        contact_landmark=np.concatenate([
            updated,zeros,zeros
        ],axis=1),

        temporal=np.concatenate([
            initial,updated,updated-initial
        ],axis=1)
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

    print("\n========== ELIGIBLE INTERVALS ==========")

    print("[INTERVALS]",len(samples))
    print("[SCENES]",len(set(scene_ids)))

    for k,label in enumerate(LABELS):

        print(
            "[LABEL]",label,
            "available",int(mask[:,k].sum()),
            "positive",int(y[mask[:,k],k].sum())
        )

    print(
        "[LANDMARK ELAPSED TICKS]",
        np.quantile([
            r["elapsed_ticks"]
            for r in samples
        ],[0,.1,.5,.9,1.]).tolist()
    )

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

            p,ck = old.fit(
                features[mode],
                y,mask,train,held
            )

            predictions[mode] = p

            ck.update(
                mode=mode,
                fold=fold,
                training_seeds=sorted(
                    set(map(int,scene_ids[train]))
                ),
                heldout_seeds=sorted(
                    set(map(int,scene_ids[held]))
                ),
                held_threshold=THRESHOLD,
                consecutive_observations=CONSECUTIVE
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

    report = {}

    for k,label in enumerate(LABELS):

        valid = [
            r for r in result
            if r["mask"][k]
        ]

        truth = [
            r["labels"][k]
            for r in valid
        ]

        entry = dict(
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

            entry["models"][mode] = dict(
                brier=e.scene_stat(
                    valid,
                    lambda r:e.brier(r,mode,k)
                ),
                auroc=e.auc(truth,p),
                average_precision=(
                    e.average_precision(truth,p)
                )
            )

        for left,right in (
            ("contact_landmark","initial"),
            ("temporal","initial"),
            ("temporal","contact_landmark")
        ):

            entry["comparisons"][
                left+"_minus_"+right
            ] = e.scene_stat(
                valid,
                lambda r:(
                    e.brier(r,left,k)
                    -e.brier(r,right,k)
                )
            )

        report[label] = entry

        print(
            "\n[EVENT]",label,
            json.dumps(entry,indent=2)
        )

    by_edge = {
        r["edge_id"]:r
        for r in result
    }

    audit_by_edge = {
        r["edge_id"]:r
        for r in audit
    }

    recovery = e.read(
        e.RECOVERY/"rows.json"
    )

    print(
        "\n========== VERIFIED RECOVERY CASES =========="
    )

    for pair in recovery:

        if not pair["physically_verified"]:
            continue

        for arm in ("retry","switch"):

            edge = int(pair[arm+"_edge"])

            print(json.dumps(dict(
                seed=pair["seed"],
                arm=arm,
                trigger=audit_by_edge[edge],
                event_predictions=by_edge.get(edge)
            )))

    for path,h in e.protected.items():

        assert v.sha(path)==h,path

    summary = dict(
        trigger=trigger_report,
        events=report,
        eligible_intervals=len(samples),
        scenes=len(set(scene_ids)),
        threshold=THRESHOLD,
        consecutive_observations=CONSECUTIVE,
        simulator_runs=0,
        world_model_training_runs=0,
        readout_training_runs=12,
        protected_scene_overlap=0,
        limitations=[
            "Trigger uses estimated contact probability, not physical acquisition.",
            "Held probability channel assumed to be index 1, consistent with original ContactWM.",
            "Trigger evaluated on retrospectively recorded development trajectories.",
            "Physical acquisition timing is a sampled proxy.",
            "Only confident target identities used for target-specific trigger verification.",
            "Prediction cohort conditional on a trigger occurring.",
            "Endpoint labels refer to the original manipulation interval.",
            "Some support damage may already have occurred before triggering.",
            "Observed belief updates are not action-conditioned imagined futures.",
            "Temporal arm has more active features.",
            "No closed-loop planning improvement established."
        ]
    )

    e.save(OUT/"rows.json",result)
    e.save(OUT/"trigger_audit.json",audit)
    e.save(OUT/"summary.json",summary)

    e.save(
        OUT/"protocol.json",
        dict(
            folds=folds,
            threshold=THRESHOLD,
            consecutive_observations=CONSECUTIVE,
            held_channel=HELD_CHANNEL,
            modes=list(MODES),
            labels=list(LABELS),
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
