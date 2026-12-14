"""Controlled ContactWM global data-scaling experiment.

Same compact architecture, same recursive dynamics objective.
Matched optimization budgets.
No simulator execution or protected evaluation episodes.
"""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_probabilistic_v1 as p

v = p.v

SOURCE = v.ROOT / "hrwm_development200_v1"
BASE = v.ROOT / "hrwm_probabilistic_v1"

SEED = 20261212
N_EVAL = 40
BATCH = 64
LR = 2e-4

ARMS = (
    "continued",
    "expanded",
    "scratch",
    "masked",
)


def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


# =========================================================
# Expanded dataset loader
# =========================================================

def load():

    protocol = v.read(SOURCE/"protocol.json")
    summary = v.read(SOURCE/"summary.json")
    index = v.read(SOURCE/"branch_index.json")

    original = v.read(v.DATA/"protocol.json")
    original_index = v.read(v.DATA/"branch_index.json")

    assert summary["complete"]
    assert summary["scenes"] == 200
    assert summary["global_branch_scenes"] == 180
    assert len(index) == 994

    assert index[:len(original_index)] == original_index

    old = set(map(int, original["seeds"]))
    all_seeds = set(map(int, protocol["seeds"]))
    nonbranchable = set(
        summary["nonbranchable_scenes"]
    )

    branchable = {
        int(e["seed"]) for e in index
    }

    assert len(old) == 46
    assert len(branchable) == 180
    assert len(nonbranchable) == 20
    assert branchable | nonbranchable == all_seeds
    assert not branchable & nonbranchable
    assert old <= branchable

    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)

    protected = set(cfg["macro_validation"])
    protected.update(cfg.get("reserved", []))
    protected.update(proto["reserved_seeds"])

    assert not all_seeds & protected
    assert not all_seeds & set(
        protocol["protected_seeds"]
    )

    # Confirm all previously protected source files
    # retain their recorded contents.
    for path, digest in protocol["source_files"].items():
        assert sha(path) == digest, path

    records = []
    keymap = {}

    trees = defaultdict(dict)
    sequences = set()
    groups = defaultdict(list)

    for entry in index:

        seed = int(entry["seed"])

        assert seed in branchable
        assert seed not in protected

        path = Path(entry["file"])

        assert sha(path) == entry["sha256"]

        row = v.read(path)

        rp = int(entry["root_priority"])
        cp = int(entry["child_priority"])

        assert (
            row["seed"],
            row["root_priority"],
            row["child_priority"],
        ) == (seed, rp, cp)

        events = {
            event["step"]: event
            for event in row["events"]
        }

        ids = []

        for t in row["macro_transitions"]:

            event = events[t["start_step"]]

            assert event["belief"] == t["initial"]

            group = (
                seed,
                event["generated_prefix"],
            )

            key = group + (
                int(t["goal"]["object"]),
            )

            rec = v.make_record(t)

            if key in keymap:

                j = keymap[key]

                for name, value in rec.items():

                    assert np.array_equal(
                        records[j][name], value
                    ), (
                        "Inconsistent repeated edge",
                        seed, key, name,
                    )

            else:

                j = len(records)

                keymap[key] = j

                records.append(
                    dict(rec, seed=seed)
                )

                groups[group].append(j)

            ids.append(j)

        assert ids, (seed, rp, cp)

        for i, j in zip(ids, ids[1:]):

            if (
                records[i]["valid"]
                and not records[i]["terminal"]
            ):

                assert np.array_equal(
                    records[i]["y"],
                    records[j]["x"],
                )

                assert np.array_equal(
                    records[i]["z"],
                    records[j]["g"],
                )

                sequences.add((i, j))

        assert (rp, cp) not in trees[seed]

        trees[seed][rp, cp] = {
            "ids": ids,
            "peak": int(
                row["result"]["max_placed"]
            ),
            "final": int(
                row["result"]["final_count"]
            ),
            "targets": [
                int(t["goal"]["object"])
                for t in row["macro_transitions"][:2]
            ],
            "candidates": [
                event["candidates"]
                for event in row["events"][:2]
            ],
            "prefix": int(
                row["macro_transitions"][0]["prefix_peak"]
            ),
        }

    pairs = [
        group for group in groups.values()
        if len(group) > 1
    ]

    sequences = sorted(sequences)

    assert set(trees) == branchable

    # Verify the original 46-scene data was reconstructed
    # identically to the original loader.
    old_records, old_trees, old_seq, old_pairs, _ = v.load()

    assert len(old_records) == 1026

    assert len(records) >= len(old_records)

    for i, reference in enumerate(old_records):

        assert set(records[i]) == set(reference)

        for key, value in reference.items():

            assert np.array_equal(
                records[i][key], value
            ), (i, key)

    for seed in old:
        assert trees[seed] == old_trees[seed]

    assert set(old_seq) <= set(sequences)

    assert set(map(tuple, old_pairs)) <= set(
        map(tuple, pairs)
    )

    print(
        "[DATA]",
        len(trees), "global scenes",
        len(records), "unique transitions",
        len(sequences), "recursive pairs",
        len(pairs), "matched action groups",
        flush=True,
    )

    print("[PASS] Original data reconstructed exactly")

    return (
        records, trees, sequences,
        pairs, old, branchable,
    )


# =========================================================
# Fixed scene partitions
# =========================================================

def partition(old, branchable):

    new = sorted(branchable-old)

    assert len(new) == 134

    rng = np.random.default_rng(SEED)

    shuffled = list(map(
        int, rng.permutation(new)
    ))

    held = set(shuffled[:N_EVAL])

    expanded = branchable-held

    assert len(held) == 40
    assert len(expanded) == 140
    assert old <= expanded
    assert not expanded & held
    assert not old & held

    return expanded, held


def load_frozen(fold, dev):

    m = p.Model("compact1")

    ck = torch.load(
        BASE/f"fold{fold}_compact1.pt",
        map_location="cpu",
        weights_only=True,
    )

    m.load_state_dict(
        ck["state_dict"], strict=True
    )

    return m.to(dev).eval()


def initialize(arm, fold, dev):

    torch.manual_seed(SEED+fold)

    if arm == "scratch":

        m = p.Model("compact1").to(dev)

    else:

        m = load_frozen(fold, dev)

    if arm == "masked":

        # Architecture identical; action removed
        # inside the original forward function.
        m.mask = True

    return m


# =========================================================
# Matched-budget training
# =========================================================

def fit(
    m, records, extra, sequences,
    pairs, train, updates, fold, arm, dev,
):

    rng = np.random.default_rng(SEED+fold)

    ids = np.asarray([
        i for i, r in enumerate(records)
        if r["seed"] in train
    ])

    seq = [
        (i,j) for i,j in sequences
        if records[i]["seed"] in train
    ]

    matched = [
        group for group in pairs
        if records[group[0]]["seed"] in train
    ]

    assert len(ids)
    assert seq
    assert matched

    assert all(
        records[i]["seed"] in train
        for i in ids
    )

    opt = torch.optim.AdamW(
        m.parameters(),
        lr=LR,
        weight_decay=1e-3,
    )

    m.train()

    logs = []

    for step in range(1, updates+1):

        ix = rng.choice(
            ids, size=BATCH,
            replace=len(ids)<BATCH,
        )

        b = p.batch(
            records, extra, ix, dev
        )

        o = p.forward(m, b)

        loss = p.mixture_loss(
            o, p.energy(m, o, b)
        ).mean()

        # Preserve original two-step rollout training.
        pp = [
            seq[j]
            for j in rng.integers(
                len(seq), size=BATCH
            )
        ]

        a = p.batch(
            records, extra,
            [i for i,j in pp], dev,
        )

        c = p.batch(
            records, extra,
            [j for i,j in pp], dev,
        )

        q = p.forward(m, a)

        s, bb = p.rollout(m, q, c)

        e1 = p.energy(m, q, a)
        e2 = p.energy(m, s, bb)

        k = m.k

        joint = (
            q["logw"][:, :, None]
            + s["logw"].reshape(BATCH,k,k)
            - e1[:, :, None]
            - e2.reshape(BATCH,k,k)
        )

        conditional = (
            -torch.logsumexp(
                joint.flatten(1), -1
            )
            - p.mixture_loss(q,e1)
        )

        loss = loss + .5*conditional.mean()

        # Preserve original matched counterfactual loss.
        pp = [
            rng.choice(
                matched[j], 2,
                replace=False,
            )
            for j in rng.integers(
                len(matched), size=BATCH
            )
        ]

        l = p.batch(
            records, extra,
            [i for i,j in pp], dev,
        )

        r = p.batch(
            records, extra,
            [j for i,j in pp], dev,
        )

        lo = p.forward(m,l)
        ro = p.forward(m,r)

        cf = sum(
            F.smooth_l1_loss(
                p.exp(lo,key)-p.exp(ro,key),
                (l[key]-r[key]).float(),
            )
            for key in ("peak","count")
        )

        cf += F.smooth_l1_loss(
            p.mean(lo,"duration")
            - p.mean(ro,"duration"),
            l["duration"]-r["duration"],
        )

        vm = l["valid"]*r["valid"]

        effect = (
            p.mean(lo,"y")[...,:3]
            - p.mean(ro,"y")[...,:3]
            - l["y"][...,:3]
            + r["y"][...,:3]
        ).abs().mean((1,2))

        cf += (
            (effect*vm).sum()
            / vm.sum().clamp_min(1)
        )

        loss = loss + .5*cf

        assert torch.isfinite(loss)

        opt.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(
            m.parameters(),5
        )

        opt.step()

        logs.append(float(loss.detach()))

        if step == 1 or step % 100 == 0:

            print(
                "[TRAIN]",
                fold, arm,
                step, "/", updates,
                "loss",
                round(
                    float(np.mean(logs)),6
                ),
                flush=True,
            )

            logs = []

    return m.eval()


# =========================================================
# Ensemble planner
# =========================================================

class Ensemble:

    def __init__(self, models):

        assert models

        self.models = models

        self.mask = all(
            m.mask for m in models
        )


ORIGINAL_SCORES = p.scores


def ensemble_scores(
    m,x,g,r,u,actions,dev,depth,
):

    if not isinstance(m,Ensemble):

        return ORIGINAL_SCORES(
            m,x,g,r,u,actions,dev,depth
        )

    values = np.stack([
        ORIGINAL_SCORES(
            model,x,g,r,u,
            actions,dev,depth,
        )
        for model in m.models
    ])

    if m.mask:

        assert np.max(
            np.ptp(values,axis=1)
        ) < 1e-5

    return values.mean(0).tolist()


@torch.no_grad()
def choose(
    models,records,extra,tree,dev,depth,
):

    previous = p.scores

    p.scores = ensemble_scores

    try:

        return p.choose(
            Ensemble(models),
            records,extra,
            tree,dev,depth,
        )

    finally:

        p.scores = previous


@torch.no_grad()
def diagnostics(
    models,records,extra,
    seq,pairs,seed,dev,
):

    ds = [
        p.diagnostic(
            model,records,extra,
            seq,pairs,seed,dev,
        )
        for model in models
    ]

    # Mean member-wise dynamics diagnostics.
    # Ensemble planning scores are evaluated separately.
    result = {}

    for key in ds[0]:

        values = [
            d[key] for d in ds
            if d.get(key) is not None
            and np.isscalar(d[key])
        ]

        if values:
            result[key] = float(
                np.mean(values)
            )

    return result


def compare(rows,name,against):

    result = v.metrics(
        rows,name,against
    )

    diff = np.asarray([
        r[name]["final"]
        - r[against]["final"]
        for r in rows
    ])

    result["final_wins"] = int(
        (diff>0).sum()
    )

    result["final_losses"] = int(
        (diff<0).sum()
    )

    result["four_box_final"] = int(sum(
        r[name]["final"]==4
        for r in rows
    ))

    return result


# =========================================================
# Driver
# =========================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--device",default="cpu"
    )

    ap.add_argument(
        "--updates",type=int,default=1200
    )

    ap.add_argument(
        "--out",type=Path,required=True
    )

    args = ap.parse_args()

    dev = torch.device(args.device)

    torch.set_num_threads(2)

    (
        records,trees,seq,pairs,
        old,branchable,
    ) = load()

    expanded,held = partition(
        old,branchable
    )

    print("[ORIGINAL TRAIN]",len(old))
    print("[EXPANDED TRAIN]",len(expanded))
    print("[EVALUATION]",len(held))
    print("[EVALUATION SEEDS]",sorted(held))

    # Protect all source artifacts used by this run.
    paths = [
        Path(p.__file__),
        Path(v.__file__),
        SOURCE/"protocol.json",
        SOURCE/"summary.json",
        SOURCE/"branch_index.json",
        BASE/"protocol.json",
        BASE/"rows.json",
        BASE/"summary.json",
    ]

    paths.extend([
        BASE/f"fold{f}_compact1.pt"
        for f in range(4)
    ])

    paths.extend([
        Path(e["file"])
        for e in v.read(
            SOURCE/"branch_index.json"
        )
    ])

    protected = {
        str(path):sha(path)
        for path in paths
    }

    manifest = {
        "original_train":sorted(old),
        "expanded_train":sorted(expanded),
        "evaluation":sorted(held),
        "ensemble_members":4,
        "updates_per_member":args.updates,
        "batch_size":BATCH,
        "learning_rate":LR,
        "arms":list(ARMS),
        "architecture":"compact1",
        "objective":"original_probabilistic_v1",
        "evaluation_partition_seed":SEED,
        "simulator":False,
        "protected_evaluation_opened":0,
        "source_hashes":protected,
        "script_sha256":sha(__file__),
    }

    args.out.mkdir(
        parents=True,exist_ok=True
    )

    protocol_path = args.out/"protocol.json"

    if protocol_path.exists():

        assert (
            v.read(protocol_path)==manifest
        ), "Resume protocol mismatch"

        print("[RESUME] Protocol verified")

    else:

        assert not any(args.out.iterdir())

        dump(protocol_path,manifest)

    extra = {
        "r":torch.zeros(
            len(records),4,p.R,
            device=dev,
        ),
        "u":torch.zeros(
            len(records),p.U,
            device=dev,
        ),
    }

    ensembles = {
        "frozen":[
            load_frozen(f,dev)
            for f in range(4)
        ]
    }

    # Every arm uses four matched initializations.
    for arm in ARMS:

        ensembles[arm] = []

        train = (
            old if arm=="continued"
            else expanded
        )

        assert not train & held

        for fold in range(4):

            path = (
                args.out
                / f"fold{fold}_{arm}.pt"
            )

            m = initialize(
                arm,fold,dev
            )

            if path.exists():

                ck = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                )

                assert ck["arm"]==arm
                assert ck["fold"]==fold

                assert ck["updates"]==args.updates

                assert ck["train_seeds"]==sorted(train)

                assert ck["evaluation_seeds"]==sorted(held)

                assert (
                    ck["protocol_sha256"]
                    ==sha(protocol_path)
                )

                m.load_state_dict(
                    ck["state_dict"],
                    strict=True,
                )

                print(
                    "[RESUME MODEL]",
                    fold,arm,
                    flush=True,
                )

            else:

                m = fit(
                    m,records,extra,
                    seq,pairs,train,
                    args.updates,
                    fold,arm,dev,
                )

                tmp = path.with_suffix(".pt.tmp")

                torch.save({
                    "state_dict":m.state_dict(),
                    "arm":arm,
                    "fold":fold,
                    "updates":args.updates,
                    "train_seeds":sorted(train),
                    "evaluation_seeds":sorted(held),
                    "action_masked":m.mask,
                    "protocol_sha256":
                        sha(protocol_path),
                },tmp)

                os.replace(tmp,path)

                print(
                    "[PASS TRAINED]",
                    fold,arm,
                    flush=True,
                )

            ensembles[arm].append(
                m.eval()
            )

    print("\n========== FIXED EVALUATION ==========")

    rows = []

    for seed in sorted(held):

        tree = trees[seed]

        nominal = tree[0,0]

        oracle = max(
            tree.values(),
            key=lambda r:(
                r["peak"],r["final"]
            ),
        )

        row = {
            "seed":seed,
            "nominal":{
                "peak":nominal["peak"],
                "final":nominal["final"],
            },
            "oracle":{
                "peak":oracle["peak"],
                "final":oracle["final"],
            },
        }

        for arm,models in ensembles.items():

            for depth in (1,2):

                row[f"{arm}_d{depth}"] = choose(
                    models,records,extra,
                    tree,dev,depth,
                )

            row[arm+"_dyn"] = diagnostics(
                models,records,extra,
                seq,pairs,seed,dev,
            )

        # Fully action-masked planner must tie all
        # root candidates and select nominal ordering.
        assert row["masked_d2"]["choice"]==[0,0]

        assert (
            row["masked_d2"]["peak"]
            ==row["nominal"]["peak"]
        )

        assert (
            row["masked_d2"]["final"]
            ==row["nominal"]["final"]
        )

        rows.append(row)

        print(
            "[SCENE]",
            json.dumps({
                "seed":seed,
                "nominal":row["nominal"],
                **{
                    arm:row[arm+"_d2"]
                    for arm in ensembles
                },
                "oracle":row["oracle"],
            }),
            flush=True,
        )

        dump(
            args.out/"partial_rows.json",
            rows,
        )

    assert len(rows)==40

    report = {}

    for arm in ensembles:

        for depth in (1,2):

            key = f"{arm}_d{depth}"

            report[key] = compare(
                rows,key,"nominal"
            )

    report["oracle"] = compare(
        rows,"oracle","nominal"
    )

    report["data_scaling_effect"] = compare(
        rows,
        "expanded_d2",
        "continued_d2",
    )

    report["expanded_vs_frozen"] = compare(
        rows,
        "expanded_d2",
        "frozen_d2",
    )

    report["inheritance_effect"] = compare(
        rows,
        "expanded_d2",
        "scratch_d2",
    )

    report["action_conditioning_effect"] = compare(
        rows,
        "expanded_d2",
        "masked_d2",
    )

    report["depth_effect"] = compare(
        rows,
        "expanded_d2",
        "expanded_d1",
    )

    report["dynamics"] = {}

    for arm in ensembles:

        ds = [
            row[arm+"_dyn"]
            for row in rows
        ]

        keys = sorted(set().union(*[
            d.keys() for d in ds
        ]))

        report["dynamics"][arm] = {
            key:float(np.mean([
                d[key] for d in ds
                if key in d
            ]))
            for key in keys
        }

    report.update({
        "evaluation_scenes":len(rows),
        "original_train_scenes":len(old),
        "expanded_train_scenes":len(expanded),
        "unique_transitions":len(records),
        "recursive_pairs":len(seq),
        "matched_action_groups":len(pairs),
        "closed_loop_tested":False,
        "protected_evaluation_opened":0,
    })

    for path,digest in protected.items():
        assert sha(path)==digest,path

    dump(args.out/"rows.json",rows)
    dump(args.out/"summary.json",report)

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(report,indent=2))

    print("[PASS] Source datasets unchanged")
    print("[PASS] Original checkpoints unchanged")
    print("[PASS] Matched optimizer budgets")
    print("[PASS] Scene-wise evaluation separation")
    print("[PASS] Action-masked control verified")
    print("[PASS] Protected evaluation unopened")


if __name__=="__main__":
    main()
