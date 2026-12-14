import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_branch_compositional_v1 as v


ROOT = Path("experiments/contactwm_mpc/runs")
PREVIOUS = ROOT / "hrwm_branch_compositional_v1"
COMPACT = ROOT / "hrwm_probabilistic_v1"

MODES = ("matched", "structured", "masked")
PERMS = np.asarray(list(itertools.permutations(range(4))))
GRAPH_WEIGHT = 0.5


def manifest():
    files = []

    for directory in (PREVIOUS, COMPACT):
        files.extend(p for p in directory.iterdir()
                     if p.is_file())

    for p in (
        Path(v.__file__),
        v.DATA / "protocol.json",
        v.DATA / "branch_index.json",
        v.CFG,
        v.PROTO,
    ):
        files.append(Path(p))

    for e in v.read(v.DATA / "branch_index.json"):
        files.append(Path(e["file"]))

    return {str(p): v.sha(p) for p in sorted(set(files))}


def geometry_graph(x):
    # Geometry-only, symmetric contact proximity.
    # Directional physical support is learned separately.
    # Coordinates and dimensions are normalized by 0.1 m.

    xyz = x[..., :3]
    size = x[..., 3:6]

    delta = xyz[:, :, None, :] - xyz[:, None, :, :]
    extent = (
        size[:, :, None, :] +
        size[:, None, :, :]
    ) / 2

    overlap = extent[..., :2] - delta[..., :2].abs()

    xy = torch.sigmoid(overlap / .03).prod(-1)

    gap = (
        delta[..., 2].abs() -
        extent[..., 2]
    ).abs()

    vertical = torch.exp(-gap / .08)

    graph = xy * vertical

    mask = 1 - torch.eye(4, device=x.device)

    return graph * mask[None]


def support_target(t, rec):
    if not rec["valid"]:
        return (
            np.zeros((4, 4), dtype=np.float32),
            0.0
        )

    physical = t["physical_successor"]

    estimated_xyz = rec["y"][:, :3]
    physical_xyz = np.asarray(
        physical["xyz"], dtype=np.float32
    ).reshape(4, 3) / .1

    distances = np.linalg.norm(
        estimated_xyz[:, None, :] -
        physical_xyz[None, :, :],
        axis=-1
    )

    errors = distances[
        np.arange(4)[None, :], PERMS
    ]

    costs = errors.sum(axis=1)
    rank = np.argsort(costs)

    perm = PERMS[rank[0]]

    # 30 mm maximum assignment error;
    # 20 mm separation between the two best
    # complete assignments.
    confident = bool(
        errors[rank[0]].max() <= .30
        and costs[rank[1]] - costs[rank[0]] >= .20
    )

    support = np.asarray(
        physical["fields"]["object_support"],
        dtype=np.float32
    ).reshape(4, 4)

    support = support[np.ix_(perm, perm)].copy()
    np.fill_diagonal(support, 0)

    return support, float(confident)


def load():
    records, trees, seq, pairs, seeds = v.load()

    extra = {}

    for e in v.read(v.DATA / "branch_index.json"):
        path = Path(e["file"])
        assert v.sha(path) == e["sha256"]

        row = v.read(path)

        ids = trees[e["seed"]][
            e["root_priority"], e["child_priority"]
        ]["ids"]

        assert len(ids) == len(row["macro_transitions"])

        for i, t in zip(ids, row["macro_transitions"]):
            rec = v.make_record(t)

            for key, value in rec.items():
                assert np.array_equal(
                    records[i][key], value
                ), (i, key)

            graph, confidence = support_target(t, rec)

            if i in extra:
                old, valid = extra[i]

                assert np.array_equal(old, graph)
                assert valid == confidence

            else:
                extra[i] = (graph, confidence)

    assert len(extra) == len(records)

    for i, rec in enumerate(records):
        rec["support_target"] = extra[i][0]
        rec["support_valid"] = extra[i][1]

    confident = sum(
        int(r["support_valid"]) for r in records
    )

    print(
        "[GRAPH SUPERVISION]",
        confident, "/", len(records),
        "geometrically aligned endpoints",
        flush=True
    )

    assert confident > 0

    return records, trees, seq, pairs, seeds


class Model(nn.Module):
    def __init__(self, mode, w=64):
        super().__init__()

        assert mode in MODES

        self.mode = mode
        self.structured = mode != "matched"
        self.masked = mode == "masked"

        self.enc = v.mlp(v.D + 1, w, w)
        self.edge = v.mlp(2*w + 9, w, w)
        self.rel = v.mlp(2*w, w, w)

        self.assembly = v.mlp(2*w, w, w)
        self.scene = v.mlp(3*w + v.G, w, w)

        self.node = v.mlp(2*w, w, v.D)
        self.glob = v.mlp(w, w, 28)
        self.head = v.mlp(w, w, 14)
        self.phys = v.mlp(2*w, w, 3)

        # Identical contact-head parameterization in
        # both action-conditioned arms.
        self.contact = v.mlp(2*w, w, 9)

        self.support = v.mlp(3*w + 7, w, 1)

    def forward(self, x, g, a, graph=None):

        n = len(x)

        ac = F.one_hot(a, 4).float()

        if self.masked:
            ac = torch.zeros_like(ac)

        h = self.enc(
            torch.cat([x, ac[:, :, None]], -1)
        )

        i = h[:, :, None].expand(-1, -1, 4, -1)
        j = h[:, None, :].expand(-1, 4, -1, -1)

        delta = (
            x[:, None, :, :3] -
            x[:, :, None, :3]
        )

        overlap = (
            x[:, :, None, 3:6] +
            x[:, None, :, 3:6]
        ) / 2 - delta.abs()

        stable_pair = (
            x[:, :, None, 12:13] *
            x[:, None, :, 12:13]
        )

        geo = torch.cat(
            [delta, overlap, stable_pair], -1
        )

        if graph is None or not self.structured:
            graph = geometry_graph(x)

        relational = torch.stack(
            [graph, graph.transpose(1, 2)], -1
        )

        msg = self.edge(
            torch.cat(
                [i, j, geo, relational], -1
            )
        )

        offdiag = (
            1 - torch.eye(4, device=x.device)
        )[None]

        h = self.rel(
            torch.cat([
                h,
                (msg * offdiag[..., None]).sum(2)/3
            ], -1)
        )

        stable = x[:, :, 12:13].clamp(0, 1)

        pooled = (
            (h * stable).sum(1) /
            stable.sum(1).clamp_min(1)
        )

        free = (
            (h * (1-stable)).sum(1) /
            (1-stable).sum(1).clamp_min(1)
        )

        assembly = self.assembly(
            torch.cat([pooled, free], -1)
        )

        scene = self.scene(torch.cat([
            h.mean(1),
            h.amax(1),
            assembly,
            g
        ], -1))

        joint = torch.cat([
            h,
            scene[:, None].expand(-1, 4, -1)
        ], -1)

        d = self.node(joint)
        dg = self.glob(scene)
        r = self.head(scene)

        duration = dg[:, 25].sigmoid()
        terminal = dg[:, 27].sigmoid()

        logits = self.contact(joint).reshape(
            n, 4, 3, 3
        )

        if self.structured:

            T = logits.softmax(-1)

            old_p = x[:, :, 6:9].clamp_min(0)

            old_p = (
                old_p + 1e-8
            ) / (
                old_p + 1e-8
            ).sum(-1, keepdim=True)

            new_p = torch.einsum(
                "bni,bnij->bnj", old_p, T
            )

        else:
            new_p = logits.mean(-2).softmax(-1)

        y = torch.cat([
            x[:, :, :3] + d[:, :, :3],
            x[:, :, 3:6],
            new_p,
            d[:, :, 9:12],
            d[:, :, 12:17].sigmoid(),
            d[:, :, 17:18].sigmoid()*1.25,
            x[:, :, 18:19],
            d[:, :, 19:20].sigmoid()
        ], -1)

        z = torch.cat([
            g[:, :25] + dg[:, :25],
            (g[:, 25]-duration).clamp_min(0)[:, None],
            dg[:, 26:27].sigmoid(),
            terminal[:, None]
        ], -1)

        ii = h[:, :, None].expand(-1, -1, 4, -1)
        jj = h[:, None, :].expand(-1, 4, -1, -1)

        ss = scene[:, None, None].expand(
            -1, 4, 4, -1
        )

        support_logits = self.support(
            torch.cat([ii, jj, ss, geo], -1)
        ).squeeze(-1)

        next_graph = support_logits.sigmoid() * offdiag

        return dict(
            y=y,
            z=z,
            duration=duration,
            terminal=terminal,
            peak=r[:, :5],
            count=r[:, 5:10],
            assembly=r[:, 10:13].sigmoid(),
            physical=y[:, :, :3]+self.phys(joint),
            graph=next_graph,
            graph_logits=support_logits
        )


def forward(m, b):
    return m(b["x"], b["g"], b["a"])


def loss(o, b):
    original = v.state_loss(o, b)

    weights = b["support_valid"]

    mask = (
        1 - torch.eye(4, device=weights.device)
    )[None]

    error = F.binary_cross_entropy_with_logits(
        o["graph_logits"],
        b["support_target"],
        reduction="none"
    )

    graph = (
        (error*mask).sum((1, 2))/12
        * weights
    ).sum() / weights.sum().clamp_min(1)

    return original + GRAPH_WEIGHT*graph


def fit(records, seq, pairs, train, mode,
        fold, epochs, dev):

    torch.manual_seed(v.SEED + fold)
    rng = np.random.default_rng(v.SEED + fold)

    m = Model(mode).to(dev)

    opt = torch.optim.AdamW(
        m.parameters(),
        lr=8e-4,
        weight_decay=1e-3
    )

    ids = np.asarray([
        i for i, r in enumerate(records)
        if r["seed"] in train
    ])

    seq = [
        (i, j) for i, j in seq
        if records[i]["seed"] in train
    ]

    groups = [
        group for group in pairs
        if records[group[0]]["seed"] in train
    ]

    assert seq and groups

    assert all(
        records[i]["seed"] == records[j]["seed"]
        for i, j in seq
    )

    assert sum(
        records[i]["support_valid"] for i in ids
    ) > 0

    for ep in range(epochs):

        m.train()
        logs = []

        for ix in np.array_split(
            rng.permutation(ids),
            math.ceil(len(ids)/64)
        ):

            b = v.batch(records, ix, dev)

            o = forward(m, b)
            total = loss(o, b)

            ss = [
                seq[k] for k in rng.integers(
                    len(seq), size=len(ix)
                )
            ]

            a = v.batch(
                records, [i for i, j in ss], dev
            )

            c = v.batch(
                records, [j for i, j in ss], dev
            )

            q = forward(m, a)

            # No observed successor and no actual
            # physical graph enters the second step.
            rollout = m(
                q["y"], q["z"], c["a"],
                graph=q["graph"]
            )

            total += .5 * loss(rollout, c)

            pp = [
                rng.choice(groups[k], 2, replace=False)
                for k in rng.integers(
                    len(groups), size=len(ix)
                )
            ]

            l = v.batch(
                records, [p[0] for p in pp], dev
            )

            r = v.batch(
                records, [p[1] for p in pp], dev
            )

            lo = forward(m, l)
            ro = forward(m, r)

            cf = sum(
                F.smooth_l1_loss(
                    v.expected(lo[key]) -
                    v.expected(ro[key]),
                    (l[key]-r[key]).float()
                )
                for key in ("peak", "count")
            )

            cf += F.smooth_l1_loss(
                lo["duration"]-ro["duration"],
                l["duration"]-r["duration"]
            )

            valid = l["valid"]*r["valid"]

            effect = (
                lo["y"][:, :, :3] -
                ro["y"][:, :, :3] -
                l["y"][:, :, :3] +
                r["y"][:, :, :3]
            ).abs().mean((1, 2))

            cf += (
                effect*valid
            ).sum()/valid.sum().clamp_min(1)

            total += .5*cf

            assert torch.isfinite(total)

            opt.zero_grad(set_to_none=True)
            total.backward()

            nn.utils.clip_grad_norm_(
                m.parameters(), 5
            )

            opt.step()

            logs.append(float(total.detach()))

        if ep == 0 or (ep+1) % 10 == 0:
            print(
                "[EPOCH]", fold, mode,
                ep+1, round(np.mean(logs), 6),
                flush=True
            )

    return m.eval()


@torch.no_grad()
def predict(m, x, g, actions, dev, graph=None):

    results = []

    for action in actions:

        xx = torch.as_tensor(
            x, dtype=torch.float32, device=dev
        )[None]

        gg = torch.as_tensor(
            g, dtype=torch.float32, device=dev
        )[None]

        aa = torch.as_tensor(
            [action], dtype=torch.long, device=dev
        )

        ss = None if graph is None else torch.as_tensor(
            graph, dtype=torch.float32, device=dev
        )[None]

        o = m(xx, gg, aa, graph=ss)

        o["peak"] = v.expected(o["peak"])
        o["count"] = v.expected(o["count"])

        results.append({
            key: val[0].cpu().numpy()
            for key, val in o.items()
        })

    if m.masked and len(results) > 1:
        for other in results[1:]:
            for key in results[0]:
                np.testing.assert_array_equal(
                    results[0][key], other[key]
                )

    return results


def values(m, x, g, actions, dev, depth):

    predictions = predict(m, x, g, actions, dev)

    prefix = float(x[:, 12].sum())

    vals = []
    planned = []

    for o in predictions:

        best = v.score(
            max(prefix, o["peak"]),
            o["count"],
            o["duration"]
        )

        child = None

        if depth == 2:

            aa = v.next_targets(o["y"], o["z"])

            if aa:
                qq = predict(
                    m, o["y"], o["z"], aa,
                    dev, graph=o["graph"]
                )

                scores = [
                    v.score(
                        max(prefix, o["peak"], u["peak"]),
                        u["count"],
                        o["duration"]+u["duration"]
                    )
                    for u in qq
                ]

                k = int(np.argmax(scores))

                best = scores[k]
                child = aa[k]

        vals.append(float(best))
        planned.append(child)

    if m.masked:
        assert np.ptp(vals) < 1e-7

    return vals, planned


def pick(vals):
    return next(
        i for i, val in enumerate(vals)
        if val >= max(vals)-1e-6
    )


def choose(m, records, tree, dev, depth):

    roots = sorted(r for r, s in tree if s == 0)

    first = [tree[r, 0] for r in roots]

    initial = records[first[0]["ids"][0]]

    aa = first[0]["candidates"][0]

    assert aa == [
        row["targets"][0] for row in first
    ]

    vals, planned = values(
        m, initial["x"], initial["g"],
        aa, dev, depth
    )

    k = pick(vals)
    root = roots[k]

    children = sorted(
        s for r, s in tree if r == root
    )

    child = children[0]

    if len(children) > 1:

        rows = [tree[root, s] for s in children]

        start = records[rows[0]["ids"][1]]

        ca = rows[0]["candidates"][1]

        assert ca == [
            row["targets"][1] for row in rows
        ]

        cv, _ = values(
            m, start["x"], start["g"],
            ca, dev, 1
        )

        child = children[pick(cv)]

    row = tree[root, child]

    matches = [
        s for s in children
        if len(tree[root, s]["targets"]) > 1
        and tree[root, s]["targets"][1] == planned[k]
    ]

    open_child = matches[0] if matches else children[0]

    open_row = tree[root, open_child]

    return dict(
        peak=row["peak"],
        final=row["final"],
        choice=[root, child],
        open_peak=open_row["peak"],
        open_final=open_row["final"],
        unavailable=bool(
            planned[k] is not None and not matches
        ),
        root_values=vals,
        predicted_child=planned[k]
    )


@torch.no_grad()
def graph_diagnostic(m, records, seq, seed, dev):

    ids = [
        i for i, r in enumerate(records)
        if r["seed"] == seed and r["support_valid"]
    ]

    mask = ~np.eye(4, dtype=bool)

    def measure(predictions, targets):

        if not predictions:
            return None

        p = np.stack(predictions)[:, mask]
        y = np.stack(targets)[:, mask]

        binary = p >= .5

        tp = int((binary & (y > .5)).sum())
        fp = int((binary & (y <= .5)).sum())
        fn = int((~binary & (y > .5)).sum())

        return dict(
            brier=float(np.mean((p-y)**2)),
            f1=float(
                2*tp/max(2*tp+fp+fn, 1)
            ),
            examples=len(p)
        )

    pred, targets = [], []

    for i in ids:

        r = records[i]

        o = predict(
            m, r["x"], r["g"], [r["a"]], dev
        )[0]

        pred.append(o["graph"])
        targets.append(r["support_target"])

    pred2, targets2 = [], []

    for i, j in seq:

        a, b = records[i], records[j]

        if a["seed"] != seed or not b["support_valid"]:
            continue

        o = predict(
            m, a["x"], a["g"], [a["a"]], dev
        )[0]

        q = predict(
            m, o["y"], o["z"], [b["a"]], dev,
            graph=o["graph"]
        )[0]

        pred2.append(q["graph"])
        targets2.append(b["support_target"])

    return dict(
        one_step=measure(pred, targets),
        two_step=measure(pred2, targets2)
    )


def paired(rows, left, right, key):

    a = np.asarray([
        r[left][key] for r in rows
    ], dtype=float)

    b = np.asarray([
        r[right][key] for r in rows
    ], dtype=float)

    delta = a-b

    rng = np.random.default_rng(20261211)

    samples = delta[
        rng.integers(
            len(delta),
            size=(20000, len(delta))
        )
    ].mean(1)

    return dict(
        mean_left=float(a.mean()),
        mean_right=float(b.mean()),
        delta=float(delta.mean()),
        ci95=np.quantile(
            samples, [.025, .975]
        ).tolist(),
        improved=int((delta > 0).sum()),
        harmed=int((delta < 0).sum()),
        scenes=len(delta)
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cpu")

    args = ap.parse_args()

    assert args.out == ROOT / "hrwm_structured_contact_v1"
    assert not args.out.exists()

    torch.set_num_threads(2)

    dev = torch.device(args.device)

    protected = manifest()

    try:

        records, trees, seq, pairs, seeds = load()

        previous = v.read(PREVIOUS / "protocol.json")
        folds = previous["folds"]

        assert previous["script_sha256"] == v.sha(v.__file__)

        assert previous["source_index_sha256"] == v.sha(
            v.DATA / "branch_index.json"
        )

        assert len(folds) == 4

        flattened = sum(folds, [])

        assert len(flattened) == len(set(flattened)) == 46
        assert set(flattened) == set(seeds)

        cfg = v.read(v.CFG)
        proto = v.read(v.PROTO)

        forbidden = (
            set(cfg["macro_validation"]) |
            set(proto["reserved_seeds"])
        )

        assert not set(seeds) & forbidden

        args.out.mkdir(parents=True, exist_ok=False)

        v.dump(args.out / "protocol.json", dict(
            folds=folds,
            modes=list(MODES),
            epochs=args.epochs,
            device=args.device,
            graph_weight=GRAPH_WEIGHT,
            source_hashes=protected,
            script_sha256=v.sha(__file__),
            development_only=True,
            simulator=False
        ))

        rows = {
            s: dict(
                seed=s,
                nominal={
                    key: trees[s][0, 0][key]
                    for key in ("peak", "final")
                }
            )
            for s in seeds
        }

        for fold, held_list in enumerate(folds):

            held = set(held_list)
            train = set(seeds)-held

            assert not train & held

            for mode in MODES:

                m = fit(
                    records, seq, pairs, train,
                    mode, fold, args.epochs, dev
                )

                path = (
                    args.out / f"fold{fold}_{mode}.pt"
                )

                torch.save(m.state_dict(), path)

                for s in sorted(held):

                    for depth in (1, 2):
                        rows[s][f"{mode}_d{depth}"] = choose(
                            m, records, trees[s], dev, depth
                        )

                    rows[s][mode+"_graph"] = (
                        graph_diagnostic(
                            m, records, seq, s, dev
                        )
                    )

                print(
                    "[PASS FOLD]", fold, mode,
                    "train", len(train),
                    "held", len(held),
                    flush=True
                )

                v.dump(
                    args.out / "partial_rows.json",
                    list(rows.values())
                )

        rows = list(rows.values())

        names = [
            f"{mode}_d{depth}"
            for mode in MODES
            for depth in (1, 2)
        ]

        summary = {}

        print("\n========== TASK RESULTS ==========")

        for name in ["nominal"] + names:

            summary[name] = dict(
                peak=float(np.mean([
                    r[name]["peak"] for r in rows
                ])),
                final=float(np.mean([
                    r[name]["final"] for r in rows
                ]))
            )

            print(name, summary[name])

        comparisons = (
            ("structured_d2", "nominal"),
            ("structured_d2", "matched_d2"),
            ("structured_d2", "masked_d2"),
            ("structured_d2", "structured_d1"),
            ("matched_d2", "matched_d1")
        )

        summary["comparisons"] = {}

        print("\n========== PAIRED COMPARISONS ==========")

        for left, right in comparisons:

            result = {
                key: paired(rows, left, right, key)
                for key in ("peak", "final")
            }

            name = left+"_vs_"+right

            summary["comparisons"][name] = result

            print(name, json.dumps(result))

        print("\n========== RELATIONAL PREDICTION ==========")

        summary["graph"] = {}

        for mode in MODES:

            summary["graph"][mode] = {}

            for horizon in ("one_step", "two_step"):

                values_ = [
                    r[mode+"_graph"][horizon]
                    for r in rows
                    if r[mode+"_graph"][horizon] is not None
                ]

                if not values_:
                    continue

                report = {
                    key: float(np.mean([
                        val[key] for val in values_
                    ]))
                    for key in ("brier", "f1")
                }

                report["scenes"] = len(values_)

                summary["graph"][mode][horizon] = report

                print(mode, horizon, report)

        print("\n========== IMAGINED CHILD AVAILABILITY ==========")

        summary["open_loop"] = {}

        for mode in MODES:

            name = mode+"_d2"

            report = dict(
                unavailable=sum(
                    r[name]["unavailable"] for r in rows
                ),
                peak=float(np.mean([
                    r[name]["open_peak"] for r in rows
                ])),
                final=float(np.mean([
                    r[name]["open_final"] for r in rows
                ]))
            )

            summary["open_loop"][mode] = report

            print(mode, report)

        # Historical compact model:
        # read its existing summary, without rerunning it.
        historical = v.read(COMPACT / "summary.json")

        summary["historical_compact_summary"] = historical

        print("\n========== HISTORICAL COMPACT RESULTS ==========")
        print(json.dumps(historical, indent=2))

        summary.update(
            scenes=len(rows),
            unique_edges=len(records),
            simulator_runs=0,
            protected_scenes_opened=0,
            closed_loop_tested=False
        )

        v.dump(args.out / "rows.json", rows)
        v.dump(args.out / "summary.json", summary)

        print("[SAVED]", args.out)

    finally:

        assert all(
            v.sha(path) == expected
            for path, expected in protected.items()
        )

        print("[PASS] Existing artifacts unchanged")


if __name__ == "__main__":
    main()
