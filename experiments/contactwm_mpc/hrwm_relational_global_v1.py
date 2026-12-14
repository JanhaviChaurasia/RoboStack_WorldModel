"""Warm-started relational global ContactWM.

Development-only matched-fold experiment.
Observed chain labels are estimated assembly labels, not physical truth.
Physical outcome heads retain their original supervision.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_probabilistic_v1 as p

v = p.v
SOURCE = v.ROOT / "hrwm_probabilistic_v1"


# ---------------------------------------------------------
# Structured assembly representation
# ---------------------------------------------------------

CHAINS = [()]
for length in range(1, 5):
    CHAINS.extend(itertools.permutations(range(4), length))

assert len(CHAINS) == 65

MEMBERS = np.zeros((65, 4), np.float32)
EDGES = np.zeros((65, 4, 4), np.float32)
CARDINALITY = np.zeros((65, 5), np.float32)

for k, chain in enumerate(CHAINS):
    MEMBERS[k, list(chain)] = 1
    CARDINALITY[k, len(chain)] = 1

    for lower, upper in zip(chain, chain[1:]):
        EDGES[k, lower, upper] = 1

CHAIN_INDEX = {
    chain: i for i, chain in enumerate(CHAINS)
}


def observed_chain(x):
    """Reconstruct estimated chain from membership and height.

    This is a belief label, not a privileged support graph.
    """
    ids = np.flatnonzero(x[:, 12] >= .5)
    ids = sorted(ids, key=lambda i: (x[i, 2], i))
    return CHAIN_INDEX[tuple(ids)]


def observed_graph(x):
    """Initial graph uses only the observed encoded belief."""
    ids = [
        observed_chain(a)
        for a in x.detach().cpu().numpy()
    ]

    return torch.as_tensor(
        EDGES[ids], dtype=x.dtype, device=x.device
    )


# ---------------------------------------------------------
# Relational successor model
# ---------------------------------------------------------

class RelationalModel(p.Model):

    def __init__(self):
        super().__init__("compact1")

        self.register_buffer(
            "chain_members",
            torch.from_numpy(MEMBERS)
        )
        self.register_buffer(
            "chain_edges",
            torch.from_numpy(EDGES)
        )
        self.register_buffer(
            "chain_cardinality",
            torch.from_numpy(CARDINALITY)
        )

        # Initial residual is zero, preserving the inherited
        # representation before graph-conditioned fine-tuning.
        self.graph_message = v.mlp(128, 64, 64)
        self.graph_projection = nn.Linear(64, 64)

        nn.init.zeros_(self.graph_projection.weight)
        nn.init.zeros_(self.graph_projection.bias)

        # Learn support compatibility from object features,
        # the predicted scene representation and geometry.
        self.support_decoder = v.mlp(
            3 * 64 + 7, 64, 1
        )

        self.root_decoder = v.mlp(128, 64, 1)
        self.chain_count_decoder = v.mlp(64, 64, 5)

    def forward(self, x, g, r, u, a, graph=None):

        n = len(x)

        if graph is None:
            graph = observed_graph(x)

        ac = F.one_hot(a, 4).float()

        h = self.enc(
            torch.cat([x, ac[:, :, None]], -1)
        )

        # Directed graph-conditioned messages.
        below = torch.bmm(
            graph.transpose(1, 2), h
        )
        above = torch.bmm(graph, h)

        gm = self.graph_message(
            torch.cat([below, above], -1)
        )
        h = h + self.graph_projection(gm)

        # Original inherited relational encoder.
        i = h[:, :, None, :].expand(-1, -1, 4, -1)
        j = h[:, None, :, :].expand(-1, 4, -1, -1)

        delta = x[:, None, :, :3] - x[:, :, None, :3]

        overlap = (
            x[:, :, None, 3:6]
            + x[:, None, :, 3:6]
        ) / 2 - delta.abs()

        geo = torch.cat([
            delta,
            overlap,
            x[:, :, None, 12:13]
            * x[:, None, :, 12:13],
        ], -1)

        mask = (
            1 - torch.eye(4, device=x.device)
        )[None, :, :, None]

        h = self.rel(torch.cat([
            h,
            (
                self.edge(torch.cat([i, j, geo], -1))
                * mask
            ).sum(2) / 3,
        ], -1))

        s = x[:, :, 12:13].clamp(0, 1)

        asm = self.asm(torch.cat([
            (h * s).sum(1) / s.sum(1).clamp_min(1),
            (h * (1-s)).sum(1)
            / (1-s).sum(1).clamp_min(1),
        ], -1))

        scene = self.scene(torch.cat([
            h.mean(1),
            h.amax(1),
            asm,
            torch.zeros_like(h[:, 0]),
            g,
        ], -1))

        q = self.mode_scene(torch.cat([
            scene,
            self.mode_emb[0][None].expand(n, -1),
        ], -1))

        joint = torch.cat([
            h,
            q[:, None].expand(-1, 4, -1),
        ], -1)

        dd = self.node(joint)
        d = dd[..., :v.D]
        dg = self.glob(q)
        o = self.head(q)

        xyz = x[..., :3] + d[..., :3]

        size = (
            x[..., 3:6] + .2 * d[..., 3:6]
        ).clamp_min(.001)

        contact = d[..., 6:9].softmax(-1)

        # -------------------------------------------------
        # Joint structured chain decoder
        # -------------------------------------------------

        rel = xyz[:, None, :, :] - xyz[:, :, None, :]

        ov = (
            size[:, :, None, :]
            + size[:, None, :, :]
        ) / 2 - rel.abs()

        pair_geo = torch.cat([
            rel,
            ov,
            graph[..., None],
        ], -1)

        hi = h[:, :, None].expand(-1, -1, 4, -1)
        hj = h[:, None, :].expand(-1, 4, -1, -1)
        hq = q[:, None, None].expand(-1, 4, 4, -1)

        edge_logits = self.support_decoder(
            torch.cat([hi, hj, hq, pair_geo], -1)
        ).squeeze(-1)

        root_logits = self.root_decoder(joint).squeeze(-1)

        count_logits = self.chain_count_decoder(q)

        # Reuse inherited membership logits as unary scores.
        unary = d[..., 12]

        chain_logits = (
            unary @ self.chain_members.T
            + torch.einsum(
                "bij,kij->bk",
                edge_logits,
                self.chain_edges,
            )
            + count_logits @ self.chain_cardinality.T
        )

        root_scores = torch.stack([
            root_logits[:, c[0]]
            if c else torch.zeros_like(root_logits[:, 0])
            for c in CHAINS
        ], -1)

        chain_logits = chain_logits + root_scores

        chain_prob = chain_logits.softmax(-1)

        member = chain_prob @ self.chain_members

        support_graph = torch.einsum(
            "bk,kij->bij",
            chain_prob,
            self.chain_edges,
        )

        belief_count = (
            chain_prob @ self.chain_cardinality
        )

        # Every marginal is derived from the same chains.
        # Count is the belief cardinality, not physical score.
        duration = dg[:, 25].sigmoid()
        terminal = dg[:, 27].sigmoid()

        # Retain learned visibility, age, retry and queue
        # dynamics. Eligibility is bounded by membership,
        # queue availability and termination probability.
        misc = d[..., 13:17].sigmoid()

        retry = misc[..., 2]
        queue = misc[..., 3]

        eligible = (
            d[..., 19].sigmoid()
            * (1-member)
            * queue
            * (1-terminal[:, None])
            * torch.sigmoid(20*(.625-retry))
        )

        y = torch.cat([
            xyz,
            size,
            contact,
            d[..., 9:12],
            member[..., None],
            misc,
            d[..., 17:18].sigmoid() * 1.25,
            x[..., 18:19],
            eligible[..., None],
        ], -1)

        z = torch.cat([
            g[..., :25] + dg[..., :25],
            (g[:, 25] - duration).clamp_min(0)[:, None],
            dg[..., 26:27].sigmoid(),
            terminal[:, None],
        ], -1)

        return {
            "y": y[:, None],
            "z": z[:, None],
            "r": torch.zeros_like(r[:, None]),
            "u": torch.zeros_like(u[:, None]),
            "peak": o[:, None, :5],
            "count": o[:, None, 5:10],
            "assembly": o[:, None, 10:13].sigmoid(),
            "physical": (
                xyz + self.phys(joint)
            )[:, None],
            "duration": duration[:, None],
            "terminal": terminal[:, None],
            "logw": torch.zeros(
                n, 1, device=x.device
            ),
            "graph": support_graph[:, None],
            "chain_logits": chain_logits[:, None],
            "chain_prob": chain_prob[:, None],
            "belief_count": belief_count[:, None],
        }


# ---------------------------------------------------------
# Matched training
# ---------------------------------------------------------

def initialize(fold, relational, dev):

    ck = torch.load(
        SOURCE / f"fold{fold}_compact1.pt",
        map_location="cpu",
        weights_only=True,
    )

    if not relational:
        m = p.Model("compact1")
        m.load_state_dict(ck["state_dict"], strict=True)
    else:
        m = RelationalModel()

        missing, unexpected = m.load_state_dict(
            ck["state_dict"], strict=False
        )

        assert not unexpected

        allowed = (
            "graph_message.",
            "graph_projection.",
            "support_decoder.",
            "root_decoder.",
            "chain_count_decoder.",
            "chain_members",
            "chain_edges",
            "chain_cardinality",
        )

        assert all(
            name.startswith(allowed)
            for name in missing
        ), missing

        print(
            "[INHERITED]",
            len(ck["state_dict"]),
            "parameter tensors",
            flush=True,
        )
        print("[NEW PARAMETERS]", missing, flush=True)

    return m.to(dev)


def make_batch(records, extra, ids, dev):
    b = p.batch(records, extra, ids, dev)

    # Explicitly retain the scene-wise fold assignment.
    b["chain_id"] = torch.as_tensor([
        observed_chain(records[i]["y"])
        for i in ids
    ], device=dev, dtype=torch.long)

    return b


def one_step(m, b):
    return m(
        b["x"], b["g"], b["r"], b["u"], b["a"]
    )


def recursive_step(m, o, b):
    args = [
        o["y"][:, 0],
        o["z"][:, 0],
        o["r"][:, 0],
        o["u"][:, 0],
        b["a"],
    ]

    if isinstance(m, RelationalModel):
        return m(*args, graph=o["graph"][:, 0])

    return m(*args)


def graph_loss(o, b):

    if "chain_logits" not in o:
        return o["y"].new_zeros(())

    valid = b["valid"].float()

    ce = F.cross_entropy(
        o["chain_logits"][:, 0],
        b["chain_id"],
        reduction="none",
    )

    return (
        (ce * valid).sum()
        / valid.sum().clamp_min(1)
    )


def transition_loss(m, o, b):
    return (
        p.mixture_loss(o, p.energy(m, o, b)).mean()
        + .25 * graph_loss(o, b)
    )


def fit(m, records, extra, seq, pairs,
        train, fold, epochs, dev, label):

    rng = np.random.default_rng(v.SEED + fold)

    ids = np.array([
        i for i, r in enumerate(records)
        if r["seed"] in train
    ])

    sequences = [
        (i, j) for i, j in seq
        if records[i]["seed"] in train
    ]

    groups = [
        g for g in pairs
        if records[g[0]]["seed"] in train
    ]

    assert sequences and groups

    opt = torch.optim.AdamW(
        m.parameters(),
        lr=2e-4,
        weight_decay=1e-3,
    )

    for epoch in range(epochs):

        m.train()
        logs = []

        for ix in np.array_split(
            rng.permutation(ids),
            math.ceil(len(ids) / 64),
        ):

            b = make_batch(records, extra, ix, dev)
            o = one_step(m, b)

            loss = transition_loss(m, o, b)

            # Recursive transition training. No actual
            # intermediate successor enters the network.
            pp = [
                sequences[j]
                for j in rng.integers(
                    len(sequences), size=len(ix)
                )
            ]

            a = make_batch(
                records, extra,
                [i for i, j in pp], dev
            )
            c = make_batch(
                records, extra,
                [j for i, j in pp], dev
            )

            q = one_step(m, a)
            s = recursive_step(m, q, c)

            loss = (
                loss
                + .5 * transition_loss(m, s, c)
            )

            # Preserve existing counterfactual objective.
            pp = [
                rng.choice(groups[j], 2, replace=False)
                for j in rng.integers(
                    len(groups), size=len(ix)
                )
            ]

            l = make_batch(
                records, extra,
                [i for i, j in pp], dev
            )
            r = make_batch(
                records, extra,
                [j for i, j in pp], dev
            )

            lo = one_step(m, l)
            ro = one_step(m, r)

            cf = sum(
                F.smooth_l1_loss(
                    p.exp(lo, key)-p.exp(ro, key),
                    (l[key]-r[key]).float(),
                )
                for key in ("peak", "count")
            )

            cf += F.smooth_l1_loss(
                p.mean(lo, "duration")
                - p.mean(ro, "duration"),
                l["duration"]-r["duration"],
            )

            vm = l["valid"] * r["valid"]

            effect = (
                p.mean(lo, "y")[..., :3]
                - p.mean(ro, "y")[..., :3]
                - l["y"][..., :3]
                + r["y"][..., :3]
            ).abs().mean((1, 2))

            cf += (
                (effect * vm).sum()
                / vm.sum().clamp_min(1)
            )

            loss = loss + .5 * cf

            assert torch.isfinite(loss), label

            opt.zero_grad(set_to_none=True)
            loss.backward()

            nn.utils.clip_grad_norm_(
                m.parameters(), 5
            )
            opt.step()

            logs.append(float(loss.detach()))

        if epoch == 0 or (epoch+1) % 5 == 0:
            print(
                "[EPOCH]",
                fold, label, epoch+1,
                round(float(np.mean(logs)), 6),
                flush=True,
            )

    return m.eval()


# ---------------------------------------------------------
# Recursive planning
# ---------------------------------------------------------

@torch.no_grad()
def predict(m, x, g, r, u, actions, dev, graph=None):

    a = torch.as_tensor(
        actions, device=dev, dtype=torch.long
    )

    def t(z):
        z = torch.as_tensor(
            z, device=dev, dtype=torch.float32
        )
        return z[None].expand((len(a),)+tuple(z.shape))

    args = [t(x), t(g), t(r), t(u), a]

    if isinstance(m, RelationalModel) and graph is not None:
        o = m(*args, graph=t(graph))
    else:
        o = m(*args)

    o["peak"] = o["peak"].softmax(-1)
    o["count"] = o["count"].softmax(-1)
    o["w"] = o.pop("logw").exp()

    return {
        k: z.cpu().numpy()
        for k, z in o.items()
    }


ORIGINAL_SCORES = p.scores


def scores(m, x, g, r, u, actions, dev, depth):

    if not isinstance(m, RelationalModel):
        return ORIGINAL_SCORES(
            m, x, g, r, u, actions, dev, depth
        )

    o = predict(m, x, g, r, u, actions, dev)

    prefix = float(x[:, 12].sum())
    result = []

    for i in range(len(actions)):

        pk = o["peak"][i, 0]
        count = o["count"][i, 0]
        dur = o["duration"][i, 0]

        val = float(p.value(
            pk, count, dur, prefix
        ))

        if depth == 2:

            y = o["y"][i, 0]
            z = o["z"][i, 0]

            aa = v.next_targets(y, z)

            if aa:

                q = predict(
                    m, y, z,
                    o["r"][i, 0],
                    o["u"][i, 0],
                    aa, dev,
                    graph=o["graph"][i, 0],
                )

                vv = p.value(
                    q["peak"],
                    q["count"],
                    dur + q["duration"],
                    prefix,
                    pk,
                )

                val = float(
                    (vv * q["w"]).sum(-1).max()
                )

        result.append(val)

    return result


@torch.no_grad()
def choose(m, records, extra, tree, dev, depth):

    previous = p.scores
    p.scores = scores

    try:
        return p.choose(
            m, records, extra, tree, dev, depth
        )
    finally:
        p.scores = previous


# ---------------------------------------------------------
# Held-out diagnostics
# ---------------------------------------------------------

@torch.no_grad()
def diagnostics(m, records, extra, seq, seed, dev):

    ids = [
        i for i, r in enumerate(records)
        if r["seed"] == seed
    ]

    b = make_batch(records, extra, ids, dev)
    o = one_step(m, b)

    def evaluate(o, b):

        result = {}

        for key in ("peak", "count"):

            prob = o[key][:, 0].softmax(-1)

            ev = prob @ torch.arange(
                5, device=dev, dtype=prob.dtype
            )

            result[key+"_mae"] = float(
                (ev-b[key]).abs().mean()
            )

            result[key+"_nll"] = float(
                -prob.gather(
                    1, b[key][:, None]
                ).clamp_min(1e-8).log().mean()
            )

        valid = b["valid"].bool()

        if valid.any():

            y = o["y"][valid, 0]
            ty = b["y"][valid]

            result["position_mm"] = float(
                torch.linalg.vector_norm(
                    y[..., :3]-ty[..., :3],
                    dim=-1,
                ).mean()*100
            )

            member = y[..., 12]
            truth = ty[..., 12]

            result["membership_brier"] = float(
                (member-truth).square().mean()
            )

            result["belief_count_mae"] = float(
                (
                    member.sum(-1)
                    - truth.sum(-1)
                ).abs().mean()
            )

            if "graph" in o:

                graph = o["graph"][valid, 0]

                target = observed_graph(ty)

                result["support_brier"] = float(
                    (graph-target).square().mean()
                )

                cp = o["belief_count"][valid, 0]

                expected = cp @ torch.arange(
                    5, device=dev, dtype=cp.dtype
                )

                assert torch.allclose(
                    expected, member.sum(-1),
                    atol=1e-5,
                )

        return result

    result = {
        "one_step": evaluate(o, b)
    }

    ss = [
        (i, j) for i, j in seq
        if records[i]["seed"] == seed
    ]

    if ss:

        a = make_batch(
            records, extra,
            [i for i, j in ss], dev
        )

        c = make_batch(
            records, extra,
            [j for i, j in ss], dev
        )

        q = one_step(m, a)
        s = recursive_step(m, q, c)

        result["two_step"] = evaluate(s, c)

    return result


# ---------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------

def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_num_threads(2)

    protocol = v.read(SOURCE/"protocol.json")
    folds = protocol["folds"]

    records, trees, seq, pairs, seeds = v.load()

    assert sorted(sum(folds, [])) == sorted(seeds)
    assert protocol["source_index_sha256"] == v.sha(
        v.DATA/"branch_index.json"
    )

    protected = {
        SOURCE/"protocol.json": v.sha(
            SOURCE/"protocol.json"
        ),
        SOURCE/"rows.json": v.sha(SOURCE/"rows.json"),
        SOURCE/"summary.json": v.sha(SOURCE/"summary.json"),
        Path(p.__file__): v.sha(p.__file__),
        Path(v.__file__): v.sha(v.__file__),
        v.DATA/"branch_index.json": v.sha(
            v.DATA/"branch_index.json"
        ),
    }

    for fold in range(len(folds)):
        path = SOURCE/f"fold{fold}_compact1.pt"
        protected[path] = v.sha(path)

    extra = {
        "r": torch.zeros(
            len(records), 4, p.R, device=dev
        ),
        "u": torch.zeros(
            len(records), p.U, device=dev
        ),
    }

    old = {
        int(row["seed"]): row
        for row in v.read(SOURCE/"rows.json")
    }

    args.out.mkdir(parents=True, exist_ok=False)

    v.dump(args.out/"protocol.json", {
        "folds": folds,
        "epochs": args.epochs,
        "learning_rate": 2e-4,
        "chain_loss_weight": .25,
        "recursive_weight": .5,
        "counterfactual_weight": .5,
        "chain_count": len(CHAINS),
        "development_only": True,
        "simulator": False,
        "physical_graph_supervision": False,
        "source_hashes": {
            str(k): z for k, z in protected.items()
        },
        "script_sha256": v.sha(__file__),
    })

    rows = {
        s: {
            "seed": s,
            "nominal": old[s]["nominal"],
        }
        for s in seeds
    }

    for fold, held in enumerate(folds):

        train = set(seeds)-set(held)

        assert not train.intersection(held)

        print(
            "\n========== FOLD", fold,
            "==========",
            flush=True,
        )

        # Exact inherited-model reference.
        torch.manual_seed(v.SEED+fold)

        m = initialize(fold, False, dev).eval()

        for s in held:

            for depth in (1, 2):

                row = choose(
                    m, records, extra,
                    trees[s], dev, depth
                )

                ref = old[s][f"compact1_d{depth}"]

                assert row["choice"] == ref["choice"], (
                    s, depth, row, ref
                )

                assert row["peak"] == ref["peak"]
                assert row["final"] == ref["final"]

                rows[s][f"frozen_d{depth}"] = row

            rows[s]["frozen_dyn"] = diagnostics(
                m, records, extra, seq, s, dev
            )

        print(
            "[PASS] Frozen compact decisions reproduced",
            flush=True,
        )

        del m

        for label, relational in (
            ("continued", False),
            ("relational", True),
        ):

            torch.manual_seed(v.SEED+fold)

            m = initialize(fold, relational, dev)

            m = fit(
                m, records, extra, seq, pairs,
                train, fold, args.epochs, dev, label
            )

            torch.save(
                {
                    "state_dict": m.state_dict(),
                    "fold": fold,
                    "label": label,
                },
                args.out/f"fold{fold}_{label}.pt",
            )

            for s in held:

                for depth in (1, 2):

                    rows[s][f"{label}_d{depth}"] = choose(
                        m, records, extra,
                        trees[s], dev, depth
                    )

                rows[s][label+"_dyn"] = diagnostics(
                    m, records, extra, seq, s, dev
                )

            del m

            print("[PASS FOLD]", fold, label, flush=True)

        v.dump(
            args.out/"partial_rows.json",
            list(rows.values()),
        )

    rows = [rows[s] for s in seeds]

    report = {}

    for label in ("frozen", "continued", "relational"):

        for depth in (1, 2):

            key = f"{label}_d{depth}"

            report[key] = v.metrics(
                rows, key, "nominal"
            )

    for against in ("frozen", "continued"):

        report[f"relational_vs_{against}"] = v.metrics(
            rows, "relational_d2", f"{against}_d2"
        )

    report["relational_depth"] = v.metrics(
        rows, "relational_d2", "relational_d1"
    )

    report["dynamics"] = {}

    for label in ("frozen", "continued", "relational"):

        ds = [r[label+"_dyn"] for r in rows]
        report["dynamics"][label] = {}

        for horizon in ("one_step", "two_step"):

            available = [
                d[horizon] for d in ds
                if horizon in d
            ]

            keys = sorted(set().union(*[
                d.keys() for d in available
            ]))

            report["dynamics"][label][horizon] = {
                k: float(np.mean([
                    d[k] for d in available if k in d
                ]))
                for k in keys
            }

    report.update({
        "scenes": len(rows),
        "closed_loop_tested": False,
        "original_validation_opened": 0,
        "reserved_opened": 0,
    })

    for path, digest in protected.items():
        assert v.sha(path) == digest, path

    v.dump(args.out/"rows.json", rows)
    v.dump(args.out/"summary.json", report)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("[PASS] Existing checkpoints unchanged")
    print("[PASS] Scene-wise out-of-fold evaluation")
    print("[PASS] No simulator execution")
    print("[PASS] Protected scenes unopened")


if __name__ == "__main__":
    main()
