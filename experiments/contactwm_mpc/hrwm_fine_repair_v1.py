import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import hrwm_cross_scale_train_v1 as c

v = c.v

MODES = ("action", "masked")
HORIZONS = (1, 4, 8, 16)

KEYS = (
    "x", "g", "y", "z", "motor",
    "physical", "good", "edge", "contacts"
)


class Fine(nn.Module):
    def __init__(self, data, train_ids, masked=False, w=64):
        super().__init__()
        self.masked = masked

        # Training-fold statistics only.
        for k in ("x", "g", "motor"):
            t = data[k][train_ids]
            dims = (0, 1) if k == "x" else (0,)

            self.register_buffer(
                k + "mean", t.mean(dims)
            )
            self.register_buffer(
                k + "scale",
                t.std(dims, unbiased=False).clamp_min(.05)
            )

        dq = (
            data["z"][train_ids, :25]
            - data["g"][train_ids, :25]
        )

        self.register_buffer(
            "dqscale",
            dq.square().mean(0).sqrt().clamp_min(.001)
        )

        self.node = v.mlp(v.D, w, w)
        self.control = v.mlp(v.G + 125, w, w)

        self.edge = v.mlp(2*w + 3, w, w)
        self.scene = v.mlp(3*w, w, w)
        self.update = v.mlp(3*w, w, w)

        self.out = v.mlp(w, w, 14)
        self.robot = v.mlp(w, w, 25)

        self.phys = v.mlp(w, w, 6)
        self.support = v.mlp(3*w, w, 1)

        # Initialize positional and robot motion at zero.
        for layer in (self.out, self.robot, self.phys):
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def norm(self, t, k):
        return (
            (t - getattr(self, k + "mean"))
            / getattr(self, k + "scale")
        ).clamp(-12, 12)

    def forward(self, x, g, a):

        a = self.norm(a, "motor")

        if self.masked:
            a = torch.zeros_like(a)

        h = self.node(self.norm(x, "x"))

        ac = self.control(
            torch.cat([self.norm(g, "g"), a], -1)
        )

        i = h[:, :, None].expand(-1, -1, 4, -1)
        j = h[:, None].expand(-1, 4, -1, -1)

        delta = (
            x[:, None, :, :3]
            - x[:, :, None, :3]
        )

        e = self.edge(
            torch.cat([i, j, delta], -1)
        )

        mask = (
            1 - torch.eye(4, device=x.device)
        )[None, :, :, None]

        msg = (e * mask).sum(2) / 3

        scene = self.scene(
            torch.cat(
                [h.mean(1), msg.mean(1), ac], -1
            )
        )

        h = self.update(
            torch.cat([
                h,
                msg,
                scene[:, None].expand(-1, 4, -1)
            ], -1)
        )

        d = self.out(h)

        y = torch.cat([
            x[:, :, :3] + .05*d[:, :, :3],

            (
                x[:, :, 3:6] + .02*d[:, :, 3:6]
            ).clamp_min(.001),

            (
                x[:, :, 6:9].clamp_min(1e-5).log()
                + d[:, :, 6:9]
            ).softmax(-1),

            x[:, :, 9:12] + .05*d[:, :, 9:12],

            x[:, :, 12:13],

            (
                x[:, :, 13:14] + .1*d[:, :, 12:13]
            ).clamp(0, 1),

            (
                x[:, :, 14:15] + .1*d[:, :, 13:14]
            ).clamp(0, 1),

            x[:, :, 15:]
        ], -1)

        z = torch.cat([
            g[:, :25] + self.dqscale*self.robot(scene),

            (g[:, 25:26] - 5/v.H).clamp_min(0),

            g[:, 26:]
        ], -1)

        p = self.phys(h)

        i = h[:, :, None].expand(-1, -1, 4, -1)
        j = h[:, None].expand(-1, 4, -1, -1)

        return dict(
            y=y,
            z=z,
            physical=y[:, :, :3] + .1*p[:, :, :3],
            contacts=p[:, :, 3:],
            edge=self.support(
                torch.cat([i, j, e], -1)
            ).squeeze(-1)
        )


def loss(o, b):

    y, t = o["y"], b["y"]

    # Prevent static objects from dominating training.
    motion = torch.linalg.vector_norm(
        t[:, :, :3] - b["x"][:, :, :3],
        dim=-1
    )

    weight = 1 + (motion/.05).clamp(max=3)

    pos = (
        F.smooth_l1_loss(
            y[:, :, :3]/.05,
            t[:, :, :3]/.05,
            reduction="none"
        ).mean(-1) * weight
    ).mean()

    aux = (
        F.smooth_l1_loss(
            y[:, :, 3:6]/.05, t[:, :, 3:6]/.05
        )
        + F.smooth_l1_loss(
            y[:, :, 9:12]/.05, t[:, :, 9:12]/.05
        )
        + F.mse_loss(y[:, :, 6:9], t[:, :, 6:9])
        + F.mse_loss(y[:, :, 13:15], t[:, :, 13:15])
    )

    # Permutation-invariant physical position labels.
    ds = torch.cdist(o["physical"], b["physical"])

    phy = (
        ds.min(1).values.mean()
        + ds.min(2).values.mean()
    ) / .2

    # Identity-sensitive labels only when alignment is confident.
    off = ~torch.eye(
        4, device=y.device, dtype=torch.bool
    )

    rel = c.masked_mean(
        F.binary_cross_entropy_with_logits(
            o["edge"][:, off],
            b["edge"][:, off],
            reduction="none"
        ),
        b["good"]
    )

    rel = rel + c.masked_mean(
        F.binary_cross_entropy_with_logits(
            o["contacts"],
            b["contacts"],
            reduction="none"
        ),
        b["good"]
    )

    return pos + .2*aux + .1*phy + .1*rel


def take(data, ids):
    return {k: a[ids] for k, a in data.items()}


def roll(m, data, paths, train=False):

    x = data["x"][paths[:, 0]]
    g = data["g"][paths[:, 0]]

    losses = []

    for j in range(paths.shape[1]):

        b = take(data, paths[:, j])

        # Only the initial observation and motor commands
        # enter the recursive rollout.
        o = m(x, g, b["motor"])
        x, g = o["y"], o["z"]

        if train:
            robot = F.smooth_l1_loss(
                (g[:, :25] - b["z"][:, :25])/m.dqscale,
                torch.zeros_like(g[:, :25])
            )

            losses.append(loss(o, b) + .1*robot)

    return (
        o,
        torch.stack(losses).mean() if train else None
    )


@torch.no_grad()
def evaluate(m, data, paths):

    result = {}

    for h, ps in paths.items():

        accum = defaultdict(list)

        for p in ps.split(128):

            o, _ = roll(m, data, p)

            start = data["x"][p[:, 0], :, :3]
            end = data["y"][p[:, -1], :, :3]

            err = torch.linalg.vector_norm(
                o["y"][:, :, :3] - end, dim=-1
            ) * 100

            pers = torch.linalg.vector_norm(
                start - end, dim=-1
            ) * 100

            moving = pers > 5
            static = ~moving

            measurements = [
                ("position_mm", err),
                ("persistence_mm", pers),
                ("moving_mm", err[moving]),
                ("moving_persistence_mm", pers[moving]),
                ("static_mm", err[static]),
                ("static_persistence_mm", pers[static])
            ]

            for k, z in measurements:
                accum[k].extend(
                    z.flatten().cpu().tolist()
                )

            for k, z in [
                ("physical_set_mm", o["physical"]),
                ("physical_persistence_mm", start)
            ]:
                d = torch.cdist(
                    z, data["physical"][p[:, -1]]
                )

                error = (
                    d.min(1).values.mean(1)
                    + d.min(2).values.mean(1)
                ) * 50

                accum[k].extend(error.cpu().tolist())

        for k, z in accum.items():
            result[f"h{h}_{k}"] = (
                float(np.mean(z)) if z else None
            )

    return result


def paired(a, b):

    d = np.array([
        x-y for x, y in zip(a, b)
        if x is not None and y is not None
    ])

    if not len(d):
        return None

    rng = np.random.default_rng(v.SEED)

    ix = rng.integers(
        len(d), size=(10000, len(d))
    )

    return dict(
        delta=float(d.mean()),
        ci95=np.percentile(
            d[ix].mean(1), [2.5, 97.5]
        ).tolist(),
        scenes=len(d)
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=48)

    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_num_threads(2)

    assert args.out.resolve().is_relative_to(
        v.ROOT.resolve()
    )

    assert v.sha(c.__file__) == (
        "18f29bc25c491c632c9bd06692ac587e0"
        "186a8826462fbabd4bb9fdf2531e0f2"
    )

    print("[LOAD] Verified cross-scale data", flush=True)

    _, _, _, _, seeds, fine, chains, bridges = c.load()

    assert len(fine) == 58228
    assert len(bridges) == 10009
    assert len(seeds) == 46

    previous = v.ROOT / "hrwm_cross_scale_train_v1"

    folds = v.read(previous/"protocol.json")["folds"]

    assert sorted(sum(folds, [])) == sorted(seeds)

    previous_rows = {
        r["seed"]: r
        for r in v.read(previous/"rows.json")
    }

    assert set(previous_rows) == set(seeds)

    scene_ids = np.array([
        r["seed"] for r in fine
    ])

    all_paths = {
        1: np.arange(len(fine))[:, None],
        4: np.asarray(chains, dtype=np.int64),
        8: np.asarray([
            b["ids"] for b in bridges
            if len(b["ids"]) == 8
        ], dtype=np.int64),
        16: np.asarray([
            b["ids"] for b in bridges
            if len(b["ids"]) == 16
        ], dtype=np.int64)
    }

    for h, paths in all_paths.items():

        assert paths.shape[1] == h

        assert np.all(
            scene_ids[paths]
            == scene_ids[paths[:, :1]]
        )

        print(
            "[PATHS]", h, len(paths), flush=True
        )

    data = {
        k: torch.as_tensor(
            np.stack([r[k] for r in fine]),
            dtype=torch.float32,
            device=dev
        )
        for k in KEYS
    }

    args.out.mkdir(parents=True, exist_ok=True)

    protocol = dict(
        script_sha256=v.sha(__file__),
        loader_sha256=v.sha(c.__file__),
        bridge_index_sha256=c.BRIDGE_SHA,
        previous_protocol_sha256=v.sha(
            previous/"protocol.json"
        ),
        previous_rows_sha256=v.sha(previous/"rows.json"),
        folds=folds,
        modes=list(MODES),
        horizons=list(HORIZONS),
        epochs=args.epochs,
        steps=args.steps,
        moving_threshold_mm=5,
        development_only=True
    )

    pp = args.out/"protocol.json"

    if pp.exists():
        assert v.read(pp) == protocol
    else:
        assert not any(args.out.iterdir())
        c.atomic(pp, protocol)

    rows = {s: {"seed": s} for s in seeds}

    for fold, held_list in enumerate(folds):

        held = set(held_list)
        train = set(seeds)-held

        train_ids = np.flatnonzero(
            np.isin(scene_ids, list(train))
        )

        train_ids_t = torch.as_tensor(
            train_ids, device=dev
        )

        train_paths = {
            h: p[np.isin(scene_ids[p[:, 0]], list(train))]
            for h, p in all_paths.items()
        }

        assert all(len(p) for p in train_paths.values())

        for mode in MODES:

            cp = args.out/f"fold{fold}_{mode}.pt"
            rp = args.out/f"fold{fold}_{mode}.json"

            if rp.exists():

                saved = v.read(rp)
                assert saved["checkpoint_sha256"] == v.sha(cp)

                rr = saved["rows"]

                assert {r["seed"] for r in rr} == held

            else:

                torch.manual_seed(v.SEED+fold)

                rng = np.random.default_rng(v.SEED+fold)

                m = Fine(
                    data,
                    train_ids_t,
                    masked=(mode == "masked")
                ).to(dev)

                if cp.exists():

                    m.load_state_dict(
                        torch.load(
                            cp,
                            map_location=dev,
                            weights_only=True
                        )
                    )

                else:

                    opt = torch.optim.AdamW(
                        m.parameters(),
                        lr=8e-4,
                        weight_decay=1e-3
                    )

                    for ep in range(args.epochs):

                        m.train()
                        logs = []

                        for step in range(args.steps):

                            h = HORIZONS[
                                step % len(HORIZONS)
                            ]

                            pool = train_paths[h]

                            p = torch.as_tensor(
                                pool[rng.integers(
                                    len(pool), size=32
                                )],
                                device=dev
                            )

                            p1 = torch.as_tensor(
                                train_paths[1][rng.integers(
                                    len(train_paths[1]),
                                    size=64
                                )],
                                device=dev
                            )

                            _, one = roll(m, data, p1, True)
                            _, multi = roll(m, data, p, True)

                            L = one + multi

                            assert torch.isfinite(L)

                            opt.zero_grad(set_to_none=True)
                            L.backward()

                            nn.utils.clip_grad_norm_(
                                m.parameters(), 5
                            )

                            opt.step()

                            logs.append(float(L.detach()))

                        if ep == 0 or (ep+1)%5 == 0:

                            print(
                                "[EPOCH]",
                                fold, mode, ep+1,
                                round(float(np.mean(logs)), 5),
                                flush=True
                            )

                    tmp = cp.with_suffix(".tmp.pt")

                    torch.save(m.state_dict(), tmp)
                    tmp.replace(cp)

                m.eval()

                if mode == "masked":

                    with torch.no_grad():

                        b = take(data, train_ids_t[:8])

                        a = m(b["x"], b["g"], b["motor"])

                        z = m(
                            b["x"], b["g"], b["motor"]+10
                        )

                        assert all(
                            torch.equal(a[k], z[k])
                            for k in a
                        )

                rr = []

                for s in sorted(held):

                    ps = {
                        h: torch.as_tensor(
                            p[scene_ids[p[:, 0]] == s],
                            device=dev
                        )
                        for h, p in all_paths.items()
                        if h in (1, 8, 16)
                    }

                    assert all(len(p) for p in ps.values())

                    rr.append(dict(
                        seed=s,
                        metrics=evaluate(m, data, ps)
                    ))

                c.atomic(rp, dict(
                    checkpoint_sha256=v.sha(cp),
                    rows=rr
                ))

            for r in rr:
                rows[r["seed"]][mode] = r["metrics"]

            print(
                "[PASS FOLD]", fold, mode,
                len(train), len(held),
                flush=True
            )

    rows = list(rows.values())

    report = {
        "means": {},
        "paired": {},
        "scenes": len(rows),
        "unique_fine": len(fine),
        "bridges": len(bridges),
        "new_simulations": 0,
        "closed_loop_tested": False,
        "reserved_opened": 0
    }

    for mode in MODES:

        keys = sorted(set.intersection(
            *(set(r[mode]) for r in rows)
        ))

        report["means"][mode] = {
            k: float(np.mean([
                r[mode][k] for r in rows
                if r[mode][k] is not None
            ]))
            for k in keys
            if any(r[mode][k] is not None for r in rows)
        }

    for h in (1, 8, 16):

        for metric, base in [
            ("position_mm", "persistence_mm"),
            ("moving_mm", "moving_persistence_mm"),
            ("static_mm", "static_persistence_mm"),
            ("physical_set_mm", "physical_persistence_mm")
        ]:

            k = f"h{h}_{metric}"
            b = f"h{h}_{base}"

            a = [r["action"].get(k) for r in rows]

            report["paired"][k+"_vs_persistence"] = paired(
                a,
                [r["action"].get(b) for r in rows]
            )

            report["paired"][k+"_vs_masked"] = paired(
                a,
                [r["masked"].get(k) for r in rows]
            )

        for mode in ("joint", "consistent"):

            for metric in ("position_mm", "physical_set_mm"):

                k = f"h{h}_{metric}"
                old = f"fine{h}_{metric}"

                report["paired"][k+"_vs_"+mode] = paired(
                    [r["action"][k] for r in rows],
                    [
                        previous_rows[r["seed"]][
                            mode+"_fine"
                        ][old]
                        for r in rows
                    ]
                )

    c.atomic(args.out/"rows.json", rows)
    c.atomic(args.out/"summary.json", report)

    print(
        json.dumps(report, indent=2),
        flush=True
    )


if __name__ == "__main__":
    main()
