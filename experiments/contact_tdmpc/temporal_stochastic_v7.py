import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import planner as pl
from . import paired_value_v4 as v4
from . import afterstate_value_v5 as v5
from . import live_paired_v1 as lp

from .dataset import (
    OUT, V, scaling,
    read, dump, sha, verify,
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/temporal_stochastic_v7"

SEED = 20261213
UPDATES = 1200
BATCH = 64
PAIR_BATCH = 16
LR = 2e-4
TAU = .01

LATENT = 192
HISTORY = (8, 4, 164)

ARMS = (
    "snapshot_deterministic",
    "temporal_deterministic",
    "temporal_stochastic",
    "temporal_blind",
)

VALUES = torch.arange(5).float()

MODES = (
    "frozen_v4",
    "learned_direct",
    "imagined",
    "masked",
    "observed",
)


def mlp(n, out, width=192):

    return nn.Sequential(
        nn.Linear(n, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, out),
    )


def build_histories(d, trees):

    n = len(d["x"])

    histories = np.zeros(
        (n, *HISTORY), np.float32
    )

    successors = np.zeros_like(
        histories
    )

    seen = np.zeros(n, bool)
    next_seen = np.zeros(n, bool)

    allowed = set(d["seeds"].tolist())

    index = read(
        scaling.SOURCE / "branch_index.json"
    )

    source_hashes = {}

    for entry in index:

        path = Path(entry["file"])

        assert sha(path) == entry["sha256"]

        row = read(path)
        seed = int(row["seed"])

        if seed not in allowed:
            continue

        source_hashes[str(path)] = entry["sha256"]

        branch = trees[seed][
            int(row["root_priority"]),
            int(row["child_priority"]),
        ]

        ts = row["macro_transitions"]

        assert len(branch["ids"]) == len(ts)

        for i, t in zip(branch["ids"], ts):

            i = int(i)

            assert seed == int(d["seeds"][i])

            b = t["initial"]

            x, g = V.encode(b)

            assert np.array_equal(
                x, d["x"][i].numpy()
            )

            assert np.array_equal(
                g, d["g"][i].numpy()
            )

            h = np.asarray(
                b["history"],
                dtype=np.float32,
            )

            assert h.shape == HISTORY
            assert np.isfinite(h).all()

            if seen[i]:

                assert np.array_equal(
                    histories[i], h
                ), ("history mismatch", seed, i)

            else:

                histories[i] = h
                seen[i] = True

            if not d["dynamics_valid"][i]:
                continue

            y = t["successor"]

            assert y is not None
            assert t["endpoint_reason"] == "selection"

            xx, gg = V.encode(y)

            assert np.array_equal(
                xx, d["y"][i].numpy()
            )

            assert np.array_equal(
                gg, d["z"][i].numpy()
            )

            h = np.asarray(
                y["history"],
                dtype=np.float32,
            )

            assert h.shape == HISTORY
            assert np.isfinite(h).all()

            if next_seen[i]:

                assert np.array_equal(
                    successors[i], h
                ), ("successor mismatch", seed, i)

            else:

                successors[i] = h
                next_seen[i] = True

    assert seen.all()

    assert np.array_equal(
        next_seen,
        d["dynamics_valid"].numpy(),
    )

    # History normalization uses training scenes only.

    h = torch.from_numpy(histories)
    hy = torch.from_numpy(successors)

    train = h[d["train_ids"]]

    mean = train.mean(dim=(0, 1, 2))

    std = train.std(
        dim=(0, 1, 2),
        unbiased=False,
    ).clamp_min(.01)

    del train

    print(
        "\n========== TEMPORAL REPLAY =========="
    )

    print("[INITIAL]", tuple(h.shape))
    print("[SUCCESSORS]", int(next_seen.sum()))

    print(
        "[PASS] Snapshot and history alignment"
    )

    print(
        "[PASS] Duplicate histories identical"
    )

    print(
        "[PASS] Training-only normalization"
    )

    return h, hy, mean, std, source_hashes


class TemporalEncoder(nn.Module):

    def __init__(
        self, base, mean, std,
        temporal=True,
    ):

        super().__init__()

        self.base = copy.deepcopy(base)
        self.base.requires_grad_(False)

        self.temporal = temporal

        self.register_buffer(
            "mean", mean.clone()
        )

        self.register_buffer(
            "std", std.clone()
        )

        # Shared temporal encoder for all objects.

        self.gru = nn.GRU(
            input_size=164,
            hidden_size=16,
            batch_first=True,
        )

    def forward(self, x, g, history):

        n = len(x)

        assert history.shape == (
            n, *HISTORY
        )

        with torch.no_grad():

            spatial = self.base.encode(x, g)

        if not self.temporal:

            # Parameter-matched snapshot control.
            # Same last-frame information and
            # same GRU architecture.

            history = history[:, -1:].expand(
                -1, 8, -1, -1
            )

        h = (
            (history - self.mean) / self.std
        ).clamp(-8., 8.)

        # (B,8,4,164) -> (B*4,8,164)

        h = (
            h.permute(0, 2, 1, 3)
            .reshape(n * 4, 8, 164)
        )

        _, hidden = self.gru(h)

        temporal = hidden[-1].reshape(n, 64)

        return F.layer_norm(
            torch.cat([
                spatial, temporal,
            ], dim=-1),
            (LATENT,),
        )


class TemporalWorldModel(nn.Module):

    def __init__(
        self, base, mean, std, arm,
    ):

        super().__init__()

        assert arm in ARMS

        self.arm = arm

        self.stochastic = arm in (
            "temporal_stochastic",
            "temporal_blind",
        )

        self.blind = arm == "temporal_blind"

        self.encoder = TemporalEncoder(
            base, mean, std,
            temporal=(
                arm != "snapshot_deterministic"
            ),
        )

        # Joint distribution:
        # 0..4 = continuing outcome, local peak k
        # 5..9 = terminal outcome, local peak k

        self.outcome = mlp(LATENT + 4, 10)

        # Every arm has the same parameter count.
        # Deterministic arms share the mean of
        # the five residual predictions.

        self.dynamics = mlp(
            LATENT + 4, 5 * LATENT
        )

        self.terminal_final = mlp(
            LATENT + 4, 25
        )

        self.duration = mlp(
            LATENT + 4, 1
        )

        self.value_head = mlp(LATENT, 5)

        self.direct_head = mlp(
            LATENT + 4, 5
        )

        # Structured belief reconstruction.

        self.decoder = mlp(LATENT, 108)

    @staticmethod
    def action_input(z, a):

        return torch.cat([
            z, F.one_hot(a, 4).float(),
        ], dim=-1)

    @staticmethod
    def bounded(h):

        m = VALUES.to(h.device)

        return m + (5. - m) * h.sigmoid()

    def encode(self, x, g, history):

        return self.encoder(x, g, history)

    def value(self, z):

        return self.bounded(
            self.value_head(z)
        )

    def direct(self, z, a):

        return self.bounded(
            self.direct_head(
                self.action_input(z, a)
            )
        )

    def transition(self, z, a, reference=None):

        n = len(z)

        if self.blind:

            action = z.new_zeros((n, 4))

        else:

            if reference is not None:
                a = reference

            action = F.one_hot(a, 4).float()

        residual = self.dynamics(
            torch.cat([
                z, action
            ], dim=-1)
        ).reshape(n, 5, LATENT)

        if not self.stochastic:

            residual = residual.mean(
                dim=1, keepdim=True
            ).expand(-1, 5, -1)

        return F.layer_norm(
            z[:, None, :] + residual,
            (LATENT,),
        )

    def plan(
        self, z, a,
        reference=None,
        observed=None,
    ):

        n = len(z)

        inp = self.action_input(z, a)

        logits = self.outcome(inp)

        probability = logits.softmax(-1)

        terminal_logits = (
            self.terminal_final(inp)
            .reshape(n, 5, 5)
        )

        terminal_probability = (
            terminal_logits.softmax(-1)
        )

        final = (
            terminal_probability
            * VALUES
        ).sum(-1)

        predicted = self.transition(
            z, a, reference
        )

        if observed is not None:

            successors = (
                observed[:, None, :]
                .expand(-1, 5, -1)
            )

        else:

            successors = predicted

        tail = self.value(
            successors.reshape(-1, LATENT)
        ).reshape(n, 5, 5)

        # Rows: local peak k.
        # Columns: incoming historical peak m.

        p = torch.arange(5)

        maximum = torch.maximum(
            p[:, None], p[None, :]
        )

        continuation = tail.gather(
            2,
            maximum[None].expand(n, -1, -1),
        )

        stop = (
            maximum.float()[None]
            + .25 * final[:, :, None]
        )

        score = (
            probability[:, :5, None]
            * continuation
        ).sum(1)

        score = score + (
            probability[:, 5:, None]
            * stop
        ).sum(1)

        return dict(
            score=score,
            logits=logits,
            terminal_logits=terminal_logits,
            predicted=predicted,
            tail=tail,
            duration=(
                self.duration(inp)
                .sigmoid().squeeze(-1)
            ),
        )


def decode_loss(model, latent, x, g):

    target = torch.cat([
        x.reshape(len(x), 80), g
    ], dim=-1)

    return F.smooth_l1_loss(
        model.decoder(latent),
        target,
        beta=.1,
    )


def pair_indices(groups, rng):

    pairs = []

    for _ in range(PAIR_BATCH):

        group = groups[
            int(rng.integers(len(groups)))
        ]

        pairs.append(
            group["pairs"][
                int(rng.integers(
                    len(group["pairs"])
                ))
            ]
        )

    i = torch.tensor([
        p[0] for p in pairs
    ], dtype=torch.long)

    j = torch.tensor([
        p[1] for p in pairs
    ], dtype=torch.long)

    return i, j


def train_arm(
    arm, base, mean, std,
    d, h, hy, targets, groups,
    updates=UPDATES,
):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    pair_rng = np.random.default_rng(
        SEED + 1
    )

    model = TemporalWorldModel(
        base, mean, std, arm
    )

    ema = copy.deepcopy(
        model.encoder
    ).eval().requires_grad_(False)

    parameters = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        parameters,
        lr=LR,
        weight_decay=1e-4,
    )

    train_ids = d["train_ids"]

    valid_all = d["dynamics_valid"]

    terminal = targets["terminal_tail"]

    assert torch.equal(
        terminal, ~valid_all
    )

    # Terminal final count from the suffix
    # target at incoming peak 4.

    finals = (
        (targets["tail"][:, 4] - 4.)
        * 4.
    ).round().long()

    assert (
        (finals >= 0) & (finals <= 4)
    ).all()

    history = []

    for step in range(1, updates + 1):

        ids = train_ids[
            torch.as_tensor(
                rng.choice(
                    len(train_ids),
                    BATCH,
                    replace=False,
                )
            )
        ]

        x, g = d["x"][ids], d["g"][ids]
        a = d["a"][ids].long()

        z = model.encode(
            x, g, h[ids]
        )

        actual = targets["total"][ids]

        direct = model.direct(z, a)

        pred = model.plan(z, a)

        local = targets["local"][ids]

        valid = valid_all[ids]

        label = (
            local + 5 * (~valid).long()
        )

        outcome_loss = F.cross_entropy(
            pred["logits"], label
        )

        planning_loss = F.smooth_l1_loss(
            pred["score"], actual,
            beta=.25,
        )

        direct_loss = F.smooth_l1_loss(
            direct, actual,
            beta=.25,
        )

        duration_loss = F.smooth_l1_loss(
            pred["duration"],
            d["duration"][ids].reshape(-1),
        )

        index = torch.arange(len(ids))

        chosen_latent = pred["predicted"][
            index, local
        ]

        chosen_tail = pred["tail"][
            index, local
        ]

        zero = z.sum() * 0.

        consistency = zero
        observed_value = zero
        imagined_value = zero

        terminal_loss = zero

        physical = decode_loss(
            model, z, x, g
        )

        if valid.any():

            vid = ids[valid]

            y = d["y"][vid]
            yg = d["z"][vid]

            observed = model.encode(
                y, yg, hy[vid]
            )

            with torch.no_grad():

                target_z = ema(
                    y, yg, hy[vid]
                )

            consistency = F.mse_loss(
                chosen_latent[valid],
                target_z,
            )

            observed_value = (
                F.smooth_l1_loss(
                    model.value(observed),
                    targets["tail"][vid],
                    beta=.25,
                )
            )

            imagined_value = (
                F.smooth_l1_loss(
                    chosen_tail[valid],
                    targets["tail"][vid],
                    beta=.25,
                )
            )

            physical = (
                physical
                + decode_loss(
                    model, observed, y, yg
                )
                + decode_loss(
                    model,
                    chosen_latent[valid],
                    y, yg,
                )
            ) / 3.

        if (~valid).any():

            stop = ~valid

            terminal_logits = (
                pred["terminal_logits"][
                    index, local
                ][stop]
            )

            terminal_loss = F.cross_entropy(
                terminal_logits,
                finals[ids[stop]],
            )

        # Paired supervision from matched
        # counterfactual action groups.

        i, j = pair_indices(
            groups, pair_rng
        )

        ij = torch.cat([i, j])

        zz = model.encode(
            d["x"][ij],
            d["g"][ij],
            h[ij],
        )

        aa = d["a"][ij].long()

        pp = model.plan(
            zz, aa
        )["score"]

        qq = model.direct(zz, aa)

        delta = (
            targets["total"][j]
            - targets["total"][i]
        )

        pair_plan = F.smooth_l1_loss(
            pp[PAIR_BATCH:]
            - pp[:PAIR_BATCH],
            delta,
            beta=.25,
        )

        pair_direct = F.smooth_l1_loss(
            qq[PAIR_BATCH:]
            - qq[:PAIR_BATCH],
            delta,
            beta=.25,
        )

        loss = (
            outcome_loss
            + terminal_loss
            + planning_loss
            + direct_loss
            + observed_value
            + imagined_value
            + consistency
            + .5 * physical
            + 2. * duration_loss
            + pair_plan
            + pair_direct
        )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(
            parameters, 5.
        )

        assert torch.isfinite(norm)

        optimizer.step()

        with torch.no_grad():

            # Only the new temporal encoder
            # is trainable. The spatial model
            # is unchanged.

            for p, q in zip(
                ema.gru.parameters(),
                model.encoder.gru.parameters(),
            ):

                p.lerp_(q, TAU)

        history.append(dict(
            total=float(loss.detach()),
            outcome=float(outcome_loss.detach()),
            terminal=float(terminal_loss.detach()),
            plan=float(planning_loss.detach()),
            direct=float(direct_loss.detach()),
            observed=float(observed_value.detach()),
            imagined=float(imagined_value.detach()),
            consistency=float(consistency.detach()),
            physical=float(physical.detach()),
            pair_plan=float(pair_plan.detach()),
            pair_direct=float(pair_direct.detach()),
        ))

        if step % 100 == 0:

            print(
                "[TRAIN]", arm, step,
                json.dumps({
                    k: float(np.mean([
                        r[k] for r in history[-100:]
                    ]))
                    for k in history[-1]
                }),
                flush=True,
            )

    model.eval().requires_grad_(False)

    for k, t in base.state_dict().items():

        assert torch.equal(
            t,
            model.encoder.base.state_dict()[k],
        ), k

    print(
        "[PASS] Frozen spatial encoder unchanged"
    )

    return model, history


@torch.no_grad()
def encode_replay(model, d, h, hy):

    zs = []
    ys = []

    for i in range(0, len(h), 256):

        s = slice(i, i + 256)

        zs.append(model.encode(
            d["x"][s],
            d["g"][s],
            h[s],
        ))

        ys.append(model.encode(
            d["y"][s],
            d["z"][s],
            hy[s],
        ))

    return torch.cat(zs), torch.cat(ys)


class TemporalPlanner(pl.Planner):

    def __init__(
        self, model, base, d,
        zs, ys, zbase,
    ):

        self.model = model
        self.base = base
        self.d = d

        self.zs = zs
        self.ys = ys
        self.zbase = zbase

        self.calls = {}

    @torch.no_grad()
    def score(
        self, i, mode, reference,
        child=False,
    ):

        self.bump("queries")

        a = self.d["a"][i:i+1].long()

        z = self.zs[i:i+1]

        # Use the same frozen child policy in
        # every arm and every evaluation mode.

        if mode == "frozen_v4" or child:

            return float(v4.utility(
                self.base,
                self.zbase[i:i+1],
                a,
            )[0])

        if mode == "learned_direct":

            return float(
                self.model.direct(z, a)[0, 0]
            )

        ref = None
        observed = None

        if mode == "masked":

            ref = torch.full_like(
                a, int(reference)
            )

        elif mode == "observed":

            if self.d["dynamics_valid"][i]:

                observed = self.ys[i:i+1]

                self.bump(
                    "observed_expansions"
                )

            else:

                self.bump(
                    "observed_unavailable"
                )

        else:

            assert mode == "imagined"

        score = self.model.plan(
            z, a,
            reference=ref,
            observed=observed,
        )["score"][0, 0]

        self.bump("imagined_expansions")

        assert torch.isfinite(score)

        return float(score)


@torch.no_grad()
def validation(model, d, targets, zs, ys):

    ids = d["val_ids"]

    z = zs[ids]
    a = d["a"][ids].long()

    r = model.plan(z, a)

    actual = targets["total"][ids]

    valid = d["dynamics_valid"][ids]

    label = (
        targets["local"][ids]
        + 5 * (~valid).long()
    )

    probability = r["logits"].softmax(-1)

    onehot = F.one_hot(
        label, 10
    ).float()

    report = dict(
        outcome_accuracy=float(
            (probability.argmax(-1) == label)
            .float().mean()
        ),

        outcome_nll=float(
            F.cross_entropy(
                r["logits"], label
            )
        ),

        outcome_brier=float(
            (probability - onehot)
            .square().sum(-1).mean()
        ),

        continuation_accuracy=float(
            (
                (probability[:, :5].sum(-1) >= .5)
                == valid
            ).float().mean()
        ),

        planned_utility_mae=float(
            (r["score"][:, 0] - actual[:, 0])
            .abs().mean()
        ),

        direct_utility_mae=float(
            (
                model.direct(z, a)[:, 0]
                - actual[:, 0]
            ).abs().mean()
        ),
    )

    vid = ids[valid]

    local = targets["local"][vid]

    selected = r["predicted"][valid][
        torch.arange(len(vid)), local
    ]

    tail = model.value(selected)

    observed_tail = model.value(ys[vid])

    report.update(
        successor_latent_mse=float(
            F.mse_loss(
                selected, ys[vid]
            )
        ),

        imagined_tail_mae=float(
            (
                tail - targets["tail"][vid]
            ).abs().mean()
        ),

        observed_tail_mae=float(
            (
                observed_tail
                - targets["tail"][vid]
            ).abs().mean()
        ),

        imagined_observed_value_gap=float(
            (tail - observed_tail)
            .abs().mean()
        ),
    )

    return report


def main():

    assert not RESULT.exists()

    torch.set_num_threads(2)

    source_hashes = dict(
        read(
            v4.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for path in (
        Path(__file__),
        Path(v5.__file__),
        Path(v4.__file__),
        Path(pl.__file__),
        Path(lp.__file__),
        OUT / "replay.npz",
        OUT / "evaluation_trees.json",
        v4.RESULT / "paired.pt",
        v4.RESULT / "protocol.json",
    ):

        source_hashes[str(path)] = sha(path)

    verify(source_hashes)

    d = pl.load_data()

    records, trees, sequences, pairs, \
        old_seeds, branchable = scaling.load()

    assert len(records) == len(d["x"])

    train_seeds = set(
        d["seeds"][d["train_ids"]].tolist()
    )

    val_seeds = set(
        d["seeds"][d["val_ids"]].tolist()
    )

    assert not train_seeds & val_seeds

    train_groups, informative, train_report = (
        v4.build_groups(d, trees, train_seeds)
    )

    val_groups, _, val_report = (
        v4.build_groups(d, trees, val_seeds)
    )

    assert train_groups
    assert val_groups

    targets = v5.build_targets(d, trees)

    h, hy, mean, std, archive_hashes = (
        build_histories(d, trees)
    )

    source_hashes.update(archive_hashes)

    base = lp.load_paired()

    zbase = pl.encode_all(base, d)

    assert zbase.shape[-1] == 128

    # Preflight every arm before creating a
    # result directory or saving a checkpoint.

    parameter_counts = {}

    for arm in ARMS:

        print("\n[PREFLIGHT]", arm)

        smoke, hist = train_arm(
            arm, base, mean, std,
            d, h, hy,
            targets, train_groups,
            updates=2,
        )

        parameter_counts[arm] = sum(
            p.numel()
            for p in smoke.parameters()
        )

        print(
            "[SMOKE LOSS]",
            json.dumps(hist[-1]),
        )

        with torch.no_grad():

            ids = d["train_ids"][:4]

            z = smoke.encode(
                d["x"][ids],
                d["g"][ids],
                h[ids],
            )

            a = d["a"][ids].long()

            pred = smoke.plan(z, a)

            assert z.shape == (4, LATENT)

            assert pred["score"].shape == (
                4, 5
            )

            assert torch.isfinite(
                pred["score"]
            ).all()

            assert torch.allclose(
                pred["logits"]
                .softmax(-1).sum(-1),
                torch.ones(4),
            )

            if not smoke.stochastic:

                assert torch.allclose(
                    pred["predicted"][:, 0],
                    pred["predicted"][:, 4],
                )

            if smoke.blind:

                altered = (a + 1) % 4

                assert torch.equal(
                    smoke.transition(z, a),
                    smoke.transition(z, altered),
                )

        del smoke, hist

    assert len(set(
        parameter_counts.values()
    )) == 1

    print(
        "[PARAMETER COUNTS]",
        json.dumps(parameter_counts),
    )

    print(
        "[PASS] All four arms operational"
    )

    RESULT.mkdir(parents=True)

    protocol = dict(
        source_hashes=source_hashes,
        seed=SEED,
        updates=UPDATES,
        batch=BATCH,
        pair_batch=PAIR_BATCH,
        learning_rate=LR,
        arms=list(ARMS),
        history_shape=list(HISTORY),
        latent=LATENT,
        train_seeds=sorted(train_seeds),
        validation_seeds=sorted(val_seeds),
        parameter_counts=parameter_counts,
        snapshot_repeats_last_frame=True,
        frozen_spatial_encoder=True,
        fixed_v4_child=True,
        candidate_prediction_gate=False,
        direct_q_blending=False,
        continuation_value_prefixes=5,
        incoming_evaluation_prefix=0,
        validation_is_development=True,
        simulator=False,
    )

    dump(
        RESULT / "protocol.json",
        protocol,
    )

    results = dict(
        complete=False,
        arms={},
    )

    for arm in ARMS:

        print(
            "\n========== ARM",
            arm, "=========="
        )

        model, history = train_arm(
            arm, base, mean, std,
            d, h, hy,
            targets, train_groups,
        )

        path = RESULT / f"{arm}.pt"

        torch.save(dict(
            model=model.state_dict(),
            arm=arm,
            protocol_sha256=sha(
                RESULT / "protocol.json"
            ),
        ), path)

        dump(
            RESULT / f"{arm}_history.json",
            history,
        )

        zs, ys = encode_replay(
            model, d, h, hy
        )

        metrics = validation(
            model, d, targets, zs, ys
        )

        print(
            "[VALIDATION]", arm,
            json.dumps(metrics)
        )

        planner = TemporalPlanner(
            model, base, d,
            zs, ys, zbase,
        )

        methods = {}
        ranks = {}

        for mode in MODES:

            if mode == "masked" and model.blind:
                continue

            ranks[mode] = v5.ranking(
                planner, val_groups, mode
            )

            print(
                "[RANKING]", arm, mode,
                json.dumps(ranks[mode]),
            )

            result = pl.evaluate(
                planner, mode
            )

            methods[mode] = result

            print(
                "[PLANNING]", arm, mode,
                json.dumps({
                    k: v for k, v in result.items()
                    if k != "decisions"
                }),
            )

        comparisons = {}

        for a, b in (
            ("imagined", "frozen_v4"),
            ("imagined", "learned_direct"),
            ("imagined", "masked"),
            ("observed", "imagined"),
        ):

            if a not in methods or b not in methods:
                continue

            name = f"{a}_vs_{b}"

            comparisons[name] = pl.compare(
                methods[a], methods[b]
            )

            print(
                "[PAIRED]", arm, name,
                json.dumps(comparisons[name]),
            )

        results["arms"][arm] = dict(
            checkpoint=str(path),
            validation=metrics,
            ranking=ranks,
            methods=methods,
            comparisons=comparisons,
        )

        dump(
            RESULT / "results.json",
            results,
        )

        verify(source_hashes)

        del model, zs, ys, planner

    comparisons = {}

    for a, b in (
        (
            "temporal_deterministic",
            "snapshot_deterministic",
        ),
        (
            "temporal_stochastic",
            "temporal_deterministic",
        ),
        (
            "temporal_stochastic",
            "temporal_blind",
        ),
    ):

        name = f"{a}_vs_{b}"

        comparisons[name] = pl.compare(
            results["arms"][a]["methods"]["imagined"],
            results["arms"][b]["methods"]["imagined"],
        )

        print(
            "[CROSS ARM]", name,
            json.dumps(comparisons[name]),
        )

    results["cross_arm"] = comparisons

    print("\n========== FINAL TABLE ==========")

    for arm, r in results["arms"].items():

        print(
            "[VALIDATION]", arm,
            json.dumps(r["validation"]),
        )

        for mode, m in r["methods"].items():

            print(
                "[SUMMARY]", arm, mode,
                "peak", m["peak"],
                "final", m["final"],
                "four_peak", m["four_peak"],
                "four_final", m["four_final"],
                "root_rank",
                r["ranking"][mode]["root"]["accuracy"],
            )

    verify(source_hashes)

    results["complete"] = True

    dump(
        RESULT / "results.json",
        results,
    )

    print("[PASS] V7 complete")
    print("[PASS] Parameter-matched temporal ablation")
    print("[PASS] Equal training budgets")
    print("[PASS] Explicit stochastic outcome model")
    print("[PASS] Independent blind dynamics")
    print("[PASS] Frozen V4 child policy")
    print("[PASS] Existing datasets unchanged")
    print("[PASS] Existing checkpoints unchanged")


if __name__ == "__main__":
    main()
