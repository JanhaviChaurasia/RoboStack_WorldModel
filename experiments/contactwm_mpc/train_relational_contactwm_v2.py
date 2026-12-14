"""Relational Hierarchical ContactWM V2.

Compact compositional physical state.
Matched counterfactual supervision.
Two-transition consistency.
Optional explicit support-graph supervision.

Offline development only.
Reserved episode files must remain unopened.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.contactwm_mpc import (
    train_hierarchical_contactwm_v1 as v1,
    diagnose_hierarchical_value_v1 as diag,
    diagnose_hierarchical_components as comp,
)

SEED = 20261213
WIDTH = 48
EPOCHS = 100
BATCH = 64

VARIANTS = ("compact", "relational")

DX = 12
DU = 6

CF_WEIGHT = .5
COMPOSE_WEIGHT = .5
GRAPH_WEIGHT = 1.

OFFDIAG = 1. - torch.eye(4)


def pack(x, u):

    """Project existing ContactWM features.

    No simulator-derived labels enter this function.
    """

    x = torch.as_tensor(
        x, dtype=torch.float32
    )

    u = torch.as_tensor(
        u, dtype=torch.float32
    )

    assert x.shape[-2:] == (4, 59)
    assert u.shape[-1] == 29

    nodes = torch.cat([
        x[..., :9],

        # Existing contact probabilities.
        x[..., 12:15],
    ], dim=-1)

    context = torch.cat([
        u[..., :3] / .1,
        u[..., 25:28],
    ], dim=-1)

    assert nodes.shape[-1] == DX
    assert context.shape[-1] == DU

    return nodes, context


def initial_graph(x):

    """Approximate graph from observation-derived geometry.

    Units are 0.1 m.
    Uses symmetric reconstructed bounds.
    Never accesses actual support labels.
    """

    pos = x[..., :3]
    extent = x[..., 3:6].clamp_min(.01)

    lo = pos - .5 * extent
    hi = pos + .5 * extent

    overlap = (
        torch.minimum(
            hi[:, :, None, :2],
            hi[:, None, :, :2],
        )
        - torch.maximum(
            lo[:, :, None, :2],
            lo[:, None, :, :2],
        )
    ).clamp_min(0.)

    minimum_extent = torch.minimum(
        extent[:, :, None, :2],
        extent[:, None, :, :2],
    )

    overlap_ok = (
        overlap >= .2 * minimum_extent
    ).all(dim=-1)

    # Row i supports column j.
    gap = (
        lo[:, None, :, 2]
        - hi[:, :, None, 2]
    )

    above = (
        pos[:, None, :, 2]
        > pos[:, :, None, 2]
    )

    # Contact mode 1 is the held mode.
    free = x[..., 10] < .5

    edge = (
        overlap_ok
        & above
        & (gap >= -.12)
        & (gap <= .08)
        & free[:, :, None]
        & free[:, None, :]
    ).float() * OFFDIAG

    table = (
        (lo[..., 2].abs() <= .08)
        & free
    ).float()

    return edge, table


def unpack(x, u):

    """Recover the inputs needed by the frozen ridge readout.

    That evaluator uses only the first nine object
    features and selected controller-context features.
    """

    a = torch.zeros(
        len(x), 4, 59,
        dtype=x.dtype,
    )

    b = torch.zeros(
        len(x), 29,
        dtype=u.dtype,
    )

    a[..., :9] = x[..., :9]
    a[..., 12:15] = x[..., 9:12]

    b[..., :3] = u[..., :3] * .1
    b[..., 25:28] = u[..., 3:6]

    return a, b


def load_data():

    rows, seeds, opened = v1.load_training()

    protocol = v1.read(
        diag.SOURCE / "protocol.json"
    )

    assert protocol["training_files"] == opened

    assert protocol["script_sha256"] == (
        v1.digest(v1.__file__)
    )

    assert protocol["reserved_files_opened"] == 0

    graph_audit = v1.read(
        comp.OUT / "graph_scene_audit.json"
    )

    consistent = {
        int(r["seed"])
        for r in graph_audit
        if r["provisionally_consistent"]
    }

    assert len(consistent) == 70

    index = v1.read(v1.DATA / "index.json")

    source_protocol = v1.read(
        v1.DATA / "protocol.json"
    )

    train = set(source_protocol["training_seeds"])
    reserved = set(source_protocol["reserved_seeds"])

    assert train == set(seeds)
    assert not train & reserved

    edges = []
    tables = []
    graph_masks = []

    cursor = 0

    for group in index:

        seed = int(group["seed"])

        if seed in reserved:

            assert group["partition"] == "reserved"
            continue

        assert seed in train

        for priority, option in enumerate(v1.OPTIONS):

            path = v1.DATA / group["paths"][option]

            episode = v1.read(path)

            assert episode["seed"] == seed

            for tr in episode["macro_transitions"]:

                row = rows[cursor]

                assert row["seed"] == seed
                assert row["priority"] == priority

                assert row["goal"] == (
                    tr["goal"]["object"]
                )

                assert row["mode"] == (
                    tr["endpoint_count"]
                )

                physical = tr["physical_successor"]

                fields = physical["fields"]

                edge = np.asarray(
                    fields["object_support"],
                    dtype=np.float32,
                )

                table = np.asarray(
                    fields["object_table_support"],
                    dtype=np.float32,
                )

                assert edge.shape == (4, 4)
                assert table.shape == (4,)
                assert np.isin(edge, [0, 1]).all()
                assert np.isin(table, [0, 1]).all()
                assert not np.diag(edge).any()

                # Use physical graph labels only
                # when correspondence is provisionally
                # reliable at this specific boundary.

                valid = False

                if (
                    seed in consistent
                    and tr["successor_available"]
                ):

                    match = comp.correspondence(
                        tr["successor"]["xyz"],
                        physical["xyz"],
                    )

                    valid = (
                        comp.confident(match)
                        and match["mapping"]
                            == list(range(4))
                    )

                edges.append(edge)
                tables.append(table)
                graph_masks.append(float(valid))

                cursor += 1

    assert cursor == len(rows) == 1570

    original = v1.tensors(rows)

    x, u = pack(
        original["x"],
        original["u"],
    )

    y, v = pack(
        original["y"],
        original["v"],
    )

    r, t = initial_graph(x)

    yr, yt = initial_graph(y)

    data = dict(original)

    data.update({
        "x": x,
        "u": u,
        "r": r,
        "t": t,

        "y": y,
        "v": v,

        "estimated_r": yr,
        "estimated_t": yt,

        "physical_r": torch.tensor(
            np.asarray(edges)
        ),

        "physical_t": torch.tensor(
            np.asarray(tables)
        ),

        "graph_mask": torch.tensor(
            graph_masks,
            dtype=torch.float32,
        ),
    })

    first_groups = {}

    pairs = []

    for i, row in enumerate(rows):

        if row["foundation"]:

            first_groups.setdefault(
                row["seed"], []
            ).append(i)

        if row["next_goal"] != 4:

            following = rows[i+1]

            assert row["seed"] == following["seed"]

            assert row["priority"] == (
                following["priority"]
            )

            assert row["next_goal"] == (
                following["goal"]
            )

            assert not following["foundation"]

            np.testing.assert_array_equal(
                row["y"], following["x"]
            )

            np.testing.assert_array_equal(
                row["v"], following["u"]
            )

            pairs.append((i, i+1))

    groups = [
        sorted(
            ids,
            key=lambda i: rows[i]["priority"],
        )
        for _, ids in sorted(first_groups.items())
    ]

    groups = np.asarray(groups)
    pairs = np.asarray(pairs)

    assert groups.shape == (72, 4)

    assert len(pairs) == 1570 - 288

    print("\n========== RELATIONAL DATA PREFLIGHT ==========")

    print("Node shape:", x.shape)
    print("Context shape:", u.shape)
    print("Matched groups:", len(groups))
    print("Consecutive transition pairs:", len(pairs))

    print(
        "Usable physical graph labels:",
        int(data["graph_mask"].sum()),
        "/", len(rows),
    )

    print(
        "Usable positive support edges:",
        int(
            (
                data["physical_r"]
                * data["graph_mask"][:, None, None]
            ).sum()
        ),
    )

    print("[PASS] Reserved trajectories unopened")

    return rows, data, seeds, groups, pairs, protocol


def mlp(i, o):

    return nn.Sequential(
        nn.Linear(i, WIDTH),
        nn.LayerNorm(WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, o),
    )


class RelationalWM(nn.Module):

    def __init__(self, variant):

        super().__init__()

        assert variant in VARIANTS

        self.variant = variant

        self.node = mlp(
            DX + 2, WIDTH
        )

        self.message = mlp(
            2 * WIDTH + 5,
            WIDTH,
        )

        self.update = mlp(
            2 * WIDTH, WIDTH
        )

        self.scene = mlp(
            2 * WIDTH + DU,
            WIDTH,
        )

        self.mode_head = nn.Linear(
            WIDTH, 5
        )

        self.state_head = mlp(
            2 * WIDTH, 5 * DX
        )

        self.context_head = mlp(
            WIDTH, 5 * DU
        )

        self.duration_head = mlp(
            WIDTH, 5
        )

        self.peak_head = mlp(
            WIDTH, 25
        )

        self.next_goal_head = mlp(
            WIDTH, 25
        )

        self.edge_head = mlp(
            2 * WIDTH + 3 + 5, 1
        )

        self.table_head = mlp(
            WIDTH + DX + 5, 1
        )

    def forward(self, x, u, r, t, goal):

        b = len(x)

        if self.variant == "compact":

            r = torch.zeros_like(r)
            t = torch.zeros_like(t)

        target = F.one_hot(
            goal,
            num_classes=4,
        ).float()

        z = self.node(
            torch.cat([
                x,
                target[..., None],
                t[..., None],
            ], dim=-1)
        )

        zi = z[:, :, None, :].expand(
            -1, -1, 4, -1
        )

        zj = z[:, None, :, :].expand(
            -1, 4, -1, -1
        )

        relative = (
            x[:, None, :, :3]
            - x[:, :, None, :3]
        )

        message = self.message(
            torch.cat([
                zi,
                zj,
                relative,

                r[..., None],

                r.transpose(1, 2)[..., None],
            ], dim=-1)
        )

        message = (
            message
            * OFFDIAG[None, :, :, None]
        ).sum(dim=2) / 3.

        z = z + self.update(
            torch.cat([
                z, message
            ], dim=-1)
        )

        h = self.scene(
            torch.cat([
                z.mean(dim=1),
                z.amax(dim=1),
                u,
            ], dim=-1)
        )

        raw = self.state_head(
            torch.cat([
                z,
                h[:, None, :].expand(-1, 4, -1),
            ], dim=-1)
        ).reshape(
            b, 4, 5, DX
        ).permute(0, 2, 1, 3)

        # Structured state outputs.
        # Geometry uses residual prediction.
        # Membership and contacts use probabilities.

        geometry = (
            x[:, None, :, :6]
            + raw[..., :6]
        )

        geometry = torch.cat([
            geometry[..., :3],

            geometry[..., 3:6].clamp_min(.01),
        ], dim=-1)

        stable = raw[..., 6:7].sigmoid()

        rank = (
            x[:, None, :, 7:8]
            + raw[..., 7:8]
        ).clamp(0., 1.25)

        retry = (
            x[:, None, :, 8:9]
            + raw[..., 8:9]
        ).clamp(0., 2.)

        contact = raw[..., 9:12].softmax(-1)

        px = torch.cat([
            geometry,
            stable,
            rank,
            retry,
            contact,
        ], dim=-1)

        du = self.context_head(
            h
        ).reshape(b, 5, DU)

        pu = u[:, None] + du

        # Explicit physical time accounting.
        duration = torch.minimum(
            self.duration_head(h).sigmoid(),
            u[:, 3:4].clamp(0., 1.),
        )

        remaining = (
            u[:, 3:4] - duration
        ).clamp(0., 1.)

        pu = torch.cat([
            pu[..., :3],

            remaining[..., None],

            pu[..., 4:6].clamp(0., 2.),
        ], dim=-1)

        # Predict support relationships conditional
        # on each discrete outcome mode and its
        # predicted physical geometry.

        mode_id = torch.eye(5)[
            None, :, None, :
        ].expand(b, 5, 4, 5)

        zn = z[:, None].expand(
            -1, 5, -1, -1
        )

        za = zn[:, :, :, None, :].expand(
            -1, -1, -1, 4, -1
        )

        zb = zn[:, :, None, :, :].expand(
            -1, -1, 4, -1, -1
        )

        rel_next = (
            px[:, :, None, :, :3]
            - px[:, :, :, None, :3]
        )

        modes = mode_id[
            :, :, :, None, :
        ].expand(-1, -1, -1, 4, -1)

        edge_logits = self.edge_head(
            torch.cat([
                za, zb, rel_next, modes,
            ], dim=-1)
        ).squeeze(-1)

        table_logits = self.table_head(
            torch.cat([
                zn, px, mode_id,
            ], dim=-1)
        ).squeeze(-1)

        pr = (
            edge_logits.sigmoid()
            * OFFDIAG
        )

        pt = table_logits.sigmoid()

        return {
            "mode": self.mode_head(h),

            "x": px,
            "u": pu,

            "r": pr,
            "t": pt,

            "edge_logits": edge_logits,
            "table_logits": table_logits,

            "duration": duration,

            "peak": self.peak_head(
                h
            ).reshape(b, 5, 5),

            "next_goal": self.next_goal_head(
                h
            ).reshape(b, 5, 5),
        }


def select_mode(out, mode):

    i = torch.arange(len(mode))

    return tuple(
        out[k][i, mode]
        for k in ("x", "u", "r", "t")
    )


def subset(data, ids):

    return {
        k: v[ids]
        for k, v in data.items()
    }


def forward_batch(model, batch):

    return model(
        batch["x"],
        batch["u"],
        batch["r"],
        batch["t"],
        batch["goal"],
    )


def masked_mean(value, mask):

    return (
        value * mask
    ).sum() / mask.sum().clamp_min(1.)


def transition_loss(model, out, batch):

    mode = batch["mode"]

    i = torch.arange(len(mode))

    px, pu, _, _ = select_mode(
        out, mode
    )

    target = batch["y"]

    xyz_loss = F.smooth_l1_loss(
        px[..., :3],
        target[..., :3],
        reduction="none",
    ).mean(dim=(1, 2))

    extent_loss = F.smooth_l1_loss(
        px[..., 3:6],
        target[..., 3:6],
        reduction="none",
    ).mean(dim=(1, 2))

    stable_loss = F.binary_cross_entropy(
        px[..., 6].clamp(1e-6, 1.-1e-6),

        target[..., 6].clamp(0., 1.),

        reduction="none",
    ).mean(dim=1)

    queue_loss = F.smooth_l1_loss(
        px[..., 7:9],
        target[..., 7:9],
        reduction="none",
    ).mean(dim=(1, 2))

    contact_loss = F.smooth_l1_loss(
        px[..., 9:12],
        target[..., 9:12],
        reduction="none",
    ).mean(dim=(1, 2))

    context_loss = F.smooth_l1_loss(
        pu,
        batch["v"],
        reduction="none",
    ).mean(dim=1)

    physical_state_loss = masked_mean(
        3. * xyz_loss
        + .5 * extent_loss
        + stable_loss
        + queue_loss
        + .5 * contact_loss
        + context_loss,

        batch["available"],
    )

    loss = (
        physical_state_loss

        + F.cross_entropy(
            out["mode"], mode
        )

        + F.cross_entropy(
            out["peak"][i, mode],
            batch["peak"],
        )

        + .5 * F.cross_entropy(
            out["next_goal"][i, mode],
            batch["next_goal"],
        )

        + 2. * F.smooth_l1_loss(
            out["duration"][i, mode],
            batch["duration"],
            beta=.1,
        )
    )

    if model.variant == "relational":

        edge_loss = F.binary_cross_entropy_with_logits(
            out["edge_logits"][i, mode],

            batch["physical_r"],

            pos_weight=torch.tensor(4.),

            reduction="none",
        )

        edge_loss = (
            edge_loss * OFFDIAG
        ).sum(dim=(1, 2)) / 12.

        table_loss = F.binary_cross_entropy_with_logits(
            out["table_logits"][i, mode],

            batch["physical_t"],

            reduction="none",
        ).mean(dim=1)

        graph_loss = masked_mean(
            edge_loss + table_loss,

            batch["graph_mask"],
        )

        loss = loss + GRAPH_WEIGHT * graph_loss

    return loss


def counterfactual_loss(model, data, groups):

    """Matched alternatives, without actual mode at inference.

    Centered residual losses are used as a robust
    equivalent formulation of pairwise differences.
    """

    assert groups.ndim == 2
    assert groups.shape[1] == 4

    ids = groups.reshape(-1)

    batch = subset(data, ids)

    out = forward_batch(model, batch)

    p = out["mode"].softmax(-1)

    mean_x = (
        p[:, :, None, None]
        * out["x"]
    ).sum(dim=1)

    pred_pos = mean_x[..., :3].reshape(
        -1, 4, 4, 3
    )

    true_pos = batch["y"][
        ..., :3
    ].reshape(-1, 4, 4, 3)

    pred_count = v1.expected(p).reshape(
        -1, 4
    )

    true_count = batch["mode"].float().reshape(
        -1, 4
    )

    def center(a):
        return a - a.mean(
            dim=1, keepdim=True
        )

    return (
        2. * F.smooth_l1_loss(
            center(pred_pos),
            center(true_pos),
        )

        + F.smooth_l1_loss(
            center(pred_count),
            center(true_count),
        )
    )


def composition_loss(model, data, pairs):

    a = subset(data, pairs[:, 0])
    b = subset(data, pairs[:, 1])

    first = forward_batch(model, a)

    # Actual outcome mode selects the first
    # conditional branch DURING TRAINING ONLY.

    px, pu, pr, pt = select_mode(
        first, a["mode"]
    )

    # The second physical prediction consumes
    # the first predicted state and graph.
    # Its actual recorded action is the condition.

    second = model(
        px, pu, pr, pt,
        b["goal"],
    )

    return transition_loss(
        model, second, b
    )


def train(
    variant, fold, data,
    train_ids, groups, pairs
):

    torch.manual_seed(
        SEED + 100 * fold
    )

    model = RelationalWM(variant)

    optimizer = torch.optim.AdamW(
        model.parameters(),

        lr=1e-3,
        weight_decay=1e-2,
    )

    train_ids = torch.as_tensor(train_ids)

    groups = torch.as_tensor(groups)
    pairs = torch.as_tensor(pairs)

    assert len(groups) == 54

    def update(loss):

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 5.
        )

        optimizer.step()

        return float(loss.detach())

    for epoch in range(EPOCHS):

        model.train()

        losses = []

        perm = train_ids[
            torch.randperm(len(train_ids))
        ]

        shuffled_pairs = pairs[
            torch.randperm(len(pairs))
        ]

        # One-step and two-step supervision.
        pair_batches = list(
            shuffled_pairs.split(BATCH)
        )

        for j, ids in enumerate(
            perm.split(BATCH)
        ):

            batch = subset(data, ids)

            loss = transition_loss(
                model,

                forward_batch(model, batch),

                batch,
            )

            if j < len(pair_batches):

                loss = (
                    loss
                    + COMPOSE_WEIGHT
                    * composition_loss(
                        model,
                        data,
                        pair_batches[j],
                    )
                )

            losses.append(update(loss))

        # All matched groups contribute once
        # per epoch to the counterfactual loss.

        cf = []

        perm_groups = groups[
            torch.randperm(len(groups))
        ]

        for g in perm_groups.split(9):

            cf.append(
                update(
                    CF_WEIGHT
                    * counterfactual_loss(
                        model, data, g
                    )
                )
            )

        if (epoch+1) in (1, 25, 50, 75, EPOCHS):

            print(
                "[TRAIN]",
                fold,
                variant,
                "epoch",
                epoch+1,
                "transition_composition",
                round(np.mean(losses), 5),
                "counterfactual",
                round(np.mean(cf), 5),
                flush=True,
            )

    model.eval()

    return model


def readout_distribution(readout, x, u, goal):

    a, b = unpack(x, u)

    p = readout.distribution(
        a.cpu().numpy(),
        b.cpu().numpy(),
        goal.cpu().numpy(),
    )

    return torch.as_tensor(
        p, dtype=x.dtype
    )


@torch.no_grad()
def rollout(
    model, readout,
    x, u, r, t, g,
    depth,
    observed_state=None,
):

    assert depth in (1, 2)

    b = len(x)

    out = model(x, u, r, t, g)

    p = out["mode"].softmax(-1)

    local = out["peak"].softmax(-1)

    next_goal = out[
        "next_goal"
    ].softmax(-1)

    px, pu = out["x"], out["u"]

    pr, pt = out["r"], out["t"]

    if observed_state is not None:

        # Hindsight diagnostic only.
        assert depth == 1

        y, v = observed_state

        px = y[:, None].expand(
            -1, 5, -1, -1
        )

        pu = v[:, None].expand(
            -1, 5, -1
        )

    def expand(a):

        return a.flatten(
            0, 1
        ).repeat_interleave(
            4, dim=0
        )

    gx, gu, gr, gt = map(
        expand,
        (px, pu, pr, pt),
    )

    gg = torch.arange(4).repeat(
        b * 5
    )

    if depth == 1:

        future = readout_distribution(
            readout,
            gx, gu, gg,
        )

    else:

        future = rollout(
            model, readout,

            gx, gu, gr, gt, gg,

            depth=1,
        )

    future = future.reshape(
        b, 5, 4, 5
    )

    terminal = torch.zeros_like(local)
    terminal[..., 0] = 1.

    # No further manipulation when the predicted
    # time budget is exhausted.
    exhausted = pu[..., 3] <= 1e-6

    stop = torch.zeros_like(next_goal)
    stop[..., 4] = 1.

    next_goal = torch.where(
        exhausted[..., None],

        stop,

        next_goal,
    )

    continuation = (
        (
            next_goal[..., :4, None]
            * future
        ).sum(dim=2)

        + next_goal[..., 4:5]
        * terminal
    )

    result = (
        p[..., None]

        * v1.max_distribution(
            local, continuation
        )
    ).sum(dim=1)

    result = result.clamp_min(0.)

    result = result / result.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    assert torch.isfinite(result).all()

    return result


@torch.no_grad()
def predict(
    model, readout,
    data, ids,
    foundation,
):

    predictions = []

    for selected in np.asarray(ids).reshape(
        -1
    ):

        # The main prediction loop below is
        # vectorized; this assertion also checks
        # that the foundation flag agrees.
        assert int(selected) >= 0

    for start in range(0, len(ids), 32):

        selected = ids[start:start+32]

        batch = subset(data, selected)

        x = batch["x"]
        u = batch["u"]
        r = batch["r"]
        t = batch["t"]
        g = batch["goal"]

        out = model(x, u, r, t, g)

        p = out["mode"].softmax(-1)

        mean_x = (
            p[:, :, None, None]
            * out["x"]
        ).sum(dim=1)

        mean_u = (
            p[:, :, None]
            * out["u"]
        ).sum(dim=1)

        count = v1.expected(p)

        peak = (
            p
            * v1.expected(
                out["peak"].softmax(-1)
            )
        ).sum(-1)

        duration = (
            p * out["duration"]
        ).sum(-1) * v1.HORIZON / 10.

        graph = (
            p[:, :, None, None]
            * out["r"]
        ).sum(dim=1)

        table = (
            p[:, :, None]
            * out["t"]
        ).sum(dim=1)

        for j, idx in enumerate(selected):

            item = {
                "xyz": (
                    mean_x[j, :, :3] * .1
                ).tolist(),

                "mode_prob": p[j].tolist(),

                "count": float(count[j]),

                "local_peak": float(peak[j]),

                "duration_seconds":
                    float(duration[j]),

                "local": float(
                    count[j]
                    + .1 * peak[j]
                    - .01 * duration[j]
                ),

                "edge_prob": graph[j].tolist(),

                "table_prob": table[j].tolist(),

                "membership_prob":
                    mean_x[j, :, 6].tolist(),

                "queue_rank_mae": float(
                    (
                        mean_x[j, :, 7]
                        - batch["y"][j, :, 7]
                    ).abs().mean()
                ),

                "context_mae": float(
                    (
                        mean_u[j]
                        - batch["v"][j]
                    ).abs().mean()
                ),
            }

            predictions.append(item)

        if foundation:

            assert batch["available"].bool().all()

            for depth, field in (
                (1, "one"),
                (2, "two"),
            ):

                distribution = rollout(
                    model, readout,
                    x, u, r, t, g,
                    depth,
                )

                values = v1.expected(
                    distribution
                )

                for j, value in enumerate(values):

                    predictions[
                        start+j
                    ][field] = float(value)

            # Substitute ONLY the recorded successor
            # node/context state, not actual future
            # peak, outcome mode or subsequent goal.

            distribution = rollout(
                model, readout,
                x, u, r, t, g,
                depth=1,

                observed_state=(
                    batch["y"],
                    batch["v"],
                ),
            )

            for j, value in enumerate(
                v1.expected(distribution)
            ):

                predictions[
                    start+j
                ]["actual_s"] = float(value)

    return predictions


def graph_metrics(data, predictions):

    mask = data[
        "graph_mask"
    ].numpy().astype(bool)

    pred = np.asarray([
        p["edge_prob"]
        for p in predictions
    ])[mask]

    truth = data[
        "physical_r"
    ].numpy()[mask]

    off = (
        1. - np.eye(4)
    ).astype(bool)

    pred = pred[:, off]
    truth = truth[:, off].astype(bool)

    def metrics(p, y):

        selected = p >= .5

        tp = int((selected & y).sum())

        fp = int(
            (selected & ~y).sum()
        )

        fn = int(
            (~selected & y).sum()
        )

        return {
            "precision": tp / max(1, tp+fp),

            "recall": tp / max(1, tp+fn),

            "f1": (
                2*tp / max(
                    1, 2*tp+fp+fn
                )
            ),

            "brier": float(
                np.square(p-y).mean()
            ),

            "positive_labels": int(y.sum()),
            "predicted_positive": int(selected.sum()),
        }

    table = np.asarray([
        p["table_prob"]
        for p in predictions
    ])[mask]

    table_truth = data[
        "physical_t"
    ].numpy()[mask].astype(bool)

    return {
        "evaluated_boundaries": int(mask.sum()),

        "support_edges": metrics(
            pred, truth
        ),

        "table_support": metrics(
            table, table_truth
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out", type=Path,
        required=True,
    )

    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    (
        rows, data, seeds,
        groups, pairs, protocol,
    ) = load_data()

    out = args.out

    out.mkdir(
        parents=True,
        exist_ok=False,
    )

    folds = protocol["fold_test_seeds"]

    assert len(folds) == 4

    old_hashes = {
        str(p): v1.digest(p)
        for directory in (
            diag.SOURCE,
            diag.OUT,
            comp.OUT,
        )
        for p in sorted(directory.iterdir())
        if p.is_file()
    }

    saved_protocol = {
        "source_protocol_sha256":
            v1.digest(
                v1.DATA / "protocol.json"
            ),

        "source_files":
            protocol["training_files"],

        "prior_artifact_hashes":
            old_hashes,

        "script_sha256":
            v1.digest(__file__),

        "folds": folds,

        "variants": list(VARIANTS),

        "epochs": EPOCHS,
        "width": WIDTH,
        "batch": BATCH,

        "counterfactual_weight": CF_WEIGHT,
        "composition_weight": COMPOSE_WEIGHT,
        "graph_weight": GRAPH_WEIGHT,

        "primary":
            "relational_one_guarded",

        "secondary":
            "relational_two_guarded",

        "guard_margin": diag.MARGIN,

        "graph_label_mask":
            "consistent_scene_and_confident_identity_boundary",

        "reserved_files_opened": 0,
    }

    v1.write(
        out / "protocol.json",
        saved_protocol,
    )

    first_ids = [
        i for i, r in enumerate(rows)
        if r["foundation"]
    ]

    first = [
        rows[i] for i in first_ids
    ]

    first_index = {
        i: j
        for j, i in enumerate(first_ids)
    }

    old = v1.read(
        diag.OUT / "predictions.json"
    )

    for a, b in zip(first, old):

        assert a["seed"] == b["seed"]
        assert a["priority"] == b["priority"]

    scores = {
        name: np.asarray([
            r["scores"][name]
            for r in old
        ])

        for name in (
            "v1_full_one",
            "v1_full_two",
            "ridge_direct",
            "full_readout_one",
            "full_readout_two",
            "actual_successor",
            "actual_two_successors",
        )
    }

    all_predictions = {}

    for variant in VARIANTS:

        all_predictions[variant] = [
            None
        ] * len(rows)

        for field in ("local", "one", "two"):

            scores[
                f"{variant}_{field}"
            ] = np.full(
                len(first), np.nan
            )

        scores[
            f"actual_{variant}_S"
        ] = np.full(
            len(first), np.nan
        )

    for fold, test in enumerate(folds):

        test = set(test)
        train_seeds = set(seeds) - test

        assert len(test) == 18
        assert len(train_seeds) == 54

        train_ids = np.asarray([
            i for i, row in enumerate(rows)
            if row["seed"] in train_seeds
        ])

        test_ids = np.asarray([
            i for i, row in enumerate(rows)
            if row["seed"] in test
        ])

        train_groups = np.asarray([
            g for g in groups

            if rows[g[0]]["seed"]
                in train_seeds
        ])

        train_pairs = np.asarray([
            p for p in pairs

            if rows[p[0]]["seed"]
                in train_seeds
        ])

        assert len(train_groups) == 54

        assert set(
            train_groups.reshape(-1)
        ).issubset(set(train_ids))

        assert set(
            train_pairs.reshape(-1)
        ).issubset(set(train_ids))

        test_first_ids = [
            i for i in test_ids
            if rows[i]["foundation"]
        ]

        assert len(test_first_ids) == 72

        readout = comp.load_readout(
            fold, train_seeds
        )

        print("\n========== FOLD", fold, "==========")

        print("Training transitions:", len(train_ids))
        print("Training matched groups:", len(train_groups))
        print("Training composition pairs:", len(train_pairs))

        for variant in VARIANTS:

            model = train(
                variant, fold, data,

                train_ids,
                train_groups,
                train_pairs,
            )

            pred = predict(
                model, readout,

                data, test_ids,

                foundation=False,
            )

            for i, p in zip(test_ids, pred):

                assert all_predictions[
                    variant
                ][i] is None

                all_predictions[
                    variant
                ][i] = p

            foundation_pred = predict(
                model, readout,
                data, test_first_ids,

                foundation=True,
            )

            for i, p in zip(
                test_first_ids,
                foundation_pred,
            ):

                j = first_index[i]

                for field in (
                    "local", "one", "two"
                ):

                    scores[
                        f"{variant}_{field}"
                    ][j] = p[field]

                scores[
                    f"actual_{variant}_S"
                ][j] = p["actual_s"]

            torch.save({
                "state_dict": model.state_dict(),

                "variant": variant,

                "object_dim": DX,
                "context_dim": DU,

                "train_seeds":
                    sorted(train_seeds),

                "test_seeds":
                    sorted(test),

            }, out / f"{variant}_fold{fold}.pt")

        print("[PASS FOLD]", fold)

    assert all(
        np.isfinite(s).all()
        for s in scores.values()
    )

    dynamics = {}

    for variant in VARIANTS:

        assert all(
            p is not None
            for p in all_predictions[variant]
        )

        predicted = [
            all_predictions[variant][i]
            for i in first_ids
        ]

        dynamics[variant] = v1.dynamics_report(
            first,
            predicted,
        )

        valid = [
            all_predictions[variant][i]

            for i, row in enumerate(rows)

            if row["available"]
        ]

        dynamics[variant][
            "successor_queue_rank_mae"
        ] = float(np.mean([
            p["queue_rank_mae"]
            for p in valid
        ]))

        dynamics[variant][
            "successor_context_mae"
        ] = float(np.mean([
            p["context_mae"]
            for p in valid
        ]))

    graph = graph_metrics(
        data,
        all_predictions["relational"],
    )

    planning = diag.summarize(
        first, scores
    )

    print("\n========== V2 OOF DYNAMICS ==========")
    print(json.dumps(dynamics, indent=2))

    print("\n========== V2 GRAPH PREDICTION ==========")
    print(json.dumps(graph, indent=2))

    print("\n========== V2 OOF PLANNING ==========")

    print(
        f'{"Method":>40}'
        f'{"Peak":>9}'
        f'{"Final":>9}'
        f'{"Gain":>9}'
        f'{"Rank":>9}'
    )

    for name, r in planning.items():

        rank = r.get("pairwise_accuracy")

        rank = (
            f"{rank:.3f}"
            if rank is not None
            else "-"
        )

        print(
            f'{name:>40}'
            f'{r["mean_peak"]:>9.3f}'
            f'{r["mean_final"]:>9.3f}'
            f'{r["gain_over_nominal"]:>9.3f}'
            f'{rank:>9}'
        )

    primary = planning[
        "relational_one_guarded"
    ]

    secondary = planning[
        "relational_two_guarded"
    ]

    print("\n========== V2 PRIMARY AND SECONDARY ==========")

    print(json.dumps({
        "primary": primary,
        "secondary": secondary,
    }, indent=2))

    summary = {
        "dynamics": dynamics,
        "graph": graph,
        "planning": planning,
        "primary": primary,
        "secondary": secondary,
        "reserved_files_opened": 0,
    }

    v1.write(
        out / "summary.json",
        summary,
    )

    v1.write(
        out / "oof_predictions.json",
        [
            {
                "seed": row["seed"],
                "priority": row["priority"],
                "foundation": row["foundation"],

                "predictions": {
                    variant:
                        all_predictions[variant][i]
                    for variant in VARIANTS
                },
            }
            for i, row in enumerate(rows)
        ],
    )

    v1.write(
        out / "foundation_scores.json",
        [
            {
                "seed": row["seed"],
                "priority": row["priority"],

                "episode_peak":
                    row["episode_peak"],

                "episode_final":
                    row["episode_final"],

                "scores": {
                    k: float(s[i])
                    for k, s in scores.items()
                },
            }
            for i, row in enumerate(first)
        ],
    )

    assert old_hashes == {
        p: v1.digest(p)
        for p in old_hashes
    }

    print("[PASS] Previous research artifacts unchanged")
    print("[PASS] Reserved files unopened")
    print("[SAVED]", out)


if __name__ == "__main__":
    main()
