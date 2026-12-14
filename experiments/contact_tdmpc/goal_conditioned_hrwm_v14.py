"""Goal-conditioned extension of the expanded compact HRWM.

Matched training-budget control.
One-step physical and counterfactual supervision.
Original ContactWM and D1-Recovery remain frozen.
"""

import itertools
import json
import copy
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import repair_expanded_d1_v11 as r
from . import expanded_hrwm_v9 as v9
from . import continuation_hrwm_v10 as v10

from .dataset import read, sha, verify

p = r.p
v = r.v

OUT = Path(
    "experiments/contact_tdmpc/runs/"
    "goal_conditioned_hrwm_v14"
)

SEED = 2026121314
UPDATES = 600
BATCH = 64
LR = 2e-4
GOAL_DIM = 59

ARMS = (
    "frozen",
    "continued",
    "goal_conditioned",
)

PERMS = torch.tensor(
    list(itertools.permutations(range(4))),
    dtype=torch.long,
)


# ============================================================
# Physical action representation
# ============================================================

def encode_goal(goal):

    source = np.asarray(
        goal["source"], np.float32
    ).reshape(3)

    xy = np.asarray(
        goal["goal_xy"], np.float32
    ).reshape(2)

    center = np.asarray(
        goal["center"], np.float32
    ).reshape(3)

    opened = np.asarray(
        goal["open"], np.float32
    ).reshape(22)

    closed = np.asarray(
        goal["closed"], np.float32
    ).reshape(22)

    support = goal["support_height"]

    order = list(map(
        int, goal["execution_order"]
    ))

    assert len(set(order)) == len(order)

    rank = np.full(
        4, 1.25, np.float32
    )

    for j, i in enumerate(order):
        rank[i] = j / 4.

    z = np.concatenate([
        source / .1,
        xy / .1,
        center / .1,
        opened,
        closed,
        np.asarray([
            float(goal["clearance"]) / .1,
            float(support) / .1
                if support is not None else 0.,
            float(support is not None),
        ], np.float32),
        rank,
    ])

    assert z.shape == (GOAL_DIM,)
    assert np.isfinite(z).all()

    return z


# ============================================================
# Original compact architecture + goal embedding
# ============================================================

class GoalModel(p.Model):

    def __init__(self, base):

        super().__init__(
            base.mode,
            w=64,
        )

        assert not self.rich
        assert not self.mask
        assert self.k == 1

        self.load_state_dict(
            base.state_dict(),
            strict=True,
        )

        self.goal_adapter = nn.Linear(
            GOAL_DIM, 64
        )

        nn.init.zeros_(
            self.goal_adapter.weight
        )

        nn.init.zeros_(
            self.goal_adapter.bias
        )

    def forward(self, x, g, r, u, a):

        n = len(x)
        k = self.k

        ac = F.one_hot(a, 4).float()

        h = self.enc(
            torch.cat([
                x, ac[:, :, None]
            ], -1)
        )

        # ONLY new input pathway.
        # Exactly zero at initialization.

        gu = self.goal_adapter(u)

        i = h[:, :, None, :].expand(
            -1, -1, 4, -1
        )

        j = h[:, None, :, :].expand(
            -1, 4, -1, -1
        )

        delta = (
            x[:, None, :, :3]
            - x[:, :, None, :3]
        )

        overlap = (
            (
                x[:, :, None, 3:6]
                + x[:, None, :, 3:6]
            ) / 2
            - delta.abs()
        )

        geo = torch.cat([
            delta,
            overlap,
            x[:, :, None, 12:13]
            * x[:, None, :, 12:13],
        ], -1)

        mask = (
            1 - torch.eye(
                4, device=x.device
            )
        )[None, :, :, None]

        message = (
            self.edge(
                torch.cat([i, j, geo], -1)
            ) * mask
        ).sum(2) / 3

        h = self.rel(
            torch.cat([h, message], -1)
        )

        s = x[:, :, 12:13].clamp(0, 1)

        asm = self.asm(
            torch.cat([
                (h*s).sum(1)
                / s.sum(1).clamp_min(1),

                (h*(1-s)).sum(1)
                / (1-s).sum(1).clamp_min(1),
            ], -1)
        )

        scene = self.scene(
            torch.cat([
                h.mean(1),
                h.amax(1),
                asm,
                gu,
                g,
            ], -1)
        )

        q = self.mode_scene(
            torch.cat([
                scene[:, None].expand(
                    -1, k, -1
                ),
                self.mode_emb[None].expand(
                    n, -1, -1
                ),
            ], -1)
        )

        joint = torch.cat([
            h[:, None].expand(
                -1, k, -1, -1
            ),
            q[:, :, None].expand(
                -1, -1, 4, -1
            ),
        ], -1)

        dd = self.node(joint)
        d = dd[..., :v.D]

        dg = self.glob(q)
        o = self.head(q)

        xx = x[:, None].expand(
            -1, k, -1, -1
        )

        gg = g[:, None].expand(
            -1, k, -1
        )

        dur = dg[..., 25].sigmoid()
        terminal = dg[..., 27].sigmoid()

        y = torch.cat([
            xx[..., :3] + d[..., :3],

            (
                xx[..., 3:6]
                + .2*d[..., 3:6]
            ).clamp_min(.001),

            d[..., 6:9].softmax(-1),
            d[..., 9:12],
            d[..., 12:17].sigmoid(),
            d[..., 17:18].sigmoid()*1.25,
            xx[..., 18:19],
            d[..., 19:20].sigmoid(),
        ], -1)

        z = torch.cat([
            gg[..., :25] + dg[..., :25],

            (
                gg[..., 25] - dur
            ).clamp_min(0)[..., None],

            dg[..., 26:27].sigmoid(),

            terminal[..., None],
        ], -1)

        rr = torch.zeros_like(
            r[:, None].expand(
                -1, k, -1, -1
            )
        )

        uu = torch.zeros(
            n, k, p.U,
            dtype=x.dtype,
            device=x.device,
        )

        return dict(
            y=y,
            z=z,
            r=rr,
            u=uu,
            peak=o[..., :5],
            count=o[..., 5:10],
            assembly=o[..., 10:13].sigmoid(),
            physical=(
                y[..., :3]
                + self.phys(joint)
            ),
            duration=dur,
            terminal=terminal,
            logw=self.mix(scene).log_softmax(-1),
        )


# ============================================================
# Reconstruct matched physical transition records
# ============================================================

def build_dataset(archive, train, val):

    unique = {}
    matched = defaultdict(dict)

    for seed, branches in sorted(
        archive.items()
    ):

        for branch in branches.values():

            for t in branch["macro_transitions"]:

                record = v.make_record(t)

                goal = encode_goal(t["goal"])

                assert int(
                    t["goal"]["object"]
                ) == int(record["a"])

                group = (
                    seed,
                    int(t["start_step"]),
                    r.live.digest(
                        t["initial"]
                    ),
                )

                action = int(record["a"])

                key = (*group, action)

                record["goal"] = goal
                record["seed"] = seed

                if key in unique:

                    previous = unique[key]

                    for field in (
                        "x", "g", "a",
                        "y", "z", "valid",
                        "duration", "peak",
                        "count", "terminal",
                        "physical", "assembly",
                        "goal",
                    ):

                        np.testing.assert_array_equal(
                            previous[field],
                            record[field],
                            err_msg=(
                                f"Duplicate mismatch "
                                f"{key} {field}"
                            ),
                        )

                else:

                    unique[key] = record

                matched[group][action] = key

    keys = list(unique)

    records = [
        unique[key] for key in keys
    ]

    index = {
        key: i for i, key in enumerate(keys)
    }

    groups = [
        [
            index[key]
            for key in actions.values()
        ]
        for actions in matched.values()
        if len(actions) > 1
    ]

    data = {}

    for field in (
        "x", "g", "a", "y", "z",
        "valid", "duration", "peak",
        "count", "terminal",
        "physical", "assembly",
        "goal", "seed",
    ):

        a = np.asarray([
            record[field]
            for record in records
        ])

        dtype = (
            torch.long
            if field in (
                "a", "peak", "count", "seed"
            )
            else torch.float32
        )

        data[field] = torch.as_tensor(
            a, dtype=dtype
        )

    train_ids = np.asarray([
        i for i, rec in enumerate(records)
        if rec["seed"] in train
    ])

    val_ids = np.asarray([
        i for i, rec in enumerate(records)
        if rec["seed"] in val
    ])

    train_groups = [
        g for g in groups
        if records[g[0]]["seed"] in train
    ]

    val_groups = [
        g for g in groups
        if records[g[0]]["seed"] in val
    ]

    assert len(train_ids) > 4000
    assert len(val_ids) > 600

    assert not (
        set(train_ids) & set(val_ids)
    )

    assert all(
        len({
            records[i]["seed"] for i in g
        }) == 1
        for g in groups
    )

    print(
        "[DATASET]",
        json.dumps(dict(
            unique=len(records),
            train=len(train_ids),
            validation=len(val_ids),
            train_groups=len(train_groups),
            validation_groups=len(val_groups),
        )),
    )

    return (
        data,
        train_ids,
        val_ids,
        train_groups,
        val_groups,
    )


def subset(data, ids):

    return {
        k: z[ids]
        for k, z in data.items()
    }


# ============================================================
# Same forward interface for all training arms
# ============================================================

def forward(model, b, arm):

    n = len(b["a"])

    rich = torch.zeros(
        n, 4, p.R,
        dtype=torch.float32,
    )

    if arm == "goal_conditioned":

        u = b["goal"]

    elif arm == "continued":

        u = torch.zeros_like(
            b["goal"]
        )

    else:

        assert arm == "frozen"

        u = torch.zeros(
            n, p.U,
            dtype=torch.float32,
        )

    out = model(
        b["x"], b["g"],
        rich, u, b["a"],
    )

    assert out["y"].shape[1] == 1

    return {
        k: z[:, 0]
        for k, z in out.items()
        if k != "logw"
    }


@torch.no_grad()
def initialization_check(base, model, b):

    a = forward(
        base, b, "frozen"
    )

    c = forward(
        model, b, "goal_conditioned"
    )

    for key in a:

        torch.testing.assert_close(
            a[key], c[key],
            atol=1e-7,
            rtol=1e-6,
        )

    print(
        "[PASS] Goal-conditioned initialization "
        "reproduces frozen Expanded HRWM"
    )


# ============================================================
# Physical one-step training objective
# ============================================================

def expected(o, key):

    return (
        o[key].softmax(-1)
        * torch.arange(
            5,
            dtype=torch.float32,
        )
    ).sum(-1)


def physical_set_loss(predicted, actual):

    # Do not assume that simulator object IDs
    # match ContactWM's persistent visual slots.

    targets = actual[:, PERMS, :]

    distance = F.smooth_l1_loss(
        predicted[:, None].expand_as(targets),
        targets,
        reduction="none",
    ).mean((-1, -2))

    return distance.min(1).values.mean()


def physical_loss(o, b):

    valid = b["valid"].float()

    def masked(x):

        return (
            (x*valid).sum()
            / valid.sum().clamp_min(1.)
        )

    pos = masked(
        F.smooth_l1_loss(
            o["y"][..., :3],
            b["y"][..., :3],
            reduction="none",
        ).mean((1, 2))
    )

    belief = masked(
        F.smooth_l1_loss(
            o["y"][..., 3:],
            b["y"][..., 3:],
            reduction="none",
        ).mean((1, 2))
    )

    global_state = masked(
        F.smooth_l1_loss(
            o["z"],
            b["z"],
            reduction="none",
        ).mean(1)
    )

    stable = masked(
        F.binary_cross_entropy(
            o["y"][..., 12].clamp(
                1e-6, 1-1e-6
            ),
            b["y"][..., 12],
            reduction="none",
        ).mean(1)
    )

    peak = F.cross_entropy(
        o["peak"],
        b["peak"],
    )

    count = F.cross_entropy(
        o["count"],
        b["count"],
    )

    assembly = F.smooth_l1_loss(
        o["assembly"],
        b["assembly"],
    )

    physical = physical_set_loss(
        o["physical"],
        b["physical"],
    )

    duration = F.smooth_l1_loss(
        o["duration"],
        b["duration"],
        beta=.1,
    )

    terminal = F.binary_cross_entropy(
        o["terminal"].clamp(
            1e-6, 1-1e-6
        ),
        b["terminal"],
    )

    return (
        peak
        + count
        + 2.*pos
        + belief
        + .5*global_state
        + .5*stable
        + .5*assembly
        + physical
        + 2.*duration
        + .5*terminal
    )


def counterfactual_loss(lo, ro, l, r):

    loss = sum(
        F.smooth_l1_loss(
            expected(lo, key)
            - expected(ro, key),

            (
                l[key] - r[key]
            ).float(),
        )
        for key in (
            "peak", "count"
        )
    )

    loss += F.smooth_l1_loss(
        lo["duration"] - ro["duration"],
        l["duration"] - r["duration"],
    )

    valid = l["valid"]*r["valid"]

    effect = (
        lo["y"][..., :3]
        - ro["y"][..., :3]
        - l["y"][..., :3]
        + r["y"][..., :3]
    ).abs().mean((1, 2))

    loss += (
        (effect*valid).sum()
        / valid.sum().clamp_min(1.)
    )

    return loss


def train_model(
    base, data, ids, groups,
    arm, fold,
):

    rng = np.random.default_rng(
        SEED + fold
    )

    torch.manual_seed(
        SEED + fold
    )

    model = GoalModel(base)

    model.requires_grad_(True)

    initialization_check(
        base,
        model,
        subset(data, ids[:16]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3,
    )

    model.train()

    losses = []

    for step in range(1, UPDATES+1):

        ix = rng.choice(
            ids,
            BATCH,
            replace=True,
        )

        b = subset(data, ix)

        o = forward(model, b, arm)

        absolute = physical_loss(o, b)

        pairs = [
            rng.choice(
                groups[j], 2,
                replace=False,
            )
            for j in rng.integers(
                len(groups),
                size=BATCH,
            )
        ]

        l = subset(
            data,
            [i for i, j in pairs],
        )

        rr = subset(
            data,
            [j for i, j in pairs],
        )

        cf = counterfactual_loss(
            forward(model, l, arm),
            forward(model, rr, arm),
            l, rr,
        )

        loss = absolute + .5*cf

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 5.
        )

        optimizer.step()

        losses.append(
            float(loss.detach())
        )

        if step == 1 or step % 100 == 0:

            print(
                "[TRAIN]",
                fold, arm,
                step, "/", UPDATES,
                "loss",
                round(
                    float(np.mean(losses)),
                    6,
                ),
                flush=True,
            )

            losses = []

    return model.eval().requires_grad_(False)


# ============================================================
# Held-out predictive evaluation
# ============================================================

@torch.no_grad()
def ensemble_predict(
    models, b, arm,
):

    outputs = []

    for model in models:

        o = forward(
            model, b, arm
        )

        o["peak"] = o["peak"].softmax(-1)
        o["count"] = o["count"].softmax(-1)

        outputs.append(o)

    return {
        key: torch.stack([
            o[key] for o in outputs
        ]).mean(0)
        for key in outputs[0]
    }


@torch.no_grad()
def predict_dataset(
    models, data, ids, arm,
):

    chunks = defaultdict(list)

    for start in range(
        0, len(ids), 128
    ):

        b = subset(
            data,
            ids[start:start+128],
        )

        o = ensemble_predict(
            models, b, arm
        )

        for key, z in o.items():

            chunks[key].append(z)

    return {
        key: torch.cat(z).numpy()
        for key, z in chunks.items()
    }


def predictive_metrics(
    models, data, ids, groups, arm,
):

    prediction = predict_dataset(
        models, data, ids, arm
    )

    idx = {
        int(i): j
        for j, i in enumerate(ids)
    }

    actual = {
        key: z[ids].numpy()
        for key, z in data.items()
    }

    prefix = actual["x"][
        :, :, 12
    ].sum(1)

    scores = np.arange(5)

    ep = prediction["peak"] @ scores
    ec = prediction["count"] @ scores

    utility = (
        (
            prediction["peak"]
            * np.maximum(
                prefix[:, None],
                scores[None, :],
            )
        ).sum(-1)

        + .1*ec
        - .02*prediction["duration"]
    )

    true_utility = (
        np.maximum(
            prefix, actual["peak"]
        )
        + .1*actual["count"]
        - .02*actual["duration"]
    )

    mask = actual["valid"] > .5

    mm = (
        np.linalg.norm(
            prediction["y"][mask, :, :3]
            - actual["y"][mask, :, :3],
            axis=-1,
        ).mean()*100
    )

    result = dict(
        transitions=len(ids),
        successor_position_mm=float(mm),
        peak_mae=float(
            np.abs(
                ep-actual["peak"]
            ).mean()
        ),
        count_mae=float(
            np.abs(
                ec-actual["count"]
            ).mean()
        ),
        duration_mae_ticks=float(
            np.abs(
                prediction["duration"]
                - actual["duration"]
            ).mean()*v.H
        ),
        assembly_mae=float(
            np.abs(
                prediction["assembly"]
                - actual["assembly"]
            ).mean()
        ),
    )

    quantities = {
        "peak": (ep, actual["peak"]),
        "count": (ec, actual["count"]),
        "utility": (
            utility, true_utility
        ),
        "duration": (
            prediction["duration"],
            actual["duration"],
        ),
    }

    pairs = [
        (idx[i], idx[j])
        for g in groups
        for i, j in itertools.combinations(g, 2)
    ]

    for name, (pred, truth) in quantities.items():

        errors = []
        correct = wrong = 0

        for i, j in pairs:

            dp = float(pred[i]-pred[j])
            dt = float(truth[i]-truth[j])

            errors.append(
                abs(dp-dt)
            )

            if abs(dt) > 1e-6:

                if dp*dt > 0:

                    correct += 1

                else:

                    wrong += 1

        result[name+"_counterfactual"] = dict(
            pairs=len(errors),
            effect_mae=float(
                np.mean(errors)
            ),
            correct=correct,
            incorrect=wrong,
            accuracy=(
                correct/(correct+wrong)
                if correct+wrong else None
            ),
        )

    return result


# ============================================================
# Archived D1-Recovery planning
# ============================================================

@torch.no_grad()
def forecast_goals(
    models, belief, candidates,
    goals, arm,
):

    x, g = v.encode(belief)

    n = len(candidates)

    b = dict(
        x=torch.tensor(
            np.repeat(
                x[None], n, axis=0
            ),
            dtype=torch.float32,
        ),
        g=torch.tensor(
            np.repeat(
                g[None], n, axis=0
            ),
            dtype=torch.float32,
        ),
        a=torch.tensor(
            candidates,
            dtype=torch.long,
        ),
        goal=torch.tensor(
            np.stack(goals),
            dtype=torch.float32,
        ),
    )

    pred = ensemble_predict(
        models, b, arm
    )

    prefix = float(
        x[:, 12].sum()
    )

    values = (
        pred["peak"].numpy()
        @ np.maximum(
            np.arange(5), prefix
        )
        + .1*(
            pred["count"].numpy()
            @ np.arange(5)
        )
        - .02*pred[
            "duration"
        ].numpy()
    )

    return dict(
        values=values,
    )


def replay_scene(branches, models, arm):

    root = branches[(0, 0)]

    b = root["events"][0]["belief"]

    candidates = r.eligible_candidates(
        root, 0
    )

    assert len(candidates) >= 2

    goals = []

    for j, target in enumerate(
        candidates
    ):

        branch = branches[(j, 0)]

        r.check_prefix(
            root, branch, 0
        )

        goal = branch["events"][0]["goal"]

        assert int(
            goal["object"]
        ) == target

        goals.append(
            encode_goal(goal)
        )

    f = forecast_goals(
        models, b, candidates,
        goals, arm,
    )

    rp = r.select_priority(
        "d1_recovery",
        f,
        b["stable"],
    )

    base = branches[(rp, 0)]

    child = r.eligible_candidates(
        base, 1
    )

    cp = 0

    if child:

        cb = base["events"][1]["belief"]

        goals = []

        for j, target in enumerate(child):

            row = branches[(rp, j)]

            r.check_prefix(
                base, row, 1
            )

            goal = row["events"][1]["goal"]

            assert int(
                goal["object"]
            ) == target

            goals.append(
                encode_goal(goal)
            )

        f = forecast_goals(
            models, cb, child,
            goals, arm,
        )

        cp = r.select_priority(
            "d1_recovery",
            f,
            cb["stable"],
            b["stable"],
        )

    row = branches[(rp, cp)]

    return dict(
        peak=int(
            row["result"]["max_placed"]
        ),
        final=int(
            row["result"]["final_count"]
        ),
        root=int(rp),
        child=int(cp),
        action_sha256=row[
            "executed_action_sha256"
        ],
    )


# ============================================================
# Main experiment
# ============================================================

def main():

    torch.set_num_threads(2)

    protocol = read(
        v9.RESULT / "protocol.json"
    )

    train = set(map(
        int,
        protocol["arms"]["expanded_220"]
    ))

    val = set(map(
        int,
        protocol["validation_scenes"]
    ))

    assert len(train) == 220
    assert len(val) == 40
    assert not train & val
    assert max(train | val) < 100000

    parent = read(
        r.OUT / "protocol.json"
    )

    assert not (
        (train | val)
        & set(parent["fresh_seeds"])
    )

    hashes = dict(
        parent["source_hashes"]
    )

    for path in (
        Path(__file__),
        Path(r.__file__),
        Path(p.__file__),
        Path(v.__file__),
        v9.RESULT / "protocol.json",
        r.OUT / "archive_results.json",
        r.OUT / "live_summary.json",
        *sorted(v9.RESULT.glob("fold*.pt")),
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    archive = r.load_archive(
        train | val,
        hashes,
    )

    verify(hashes)

    manifest = dict(
        train_scenes=sorted(train),
        validation_scenes=sorted(val),
        goal_dim=GOAL_DIM,
        updates=UPDATES,
        batch=BATCH,
        lr=LR,
        arms=list(ARMS),
        objective=(
            "one_step_physical_and_"
            "matched_counterfactual"
        ),
        recursive_training=False,
        recovery_guard_unchanged=True,
        simulation=False,
        official_scenes_used=0,
        source_hashes=hashes,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == manifest

    else:

        assert not any(OUT.iterdir())

        v10.save(pp, manifest)

    try:

        (
            data,
            train_ids,
            val_ids,
            train_groups,
            val_groups,
        ) = build_dataset(
            archive, train, val
        )

        _, frozen = r.research.load_models()

        assert len(frozen) == 4

        for model in frozen:

            model.eval().requires_grad_(False)

        models = {
            "frozen": frozen,
            "continued": [],
            "goal_conditioned": [],
        }

        for fold, base in enumerate(frozen):

            for arm in (
                "continued",
                "goal_conditioned",
            ):

                path = (
                    OUT / f"fold{fold}_{arm}.pt"
                )

                if path.exists():

                    ck = torch.load(
                        path,
                        map_location="cpu",
                        weights_only=True,
                    )

                    assert ck["arm"] == arm

                    assert (
                        ck["protocol_sha256"]
                        == sha(pp)
                    )

                    model = GoalModel(base)

                    model.load_state_dict(
                        ck["model"],
                        strict=True,
                    )

                    model.eval()
                    model.requires_grad_(False)

                    print(
                        "[RESUME]", fold, arm
                    )

                else:

                    model = train_model(
                        base, data,
                        train_ids,
                        train_groups,
                        arm, fold,
                    )

                    v10.torch_save(
                        path,
                        dict(
                            model=model.state_dict(),
                            arm=arm,
                            fold=fold,
                            protocol_sha256=sha(pp),
                        ),
                    )

                models[arm].append(model)

        predictions = {}

        print(
            "\n========== HELD-OUT PHYSICAL "
            "PREDICTION =========="
        )

        for arm in ARMS:

            predictions[arm] = (
                predictive_metrics(
                    models[arm],
                    data,
                    val_ids,
                    val_groups,
                    arm,
                )
            )

            print(
                "[PREDICTIVE METRICS]",
                arm,
                json.dumps(
                    predictions[arm],
                    indent=2,
                ),
            )

        v10.save(
            OUT / "predictive_metrics.json",
            predictions,
        )

        previous = read(
            r.OUT / "archive_results.json"
        )

        refs = {
            int(row["seed"]):
                row["arms"]["d1_recovery"]
            for row in previous["records"]
        }

        assert set(refs) == val

        records = []

        print(
            "\n========== ARCHIVED D1-RECOVERY "
            "PLANNING =========="
        )

        for seed in sorted(val):

            arms = {}

            for arm in ARMS:

                arms[arm] = replay_scene(
                    archive[seed],
                    models[arm],
                    arm,
                )

            # The frozen architecture must replay
            # the validated V11 decisions exactly.

            for key in (
                "peak", "final",
                "root", "child",
                "action_sha256",
            ):

                assert (
                    arms["frozen"][key]
                    == refs[seed][key]
                ), (
                    "Frozen D1 replay mismatch",
                    seed,
                    key,
                )

            records.append(dict(
                seed=seed,
                arms=arms,
            ))

            print(
                "[ARCHIVE]", seed,
                {
                    a: [
                        z["peak"],
                        z["final"],
                    ]
                    for a, z in arms.items()
                },
                flush=True,
            )

        outcomes = {
            arm: [
                [
                    z["arms"][arm]["peak"],
                    z["arms"][arm]["final"],
                ]
                for z in records
            ]
            for arm in ARMS
        }

        summaries = {
            arm: v10.summarize(
                outcomes[arm]
            )
            for arm in ARMS
        }

        comparisons = {
            "goal_vs_frozen": v10.compare(
                outcomes["goal_conditioned"],
                outcomes["frozen"],
            ),
            "goal_vs_continued": v10.compare(
                outcomes["goal_conditioned"],
                outcomes["continued"],
            ),
            "continued_vs_frozen": v10.compare(
                outcomes["continued"],
                outcomes["frozen"],
            ),
        }

        report = dict(
            complete=True,
            independent_live=False,
            predictive_metrics=predictions,
            summaries=summaries,
            paired=comparisons,
            records=records,
        )

        v10.save(
            OUT / "results.json",
            report,
        )

        print(
            "\n========== FINAL PLANNING RESULTS =========="
        )

        print(json.dumps(
            summaries, indent=2
        ))

        print(
            "\n========== PAIRED COMPARISONS =========="
        )

        print(json.dumps(
            comparisons, indent=2
        ))

        goal = predictions["goal_conditioned"]
        frozen_metrics = predictions["frozen"]
        control = predictions["continued"]

        # Require improvement in actual action effects,
        # not merely lower training loss.
        count_effect_improved = all(
            goal["count_counterfactual"]["effect_mae"]
            < ref["count_counterfactual"]["effect_mae"]
            for ref in (
                frozen_metrics, control
            )
        )

        count_ranking_improved = all(
            goal["count_counterfactual"]["accuracy"]
            > ref["count_counterfactual"]["accuracy"]
            for ref in (
                frozen_metrics, control
            )
        )

        peak_effect_preserved = (
            goal["peak_counterfactual"]["effect_mae"]
            <= frozen_metrics[
                "peak_counterfactual"
            ]["effect_mae"] + .02
        )

        planning_improved = (
            summaries["goal_conditioned"]["peak"]
            >= 2.900 - 1e-9
            and summaries[
                "goal_conditioned"
            ]["final"] >= 2.400 - 1e-9
            and summaries[
                "goal_conditioned"
            ]["peak"]
            >= summaries[
                "continued"
            ]["peak"]
        )

        accepted = (
            count_effect_improved
            and count_ranking_improved
            and peak_effect_preserved
            and planning_improved
        )

        selection = dict(
            accepted=bool(accepted),
            count_effect_improved=bool(
                count_effect_improved
            ),
            count_ranking_improved=bool(
                count_ranking_improved
            ),
            peak_effect_preserved=bool(
                peak_effect_preserved
            ),
            planning_improved=bool(
                planning_improved
            ),
            live_goal_generation_verified=False,
            independent_live_required=True,
        )

        v10.save(
            OUT / "selection.json",
            selection,
        )

        print(
            "\n[ACCEPTANCE]",
            json.dumps(selection, indent=2),
        )

        print("[PASS] No new simulation")
        print("[PASS] Original D1-Recovery preserved")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
