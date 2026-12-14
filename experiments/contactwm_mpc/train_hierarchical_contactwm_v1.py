"""Hierarchical ContactWM V1.

Scene-grouped offline development.

Probabilistic goal-conditioned transition model over
a projection of the existing ContactWM belief.

No reserved episode files are opened.
No simulator execution.
No frozen controller modifications.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path("experiments/contactwm_mpc/runs")
DATA = ROOT / "hierarchical_transitions96_v1"

OPTIONS = tuple(
    f"priority{i}" for i in range(4)
)

SEED = 20261212
FOLDS = 4
EPOCHS = 100
BATCH = 64
WIDTH = 64
HORIZON = 1795
MARGIN = 0.10

VARIANTS = (
    "full",
    "geometry",
    "goal_masked",
    "direct",
)

GEOMETRY_DIM = 9
REMAINING_INDEX = 25


def read(path):
    return json.loads(
        Path(path).read_text()
    )


def write(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2)
    )


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def arr(value):
    a = np.asarray(value, dtype=np.float32)
    assert np.isfinite(a).all()
    return a


def object_array(value):
    return arr(value).reshape(4, -1)


def belief_features(belief):

    """Observation-derived inputs ONLY.

    Preserve the original ContactWM object slots.
    Do not use physical labels, future outcomes,
    scene identifiers or branch identifiers.
    """

    xyz = arr(belief["xyz"])
    bounds = arr(belief["bounds"])

    assert xyz.shape == (4, 3)
    assert bounds.shape == (4, 2, 3)

    extent = bounds[:, 1] - bounds[:, 0]

    assert (extent >= 0).all()

    stable = np.zeros((4, 1), np.float32)

    for i in belief["stable"]:
        stable[int(i)] = 1.

    # Controller queue rank. Missing objects
    # receive a distinct sentinel rank.
    order = list(map(int, belief["order"]))

    assert len(set(order)) == len(order)

    rank = np.full((4, 1), 1.25, np.float32)

    for j, i in enumerate(order):
        rank[i] = j / 4.

    retries = object_array(
        belief["object_retries"]
    ) / 2.

    geometry = np.concatenate([
        xyz / 0.1,
        extent / 0.1,
        stable,
        rank,
        retries,
    ], axis=1)

    assert geometry.shape == (
        4, GEOMETRY_DIM
    )

    snap = belief["filter"]

    history = arr(belief["history"])

    # Existing ContactWM history:
    # time x objects x local/context features.
    assert history.ndim == 3, history.shape
    assert history.shape[1] == 4
    assert history.shape[2] >= 12
    assert history.shape[0] > 0

    # Local x, p, v, size portion of the history.
    # Compact temporal statistics to avoid an
    # oversized sequence encoder on 72 scenes.
    h = history[:, :, :12]

    objects = np.concatenate([
        geometry,

        object_array(snap["x"]),
        object_array(snap["p"]),
        object_array(snap["v"]),
        object_array(snap["size"]),

        object_array(belief["ages"]) / 40.,
        object_array(belief["visible"]),

        h.mean(axis=0),
        h.std(axis=0),

        h[-1] - h[0],
    ], axis=1)

    q = arr(belief["q"]).reshape(-1)

    assert q.shape == (25,)

    lag = (
        int(belief["step"])
        - int(belief["observation_step"])
    )

    context = np.concatenate([
        q,
        arr([
            belief["remaining"] / HORIZON,
            belief["cursor"] / 4.,
            belief["retries"] / 12.,
            lag / 5.,
        ]),
    ])

    assert context.shape == (29,)

    return objects, context


def load_training():

    protocol = read(DATA / "protocol.json")
    index = read(DATA / "index.json")

    training = set(map(
        int, protocol["training_seeds"]
    ))

    reserved = set(map(
        int, protocol["reserved_seeds"]
    ))

    assert len(training) == 72
    assert len(reserved) == 24
    assert not training & reserved

    assert len(index) == 96

    rows = []
    schema = None
    opened = []

    for group in index:

        seed = int(group["seed"])

        if seed in reserved:

            assert group["partition"] == "reserved"

            # Never open reserved trajectory files.
            continue

        assert seed in training
        assert group["partition"] == "train"
        assert group["eligible"]

        common = None
        physical_common = None

        for priority, option in enumerate(OPTIONS):

            relative = group["paths"][option]

            assert relative is not None
            assert Path(relative).name == relative

            path = DATA / relative

            episode = read(path)

            opened.append({
                "file": relative,
                "sha256": digest(path),
            })

            assert int(episode["seed"]) == seed
            assert episode["variant"] == option

            if schema is None:

                schema = episode[
                    "physical_label_schema"
                ]

            macro = episode["macro_transitions"]

            assert macro

            first = macro[0]

            assert first["matched_foundation"]

            if common is None:

                common = first["initial"]
                physical_common = first[
                    "physical_initial"
                ]

            else:

                assert common == first["initial"]

                assert physical_common == (
                    first["physical_initial"]
                )

            for j, tr in enumerate(macro):

                start = int(tr["start_step"])
                end = int(tr["end_step"])

                assert end > start

                assert end - start == (
                    tr["duration_ticks"]
                )

                assert tr["physical_successor_available"]

                x, u = belief_features(
                    tr["initial"]
                )

                g = int(tr["goal"]["object"])

                assert 0 <= g < 4

                available = bool(
                    tr["successor_available"]
                )

                if available:

                    y, v = belief_features(
                        tr["successor"]
                    )

                else:

                    y = np.zeros_like(x)
                    v = np.zeros_like(u)

                # Index 4 represents no subsequent
                # manipulation in this trajectory.
                next_goal = 4

                if j + 1 < len(macro):

                    following = macro[j+1]

                    assert following[
                        "start_step"
                    ] == end, (
                        "Noncontiguous macro transitions",
                        seed, option, j,
                    )

                    assert available

                    assert tr["successor"] == (
                        following["initial"]
                    ), (
                        "Successor/initial mismatch",
                        seed, option, j,
                    )

                    next_goal = int(
                        following["goal"]["object"]
                    )

                    assert 0 <= next_goal < 4

                mode = int(tr["endpoint_count"])
                peak = int(tr["local_peak"])

                future = max(
                    peak,
                    int(tr["continuation_peak"]),
                )

                assert 0 <= mode <= 4
                assert 0 <= peak <= 4
                assert 0 <= future <= 4

                if j == 0:

                    assert future == (
                        episode["max_placed"]
                    )

                physical = arr(
                    tr["physical_successor"]["xyz"]
                )

                assert physical.shape == (4, 3)

                rows.append({
                    "seed": seed,
                    "priority": priority,

                    "foundation": j == 0,

                    "x": x,
                    "u": u,
                    "goal": g,

                    "y": y,
                    "v": v,

                    "available": available,

                    "mode": mode,
                    "peak": peak,
                    "future": future,

                    "duration":
                        tr["duration_ticks"] / HORIZON,

                    "next_goal": next_goal,

                    "physical_xyz": physical,

                    "episode_peak":
                        int(episode["max_placed"]),

                    "episode_final":
                        int(episode["final_count"]),
                })

    assert len(opened) == 288
    assert len(rows) == 1570

    first = [
        r for r in rows if r["foundation"]
    ]

    assert len(first) == 288

    assert len({
        r["seed"] for r in rows
    }) == 72

    for seed in training:

        group = [
            r for r in first
            if r["seed"] == seed
        ]

        assert len(group) == 4

        assert len({
            r["goal"] for r in group
        }) == 4

        for r in group[1:]:

            np.testing.assert_array_equal(
                group[0]["x"], r["x"]
            )

            np.testing.assert_array_equal(
                group[0]["u"], r["u"]
            )

    print("\n========== DATA PREFLIGHT ==========")

    print("Training scenes:", len(training))
    print("Training episodes:", len(opened))
    print("Training transitions:", len(rows))

    print(
        "Available successor beliefs:",
        sum(r["available"] for r in rows),
    )

    print(
        "Object features:",
        rows[0]["x"].shape,
    )

    print(
        "Context features:",
        rows[0]["u"].shape,
    )

    print(
        "[PHYSICAL LABEL SCHEMA]",
        json.dumps(schema, indent=2),
    )

    print("[PASS] Trajectory boundary continuity")
    print("[PASS] Matched foundation inputs")
    print("[PASS] Reserved episode files unopened")

    return rows, sorted(training), opened


def tensors(rows):

    keys = (
        "x", "u", "goal", "y", "v",
        "available", "mode", "peak",
        "future", "duration", "next_goal",
    )

    result = {}

    for key in keys:

        value = np.asarray([
            r[key] for r in rows
        ])

        dtype = (
            torch.long
            if key in (
                "goal", "mode", "peak",
                "future", "next_goal",
            )
            else torch.float32
        )

        result[key] = torch.as_tensor(
            value, dtype=dtype
        )

    return result


def fit_normalizer(data):

    x = data["x"].reshape(
        -1, data["x"].shape[-1]
    )

    u = data["u"]

    norm = {
        "xm": x.mean(0),
        "xs": x.std(0, unbiased=False).clamp_min(.05),

        "um": u.mean(0),
        "us": u.std(0, unbiased=False).clamp_min(.05),
    }

    xn = (x - norm["xm"]) / norm["xs"]
    un = (u - norm["um"]) / norm["us"]

    # Bound recursively imagined states to
    # the training-domain feature ranges.
    norm["xmin"] = xn.amin(0) - .25
    norm["xmax"] = xn.amax(0) + .25

    norm["umin"] = un.amin(0) - .25
    norm["umax"] = un.amax(0) + .25

    return norm


def normalize(data, norm):

    result = dict(data)

    for key in ("x", "y"):

        result[key] = (
            data[key] - norm["xm"]
        ) / norm["xs"]

    for key in ("u", "v"):

        result[key] = (
            data[key] - norm["um"]
        ) / norm["us"]

    return result


def mlp(i, o, hidden=WIDTH):

    return nn.Sequential(
        nn.Linear(i, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),

        nn.Linear(hidden, hidden),
        nn.SiLU(),

        nn.Linear(hidden, o),
    )


class HierarchicalContactWM(nn.Module):

    """Trainable macro-scale operator.

    Existing fine-scale ContactWM is not changed.

    Shared per-object encoder and pooled relational
    scene context, with discrete outcome-conditioned
    physical successor prediction.
    """

    def __init__(self, d, c, variant):

        super().__init__()

        self.d = d
        self.c = c
        self.variant = variant

        self.object_encoder = mlp(
            d + 1, WIDTH
        )

        self.scene_encoder = mlp(
            2 * WIDTH + c, WIDTH
        )

        self.mode_head = nn.Linear(
            WIDTH, 5
        )

        self.object_transition = mlp(
            2 * WIDTH, 5 * d
        )

        self.context_transition = mlp(
            WIDTH, 5 * c
        )

        self.peak_head = mlp(
            WIDTH, 5 * 5
        )

        self.next_goal_head = mlp(
            WIDTH, 5 * 5
        )

        self.duration_head = mlp(
            WIDTH, 5
        )

        self.value_head = mlp(
            WIDTH, 5
        )

    def encode(self, x, u, goal):

        if self.variant == "geometry":

            x = torch.cat([
                x[:, :, :GEOMETRY_DIM],
                torch.zeros_like(
                    x[:, :, GEOMETRY_DIM:]
                ),
            ], dim=-1)

            # Remove observation-lag context too.
            u = torch.cat([
                u[:, :-1],
                torch.zeros_like(u[:, -1:]),
            ], dim=-1)

        target = F.one_hot(
            goal, num_classes=5
        )[:, :4].float()

        if self.variant == "goal_masked":

            target = torch.zeros_like(target)

        z = self.object_encoder(
            torch.cat([
                x, target.unsqueeze(-1)
            ], dim=-1)
        )

        scene = self.scene_encoder(
            torch.cat([
                z.mean(1),
                z.amax(1),
                u,
            ], dim=-1)
        )

        return z, scene

    def value(self, x, u, goal=None):

        if goal is None:

            # State value: no chosen goal.
            goal = torch.full(
                (len(x),), 4,
                dtype=torch.long,
                device=x.device,
            )

        _, h = self.encode(
            x, u, goal
        )

        return self.value_head(h)

    def forward(self, x, u, goal):

        z, h = self.encode(
            x, u, goal
        )

        b = len(x)

        pair = torch.cat([
            z,
            h[:, None, :].expand(-1, 4, -1),
        ], dim=-1)

        dx = self.object_transition(
            pair
        ).reshape(
            b, 4, 5, self.d
        ).permute(0, 2, 1, 3)

        du = self.context_transition(
            h
        ).reshape(b, 5, self.c)

        return {
            "mode": self.mode_head(h),

            "x": x[:, None] + dx,

            "u": u[:, None] + du,

            "peak": self.peak_head(
                h
            ).reshape(b, 5, 5),

            "next_goal": self.next_goal_head(
                h
            ).reshape(b, 5, 5),

            "duration": torch.sigmoid(
                self.duration_head(h)
            ),
        }


def subset(data, indices):

    return {
        k: v[indices]
        for k, v in data.items()
    }


def loss_function(model, batch):

    x = batch["x"]
    u = batch["u"]
    g = batch["goal"]

    if model.variant == "direct":

        return F.cross_entropy(
            model.value(x, u, g),
            batch["future"],
        )

    out = model(x, u, g)

    i = torch.arange(len(x))
    mode = batch["mode"]

    available = batch["available"]

    px = out["x"][i, mode]
    pu = out["u"][i, mode]

    lx = F.smooth_l1_loss(
        px, batch["y"],
        reduction="none",
    ).mean(dim=(1, 2))

    lu = F.smooth_l1_loss(
        pu, batch["v"],
        reduction="none",
    ).mean(dim=1)

    state_loss = (
        (lx + .5 * lu)
        * available
    ).sum() / available.sum().clamp_min(1.)

    mode_loss = F.cross_entropy(
        out["mode"], mode
    )

    peak_loss = F.cross_entropy(
        out["peak"][i, mode],
        batch["peak"],
    )

    next_loss = F.cross_entropy(
        out["next_goal"][i, mode],
        batch["next_goal"],
    )

    duration_loss = F.smooth_l1_loss(
        out["duration"][i, mode],
        batch["duration"],
        beta=.1,
    )

    value_loss = F.cross_entropy(
        model.value(x, u),
        batch["future"],
    )

    return (
        2. * state_loss
        + mode_loss
        + peak_loss
        + .5 * next_loss
        + 2. * duration_loss
        + value_loss
    )


def train_model(raw, variant, fold):

    torch.manual_seed(
        SEED + 100 * fold
    )

    norm = fit_normalizer(raw)

    data = normalize(raw, norm)

    model = HierarchicalContactWM(
        data["x"].shape[-1],
        data["u"].shape[-1],
        variant,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
    )

    n = len(data["x"])

    for epoch in range(EPOCHS):

        model.train()

        perm = torch.randperm(n)

        losses = []

        for ids in perm.split(BATCH):

            batch = subset(data, ids)

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = loss_function(
                model, batch
            )

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 5.
            )

            optimizer.step()

            losses.append(float(
                loss.detach()
            ))

        if (epoch+1) in (1, 50, EPOCHS):

            print(
                "[TRAIN]",
                fold,
                variant,
                "epoch",
                epoch+1,
                "loss",
                round(np.mean(losses), 6),
                flush=True,
            )

    model.eval()

    return model, norm


def bounded_state(out, u, norm):

    x = out["x"]
    v = out["u"]

    x = torch.maximum(
        torch.minimum(x, norm["xmax"]),
        norm["xmin"],
    )

    # Propagate the remaining-time budget
    # consistently with the predicted duration.
    remaining = (
        u[:, REMAINING_INDEX]
        * norm["us"][REMAINING_INDEX]
        + norm["um"][REMAINING_INDEX]
    )

    remaining = (
        remaining[:, None]
        - out["duration"]
    ).clamp(0., 1.)

    remaining = (
        remaining
        - norm["um"][REMAINING_INDEX]
    ) / norm["us"][REMAINING_INDEX]

    v = torch.cat([
        v[:, :, :REMAINING_INDEX],
        remaining[:, :, None],
        v[:, :, REMAINING_INDEX+1:],
    ], dim=-1)

    v = torch.maximum(
        torch.minimum(v, norm["umax"]),
        norm["umin"],
    )

    return x, v


def expected(distribution):

    values = torch.arange(
        5, dtype=distribution.dtype,
        device=distribution.device,
    )

    return (
        distribution * values
    ).sum(dim=-1)


def max_distribution(a, b):

    """Approximate distribution of max(A, B).

    Conditional independence approximation.
    """

    cdf = (
        a.cumsum(-1)
        * b.cumsum(-1)
    )

    return torch.diff(
        cdf,
        dim=-1,
        prepend=torch.zeros_like(
            cdf[..., :1]
        ),
    )


def rollout(model, x, u, goal, norm, depth):

    """Compose predicted successor beliefs.

    At depth 2, follow the predicted distribution
    of the existing controller's next goal.

    No observed successor or true future action
    is available to this function.
    """

    assert depth in (1, 2)

    b = len(x)

    out = model(x, u, goal)

    mode = out["mode"].softmax(-1)

    local = out["peak"].softmax(-1)

    next_goal = out[
        "next_goal"
    ].softmax(-1)

    px, pu = bounded_state(
        out, u, norm
    )

    flat_x = px.reshape(
        b * 5, 4, model.d
    )

    flat_u = pu.reshape(
        b * 5, model.c
    )

    terminal = torch.zeros_like(local)
    terminal[..., 0] = 1.

    if depth == 1:

        value = model.value(
            flat_x, flat_u
        ).softmax(-1).reshape(
            b, 5, 5
        )

        continuation = (
            next_goal[..., 4:5] * terminal
            + (
                1. - next_goal[..., 4:5]
            ) * value
        )

    else:

        # Enumerate the next controller goal,
        # weighted by its predicted probability.
        #
        # This is NOT yet free second-goal search.
        gx = flat_x.repeat_interleave(
            4, dim=0
        )

        gu = flat_u.repeat_interleave(
            4, dim=0
        )

        gg = torch.arange(4).repeat(
            len(flat_x)
        )

        future = rollout(
            model, gx, gu, gg,
            norm, depth=1,
        ).reshape(b, 5, 4, 5)

        continuation = (
            (
                next_goal[..., :4, None]
                * future
            ).sum(dim=2)
            + next_goal[..., 4:5]
                * terminal
        )

    # Terminal branches retain their local peak.
    result = max_distribution(
        local, continuation
    )

    result = (
        mode[..., None] * result
    ).sum(dim=1)

    return result


@torch.no_grad()
def predict(model, norm, raw):

    data = normalize(raw, norm)

    result = []

    for ids in torch.arange(
        len(data["x"])
    ).split(32):

        batch = subset(data, ids)

        x = batch["x"]
        u = batch["u"]
        g = batch["goal"]

        if model.variant == "direct":

            score = expected(
                model.value(
                    x, u, g
                ).softmax(-1)
            )

            for value in score:

                result.append({
                    "direct": float(value),
                })

            continue

        out = model(x, u, g)

        mode = out["mode"].softmax(-1)

        px, _ = bounded_state(
            out, u, norm
        )

        mean_x = (
            mode[:, :, None, None] * px
        ).sum(dim=1)

        mean_x = (
            mean_x * norm["xs"]
            + norm["xm"]
        )

        xyz = (
            mean_x[:, :, :3] * .1
        )

        count = expected(mode)

        peak = (
            mode * expected(
                out["peak"].softmax(-1)
            )
        ).sum(-1)

        duration = (
            mode * out["duration"]
        ).sum(-1) * HORIZON / 10.

        local = (
            count
            + .1 * peak
            - .01 * duration
        )

        one = expected(
            rollout(
                model, x, u, g,
                norm, depth=1,
            )
        )

        two = expected(
            rollout(
                model, x, u, g,
                norm, depth=2,
            )
        )

        # Diagnostic using an observed successor.
        # Not used by the deployable planner.
        actual_successor_value = expected(
            model.value(
                batch["y"],
                batch["v"],
            ).softmax(-1)
        )

        for i in range(len(x)):

            result.append({
                "xyz": xyz[i].tolist(),

                "mode_prob":
                    mode[i].tolist(),

                "count": float(count[i]),

                "local_peak": float(peak[i]),

                "duration_seconds":
                    float(duration[i]),

                "local": float(local[i]),

                "one_step": float(one[i]),

                "two_step": float(two[i]),

                "observed_successor_value":
                    float(
                        actual_successor_value[i]
                    ),
            })

    return result


def paired_ci(diff):

    diff = np.asarray(diff)

    rng = np.random.default_rng(SEED)

    ids = rng.integers(
        0, len(diff),
        size=(10000, len(diff)),
    )

    return np.percentile(
        diff[ids].mean(1),
        [2.5, 97.5],
    ).tolist()


def unordered_position_error(a, b):

    """Permutation-invariant geometry diagnostic.

    Does not assume that physical simulator IDs
    equal ContactWM object slots.
    """

    a = np.asarray(a)
    b = np.asarray(b)

    return min(
        np.linalg.norm(
            a - b[list(p)], axis=-1
        ).mean()
        for p in itertools.permutations(
            range(4)
        )
    ) * 100.


def dynamics_report(rows, predictions):

    # Main dynamics report uses the matched
    # foundation states only.

    pos = []
    persist = []

    physical_pos = []
    physical_persist = []

    count_error = []
    brier = []

    duration_error = []

    effects = []
    zero_effects = []

    pos_effects = []
    zero_pos_effects = []

    groups = {}

    for row, pred in zip(rows, predictions):

        if not row["foundation"]:
            continue

        assert row["available"]

        y = row["y"][:, :3] * .1
        x = row["x"][:, :3] * .1

        p = np.asarray(pred["xyz"])

        pos.append(
            np.linalg.norm(
                p - y, axis=-1
            ).mean() * 100.
        )

        persist.append(
            np.linalg.norm(
                x - y, axis=-1
            ).mean() * 100.
        )

        physical_pos.append(
            unordered_position_error(
                p, row["physical_xyz"]
            )
        )

        physical_persist.append(
            unordered_position_error(
                x, row["physical_xyz"]
            )
        )

        count_error.append(
            abs(pred["count"] - row["mode"])
        )

        onehot = np.eye(5)[row["mode"]]

        brier.append(
            np.square(
                np.asarray(pred["mode_prob"])
                - onehot
            ).sum()
        )

        duration_error.append(
            abs(
                pred["duration_seconds"]
                - row["duration"]
                    * HORIZON / 10.
            )
        )

        groups.setdefault(
            row["seed"], []
        ).append((row, pred))

    for group in groups.values():

        assert len(group) == 4

        for (a, pa), (b, pb) in (
            itertools.combinations(group, 2)
        ):

            true = a["mode"] - b["mode"]

            estimated = (
                pa["count"] - pb["count"]
            )

            effects.append(
                abs(estimated - true)
            )

            zero_effects.append(abs(true))

            true_xyz = (
                a["y"][:, :3]
                - b["y"][:, :3]
            ) * .1

            predicted_xyz = (
                np.asarray(pa["xyz"])
                - np.asarray(pb["xyz"])
            )

            pos_effects.append(
                np.linalg.norm(
                    predicted_xyz - true_xyz,
                    axis=-1,
                ).mean() * 100.
            )

            zero_pos_effects.append(
                np.linalg.norm(
                    true_xyz, axis=-1
                ).mean() * 100.
            )

    return {
        "estimated_successor_position_cm":
            float(np.mean(pos)),

        "estimated_position_persistence_cm":
            float(np.mean(persist)),

        "physical_unordered_position_cm":
            float(np.mean(physical_pos)),

        "physical_unordered_persistence_cm":
            float(np.mean(physical_persist)),

        "endpoint_count_mae":
            float(np.mean(count_error)),

        "endpoint_count_brier":
            float(np.mean(brier)),

        "duration_mae_seconds":
            float(np.mean(duration_error)),

        "count_effect_mae":
            float(np.mean(effects)),

        "count_zero_effect_mae":
            float(np.mean(zero_effects)),

        "position_effect_mae_cm":
            float(np.mean(pos_effects)),

        "position_zero_effect_mae_cm":
            float(np.mean(zero_pos_effects)),
    }


def planning_report(rows, predictions):

    groups = {}

    for i, row in enumerate(rows):

        if row["foundation"]:

            groups.setdefault(
                row["seed"], []
            ).append(i)

    ids = []

    for seed in sorted(groups):

        ix = sorted(
            groups[seed],
            key=lambda i: rows[i]["priority"],
        )

        assert len(ix) == 4

        ids.append(ix)

    ids = np.asarray(ids)

    n = len(ids)

    peak = np.asarray([
        r["episode_peak"] for r in rows
    ])[ids]

    final = np.asarray([
        r["episode_final"] for r in rows
    ])[ids]

    i = np.arange(n)
    nominal = peak[:, 0]

    oracle = (
        peak + .1 * final
    ).argmax(axis=1)

    best_fixed = int(
        peak.mean(axis=0).argmax()
    )

    report = {}

    def record(name, chosen, scores=None):

        p = peak[i, chosen]
        f = final[i, chosen]

        gain = p - nominal

        diff_fixed = (
            p - peak[:, best_fixed]
        )

        m = {
            "mean_peak": float(p.mean()),
            "mean_final": float(f.mean()),

            "gain_over_nominal":
                float(gain.mean()),

            "gain_ci95": paired_ci(gain),

            "gain_over_best_fixed":
                float(diff_fixed.mean()),

            "gain_over_best_fixed_ci95":
                paired_ci(diff_fixed),

            "wins": int((gain > 0).sum()),
            "losses": int((gain < 0).sum()),

            "choices": np.bincount(
                chosen, minlength=4
            ).tolist(),

            "oracle_regret": float(
                (
                    peak[i, oracle] - p
                ).mean()
            ),
        }

        if scores is not None:

            correct = []

            for a, b in (
                itertools.combinations(
                    range(4), 2
                )
            ):

                truth = (
                    peak[:, a] - peak[:, b]
                )

                pred = (
                    scores[:, a]
                    - scores[:, b]
                )

                mask = truth != 0

                correct.extend(
                    np.where(
                        np.abs(pred[mask]) < 1e-8,
                        .5,
                        (
                            np.sign(pred[mask])
                            == np.sign(truth[mask])
                        ).astype(float),
                    ).tolist()
                )

            m["peak_pairwise_accuracy"] = (
                float(np.mean(correct))
                if correct else None
            )

            m["mean_score_spread"] = float(
                np.ptp(scores, axis=1).mean()
            )

        report[name] = m

    for p in range(4):

        record(
            OPTIONS[p],
            np.full(n, p),
        )

    record("oracle", oracle)

    for variant, values in predictions.items():

        fields = (
            ("direct",)
            if variant == "direct"
            else (
                "local",
                "one_step",
                "two_step",
            )
        )

        for field in fields:

            scores = np.asarray([
                p[field] for p in values
            ])[ids]

            chosen = scores.argmax(axis=1)

            name = variant + "_" + field

            record(
                name + "_raw",
                chosen,
                scores,
            )

            # Margin applies to expected peak
            # for lookahead/direct selectors.
            # Local utility is diagnostic only.
            if field != "local":

                gain = (
                    scores[i, chosen]
                    - scores[:, 0]
                )

                guarded = np.where(
                    gain > MARGIN,
                    chosen,
                    0,
                )

                record(
                    name + "_guarded",
                    guarded,
                    scores,
                )

    # Is the learned state value useful if we
    # give it the actual first successor?
    # Hindsight diagnostic only.
    values = predictions["full"]

    teacher_scores = np.asarray([
        max(
            r["peak"],
            p["observed_successor_value"],
        )
        if r["next_goal"] != 4
        else float(r["peak"])
        for r, p in zip(rows, values)
    ])[ids]

    record(
        "observed_successor_value_diagnostic",
        teacher_scores.argmax(axis=1),
        teacher_scores,
    )

    return {
        "scenes": n,

        # Descriptive comparator selected using
        # the complete OOF outcome table.
        "best_fixed": OPTIONS[best_fixed],

        "metrics": report,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    rows, seeds, opened = load_training()

    out = args.out

    out.mkdir(
        parents=True, exist_ok=False
    )

    rng = np.random.default_rng(SEED)

    folds = [
        sorted(map(int, a))
        for a in np.array_split(
            rng.permutation(seeds),
            FOLDS,
        )
    ]

    protocol = {
        "training_source": str(DATA),

        "source_protocol_sha256":
            digest(DATA / "protocol.json"),

        "training_files": opened,

        "script_sha256": digest(__file__),

        "fold_test_seeds": folds,

        "epochs": EPOCHS,
        "batch": BATCH,
        "width": WIDTH,

        "margin": MARGIN,

        "variants": list(VARIANTS),

        "primary":
            "full_two_step_guarded",

        "reserved_files_opened": 0,

        "physical_position_supervision":
            "estimated_slots_only",

        "physical_position_diagnostic":
            "unordered_permutation_invariant",

        "second_goal":
            "predicted_nominal_continuation",
    }

    write(
        out / "protocol.json",
        protocol,
    )

    predictions = {
        v: [None] * len(rows)
        for v in VARIANTS
    }

    for fold, test_seeds in enumerate(folds):

        test_seeds = set(test_seeds)

        train_ids = [
            i for i, r in enumerate(rows)
            if r["seed"] not in test_seeds
        ]

        test_ids = [
            i for i, r in enumerate(rows)
            if r["seed"] in test_seeds
        ]

        train_seeds = {
            rows[i]["seed"]
            for i in train_ids
        }

        assert len(train_seeds) == 54
        assert len(test_seeds) == 18

        assert not train_seeds & test_seeds

        raw_train = tensors([
            rows[i] for i in train_ids
        ])

        raw_test = tensors([
            rows[i] for i in test_ids
        ])

        print(
            "\n========== FOLD",
            fold, "=========="
        )

        print(
            "Train transitions:",
            len(train_ids),
            "Test transitions:",
            len(test_ids),
        )

        for variant in VARIANTS:

            model, norm = train_model(
                raw_train,
                variant,
                fold,
            )

            predicted = predict(
                model, norm, raw_test
            )

            assert len(predicted) == (
                len(test_ids)
            )

            for i, pred in zip(
                test_ids, predicted
            ):

                assert (
                    predictions[variant][i]
                    is None
                )

                predictions[variant][i] = pred

            torch.save({
                "state_dict":
                    model.state_dict(),

                "norm": norm,

                "variant": variant,

                "object_dim": model.d,
                "context_dim": model.c,

                "train_seeds":
                    sorted(train_seeds),

                "test_seeds":
                    sorted(test_seeds),

            }, out / (
                f"{variant}_fold{fold}.pt"
            ))

        print(
            "[PASS FOLD]",
            fold,
            flush=True,
        )

    for v in VARIANTS:

        assert all(
            p is not None
            for p in predictions[v]
        )

    print(
        "\n========== OOF DYNAMICS =========="
    )

    dynamics = {}

    for variant in (
        "full", "geometry", "goal_masked"
    ):

        m = dynamics_report(
            rows,
            predictions[variant],
        )

        dynamics[variant] = m

        print(
            variant,
            json.dumps(m, indent=2),
        )

    planning = planning_report(
        rows, predictions
    )

    print(
        "\n========== OOF PLANNING =========="
    )

    print(
        f'{"Method":>40}'
        f'{"Peak":>9}'
        f'{"Final":>9}'
        f'{"Gain":>9}'
        f'{"Rank":>9}'
    )

    for name, m in (
        planning["metrics"].items()
    ):

        rank = m.get(
            "peak_pairwise_accuracy"
        )

        rank = (
            f"{rank:.3f}"
            if rank is not None
            else "-"
        )

        print(
            f'{name:>40}'
            f'{m["mean_peak"]:>9.3f}'
            f'{m["mean_final"]:>9.3f}'
            f'{m["gain_over_nominal"]:>9.3f}'
            f'{rank:>9}'
        )

    print(
        "\n========== PRIMARY SELECTOR =========="
    )

    primary = planning["metrics"][
        "full_two_step_guarded"
    ]

    print(
        json.dumps(primary, indent=2)
    )

    write(out / "summary.json", {
        "dynamics": dynamics,
        "planning": planning,
        "primary": primary,
        "reserved_files_opened": 0,
    })

    write(
        out / "oof_predictions.json",
        [
            {
                "seed": row["seed"],

                "priority":
                    row["priority"],

                "foundation":
                    row["foundation"],

                "episode_peak":
                    row["episode_peak"],

                "episode_final":
                    row["episode_final"],

                "predictions": {
                    v: predictions[v][i]
                    for v in VARIANTS
                },
            }
            for i, row in enumerate(rows)
        ],
    )

    print("[PASS] Reserved episode files unopened")
    print("[SAVED]", out)


if __name__ == "__main__":
    main()
