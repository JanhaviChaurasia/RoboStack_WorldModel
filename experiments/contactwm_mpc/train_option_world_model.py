"""Option-conditioned world model and direct value baseline.

Scene-grouped cross-validation.
Separate recovery-oracle development evaluation.
No simulator access during model fitting or inference.
"""

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TRAIN = Path(
    "experiments/contactwm_mpc/runs/"
    "option_training120_v1"
)

DEV = Path(
    "experiments/contactwm_mpc/runs/"
    "recovery_grasp_val24_audited_v2"
)

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "option_world_model_v1"
)

OPTIONS = (
    "nominal",
    "x_minus_20",
    "y_minus_20",
)

SEED = 20261208
FOLDS = 5
WIDTH = 32
EPOCHS = 250
HORIZON = 1795
MARGIN = 0.10


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        )
    )
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def arr(value):
    x = np.asarray(value, dtype=np.float32)
    assert np.isfinite(x).all()
    return x


def object_order(anchor):
    """Target first, other objects ordered by position."""

    xyz = arr(anchor["xyz"])
    target = int(anchor["object"])

    assert xyz.shape == (4, 3)
    assert 0 <= target < 4

    others = sorted(
        [i for i in range(4) if i != target],
        key=lambda i: tuple(xyz[i]),
    )

    return [target] + others


def features(anchor):
    """Features available at the observation-only decision.

    Deliberately exclude scene IDs, actual simulator states,
    true stable counts, future observations and outcomes.

    This uses fields common to the training collector
    and existing development oracle.
    """

    ids = object_order(anchor)

    xyz = arr(anchor["xyz"])
    bounds = arr(anchor["bounds"])

    q = arr(anchor["q"])
    source = arr(anchor["source"])
    center = arr(anchor["center"])
    rotation = arr(anchor["rotation"])
    goal = arr(anchor["goal"])
    opened = arr(anchor["open"])
    closed = arr(anchor["closed"])

    assert bounds.shape == (4, 2, 3)
    assert q.shape == (25,)
    assert rotation.shape == (3, 3)

    stable = set(anchor["stable"])

    target = xyz[ids[0]]

    extent = (
        bounds[:, 1, :] - bounds[:, 0, :]
    )

    wrist_goal = source - rotation @ center

    pieces = [
        target / 0.1,

        (
            (xyz[ids] - target) / 0.1
        ).reshape(-1),

        (
            extent[ids] / 0.1
        ).reshape(-1),

        arr([
            i in stable for i in ids
        ]),

        q[:3] / 0.1,

        (q[:3] - wrist_goal) / 0.1,

        (rotation @ center) / 0.1,

        (goal - source[:2]) / 0.1,

        arr([
            np.mean(
                np.abs(q[3:] - opened)
            ),
            np.mean(
                np.abs(q[3:] - closed)
            ),
            np.mean(
                np.abs(closed - opened)
            ),

            (
                float(anchor["clearance"])
                - float(source[2])
            ) / 0.1,

            float(anchor["remaining"])
                / HORIZON,

            float(anchor["retries"]) / 12,

            float(anchor["object_retries"]) / 2,

            float(anchor["cursor"]) / 4,
        ]),
    ]

    x = np.concatenate(pieces)

    assert np.isfinite(x).all()

    return x


def episode_target(branch):
    return arr([
        branch["max_placed"] / 4.0,
        branch["final_count"] / 4.0,
    ])


def transition_target(branch):
    """12 position deltas + count + peak + time + mask."""

    anchor = branch["anchor"]
    tr = branch["transition"]

    ids = object_order(anchor)

    initial = arr(anchor["xyz"])[ids]

    available = bool(
        tr["successor_available"]
    )

    if available:

        successor = arr(
            tr["successor"]["xyz"]
        )[ids]

        delta = (
            (successor - initial) / 0.1
        ).reshape(-1)

    else:

        # Masked placeholder, not a physical target.
        delta = np.zeros(
            12, dtype=np.float32
        )

    return np.concatenate([
        delta,

        arr([
            tr["endpoint_count"] / 4.0,
            tr["local_peak"] / 4.0,
            tr["duration_ticks"] / 500.0,
            float(available),
        ]),
    ])


def load_training():

    data = read(TRAIN / "dataset.json")

    assert len(data) == 120

    groups = []

    for row in data:

        nominal = row["nominal"]

        if nominal["transition"] is None:
            continue

        assert set(row) == set(OPTIONS)

        anchor = nominal["anchor"]

        ids = [
            int(row[o]["seed"])
            for o in OPTIONS
        ]

        assert len(set(ids)) == 1

        for option in OPTIONS:

            tr = row[option]["transition"]

            assert tr["initial"] == (
                nominal["transition"]["initial"]
            )

            assert tr["duration_ticks"] > 0

            assert (
                tr["end_step"]
                - tr["start_step"]
                == tr["duration_ticks"]
            )

            assert tr["episode_peak"] == (
                row[option]["max_placed"]
            )

            np.testing.assert_array_equal(
                features(row[option]["anchor"]),
                features(anchor),
            )

        groups.append({
            "seed": ids[0],

            "x": features(anchor),

            "transition": np.stack([
                transition_target(row[o])
                for o in OPTIONS
            ]),

            "value": np.stack([
                episode_target(row[o])
                for o in OPTIONS
            ]),
        })

    assert len(groups) == 95

    assert len({
        r["seed"] for r in groups
    }) == len(groups)

    return groups


def load_dev():

    records = read(DEV / "records.json")

    assert len(records) == 24

    rows = []

    for r in records:

        nominal = r["nominal"]

        anchor = nominal["anchor"]

        rows.append({
            "seed": int(nominal["seed"]),

            "x": (
                features(anchor)
                if anchor is not None
                else None
            ),

            "value": np.stack([
                episode_target(r[o])
                for o in OPTIONS
            ]),
        })

    assert sum(
        r["x"] is not None for r in rows
    ) == 21

    return rows


class MLP(nn.Module):

    def __init__(self, d_in, d_out):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_in, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Dropout(0.10),

            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Dropout(0.10),

            nn.Linear(WIDTH, d_out),
        )

    def forward(self, x):
        return self.net(x)


def tensor(x):
    return torch.as_tensor(
        x, dtype=torch.float32
    )


def expand_state(x):
    return x[:, None, :].expand(
        -1, 3, -1
    )


def with_action(x):

    a = torch.eye(3).expand(
        len(x), -1, -1
    )

    return torch.cat([
        expand_state(x), a
    ], dim=-1)


def utility(value):
    # Convert normalized count predictions back to boxes.
    return 4.0 * (
        value[..., 0]
        + 0.1 * value[..., 1]
    )


def difference_loss(pred, target):

    # Pairwise differences within the same initial state.
    # This prevents learning only between-scene difficulty.
    dp = (
        pred[:, :, None]
        - pred[:, None, :]
    )

    dt = (
        target[:, :, None]
        - target[:, None, :]
    )

    return F.smooth_l1_loss(
        dp, dt, beta=0.10
    )


def ranking_loss(pred, target):

    p = utility(pred)
    y = utility(target)

    dp = p[:, :, None] - p[:, None, :]
    dy = y[:, :, None] - y[:, None, :]

    informative = dy > 1e-5

    if not informative.any():
        return p.sum() * 0.0

    return F.relu(
        0.10 - dp[informative]
    ).mean()


def value_loss(pred, target):

    absolute = F.smooth_l1_loss(
        pred, target, beta=0.15
    )

    relative = difference_loss(
        pred, target
    )

    rank = ranking_loss(
        pred, target
    )

    return (
        absolute
        + 0.5 * relative
        + 0.10 * rank
    )


def dynamics_loss(pred, target):

    mask = target[..., 15] > 0.5

    if mask.any():

        position = F.smooth_l1_loss(
            pred[..., :12][mask],
            target[..., :12][mask],
            beta=0.20,
        )

    else:

        position = pred.sum() * 0.0

    # Pairwise successor-motion differences,
    # using only pairs with available observations.
    pair_mask = (
        mask[:, :, None]
        & mask[:, None, :]
    )

    dpos = (
        pred[:, :, None, :12]
        - pred[:, None, :, :12]
    )

    tpos = (
        target[:, :, None, :12]
        - target[:, None, :, :12]
    )

    if pair_mask.any():

        relative_position = (
            F.smooth_l1_loss(
                dpos[pair_mask],
                tpos[pair_mask],
                beta=0.20,
            )
        )

    else:

        relative_position = pred.sum() * 0.0

    count_peak = F.smooth_l1_loss(
        pred[..., 12:14],
        target[..., 12:14],
        beta=0.15,
    )

    duration = F.smooth_l1_loss(
        pred[..., 14],
        target[..., 14],
        beta=0.15,
    )

    available = (
        F.binary_cross_entropy_with_logits(
            pred[..., 15],
            target[..., 15],
        )
    )

    relative = difference_loss(
        pred[..., 12:15],
        target[..., 12:15],
    )

    return (
        position
        + 0.25 * relative_position
        + 2.0 * count_peak
        + 0.5 * duration
        + 0.1 * available
        + 0.5 * relative
    )


def optimize(model, loss_fn, name):

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-2,
    )

    model.train()

    for epoch in range(EPOCHS):

        opt.zero_grad()

        loss = loss_fn(model)

        assert torch.isfinite(loss), (
            name, epoch
        )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        opt.step()

        if epoch in (
            0, 49, 99, 149, 199, EPOCHS-1
        ):

            print(
                "[TRAIN]",
                name,
                "epoch", epoch+1,
                "loss", round(loss.item(), 6),
                flush=True,
            )

    model.eval()


def fit(groups, train_ids, fold):

    torch.manual_seed(SEED + fold)

    x = tensor(np.stack([
        groups[i]["x"]
        for i in train_ids
    ]))

    z = tensor(np.stack([
        groups[i]["transition"]
        for i in train_ids
    ]))

    y = tensor(np.stack([
        groups[i]["value"]
        for i in train_ids
    ]))

    mu = x.mean(dim=0)

    # Input features have already been physically scaled.
    # Prevent near-constant dimensions becoming amplified.
    sigma = x.std(
        dim=0, unbiased=False
    ).clamp_min(0.05)

    x = (x - mu) / sigma

    xa = with_action(x)

    d = x.shape[-1]

    dynamics = MLP(d + 3, 16)
    evaluator = MLP(d + 16, 2)
    direct = MLP(d + 3, 2)

    optimize(
        dynamics,
        lambda m: dynamics_loss(m(xa), z),
        f"fold{fold}/dynamics",
    )

    # The outcome evaluator learns from observed
    # option transitions. No candidate action is provided.
    # Position placeholder is zero only when availability
    # is false, with the availability flag retained.
    teacher_input = torch.cat([
        expand_state(x), z
    ], dim=-1)

    optimize(
        evaluator,
        lambda m: value_loss(
            m(teacher_input), y
        ),
        f"fold{fold}/outcome_evaluator",
    )

    # Independent direct value baseline.
    optimize(
        direct,
        lambda m: value_loss(
            m(xa), y
        ),
        f"fold{fold}/direct_value",
    )

    # Train-only fixed policy comparator.
    fixed = int(
        utility(y).mean(dim=0).argmax()
    )

    return {
        "fold": fold,
        "mu": mu,
        "sigma": sigma,

        "dynamics": dynamics,
        "evaluator": evaluator,
        "direct": direct,

        "train_fixed": fixed,
        "input_dim": d,
    }


@torch.no_grad()
def predict(bundle, features_array):

    x = tensor(features_array)

    x = (
        (x - bundle["mu"])
        / bundle["sigma"]
    )

    xa = with_action(x)

    z = bundle["dynamics"](xa)

    # Restrict scalar predictions to physical domains.
    z = z.clone()

    z[..., 12:14] = (
        z[..., 12:14].clamp(0., 1.)
    )

    z[..., 14] = (
        z[..., 14].clamp(
            0., HORIZON / 500.
        )
    )

    available = torch.sigmoid(
        z[..., 15:16]
    )

    # Marginalize whether the successor observation
    # will be available, instead of interpreting a
    # missing observation as a known zero displacement.
    z_available = z.clone()
    z_available[..., 15] = 1.

    z_missing = z.clone()
    z_missing[..., :12] = 0.
    z_missing[..., 15] = 0.

    g = bundle["evaluator"]

    va = g(torch.cat([
        expand_state(x), z_available
    ], dim=-1)).clamp(0., 1.)

    vm = g(torch.cat([
        expand_state(x), z_missing
    ], dim=-1)).clamp(0., 1.)

    wm_value = (
        available * va
        + (1.0 - available) * vm
    )

    direct_value = (
        bundle["direct"](xa)
        .clamp(0., 1.)
    )

    transition = z.clone()

    transition[..., 15:16] = available

    return {
        "wm": wm_value.cpu().numpy(),
        "direct": direct_value.cpu().numpy(),
        "transition": transition.cpu().numpy(),
    }


def score(value):

    return 4.0 * (
        value[..., 0]
        + 0.1 * value[..., 1]
    )


def choose(value, guarded):

    s = score(value)

    best = int(np.argmax(s))

    if guarded and (
        s[best] - s[0] <= MARGIN
    ):
        return 0

    return best


def report(rows, name):

    print(
        f"\n========== {name} =========="
    )

    truth = np.stack([
        r["value"] for r in rows
    ]) * 4.0

    n = len(rows)

    nominal = truth[:, 0]

    rng = np.random.default_rng(SEED)

    boot = rng.integers(
        0, n, size=(10000, n)
    )

    eligible = np.asarray([
        r.get("wm") is not None
        for r in rows
    ])

    oracle = np.argmax(
        truth[..., 0]
        + 0.1 * truth[..., 1],
        axis=1,
    )

    choices = {
        "nominal": np.zeros(n, dtype=int),

        "fixed_x": np.where(
            eligible, 1, 0
        ),

        "fixed_y": np.where(
            eligible, 2, 0
        ),

        "oracle": oracle,
    }

    if all(
        "train_fixed" in r for r in rows
    ):

        choices["train_selected_fixed"] = (
            np.asarray([
                r["train_fixed"] for r in rows
            ])
        )

    for model in ("wm", "direct"):

        for guarded in (False, True):

            method = (
                model
                + (
                    "_guarded"
                    if guarded
                    else "_raw"
                )
            )

            choices[method] = np.asarray([
                choose(r[model], guarded)
                if r.get(model) is not None
                else 0
                for r in rows
            ])

    best_fixed = max(
        ("nominal", "fixed_x", "fixed_y"),
        key=lambda k: float(
            truth[
                np.arange(n), choices[k], 0
            ].mean()
        ),
    )

    fixed_outcome = truth[
        np.arange(n), choices[best_fixed]
    ]

    def metrics(selected):

        gain = selected[:, 0] - nominal[:, 0]

        gain_fixed = (
            selected[:, 0]
            - fixed_outcome[:, 0]
        )

        final_gain = (
            selected[:, 1]
            - nominal[:, 1]
        )

        return {
            "mean_peak": float(
                selected[:, 0].mean()
            ),

            "mean_final": float(
                selected[:, 1].mean()
            ),

            "peak_gain": float(gain.mean()),

            "peak_gain_ci95": np.percentile(
                gain[boot].mean(axis=1),
                [2.5, 97.5],
            ).tolist(),

            "gain_over_best_fixed": float(
                gain_fixed.mean()
            ),

            "gain_over_best_fixed_ci95":
                np.percentile(
                    gain_fixed[boot].mean(axis=1),
                    [2.5, 97.5],
                ).tolist(),

            "final_gain": float(
                final_gain.mean()
            ),

            "wins": int((gain > 0).sum()),
            "losses": int((gain < 0).sum()),
            "ties": int((gain == 0).sum()),
        }

    result = {
        "groups": n,
        "eligible": int(eligible.sum()),

        "best_fixed_on_this_set": best_fixed,

        "methods": {},
        "ranking": {},
    }

    for method, selected_ids in choices.items():

        selected = truth[
            np.arange(n), selected_ids
        ]

        stats = metrics(selected)

        stats["choices"] = dict(Counter(
            OPTIONS[i] for i in selected_ids
        ))

        stats["oracle_regret"] = float(
            (
                truth[np.arange(n), oracle, 0]
                - selected[:, 0]
            ).mean()
        )

        stats["improved_scenes"] = [
            r["seed"]
            for r, p, q in zip(
                rows, selected[:, 0], nominal[:, 0]
            )
            if p > q
        ]

        stats["regressed_scenes"] = [
            r["seed"]
            for r, p, q in zip(
                rows, selected[:, 0], nominal[:, 0]
            )
            if p < q
        ]

        result["methods"][method] = stats

        print(
            method,
            json.dumps(stats),
            flush=True,
        )

    # Expected outcome of uniform random option selection.
    random_outcome = truth.mean(axis=1)

    result["methods"]["random_expected"] = {
        "mean_peak": float(
            random_outcome[:, 0].mean()
        ),
        "mean_final": float(
            random_outcome[:, 1].mean()
        ),
    }

    for model in ("wm", "direct"):

        correct = 0.
        informative = 0

        for r in rows:

            if r.get(model) is None:
                continue

            s = score(r[model])

            y = r["value"][:, 0]

            for a, b in itertools.combinations(
                range(3), 2
            ):

                dy = y[a] - y[b]

                if abs(dy) < 1e-6:
                    continue

                dp = s[a] - s[b]

                informative += 1

                if abs(dp) < 1e-6:
                    correct += 0.5
                elif dp * dy > 0:
                    correct += 1.0

        result["ranking"][model] = {
            "pairs": informative,

            "accuracy": (
                correct / informative
                if informative
                else None
            ),
        }

    print(
        "[RANKING]",
        json.dumps(result["ranking"]),
    )

    return result


def dynamics_report(rows):

    z = np.stack([
        r["true_transition"] for r in rows
    ])

    p = np.stack([
        r["predicted_transition"]
        for r in rows
    ])

    mask = z[..., 15] > 0.5

    # Convert normalized displacement to centimetres.
    error = (
        (p[..., :12] - z[..., :12])
        .reshape(len(rows), 3, 4, 3)
        * 10.0
    )

    persistence_error = (
        z[..., :12]
        .reshape(len(rows), 3, 4, 3)
        * 10.0
    )

    return {
        "observed_successors": int(mask.sum()),

        "position_l2_error_cm": float(
            np.linalg.norm(
                error[mask], axis=-1
            ).mean()
        ),

        "persistence_l2_error_cm": float(
            np.linalg.norm(
                persistence_error[mask],
                axis=-1,
            ).mean()
        ),

        "endpoint_count_mae_boxes": float(
            (
                np.abs(
                    p[..., 12] - z[..., 12]
                ) * 4.0
            ).mean()
        ),

        "local_peak_mae_boxes": float(
            (
                np.abs(
                    p[..., 13] - z[..., 13]
                ) * 4.0
            ).mean()
        ),

        "duration_mae_ticks": float(
            (
                np.abs(
                    p[..., 14] - z[..., 14]
                ) * 500.
            ).mean()
        ),

        "availability_brier": float(
            (
                p[..., 15] - z[..., 15]
            ).__pow__(2).mean()
        ),
    }


def checkpoint(bundle, train_ids, groups):

    return {
        "fold": bundle["fold"],

        "input_dim": bundle["input_dim"],
        "width": WIDTH,

        "mu": bundle["mu"],
        "sigma": bundle["sigma"],

        "dynamics":
            bundle["dynamics"].state_dict(),

        "evaluator":
            bundle["evaluator"].state_dict(),

        "direct":
            bundle["direct"].state_dict(),

        "train_fixed": bundle["train_fixed"],

        "options": OPTIONS,

        "train_seeds": [
            groups[i]["seed"]
            for i in train_ids
        ],
    }


def serializable(rows):

    return [
        {
            k: (
                v.tolist()
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in r.items()
            if k != "x"
        }
        for r in rows
    ]


def main():

    torch.set_num_threads(2)

    OUT.mkdir(
        parents=True, exist_ok=False
    )

    groups = load_training()

    dev = load_dev()

    assert not (
        {r["seed"] for r in groups}
        & {r["seed"] for r in dev}
    )

    n = len(groups)

    print(
        "[DATA]",
        "groups", n,
        "transitions", 3*n,
        "input_dim", len(groups[0]["x"]),
        "dev_scenes", len(dev),
        flush=True,
    )

    rng = np.random.default_rng(SEED)

    folds = np.array_split(
        rng.permutation(n), FOLDS
    )

    protocol = {
        "seed": SEED,
        "folds": FOLDS,
        "epochs": EPOCHS,
        "width": WIDTH,
        "selection_margin": MARGIN,
        "options": OPTIONS,

        "training_sha256": digest(
            TRAIN / "dataset.json"
        ),

        "development_sha256": digest(
            DEV / "records.json"
        ),

        "script_sha256": digest(
            Path(__file__)
        ),

        "fold_test_seeds": [
            [
                groups[i]["seed"]
                for i in ids
            ]
            for ids in folds
        ],

        "primary_selector": "wm_guarded",
    }

    write(
        OUT / "protocol.json",
        protocol,
    )

    bundles = []
    oof = [None] * n

    for fold, test_ids in enumerate(folds):

        train_ids = np.setdiff1d(
            np.arange(n), test_ids
        )

        assert not (
            set(train_ids) & set(test_ids)
        )

        print(
            "\n[FOLD]", fold,
            "train", len(train_ids),
            "test", len(test_ids),
            flush=True,
        )

        bundle = fit(
            groups, train_ids, fold
        )

        torch.save(
            checkpoint(
                bundle, train_ids, groups
            ),

            OUT / f"fold_{fold}.pt",
        )

        bundles.append(bundle)

        pred = predict(
            bundle,
            np.stack([
                groups[i]["x"]
                for i in test_ids
            ]),
        )

        for j, i in enumerate(test_ids):

            i = int(i)

            assert oof[i] is None

            oof[i] = {
                "seed": groups[i]["seed"],

                "value": groups[i]["value"],

                "wm": pred["wm"][j],
                "direct": pred["direct"][j],

                "true_transition":
                    groups[i]["transition"],

                "predicted_transition":
                    pred["transition"][j],

                "train_fixed":
                    bundle["train_fixed"],

                "fold": fold,
            }

    assert all(
        r is not None for r in oof
    )

    write(
        OUT / "oof_predictions.json",
        serializable(oof),
    )

    oof_report = report(
        oof,
        "OUT-OF-FOLD TRAINING EVALUATION",
    )

    dyn = dynamics_report(oof)

    print(
        "\n========== DYNAMICS ACCURACY =========="
    )

    print(json.dumps(dyn, indent=2))

    # Each ensemble member was trained on a different
    # four-fifths subset of training scene groups.
    # The development benchmark is never used to fit
    # weights, normalization or selection margins.
    eligible = [
        r for r in dev
        if r["x"] is not None
    ]

    x = np.stack([
        r["x"] for r in eligible
    ])

    ensemble = [
        predict(bundle, x)
        for bundle in bundles
    ]

    for j, r in enumerate(eligible):

        for model in ("wm", "direct"):

            r[model] = np.mean([
                e[model][j] for e in ensemble
            ], axis=0)

        r["predicted_transition"] = np.mean([
            e["transition"][j]
            for e in ensemble
        ], axis=0)

        r["wm_ensemble_score_std"] = (
            np.std([
                score(e["wm"][j])
                for e in ensemble
            ], axis=0)
        )

    for r in dev:

        if r["x"] is None:
            r["wm"] = None
            r["direct"] = None

    write(
        OUT / "dev_predictions.json",
        serializable(dev),
    )

    dev_all = report(
        dev,
        "SEPARATE DEVELOPMENT BENCHMARK: ALL 24",
    )

    dev_eligible = report(
        eligible,
        "DEVELOPMENT BENCHMARK: 21 ELIGIBLE",
    )

    summary = {
        "oof": oof_report,
        "dynamics": dyn,
        "development_all": dev_all,
        "development_eligible": dev_eligible,
    }

    write(
        OUT / "summary.json",
        summary,
    )

    print(
        "\n========== PRIMARY SELECTOR =========="
    )

    for label, r in (
        ("OOF", oof_report),
        ("DEV", dev_all),
    ):

        primary = r["methods"]["wm_guarded"]

        print(
            label,
            json.dumps(primary, indent=2),
        )

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
