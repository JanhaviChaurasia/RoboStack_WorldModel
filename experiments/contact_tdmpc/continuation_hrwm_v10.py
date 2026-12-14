"""Frozen HRWM continuation-value learning.

One root decision followed by nominal continuation.
No simulator interaction, TD bootstrapping, recursive
value maximization, or modification of existing models.
"""

import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import expanded_hrwm_live_v9 as research
from . import expanded_hrwm_v9 as v9
from . import collect_balanced_v8 as v8

from .dataset import scaling, read, sha, verify

live = research.live
p = live.p
v = live.v

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/continuation_hrwm_v10"

SEED = 2026121310
UPDATES = 600
BATCH = 32
WIDTH = 128
LR = 3e-4
FINAL_WEIGHT = .25
PAIR_WEIGHT = 1.

ARMS = (
    "imagined_successor",
    "outcome_only",
    "direct",
)

DEVICE = "cpu"


def save(path, obj):

    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(json.dumps(
        obj,
        indent=2,
        allow_nan=False,
    ))

    os.replace(tmp, path)


def torch_save(path, obj):

    tmp = path.with_suffix(".tmp.pt")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def gather_branches(
    train_seeds,
    val_seeds,
    hashes,
):

    allowed = train_seeds | val_seeds

    groups = defaultdict(dict)

    sources = (
        scaling.SOURCE / "branch_index.json",
        v8.RESULT / "branch_index.json",
    )

    for source in sources:

        hashes[str(source)] = sha(source)

        index = read(source)

        assert isinstance(index, list)

        for entry in index:

            path = Path(entry["file"])

            # Filter by scene before reading trajectory data.
            seed = int(path.stem.split("_")[0])

            if seed not in allowed:
                continue

            assert sha(path) == entry["sha256"]

            row = read(path)

            assert int(row["seed"]) == seed

            # Only nominal continuation after root.
            if int(row["child_priority"]) != 0:
                continue

            root = int(row["root_priority"])

            assert row["events"]
            assert row["macro_transitions"]

            hashes[str(path)] = entry["sha256"]

            if root in groups[seed]:

                previous = groups[seed][root]

                assert (
                    previous["executed_action_sha256"]
                    == row["executed_action_sha256"]
                )

            else:

                groups[seed][root] = row

    assert set(groups) == allowed, (
        "Incomplete scene coverage",
        sorted(allowed - set(groups)),
    )

    output = []

    for seed, branches in sorted(groups.items()):

        assert 0 in branches

        nominal = branches[0]
        event = nominal["events"][0]

        candidates = list(map(
            int, event["candidates"]
        ))

        assert 2 <= len(candidates) <= 4

        assert set(branches) == set(
            range(len(candidates))
        ), (
            seed,
            candidates,
            sorted(branches),
        )

        outcomes = []

        for priority, target in enumerate(candidates):

            row = branches[priority]

            actual = row["events"][0]

            # All actions must start from the same
            # observed and physical history.
            for key in (
                "step",
                "belief",
                "candidates",
                "generated_prefix",
                "physics_frame_prefix",
                "rgb_frame_prefix",
            ):

                assert actual[key] == event[key], (
                    seed, priority, key
                )

            assert int(
                actual["goal"]["object"]
            ) == target

            result = row["result"]

            peak = int(result["max_placed"])
            final = int(result["final_count"])

            assert 0 <= final <= peak <= 4

            outcomes.append([peak, final])

        output.append(dict(
            seed=seed,
            split=(
                "train" if seed in train_seeds
                else "validation"
            ),
            belief=event["belief"],
            candidates=candidates,
            outcomes=outcomes,
        ))

    return output


@torch.no_grad()
def make_features(models, belief, actions):

    x, g = v.encode(belief)

    x = np.asarray(x, dtype=np.float32)
    g = np.asarray(g, dtype=np.float32)

    rich = np.zeros((4, p.R), np.float32)
    extra = np.zeros(p.U, np.float32)

    prefix = float(x[:, 12].sum())

    n = len(actions)

    imagined = []
    outcome_only = []
    weights = []

    for model in models:

        pred = p.predict(
            model,
            x,
            g,
            rich,
            extra,
            actions,
            DEVICE,
        )

        w = np.asarray(
            pred["w"],
            dtype=np.float32,
        )

        assert w.ndim == 2
        assert w.shape[0] == n

        k = w.shape[1]

        assert np.isfinite(w).all()
        assert (w >= 0).all()

        np.testing.assert_allclose(
            w.sum(-1),
            1.,
            atol=1e-5,
        )

        state = np.concatenate([
            np.asarray(pred["y"]).reshape(n, k, -1),
            np.asarray(pred["z"]).reshape(n, k, -1),
        ], axis=-1).astype(np.float32)

        local = np.concatenate([
            np.asarray(pred["peak"]).reshape(n, k, -1),
            np.asarray(pred["count"]).reshape(n, k, -1),
            np.asarray(pred["duration"]).reshape(n, k, -1),
            np.full(
                (n, k, 1),
                prefix,
                np.float32,
            ),
        ], axis=-1).astype(np.float32)

        # Main method has no explicit action ID.
        # Action-dependent information must arrive
        # through the frozen HRWM predictions.
        imagined.append(np.concatenate([
            state, local,
        ], axis=-1))

        # Same architecture, no successor state.
        outcome_only.append(np.concatenate([
            np.zeros_like(state), local,
        ], axis=-1))

        weights.append(w)

    imagined = np.stack(imagined, axis=1)
    outcome_only = np.stack(outcome_only, axis=1)

    # A x M x K
    weights = np.stack(weights, axis=1)
    weights /= len(models)

    a, m, k, _ = imagined.shape

    direct = []

    for action in actions:

        onehot = np.eye(
            4, dtype=np.float32
        )[int(action)]

        direct.append(np.concatenate([
            x.ravel(),
            g.ravel(),
            onehot,
        ]))

    direct = np.asarray(direct, np.float32)

    # Duplicate direct features over ensemble/mode
    # dimensions, making its output independent
    # of the HRWM's predictions.
    direct = np.broadcast_to(
        direct[:, None, None, :],
        (a, m, k, direct.shape[-1]),
    ).copy()

    features = {
        "imagined_successor": imagined,
        "outcome_only": outcome_only,
        "direct": direct,
    }

    for z in features.values():

        assert np.isfinite(z).all()

    # Direct arm receives uniform weights:
    # no world-model information at all.
    direct_weights = np.full_like(
        weights, 1. / (m * k)
    )

    return features, weights, direct_weights


def tensorize(groups, models):

    data = []

    for i, group in enumerate(groups):

        features, w, dw = make_features(
            models,
            group["belief"],
            group["candidates"],
        )

        d1, _ = live.ensemble_scores(
            models,
            group["belief"],
            group["candidates"],
            1,
            DEVICE,
        )

        data.append(dict(
            group=group,
            features=features,
            weights=w,
            direct_weights=dw,
            d1=np.asarray(d1).tolist(),
        ))

        if (i + 1) % 20 == 0:

            print(
                "[FROZEN FEATURES]",
                i + 1, "/", len(groups),
                flush=True,
            )

    dim = max(
        z.shape[-1]
        for row in data
        for z in row["features"].values()
    )

    n = len(data)

    _, m, k = data[0]["weights"].shape

    A = max(
        len(row["group"]["candidates"])
        for row in data
    )

    arrays = {
        arm: np.zeros(
            (n, A, m, k, dim),
            np.float32,
        )
        for arm in ARMS
    }

    weights = np.zeros(
        (n, A, m, k),
        np.float32,
    )

    direct_weights = np.zeros_like(weights)

    targets = np.zeros(
        (n, A, 2),
        np.float32,
    )

    mask = np.zeros(
        (n, A),
        bool,
    )

    for i, row in enumerate(data):

        g = row["group"]

        a = len(g["candidates"])

        targets[i, :a] = g["outcomes"]
        mask[i, :a] = True

        weights[i, :a] = row["weights"]
        direct_weights[i, :a] = row["direct_weights"]

        for arm, z in row["features"].items():

            arrays[arm][i, :a, :, :, :z.shape[-1]] = z

    train = np.asarray([
        i for i, row in enumerate(data)
        if row["group"]["split"] == "train"
    ])

    val = np.asarray([
        i for i, row in enumerate(data)
        if row["group"]["split"] == "validation"
    ])

    return dict(
        features={
            arm: torch.from_numpy(z)
            for arm, z in arrays.items()
        },
        weights=torch.from_numpy(weights),
        direct_weights=torch.from_numpy(direct_weights),
        targets=torch.from_numpy(targets),
        mask=torch.from_numpy(mask),
        train=train,
        validation=val,
        groups=[row["group"] for row in data],
        d1=[row["d1"] for row in data],
        dim=dim,
    )


class ContinuationHead(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, WIDTH),
            nn.LayerNorm(WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 2),
        )

    def forward(self, x):

        raw = self.net(x)

        peak = 4. * raw[..., 0].sigmoid()

        # Enforce final <= peak by construction.
        final = peak * raw[..., 1].sigmoid()

        return torch.stack(
            [peak, final], dim=-1
        )


def utility(values):

    return (
        values[..., 0]
        + FINAL_WEIGHT * values[..., 1]
    )


def predict(head, x, weights, mean, std):

    z = (x - mean) / std

    values = head(z)

    # Average values over predicted modes and
    # independently trained world-model members.
    return (
        values * weights[..., None]
    ).sum(dim=(-3, -2))


def get_weights(data, arm):

    return (
        data["direct_weights"]
        if arm == "direct"
        else data["weights"]
    )


def fit(data, arm):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    x = data["features"][arm]
    w = get_weights(data, arm)

    y = data["targets"]
    mask = data["mask"]

    train = data["train"]

    # Normalization computed from training only.
    tx = x[train][mask[train]].reshape(
        -1, data["dim"]
    )

    tw = w[train][mask[train]].reshape(-1)

    tw = tw / tw.sum()

    mean = (tx * tw[:, None]).sum(0)

    variance = (
        (tx - mean).square() * tw[:, None]
    ).sum(0)

    std = variance.sqrt().clamp_min(.03)

    head = ContinuationHead(data["dim"])

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    for step in range(UPDATES):

        ids = rng.choice(
            train,
            size=BATCH,
            replace=True,
        )

        pred = predict(
            head,
            x[ids],
            w[ids],
            mean,
            std,
        )

        true = y[ids]
        valid = mask[ids]

        absolute = F.smooth_l1_loss(
            pred[valid],
            true[valid],
            reduction="none",
        )

        loss_absolute = (
            absolute[:, 0]
            + FINAL_WEIGHT * absolute[:, 1]
        ).mean()

        # Counterfactual ranking supervision.
        # Compare matched candidates within the
        # same decision state, not different scenes.
        pv = utility(pred)
        tv = utility(true)

        dp = pv[:, :, None] - pv[:, None, :]
        dt = tv[:, :, None] - tv[:, None, :]

        upper = torch.triu(
            torch.ones(
                valid.shape[1],
                valid.shape[1],
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        pairs = (
            valid[:, :, None]
            & valid[:, None, :]
            & upper[None, :, :]
        )

        loss_pair = F.smooth_l1_loss(
            dp[pairs],
            dt[pairs],
        )

        loss = (
            loss_absolute
            + PAIR_WEIGHT * loss_pair
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        nn.utils.clip_grad_norm_(
            head.parameters(), 5.
        )

        optimizer.step()

        if (step + 1) % 100 == 0:

            print(
                "[TRAIN]",
                arm,
                step + 1,
                "absolute",
                round(loss_absolute.item(), 6),
                "pair",
                round(loss_pair.item(), 6),
                flush=True,
            )

    head.eval()

    return head, mean, std


def summarize(outcomes):

    a = np.asarray(outcomes)

    return dict(
        scenes=len(a),
        peak=float(a[:, 0].mean()),
        final=float(a[:, 1].mean()),
        four_peak=int((a[:, 0] == 4).sum()),
        four_final=int((a[:, 1] == 4).sum()),
    )


def compare(a, b):

    delta = (
        np.asarray(a, np.float64)
        - np.asarray(b, np.float64)
    )

    rng = np.random.default_rng(SEED)

    boot = delta[
        rng.integers(
            0, len(delta),
            (10000, len(delta)),
        )
    ].mean(1)

    result = {}

    for i, key in enumerate(("peak", "final")):

        result[key] = dict(
            gain=float(delta[:, i].mean()),
            ci95=np.quantile(
                boot[:, i], [.025, .975]
            ).tolist(),
            higher=int((delta[:, i] > 0).sum()),
            lower=int((delta[:, i] < 0).sum()),
            equal=int((delta[:, i] == 0).sum()),
        )

    return result


def rank_metrics(scores, outcomes):

    good = bad = ties = 0

    for s, y in zip(scores, outcomes):

        y = np.asarray(y)

        target = y[:, 0] + FINAL_WEIGHT*y[:, 1]

        for i in range(len(s)):

            for j in range(i+1, len(s)):

                dt = target[i] - target[j]
                dp = s[i] - s[j]

                if abs(dt) <= 1e-6:
                    continue

                if abs(dp) <= 1e-6:
                    ties += 1
                elif dt*dp > 0:
                    good += 1
                else:
                    bad += 1

    total = good + bad + ties

    return dict(
        correct=good,
        incorrect=bad,
        prediction_ties=ties,
        accuracy=good/total if total else None,
    )


@torch.no_grad()
def evaluate(data, checkpoints):

    ids = data["validation"]

    selected = defaultdict(list)
    scores_by_arm = defaultdict(list)
    outcomes = []

    records = []

    for i in ids:

        group = data["groups"][i]

        y = np.asarray(group["outcomes"])

        n = len(y)

        outcomes.append(y.tolist())

        choices = {
            "nominal": 0,
            "expanded_d1_root_only": int(
                p.pick(data["d1"][i])
            ),
            "episode_oracle": max(
                range(n),
                key=lambda j: tuple(y[j]),
            ),
        }

        scores_by_arm[
            "expanded_d1_root_only"
        ].append(data["d1"][i])

        predictions = {}

        for arm, (head, mean, std) in checkpoints.items():

            pred = predict(
                head,
                data["features"][arm][i, :n],
                get_weights(data, arm)[i, :n],
                mean,
                std,
            )

            scores = utility(pred).numpy()

            choices[arm] = int(p.pick(scores))

            scores_by_arm[arm].append(
                scores.tolist()
            )

            predictions[arm] = pred.tolist()

        for arm, choice in choices.items():

            selected[arm].append(
                y[choice].tolist()
            )

        records.append(dict(
            seed=group["seed"],
            candidates=group["candidates"],
            outcomes=y.tolist(),
            choices=choices,
            predictions=predictions,
        ))

    summaries = {
        arm: summarize(y)
        for arm, y in selected.items()
    }

    paired = {}

    for arm in selected:

        if arm == "nominal":
            continue

        paired[arm + "_vs_nominal"] = compare(
            selected[arm],
            selected["nominal"],
        )

    for other in (
        "outcome_only",
        "direct",
        "expanded_d1_root_only",
    ):

        paired[
            "imagined_successor_vs_" + other
        ] = compare(
            selected["imagined_successor"],
            selected[other],
        )

    ranking = {
        arm: rank_metrics(
            scores,
            outcomes,
        )
        for arm, scores in scores_by_arm.items()
    }

    return dict(
        complete=True,
        independent_live=False,
        summaries=summaries,
        paired=paired,
        ranking=ranking,
        records=records,
    )


def main():

    torch.set_num_threads(2)

    tp = read(v9.RESULT / "protocol.json")

    lp = read(research.OUT / "protocol.json")

    train_seeds = set(map(
        int, tp["arms"]["expanded_220"]
    ))

    val_seeds = set(map(
        int, tp["validation_scenes"]
    ))

    assert len(train_seeds) == 220
    assert len(val_seeds) == 40

    assert not train_seeds & val_seeds

    assert not (
        (train_seeds | val_seeds)
        & set(map(int, lp["seeds"]))
    )

    assert max(train_seeds | val_seeds) < 100000

    hashes = dict(lp["source_hashes"])

    for path in (
        Path(__file__),
        Path(v9.__file__),
        Path(research.__file__),
        Path(p.__file__),
        Path(v.__file__),
        v9.RESULT / "protocol.json",
        v9.RESULT / "training_complete.json",
        research.OUT / "protocol.json",
        *sorted(v9.RESULT.glob("fold*.pt")),
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    groups = gather_branches(
        train_seeds,
        val_seeds,
        hashes,
    )

    assert len(groups) == 260

    protocol = dict(
        seed=SEED,
        train_scenes=sorted(train_seeds),
        validation_scenes=sorted(val_seeds),
        updates=UPDATES,
        batch=BATCH,
        width=WIDTH,
        lr=LR,
        pair_weight=PAIR_WEIGHT,
        final_weight=FINAL_WEIGHT,
        arms=list(ARMS),
        continuation="root_action_then_nominal",
        target="actual_episode_peak_and_final",
        trainable="continuation_head_only",
        td_bootstrapping=False,
        simulation=False,
        official_scenes_used=0,
        source_hashes=hashes,
    )

    RESULT.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = RESULT / "protocol.json"

    if path.exists():

        assert read(path) == protocol

    else:

        assert not any(RESULT.iterdir())
        save(path, protocol)

    print(
        "[DATASET]",
        "train", len(train_seeds),
        "validation", len(val_seeds),
        "root actions", sum(
            len(g["candidates"])
            for g in groups
        ),
        flush=True,
    )

    try:

        _, models = research.load_models()

        assert len(models) == 4

        for model in models:

            model.eval()
            model.requires_grad_(False)

        print("[PASS] Four frozen expanded HRWMs")

        data = tensorize(groups, models)

        print(
            "[FEATURE SHAPE]",
            data["features"][
                "imagined_successor"
            ].shape,
        )

        print(
            "[TRAINABLE PARAMETERS PER ARM]",
            sum(
                x.numel()
                for x in ContinuationHead(
                    data["dim"]
                ).parameters()
            ),
        )

        checkpoints = {}

        for arm in ARMS:

            path = RESULT / f"{arm}.pt"

            if path.exists():

                ck = torch.load(
                    path,
                    map_location="cpu",
                    weights_only=True,
                )

                assert ck["arm"] == arm

                assert ck["protocol_sha256"] == sha(
                    RESULT / "protocol.json"
                )

                head = ContinuationHead(
                    data["dim"]
                )

                head.load_state_dict(
                    ck["model"],
                    strict=True,
                )

                head.eval()

                mean, std = ck["mean"], ck["std"]

                print("[RESUME]", arm)

            else:

                head, mean, std = fit(
                    data, arm
                )

                torch_save(path, dict(
                    arm=arm,
                    model=head.state_dict(),
                    mean=mean,
                    std=std,
                    dim=data["dim"],
                    protocol_sha256=sha(
                        RESULT / "protocol.json"
                    ),
                ))

            checkpoints[arm] = (
                head, mean, std
            )

        result = evaluate(
            data,
            checkpoints,
        )

        save(
            RESULT / "results.json",
            result,
        )

        print("\n========== V10 FINAL TABLE ==========")

        print(json.dumps(
            result["summaries"],
            indent=2,
        ))

        print("\n========== MATCHED ACTION RANKING ==========")

        print(json.dumps(
            result["ranking"],
            indent=2,
        ))

        print("\n========== PAIRED COMPARISONS ==========")

        print(json.dumps(
            result["paired"],
            indent=2,
        ))

        print("[PASS] V10 offline experiment complete")
        print("[PASS] No new simulation")
        print("[PASS] Separate continuation checkpoints")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
