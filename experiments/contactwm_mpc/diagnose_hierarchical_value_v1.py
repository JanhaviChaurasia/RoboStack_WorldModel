"""Diagnose hierarchical ContactWM's planning bottleneck.

Reuse frozen OOF dynamics checkpoints.
Fit compact continuation readouts on later boundaries.
Compare predicted and observed successor states.

No simulator execution.
No reserved trajectories.
No changes to existing checkpoints.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    train_hierarchical_contactwm_v1 as v1
)


SOURCE = Path(
    "experiments/contactwm_mpc/runs/"
    "hierarchical_goal_wm_oof_v1_20261209T061444Z"
)

OUT = SOURCE.parent / (
    "hierarchical_value_diagnostic_v1"
)

ALPHA = 30.
MARGIN = .10

VALUES = np.arange(5, dtype=np.float64)


def features(x, u, g):

    """Compact physical and controller context.

    Inputs contain observation-derived quantities only.
    Sort by controller queue rank, not scene identity.
    """

    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    g = np.asarray(g, dtype=np.int64)

    assert x.ndim == 3
    assert x.shape[1:] == (4, 59)
    assert u.shape == (len(x), 29)

    assert ((g >= 0) & (g < 4)).all()

    geom = x[:, :, :9].copy()

    # Membership and retry features can be
    # continuous in imagined successor states.
    geom[:, :, 6] = np.clip(
        geom[:, :, 6], 0., 1.
    )

    geom[:, :, 7] = np.clip(
        geom[:, :, 7], 0., 1.25
    )

    geom[:, :, 8] = np.clip(
        geom[:, :, 8], 0., 2.
    )

    order = np.argsort(
        geom[:, :, 7],
        axis=1,
        kind="stable",
    )

    i = np.arange(len(x))

    ordered = geom[
        i[:, None], order
    ]

    target = geom[i, g]

    relative = (
        ordered[:, :, :3]
        - target[:, None, :3]
    )

    target_marker = (
        order == g[:, None]
    ).astype(np.float64)

    context = np.concatenate([
        u[:, :3],

        # Remaining time, cursor, retries.
        u[:, 25:28],
    ], axis=1)

    result = np.concatenate([
        ordered.reshape(len(x), -1),

        target,

        relative.reshape(len(x), -1),

        target_marker,

        context,
    ], axis=1)

    assert np.isfinite(result).all()

    return result


class RidgeReadout:

    def fit(self, rows):

        assert rows

        x = np.stack([
            r["x"] for r in rows
        ])

        u = np.stack([
            r["u"] for r in rows
        ])

        g = np.asarray([
            r["goal"] for r in rows
        ])

        z = features(x, u, g)

        y = np.eye(5)[[
            r["future"] for r in rows
        ]]

        # Equal total training weight per scene.
        counts = Counter(
            r["seed"] for r in rows
        )

        weight = np.asarray([
            1. / counts[r["seed"]]
            for r in rows
        ])

        weight /= weight.mean()

        self.mu = np.average(
            z, axis=0, weights=weight
        )

        self.sigma = np.sqrt(
            np.average(
                (z - self.mu) ** 2,
                axis=0,
                weights=weight,
            )
        ).clip(.05)

        z = (z - self.mu) / self.sigma

        self.bias = np.average(
            y, axis=0, weights=weight
        )

        lhs = (
            z.T @ (weight[:, None] * z)
            + ALPHA * np.eye(z.shape[1])
        )

        rhs = z.T @ (
            weight[:, None]
            * (y - self.bias)
        )

        self.w = np.linalg.solve(
            lhs, rhs
        )

        self.train_seeds = sorted(
            counts.keys()
        )

        return self

    def distribution(self, x, u, g):

        z = features(x, u, g)

        z = (
            z - self.mu
        ) / self.sigma

        p = z @ self.w + self.bias

        # Project linear class predictions to
        # nonnegative normalized probabilities.
        p = np.maximum(p, 0.)

        total = p.sum(axis=1, keepdims=True)

        p = np.divide(
            p,
            total,
            out=np.full_like(p, .2),
            where=total > 1e-12,
        )

        assert np.isfinite(p).all()

        np.testing.assert_allclose(
            p.sum(axis=1),
            1.,
            atol=1e-8,
            rtol=0,
        )

        return p

    def save(self, path):

        np.savez(
            path,

            mu=self.mu,
            sigma=self.sigma,
            weights=self.w,
            bias=self.bias,

            train_seeds=np.asarray(
                self.train_seeds
            ),
        )


def load_dynamics(variant, fold, train, test):

    path = SOURCE / (
        f"{variant}_fold{fold}.pt"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["variant"] == variant

    assert set(
        checkpoint["train_seeds"]
    ) == train

    assert set(
        checkpoint["test_seeds"]
    ) == test

    model = v1.HierarchicalContactWM(
        checkpoint["object_dim"],
        checkpoint["context_dim"],
        variant,
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.eval()

    return model, checkpoint["norm"]


def normalize_inputs(x, u, norm):

    x = torch.as_tensor(
        x, dtype=torch.float32
    )

    u = torch.as_tensor(
        u, dtype=torch.float32
    )

    return (
        (x - norm["xm"]) / norm["xs"],

        (u - norm["um"]) / norm["us"],
    )


def readout_distribution(
    readout, x, u, g, norm
):

    # Convert predicted normalized beliefs
    # back into ContactWM feature units.

    raw_x = (
        x * norm["xs"]
        + norm["xm"]
    )

    raw_u = (
        u * norm["us"]
        + norm["um"]
    )

    p = readout.distribution(
        raw_x.detach().cpu().numpy(),
        raw_u.detach().cpu().numpy(),
        g.detach().cpu().numpy(),
    )

    return torch.as_tensor(
        p, dtype=x.dtype
    )


@torch.no_grad()
def rollout(model, norm, readout, x, u, g, depth):

    """Predicted-only rollout.

    The learned successor state is explicitly
    consumed by the continuation readout or
    by another invocation of the dynamics.
    """

    assert depth in (1, 2)

    b = len(x)

    out = model(x, u, g)

    mode = out["mode"].softmax(-1)

    local = out["peak"].softmax(-1)

    next_goal = out[
        "next_goal"
    ].softmax(-1)

    px, pu = v1.bounded_state(
        out, u, norm
    )

    flat_x = px.reshape(
        b * 5, 4, model.d
    )

    flat_u = pu.reshape(
        b * 5, model.c
    )

    gx = flat_x.repeat_interleave(
        4, dim=0
    )

    gu = flat_u.repeat_interleave(
        4, dim=0
    )

    gg = torch.arange(4).repeat(
        len(flat_x)
    )

    if depth == 1:

        future = readout_distribution(
            readout, gx, gu, gg, norm
        )

    else:

        future = rollout(
            model,
            norm,
            readout,
            gx, gu, gg,
            depth=1,
        )

    future = future.reshape(
        b, 5, 4, 5
    )

    terminal = torch.zeros_like(local)

    terminal[..., 0] = 1.

    continuation = (
        (
            next_goal[..., :4, None]
            * future
        ).sum(dim=2)

        + next_goal[..., 4:5]
        * terminal
    )

    distribution = v1.max_distribution(
        local, continuation
    )

    result = (
        mode[..., None]
        * distribution
    ).sum(dim=1)

    result = result.clamp_min(0.)

    result = result / result.sum(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)

    assert torch.isfinite(result).all()

    return result


@torch.no_grad()
def predict_scores(
    model, norm, readout, rows, depth
):

    scores = []

    for start in range(0, len(rows), 16):

        batch = rows[start:start+16]

        x = np.stack([
            r["x"] for r in batch
        ])

        u = np.stack([
            r["u"] for r in batch
        ])

        g = torch.as_tensor([
            r["goal"] for r in batch
        ], dtype=torch.long)

        x, u = normalize_inputs(
            x, u, norm
        )

        p = rollout(
            model, norm, readout,
            x, u, g,
            depth,
        )

        scores.extend(
            v1.expected(p).tolist()
        )

    return np.asarray(scores)


def max_expected(p, floor):

    return float(
        np.asarray(p)
        @ np.maximum(VALUES, floor)
    )


def observed_readout(row, readout):

    """Hindsight: actual successor and actual next goal."""

    peak = row["peak"]

    if row["next_goal"] == 4:

        return float(peak)

    assert row["available"]

    p = readout.distribution(
        row["y"][None],
        row["v"][None],
        [row["next_goal"]],
    )[0]

    return max_expected(p, peak)


@torch.no_grad()
def observed_then_imagined(
    row, model, norm, readout
):

    """Hindsight first transition, predicted second."""

    if row["next_goal"] == 4:

        return float(row["peak"])

    assert row["available"]

    x, u = normalize_inputs(
        row["y"][None],
        row["v"][None],
        norm,
    )

    g = torch.as_tensor(
        [row["next_goal"]],
        dtype=torch.long,
    )

    p = rollout(
        model, norm, readout,
        x, u, g,
        depth=1,
    )[0].cpu().numpy()

    return max_expected(
        p, row["peak"]
    )


def observed_two_steps(rows, i, readout):

    """Hindsight upper-information diagnostic.

    Uses two physically executed transitions.
    Never a deployable selector.
    """

    row = rows[i]

    if row["next_goal"] == 4:

        return float(row["peak"])

    following = rows[i+1]

    assert row["seed"] == following["seed"]

    assert row["priority"] == (
        following["priority"]
    )

    assert not following["foundation"]

    assert row["next_goal"] == (
        following["goal"]
    )

    np.testing.assert_array_equal(
        row["y"], following["x"]
    )

    np.testing.assert_array_equal(
        row["v"], following["u"]
    )

    floor = max(
        row["peak"],
        following["peak"],
    )

    if following["next_goal"] == 4:

        return float(floor)

    assert following["available"]

    p = readout.distribution(
        following["y"][None],
        following["v"][None],
        [following["next_goal"]],
    )[0]

    return max_expected(p, floor)


def summarize(first, scores):

    assert len(first) == 288

    groups = {}

    for i, row in enumerate(first):

        groups.setdefault(
            row["seed"], []
        ).append(i)

    ids = np.asarray([
        sorted(
            groups[s],
            key=lambda i: first[i]["priority"]
        )
        for s in sorted(groups)
    ])

    assert ids.shape == (72, 4)

    peak = np.asarray([
        r["episode_peak"]
        for r in first
    ])[ids]

    final = np.asarray([
        r["episode_final"]
        for r in first
    ])[ids]

    n = len(ids)

    i = np.arange(n)

    nominal = peak[:, 0]

    oracle_choice = (
        peak + .1 * final
    ).argmax(axis=1)

    oracle_peak = peak[i, oracle_choice]

    metrics = {}

    def record(name, chosen, score=None):

        p = peak[i, chosen]
        f = final[i, chosen]

        gain = p - nominal

        vs_fixed3 = p - peak[:, 3]

        report = {
            "mean_peak": float(p.mean()),

            "mean_final": float(f.mean()),

            "gain_over_nominal":
                float(gain.mean()),

            "gain_ci95":
                v1.paired_ci(gain),

            "gain_over_fixed3":
                float(vs_fixed3.mean()),

            "gain_over_fixed3_ci95":
                v1.paired_ci(vs_fixed3),

            "wins": int((gain > 0).sum()),

            "losses": int((gain < 0).sum()),

            "ties": int((gain == 0).sum()),

            "choices":
                np.bincount(
                    chosen,
                    minlength=4,
                ).tolist(),

            "oracle_regret":
                float((oracle_peak - p).mean()),
        }

        if score is not None:

            ranks = []

            errors = []

            for a, b in itertools.combinations(
                range(4), 2
            ):

                truth = peak[:, a] - peak[:, b]

                pred = score[:, a] - score[:, b]

                mask = truth != 0

                ranks.extend(
                    np.where(
                        np.abs(pred[mask]) < 1e-8,
                        .5,
                        (
                            np.sign(pred[mask])
                            == np.sign(truth[mask])
                        ).astype(float),
                    ).tolist()
                )

                errors.extend(
                    np.abs(pred - truth).tolist()
                )

            report["pairwise_accuracy"] = float(
                np.mean(ranks)
            )

            report["peak_effect_mae"] = float(
                np.mean(errors)
            )

            report["mean_score_spread"] = float(
                np.ptp(score, axis=1).mean()
            )

        metrics[name] = report

    for p in range(4):

        record(
            f"priority{p}",
            np.full(n, p),
        )

    record("oracle", oracle_choice)

    for name, values in scores.items():

        s = np.asarray(values)[ids]

        assert np.isfinite(s).all()

        best = s.argmax(axis=1)

        record(
            name + "_raw",
            best,
            s,
        )

        if not name.startswith("actual_"):

            guarded = np.where(
                s[i, best] - s[:, 0] > MARGIN,
                best,
                0,
            )

            record(
                name + "_guarded",
                guarded,
                s,
            )

    return metrics


def main():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    # Existing loader opens ONLY training scenes.
    rows, seeds, opened = v1.load_training()

    protocol = v1.read(
        SOURCE / "protocol.json"
    )

    assert protocol["training_files"] == opened

    assert protocol["script_sha256"] == (
        v1.digest(v1.__file__)
    )

    assert protocol["reserved_files_opened"] == 0

    folds = protocol["fold_test_seeds"]

    assert len(folds) == 4

    assert sorted(
        s for f in folds for s in f
    ) == sorted(seeds)

    old = v1.read(
        SOURCE / "oof_predictions.json"
    )

    assert len(old) == len(rows)

    for a, b in zip(rows, old):

        for key in (
            "seed", "priority", "foundation",
            "episode_peak", "episode_final",
        ):

            assert a[key] == b[key]

    first_ids = [
        i for i, r in enumerate(rows)
        if r["foundation"]
    ]

    first = [
        rows[i] for i in first_ids
    ]

    assert len(first) == 288

    names = (
        "v1_full_one",
        "v1_full_two",
        "ridge_direct",
        "full_readout_one",
        "full_readout_two",
        "geometry_readout_one",
        "geometry_readout_two",
        "actual_local",
        "actual_successor",
        "actual_first_then_model",
        "actual_two_successors",
    )

    scores = {
        name: np.full(len(first), np.nan)
        for name in names
    }

    for j, i in enumerate(first_ids):

        row = rows[i]

        pred = old[i]["predictions"]["full"]

        scores["v1_full_one"][j] = (
            pred["one_step"]
        )

        scores["v1_full_two"][j] = (
            pred["two_step"]
        )

        scores["actual_local"][j] = (
            row["mode"]
            + .1 * row["peak"]
            - .001 * row["duration"] * v1.HORIZON
        )

    OUT.mkdir(
        parents=True, exist_ok=False
    )

    fixed_protocol = {
        "source": str(SOURCE),

        "source_protocol_sha256":
            v1.digest(SOURCE / "protocol.json"),

        "script_sha256":
            v1.digest(__file__),

        "folds": folds,

        "alpha": ALPHA,
        "margin": MARGIN,

        "primary":
            "full_readout_two_guarded",

        "continuation_training":
            "nonfoundation_boundaries_only",

        "continuation_condition":
            "observation_belief_and_next_goal",

        "reserved_files_opened": 0,

        "new_dynamics_training": False,

        "checkpoint_hashes": {
            p.name: v1.digest(p)
            for p in sorted(SOURCE.glob("*.pt"))
        },
    }

    v1.write(
        OUT / "protocol.json",
        fixed_protocol,
    )

    for fold, test in enumerate(folds):

        test = set(test)
        train = set(seeds) - test

        assert len(train) == 54
        assert len(test) == 18

        later = [
            r for r in rows
            if r["seed"] in train
            and not r["foundation"]
        ]

        train_first = [
            r for r in first
            if r["seed"] in train
        ]

        ids = [
            i for i, r in enumerate(first)
            if r["seed"] in test
        ]

        test_first = [
            first[i] for i in ids
        ]

        assert len(train_first) == 216
        assert len(test_first) == 72

        value = RidgeReadout().fit(later)

        direct = RidgeReadout().fit(
            train_first
        )

        assert not (
            set(value.train_seeds) & test
        )

        assert not (
            set(direct.train_seeds) & test
        )

        value.save(
            OUT / f"value_fold{fold}.npz"
        )

        direct.save(
            OUT / f"direct_fold{fold}.npz"
        )

        print(
            "[FOLD]", fold,

            "continuation_training_rows",
            len(later),

            "direct_training_rows",
            len(train_first),

            "test_foundations",
            len(ids),

            flush=True,
        )

        x = np.stack([
            r["x"] for r in test_first
        ])

        u = np.stack([
            r["u"] for r in test_first
        ])

        g = [
            r["goal"] for r in test_first
        ]

        scores["ridge_direct"][ids] = (
            direct.distribution(x, u, g)
            @ VALUES
        )

        scores["actual_successor"][ids] = [
            observed_readout(r, value)
            for r in test_first
        ]

        scores["actual_two_successors"][ids] = [
            observed_two_steps(
                rows,
                first_ids[i],
                value,
            )
            for i in ids
        ]

        for variant in ("full", "geometry"):

            model, norm = load_dynamics(
                variant,
                fold,
                train,
                test,
            )

            for depth, name in (
                (1, "one"),
                (2, "two"),
            ):

                scores[
                    f"{variant}_readout_{name}"
                ][ids] = predict_scores(
                    model,
                    norm,
                    value,
                    test_first,
                    depth,
                )

            if variant == "full":

                scores[
                    "actual_first_then_model"
                ][ids] = [
                    observed_then_imagined(
                        r, model, norm, value
                    )
                    for r in test_first
                ]

        print("[PASS FOLD]", fold)

    metrics = summarize(
        first, scores
    )

    # Reproduce the established V1 result.
    previous = v1.read(
        SOURCE / "summary.json"
    )

    np.testing.assert_allclose(
        metrics[
            "v1_full_two_guarded"
        ]["mean_peak"],

        previous["primary"]["mean_peak"],

        atol=1e-12,
        rtol=0,
    )

    np.testing.assert_allclose(
        metrics[
            "v1_full_two_guarded"
        ]["mean_final"],

        previous["primary"]["mean_final"],

        atol=1e-12,
        rtol=0,
    )

    print("[PASS] V1 decision regression")

    print(
        "\n========== VALUE BOTTLENECK RESULTS =========="
    )

    print(
        f'{"Method":>42}'
        f'{"Peak":>9}'
        f'{"Final":>9}'
        f'{"Gain":>9}'
        f'{"Rank":>9}'
    )

    for name, r in metrics.items():

        rank = r.get("pairwise_accuracy")

        rank = (
            f"{rank:.3f}"
            if rank is not None
            else "-"
        )

        print(
            f'{name:>42}'
            f'{r["mean_peak"]:>9.3f}'
            f'{r["mean_final"]:>9.3f}'
            f'{r["gain_over_nominal"]:>9.3f}'
            f'{rank:>9}'
        )

    important = (
        "v1_full_two_guarded",
        "ridge_direct_guarded",
        "full_readout_one_guarded",
        "full_readout_two_guarded",
        "geometry_readout_two_guarded",
        "actual_local_raw",
        "actual_successor_raw",
        "actual_first_then_model_raw",
        "actual_two_successors_raw",
    )

    print(
        "\n========== DETAILED COMPARISONS =========="
    )

    print(json.dumps({
        name: metrics[name]
        for name in important
    }, indent=2))

    v1.write(
        OUT / "summary.json",
        {
            "metrics": metrics,

            "primary":
                metrics[
                    "full_readout_two_guarded"
                ],

            "reserved_files_opened": 0,
        },
    )

    v1.write(
        OUT / "predictions.json",
        [
            {
                "seed": row["seed"],

                "priority": row["priority"],

                "episode_peak": row["episode_peak"],

                "episode_final": row["episode_final"],

                "scores": {
                    k: float(v[i])
                    for k, v in scores.items()
                },
            }
            for i, row in enumerate(first)
        ],
    )

    # Verify existing dynamics files unchanged.
    assert fixed_protocol["checkpoint_hashes"] == {
        p.name: v1.digest(p)
        for p in sorted(SOURCE.glob("*.pt"))
    }

    print("[PASS] Dynamics checkpoints unchanged")
    print("[PASS] Reserved files unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
