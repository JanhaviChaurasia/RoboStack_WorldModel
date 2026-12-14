"""Matched action-effect dynamics.

Same scene folds as OptionWM V1.
No simulator access.
No development-set hyperparameter tuning.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import train_option_world_model as v1

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "option_world_model_residual_v2"
)

ALPHA = 30.0
MARGIN = 0.10
OPTIONS = v1.OPTIONS
PAIRS = list(itertools.combinations(range(3), 2))


def fit_ridge(x, y, mask):

    x = x[mask]
    y = y[mask]

    assert len(x) > 0

    # Unregularized intercept.
    xm = x.mean(axis=0)
    ym = y.mean(axis=0)

    xc = x - xm
    yc = y - ym

    w = np.linalg.solve(
        xc.T @ xc
        + ALPHA * np.eye(x.shape[1]),
        xc.T @ yc,
    )

    bias = ym - xm @ w

    return w, bias, ym


def fit(x, z):

    mu = x.mean(axis=0)

    sigma = np.maximum(
        x.std(axis=0), 0.05
    )

    x = (x - mu) / sigma

    # Three options:
    # 0: nominal
    # 1: x_minus_20
    # 2: y_minus_20

    d = z[:, 1:, :15] - z[:, :1, :15]

    weights = np.zeros(
        (2, x.shape[1], 15)
    )

    bias = np.zeros((2, 15))
    prior = np.zeros((2, 15))

    for a in range(2):

        valid = (
            (z[:, 0, 15] > 0.5)
            & (z[:, a+1, 15] > 0.5)
        )

        # Position effects require two observed successors.
        w, b, mean = fit_ridge(
            x, d[:, a, :12], valid
        )

        weights[a, :, :12] = w
        bias[a, :12] = b
        prior[a, :12] = mean

        # Count, local peak and duration always available.
        valid = np.ones(len(x), dtype=bool)

        w, b, mean = fit_ridge(
            x, d[:, a, 12:15], valid
        )

        weights[a, :, 12:15] = w
        bias[a, 12:15] = b
        prior[a, 12:15] = mean

    return {
        "mu": mu,
        "sigma": sigma,
        "weights": weights,
        "bias": bias,
        "prior": prior,
    }


def predict(model, x):

    x = (
        (x - model["mu"])
        / model["sigma"]
    )

    d = np.einsum(
        "nd,ado->nao",
        x, model["weights"],
    ) + model["bias"]

    # Nominal action effect is exactly zero.
    zero = np.zeros((len(x), 1, 15))

    learned = np.concatenate(
        [zero, d], axis=1
    )

    mean_effect = np.concatenate([
        zero,
        np.broadcast_to(
            model["prior"],
            (len(x), 2, 15),
        ),
    ], axis=1)

    return learned, mean_effect


def local_utility(z):

    # Same objective used in the completed diagnostic.
    # Count units: boxes.
    # Duration normalization: 500 ticks = 50 seconds.
    return (
        4.0 * z[..., 12]
        + 0.4 * z[..., 13]
        - 0.5 * z[..., 14]
    )


def pair_differences(z):

    return np.stack([
        z[:, a] - z[:, b]
        for a, b in PAIRS
    ], axis=1)


def position_error(x):

    return float(
        np.linalg.norm(
            x.reshape(-1, 4, 3) * 10.,
            axis=-1,
        ).mean()
    )


def sign_accuracy(p, y):

    mask = np.abs(y) > 1e-6

    if not mask.any():
        return None

    return float(np.where(
        np.abs(p[mask]) < 1e-6,
        0.5,
        (p[mask] * y[mask] > 0).astype(float),
    ).mean())


def dynamics_report(z, predictions):

    true_d = pair_differences(z[..., :15])

    valid = np.stack([
        (z[:, a, 15] > 0.5)
        & (z[:, b, 15] > 0.5)
        for a, b in PAIRS
    ], axis=1)

    true_utility = pair_differences(
        local_utility(z)
    )

    result = {}

    for name, pred in predictions.items():

        d = pair_differences(pred[..., :15])

        utility = pair_differences(
            local_utility(pred)
        )

        result[name] = {
            "position_difference_error_cm":
                position_error(
                    (d - true_d)[..., :12][valid]
                ),

            "position_effect_magnitude_cm":
                position_error(
                    d[..., :12][valid]
                ),

            "count_difference_mae_boxes":
                float(
                    np.abs(
                        d[..., 12] - true_d[..., 12]
                    ).mean() * 4
                ),

            "count_effect_sign_accuracy":
                sign_accuracy(
                    d[..., 12], true_d[..., 12]
                ),

            "local_peak_difference_mae_boxes":
                float(
                    np.abs(
                        d[..., 13] - true_d[..., 13]
                    ).mean() * 4
                ),

            "duration_difference_mae_seconds":
                float(
                    np.abs(
                        d[..., 14] - true_d[..., 14]
                    ).mean() * 50
                ),

            "local_utility_difference_mae":
                float(
                    np.abs(
                        utility - true_utility
                    ).mean()
                ),

            "local_utility_sign_accuracy":
                sign_accuracy(
                    utility, true_utility
                ),
        }

        print(
            name,
            json.dumps(result[name], indent=2),
        )

    return result


def evaluate(name, scores, truth, eligible):

    n = len(truth)

    nominal = truth[:, 0, 0]

    fixed_y = truth[:, 2, 0]

    rng = np.random.default_rng(v1.SEED)

    boot = rng.integers(
        0, n, size=(10000, n)
    )

    choice = np.argmax(scores, axis=1)

    choice = np.where(
        eligible, choice, 0
    )

    if name.endswith("_guarded"):

        gain = (
            scores.max(axis=1) - scores[:, 0]
        )

        choice[gain <= MARGIN] = 0

    selected = truth[
        np.arange(n), choice
    ]

    peak = selected[:, 0]

    gain = peak - nominal
    gain_y = peak - fixed_y

    oracle = truth[..., 0].max(axis=1)

    result = {
        "mean_peak": float(peak.mean()),

        "mean_final": float(
            selected[:, 1].mean()
        ),

        "gain_over_nominal":
            float(gain.mean()),

        "gain_ci95": np.percentile(
            gain[boot].mean(axis=1),
            [2.5, 97.5],
        ).tolist(),

        "gain_over_fixed_y":
            float(gain_y.mean()),

        "gain_over_fixed_y_ci95":
            np.percentile(
                gain_y[boot].mean(axis=1),
                [2.5, 97.5],
            ).tolist(),

        "oracle_regret": float(
            (oracle - peak).mean()
        ),

        "wins": int((gain > 0).sum()),
        "losses": int((gain < 0).sum()),
        "ties": int((gain == 0).sum()),

        "choices": dict(Counter(
            OPTIONS[i] for i in choice
        )),

        "peak_pairwise_accuracy":
            sign_accuracy(
                pair_differences(scores)[eligible],
                pair_differences(
                    truth[..., 0]
                )[eligible],
            ),

        "mean_predicted_score_spread":
            float(np.ptp(
                scores[eligible], axis=1
            ).mean()),
    }

    print(name, json.dumps(result))

    return result, choice


def planning_report(
    truth, eligible, learned, prior, old, actual=None
):

    n = len(truth)

    scores = {
        "nominal":
            np.zeros((n, 3)),

        "fixed_x":
            np.tile([0., 1., 0.], (n, 1)),

        "fixed_y":
            np.tile([0., 0., 1.], (n, 1)),

        "mean_effect_raw":
            local_utility(prior),

        "v1_local_raw":
            local_utility(old),

        "v1_local_guarded":
            local_utility(old),

        "v2_local_raw":
            local_utility(learned),

        "v2_local_guarded":
            local_utility(learned),

        "full_episode_oracle":
            truth[..., 0]
            + 0.1 * truth[..., 1],
    }

    if actual is not None:

        scores["actual_local_oracle"] = (
            local_utility(actual)
        )

    result = {}
    selections = {}

    for name, value in scores.items():

        stats, choice = evaluate(
            name, value, truth, eligible
        )

        result[name] = stats

        selections[name] = choice.tolist()

    result["random_expected"] = {
        "mean_peak": float(
            truth[..., 0].mean()
        ),
        "mean_final": float(
            truth[..., 1].mean()
        ),
    }

    return result, selections


def main():

    groups = v1.load_training()
    dev = v1.load_dev()

    oof = v1.read(
        v1.OUT / "oof_predictions.json"
    )

    dev_old = v1.read(
        v1.OUT / "dev_predictions.json"
    )

    assert len(groups) == len(oof) == 95
    assert len(dev) == len(dev_old) == 24

    lookup = {
        int(r["seed"]): r for r in oof
    }

    dev_lookup = {
        int(r["seed"]): r for r in dev_old
    }

    seeds = [int(g["seed"]) for g in groups]

    x = np.stack([
        g["x"] for g in groups
    ]).astype(float)

    z = np.stack([
        g["transition"] for g in groups
    ]).astype(float)

    truth = np.stack([
        g["value"] for g in groups
    ]).astype(float) * 4

    old = np.stack([
        lookup[s]["predicted_transition"]
        for s in seeds
    ]).astype(float)

    assert z.shape == old.shape == (95, 3, 16)

    folds = np.asarray([
        lookup[s]["fold"] for s in seeds
    ])

    protocol = v1.read(
        v1.OUT / "protocol.json"
    )

    for fold in range(5):

        assert set(
            np.asarray(seeds)[folds == fold]
        ) == set(
            protocol["fold_test_seeds"][fold]
        )

    OUT.mkdir(parents=True, exist_ok=False)

    v1.write(OUT / "protocol.json", {
        "alpha": ALPHA,
        "margin": MARGIN,
        "primary": "v2_local_guarded",
        "local_objective":
            "count+0.1*local_peak-0.01*seconds",
        "training_source_sha256":
            v1.digest(v1.TRAIN / "dataset.json"),
        "v1_oof_sha256":
            v1.digest(v1.OUT / "oof_predictions.json"),
        "script_sha256":
            v1.digest(Path(__file__)),
        "fold_test_seeds":
            protocol["fold_test_seeds"],
    })

    residual = np.zeros((95, 3, 15))
    prior = np.zeros_like(residual)

    models = []

    for fold in range(5):

        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)

        assert len(train) == 76
        assert len(test) == 19

        model = fit(x[train], z[train])

        residual[test], prior[test] = predict(
            model, x[test]
        )

        np.savez_compressed(
            OUT / f"fold_{fold}.npz",
            **model,
            train_seeds=np.asarray(seeds)[train],
        )

        models.append(model)

        print(
            "[PASS FOLD]", fold,
            "train", len(train),
            "test", len(test),
        )

    # Compose existing nominal dynamics with new effects.
    # Keep unclipped effects for counterfactual diagnosis.
    base = old[:, :1, :15]

    learned_transition = base + residual
    mean_transition = base + prior

    print("\n========== OOF COUNTERFACTUAL DYNAMICS ==========")

    dynamics = dynamics_report(z, {
        "zero_effect": np.zeros_like(residual),
        "mean_effect": mean_transition,
        "v1": old,
        "v2": learned_transition,
    })

    mask = z[..., 15] > 0.5

    absolute = {
        "v1_position_error_cm":
            position_error(
                (old[..., :12] - z[..., :12])[mask]
            ),

        "v2_position_error_cm":
            position_error(
                (
                    learned_transition[..., :12]
                    - z[..., :12]
                )[mask]
            ),
    }

    print("\n[ABSOLUTE POSITION]", json.dumps(absolute))

    print("\n========== OOF PLANNING ==========")

    oof_results, oof_choices = planning_report(
        truth,
        np.ones(len(x), dtype=bool),
        learned_transition,
        mean_transition,
        old,
        actual=z,
    )

    # Independent development scene predictions.
    # No fitting or normalization on this dataset.

    eligible = np.asarray([
        r["x"] is not None for r in dev
    ])

    assert eligible.sum() == 21

    assert not (
        set(seeds)
        & {int(r["seed"]) for r in dev}
    )

    dev_x = np.stack([
        r["x"] for r in dev
        if r["x"] is not None
    ]).astype(float)

    predictions = [
        predict(model, dev_x)
        for model in models
    ]

    dev_residual = np.mean([
        p[0] for p in predictions
    ], axis=0)

    dev_prior = np.mean([
        p[1] for p in predictions
    ], axis=0)

    dev_v1 = np.zeros((24, 3, 15))

    for i, row in enumerate(dev):

        if eligible[i]:

            dev_v1[i] = np.asarray(
                dev_lookup[int(row["seed"])][
                    "predicted_transition"
                ]
            )[..., :15]

    dev_v2 = np.zeros_like(dev_v1)
    dev_mean = np.zeros_like(dev_v1)

    dev_v2[eligible] = (
        dev_v1[eligible, :1, :]
        + dev_residual
    )

    dev_mean[eligible] = (
        dev_v1[eligible, :1, :]
        + dev_prior
    )

    dev_truth = np.stack([
        r["value"] for r in dev
    ]).astype(float) * 4

    print("\n========== DEVELOPMENT PLANNING ==========")

    dev_results, dev_choices = planning_report(
        dev_truth,
        eligible,
        dev_v2,
        dev_mean,
        dev_v1,
    )

    np.savez_compressed(
        OUT / "oof_transitions.npz",
        seeds=np.asarray(seeds),
        true=z,
        v1=old,
        v2=learned_transition,
        residual=residual,
        prior=prior,
    )

    np.savez_compressed(
        OUT / "dev_transitions.npz",
        seeds=np.asarray([
            r["seed"] for r in dev
        ]),
        eligible=eligible,
        v1=dev_v1,
        v2=dev_v2,
    )

    v1.write(OUT / "selections.json", {
        "oof_seeds": seeds,
        "oof_choices": oof_choices,
        "dev_seeds": [
            r["seed"] for r in dev
        ],
        "dev_choices": dev_choices,
        "options": list(OPTIONS),
    })

    v1.write(OUT / "summary.json", {
        "dynamics": dynamics,
        "absolute_position": absolute,
        "oof": oof_results,
        "development": dev_results,
    })

    print("\n========== PRIMARY SELECTOR ==========")

    print("OOF", json.dumps(
        oof_results["v2_local_guarded"],
        indent=2,
    ))

    print("DEV", json.dumps(
        dev_results["v2_local_guarded"],
        indent=2,
    ))

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
