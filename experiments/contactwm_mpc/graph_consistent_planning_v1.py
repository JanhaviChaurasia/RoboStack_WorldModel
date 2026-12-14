"""Graph-consistent membership for hierarchical ContactWM.

No retraining.
No simulator execution.
No reserved trajectories.
All planning inputs are observation-derived or predicted.

Compare:
    original membership
    graph-derived membership
    count-consistent membership
    graph-assisted count-consistent membership
"""

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    train_relational_contactwm_v2 as v2,
    train_hierarchical_contactwm_v1 as v1,
    diagnose_hierarchical_value_v1 as diag,
    diagnose_hierarchical_components as comp,
)

SOURCE = Path(
    "experiments/contactwm_mpc/runs/"
    "relational_goal_wm_oof_v2_20261209T150341Z"
)

OUT = SOURCE.parent / (
    "graph_consistent_planning_v1"
)

# Existing task-level goal-region constants.
# Positions in the compact model use 0.1 m units.
GOAL_XY_METERS = (.16, 0.)
GOAL_HALF_WIDTH_METERS = .085

# Soft geometric goal-region boundary.
GOAL_SMOOTHING_METERS = .01

EPS = .01

VARIANTS = (
    "original",
    "graph_only",
    "count_consistent",
    "graph_count_consistent",
)

PRIMARY = "graph_count_consistent_guarded"

# Enumerate all possible memberships of four objects.
SUBSETS = torch.tensor(
    list(itertools.product((0., 1.), repeat=4)),
    dtype=torch.float32,
)

SUBSET_COUNTS = SUBSETS.sum(dim=-1)

MODES = torch.arange(5)


def graph_membership(out):

    """Approximate support-chain reachability.

    Shape:
        x: B x 5 x 4 x 12
        r: B x 5 x 4 x 4
        t: B x 5 x 4

    Row i supports column j.

    No actual physical support labels are used.
    """

    x = out["x"]
    r = out["r"].clamp(0., 1.)
    t = out["t"].clamp(0., 1.)

    pos = x[..., :3] * .1

    goal = torch.tensor(
        GOAL_XY_METERS,
        dtype=pos.dtype,
        device=pos.device,
    )

    distance = (
        pos[..., :2] - goal
    ).abs().amax(dim=-1)

    goal_confidence = (
        (
            GOAL_HALF_WIDTH_METERS
            - distance
        ) / GOAL_SMOOTHING_METERS
    ).sigmoid()

    # Existing compact contact feature:
    # indices 9:12 are the three contact modes,
    # with index 10 representing held probability.

    free = (
        1. - x[..., 10]
    ).clamp(0., 1.)

    roots = t * goal_confidence * free

    # Exclude self-support.
    # Require the supported object to be free.

    offdiag = (
        1. - torch.eye(
            4, dtype=r.dtype,
            device=r.device,
        )
    )

    edges = (
        r * offdiag
        * free[..., None, :]
    )

    reach = roots

    for _ in range(3):

        through_support = (
            reach[..., :, None] * edges
        ).amax(dim=-2)

        reach = torch.maximum(
            reach,
            through_support,
        )

    assert reach.shape == roots.shape

    return reach.clamp(0., 1.)


def conditional_membership(p):

    """Project membership onto each count branch.

    For every outcome mode k, form a probability
    distribution over the subsets containing exactly
    k objects.

    Return marginal membership probabilities under
    that subset distribution.
    """

    assert p.ndim == 3
    assert p.shape[1:] == (5, 4)

    subsets = SUBSETS.to(p.device)

    p = p.clamp(EPS, 1. - EPS)

    log_weight = (
        p[..., None, :].log()
        * subsets[None, None, :, :]

        + (1. - p[..., None, :]).log()
        * (1. - subsets[None, None, :, :])
    ).sum(dim=-1)

    valid = (
        SUBSET_COUNTS.to(p.device)[None, :]
        == MODES.to(p.device)[:, None]
    )

    log_weight = log_weight.masked_fill(
        ~valid[None],
        float("-inf"),
    )

    weights = log_weight.softmax(dim=-1)

    membership = weights @ subsets

    assert torch.isfinite(membership).all()

    torch.testing.assert_close(
        membership.sum(dim=-1),

        MODES.to(p.device).float()[
            None, :
        ].expand(len(p), -1),

        atol=1e-5,
        rtol=0,
    )

    return membership


def membership_variants(out):

    original = out[
        "x"
    ][..., 6].clamp(0., 1.)

    graph = graph_membership(out)

    # Fixed equal-weight log-odds combination.
    # No fitted parameters or threshold search.

    neural_logit = torch.logit(
        original.clamp(EPS, 1. - EPS)
    )

    graph_logit = torch.logit(
        graph.clamp(EPS, 1. - EPS)
    )

    fused = (
        .5 * neural_logit
        + .5 * graph_logit
    ).sigmoid()

    return {
        "original": original,

        "graph_only": graph,

        "count_consistent":
            conditional_membership(original),

        "graph_count_consistent":
            conditional_membership(fused),
    }


@torch.no_grad()
def evaluate_batch(model, readout, batch):

    out = v2.forward_batch(model, batch)

    mode = out["mode"].softmax(dim=-1)

    local = out["peak"].softmax(dim=-1)

    next_goal = out[
        "next_goal"
    ].softmax(dim=-1)

    pu = out["u"]

    b = len(mode)

    terminal = torch.zeros_like(local)
    terminal[..., 0] = 1.

    stop = torch.zeros_like(next_goal)
    stop[..., 4] = 1.

    next_goal = torch.where(
        (pu[..., 3] <= 1e-6)[..., None],
        stop,
        next_goal,
    )

    assert batch["available"].bool().all()

    membership = membership_variants(out)

    result = {}

    for variant, member in membership.items():

        px = out["x"].clone()

        # This is the ONLY modified successor field.
        px[..., 6] = member

        gx = px.flatten(
            0, 1
        ).repeat_interleave(4, dim=0)

        gu = pu.flatten(
            0, 1
        ).repeat_interleave(4, dim=0)

        gg = torch.arange(4).repeat(b * 5)

        future = v2.readout_distribution(
            readout,
            gx, gu, gg,
        ).reshape(b, 5, 4, 5)

        continuation = (
            (
                next_goal[..., :4, None]
                * future
            ).sum(dim=2)

            + next_goal[..., 4:5]
            * terminal
        )

        distribution = (
            mode[..., None]

            * v1.max_distribution(
                local,
                continuation,
            )
        ).sum(dim=1)

        distribution = distribution.clamp_min(0.)

        distribution /= distribution.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)

        score = v1.expected(distribution)

        # Marginal predictions, without access
        # to the actual outcome mode.

        mean_membership = (
            mode[..., None] * member
        ).sum(dim=1)

        assert torch.isfinite(score).all()
        assert torch.isfinite(mean_membership).all()

        result[variant] = {
            "score": score.numpy(),
            "membership": mean_membership.numpy(),
        }

    return result


def membership_report(predicted, target):

    error = predicted - target

    return {
        "membership_mae":
            float(np.abs(error).mean()),

        "membership_squared_error":
            float(np.square(error).mean()),

        "membership_sum_mae":
            float(
                np.abs(
                    error.sum(axis=-1)
                ).mean()
            ),

        "membership_binary_accuracy":
            float(
                (
                    (predicted >= .5)
                    == (target >= .5)
                ).mean()
            ),
    }


def main():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    assert SOURCE.is_dir()
    assert not OUT.exists()

    protocol = v1.read(
        SOURCE / "protocol.json"
    )

    assert protocol[
        "reserved_files_opened"
    ] == 0

    assert protocol[
        "script_sha256"
    ] == v1.digest(v2.__file__)

    protected = [
        *SOURCE.glob("*.pt"),
        *diag.OUT.glob("*.npz"),
    ]

    hashes = {
        str(p): v1.digest(p)
        for p in protected
    }

    (
        rows, data, seeds,
        groups, pairs, original_protocol,
    ) = v2.load_data()

    assert protocol["folds"] == (
        original_protocol["fold_test_seeds"]
    )

    first_ids = [
        i for i, row in enumerate(rows)
        if row["foundation"]
    ]

    first = [
        rows[i] for i in first_ids
    ]

    assert len(first) == 288

    lookup = {
        i: j for j, i in enumerate(first_ids)
    }

    target = data[
        "y"
    ][first_ids, :, 6].numpy()

    actual_count = data[
        "mode"
    ][first_ids].numpy()

    # Membership and official count describe related
    # but not necessarily identical quantities.
    # Measure their compatibility, not assume it.

    target_sum = target.sum(axis=-1)

    print(
        "\n========== MEMBERSHIP TARGET CONSISTENCY =========="
    )

    print(json.dumps({
        "foundation_transitions": len(first),

        "mean_actual_membership_sum":
            float(target_sum.mean()),

        "mean_actual_endpoint_count":
            float(actual_count.mean()),

        "membership_count_agreement":
            float(
                np.isclose(
                    target_sum,
                    actual_count,
                ).mean()
            ),

        "membership_count_mae":
            float(
                np.abs(
                    target_sum - actual_count
                ).mean()
            ),
    }, indent=2))

    OUT.mkdir(parents=True, exist_ok=False)

    fixed_protocol = {
        "source": str(SOURCE),

        "script_sha256": v1.digest(__file__),

        "checkpoint_hashes": hashes,

        "folds": protocol["folds"],

        "variants": list(VARIANTS),

        "primary": PRIMARY,

        "goal_xy_m": list(GOAL_XY_METERS),

        "goal_half_width_m":
            GOAL_HALF_WIDTH_METERS,

        "goal_smoothing_m":
            GOAL_SMOOTHING_METERS,

        "fusion": "equal_weight_log_odds",

        "count_projection":
            "exact_subset_cardinality",

        "guard_margin": diag.MARGIN,

        "reserved_files_opened": 0,

        "new_training": False,
    }

    v1.write(
        OUT / "protocol.json",
        fixed_protocol,
    )

    scores = {
        k: np.full(len(first), np.nan)
        for k in VARIANTS
    }

    predictions = {
        k: np.full(
            (len(first), 4), np.nan
        )
        for k in VARIANTS
    }

    for fold, test in enumerate(protocol["folds"]):

        test = set(test)
        train = set(seeds) - test

        assert len(train) == 54
        assert len(test) == 18

        ck = torch.load(
            SOURCE / f"relational_fold{fold}.pt",
            map_location="cpu",
            weights_only=True,
        )

        assert ck["variant"] == "relational"

        assert set(
            ck["train_seeds"]
        ) == train

        assert set(
            ck["test_seeds"]
        ) == test

        model = v2.RelationalWM("relational")

        model.load_state_dict(
            ck["state_dict"],
            strict=True,
        )

        model.eval()

        readout = comp.load_readout(
            fold, train
        )

        ids = [
            i for i in first_ids
            if rows[i]["seed"] in test
        ]

        assert len(ids) == 72

        for start in range(0, len(ids), 16):

            selected = ids[start:start+16]

            batch = v2.subset(
                data, selected
            )

            results = evaluate_batch(
                model, readout, batch
            )

            destination = [
                lookup[i] for i in selected
            ]

            for variant, pred in results.items():

                scores[variant][destination] = (
                    pred["score"]
                )

                predictions[variant][destination] = (
                    pred["membership"]
                )

        print("[PASS FOLD]", fold)

    for variant in VARIANTS:

        assert np.isfinite(
            scores[variant]
        ).all()

        assert np.isfinite(
            predictions[variant]
        ).all()

    old = v1.read(
        SOURCE / "foundation_scores.json"
    )

    assert len(old) == len(first)

    for a, b in zip(first, old):

        assert a["seed"] == b["seed"]
        assert a["priority"] == b["priority"]

    np.testing.assert_allclose(
        scores["original"],

        [
            r["scores"]["relational_one"]
            for r in old
        ],

        atol=2e-5,
        rtol=0,
    )

    print("[PASS] Original V2 score regression")

    membership_metrics = {
        variant: membership_report(
            predictions[variant],
            target,
        )
        for variant in VARIANTS
    }

    print(
        "\n========== MEMBERSHIP PREDICTION =========="
    )

    print(json.dumps(
        membership_metrics,
        indent=2,
    ))

    # Include previous comparisons without
    # retraining or changing their scores.

    scores["v1_full_two"] = np.asarray([
        r["scores"]["v1_full_two"]
        for r in old
    ])

    scores["ridge_direct"] = np.asarray([
        r["scores"]["ridge_direct"]
        for r in old
    ])

    scores["actual_successor"] = np.asarray([
        r["scores"]["actual_relational_S"]
        for r in old
    ])

    metrics = diag.summarize(
        first, scores
    )

    print(
        "\n========== GRAPH-CONSISTENT PLANNING =========="
    )

    print(
        f'{"Method":>38}'
        f'{"Peak":>9}'
        f'{"Final":>9}'
        f'{"Gain":>9}'
        f'{"Rank":>9}'
    )

    for name, r in metrics.items():

        rank = r.get("pairwise_accuracy")

        rank = (
            "-"
            if rank is None
            else f"{rank:.3f}"
        )

        print(
            f'{name:>38}'
            f'{r["mean_peak"]:>9.3f}'
            f'{r["mean_final"]:>9.3f}'
            f'{r["gain_over_nominal"]:>9.3f}'
            f'{rank:>9}'
        )

    primary = metrics[PRIMARY]

    nominal = metrics["priority0"]

    count_only = metrics[
        "count_consistent_guarded"
    ]

    # Paired comparison against the count-only
    # projection using the identical guard rule.

    group_ids = np.asarray([
        sorted(
            [
                i for i, r in enumerate(first)
                if r["seed"] == seed
            ],

            key=lambda i: first[i]["priority"],
        )
        for seed in sorted(seeds)
    ])

    assert group_ids.shape == (72, 4)

    peak = np.asarray([
        r["episode_peak"] for r in first
    ])[group_ids]

    def guarded_choice(name):

        s = scores[name][group_ids]

        best = s.argmax(axis=1)

        i = np.arange(len(s))

        return np.where(
            s[i, best] - s[:, 0] > diag.MARGIN,
            best,
            0,
        )

    i = np.arange(len(peak))

    graph_choice = guarded_choice(
        "graph_count_consistent"
    )

    count_choice = guarded_choice(
        "count_consistent"
    )

    difference = (
        peak[i, graph_choice]
        - peak[i, count_choice]
    )

    graph_contribution = {
        "gain_over_count_only":
            float(difference.mean()),

        "paired_ci95":
            v1.paired_ci(difference),

        "wins": int((difference > 0).sum()),

        "losses": int((difference < 0).sum()),

        "ties": int((difference == 0).sum()),
    }

    print(
        "\n========== GRAPH CONTRIBUTION =========="
    )

    print(json.dumps(
        graph_contribution,
        indent=2,
    ))

    # Development gate. The confidence intervals
    # are reported separately; passing this gate
    # is not proof of independent generalization.

    criteria = {
        "peak_gain_at_least_point_10":
            primary["gain_over_nominal"] >= .10,

        "ranking_at_least_60_percent":
            primary["pairwise_accuracy"] >= .60,

        "final_count_not_degraded":
            primary["mean_final"]
                >= nominal["mean_final"],

        "graph_beats_count_only":
            primary["mean_peak"]
                > count_only["mean_peak"],
    }

    print("\n========== PRIMARY SELECTOR ==========")

    print(json.dumps(
        primary,
        indent=2,
    ))

    print("\n========== DEVELOPMENT GATE ==========")

    print(json.dumps({
        "criteria": criteria,
        "passed": all(criteria.values()),
    }, indent=2))

    v1.write(OUT / "summary.json", {
        "membership": membership_metrics,
        "planning": metrics,
        "primary": primary,
        "graph_contribution": graph_contribution,
        "criteria": criteria,
        "passed": all(criteria.values()),
        "reserved_files_opened": 0,
    })

    v1.write(OUT / "predictions.json", [
        {
            "seed": row["seed"],
            "priority": row["priority"],

            "scores": {
                k: float(v[i])
                for k, v in scores.items()
            },

            "membership": {
                k: v[i].tolist()
                for k, v in predictions.items()
            },
        }
        for i, row in enumerate(first)
    ])

    assert hashes == {
        p: v1.digest(p)
        for p in hashes
    }

    print("[PASS] Existing checkpoints unchanged")
    print("[PASS] Reserved trajectories unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
