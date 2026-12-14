"""Factorized hierarchy diagnosis and physical graph audit.

No simulator execution.
No retraining.
No reserved trajectory files.
No changes to existing checkpoints.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.contactwm_mpc import (
    train_hierarchical_contactwm_v1 as v1
)

from experiments.contactwm_mpc import (
    diagnose_hierarchical_value_v1 as diag
)

OUT = diag.OUT.parent / (
    "hierarchical_component_diagnostic_v1"
)

PERMS = np.asarray(
    list(itertools.permutations(range(4)))
)

# Conservative geometric correspondence audit.
# These are diagnostic confidence criteria,
# not proof of semantic object identity.
MAX_MATCH_ERROR = .04
MIN_ASSIGNMENT_MARGIN = .04


def load_readout(fold, train):

    path = diag.OUT / f"value_fold{fold}.npz"

    obj = diag.RidgeReadout()

    with np.load(path, allow_pickle=False) as ck:

        obj.mu = ck["mu"].copy()
        obj.sigma = ck["sigma"].copy()
        obj.w = ck["weights"].copy()
        obj.bias = ck["bias"].copy()

        obj.train_seeds = (
            ck["train_seeds"].tolist()
        )

    assert set(obj.train_seeds) == train

    return obj


def name(mask):

    return (
        "".join(
            letter
            for bit, letter in enumerate("SPG")
            if mask & (1 << bit)
        )
        or "none"
    )


def stats(values):

    a = np.asarray(values, dtype=float)

    if not len(a):
        return None

    return {
        "n": len(a),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }


@torch.no_grad()
def component_scores(model, norm, readout, rows):

    raw_x = np.stack([
        r["x"] for r in rows
    ])

    raw_u = np.stack([
        r["u"] for r in rows
    ])

    g = torch.as_tensor([
        r["goal"] for r in rows
    ], dtype=torch.long)

    assert all(r["available"] for r in rows)

    x, u = diag.normalize_inputs(
        raw_x, raw_u, norm
    )

    actual_x, actual_u = diag.normalize_inputs(
        np.stack([r["y"] for r in rows]),
        np.stack([r["v"] for r in rows]),
        norm,
    )

    b = len(x)

    out = model(x, u, g)

    mode = out["mode"].softmax(-1)

    predicted_local = (
        out["peak"].softmax(-1)
    )

    predicted_goal = (
        out["next_goal"].softmax(-1)
    )

    predicted_x, predicted_u = (
        v1.bounded_state(out, u, norm)
    )

    true_peak = torch.as_tensor([
        r["peak"] for r in rows
    ], dtype=torch.long)

    true_goal = torch.as_tensor([
        r["next_goal"] for r in rows
    ], dtype=torch.long)

    observed_local = F.one_hot(
        true_peak,
        num_classes=5,
    ).float()[:, None].expand(-1, 5, -1)

    observed_goal = F.one_hot(
        true_goal,
        num_classes=5,
    ).float()[:, None].expand(-1, 5, -1)

    observed_x = actual_x[:, None].expand(
        -1, 5, -1, -1
    )

    observed_u = actual_u[:, None].expand(
        -1, 5, -1
    )

    futures = {}

    for use_observed_state in (False, True):

        px = (
            observed_x if use_observed_state
            else predicted_x
        )

        pu = (
            observed_u if use_observed_state
            else predicted_u
        )

        gx = px.reshape(
            b * 5, 4, model.d
        ).repeat_interleave(4, dim=0)

        gu = pu.reshape(
            b * 5, model.c
        ).repeat_interleave(4, dim=0)

        gg = torch.arange(4).repeat(
            b * 5
        )

        # Same readout and same dynamics as
        # the previous value bottleneck diagnostic.

        futures[(use_observed_state, 1)] = (
            diag.readout_distribution(
                readout, gx, gu, gg, norm
            ).reshape(b, 5, 4, 5)
        )

        futures[(use_observed_state, 2)] = (
            diag.rollout(
                model,
                norm,
                readout,
                gx, gu, gg,
                depth=1,
            ).reshape(b, 5, 4, 5)
        )

    terminal = torch.zeros_like(
        predicted_local
    )

    terminal[..., 0] = 1.

    scores = {}

    for depth in (1, 2):

        for mask in range(8):

            # Bit 0 = observed successor state.
            # Bit 1 = observed local peak.
            # Bit 2 = observed next goal.

            use_s = bool(mask & 1)
            use_p = bool(mask & 2)
            use_g = bool(mask & 4)

            local = (
                observed_local if use_p
                else predicted_local
            )

            next_goal = (
                observed_goal if use_g
                else predicted_goal
            )

            future = futures[(use_s, depth)]

            continuation = (
                (
                    next_goal[..., :4, None]
                    * future
                ).sum(dim=2)

                + next_goal[..., 4:5]
                * terminal
            )

            result = v1.max_distribution(
                local, continuation
            )

            result = (
                mode[..., None] * result
            ).sum(dim=1)

            result = result.clamp_min(0.)

            result = result / result.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

            score = v1.expected(
                result
            ).cpu().numpy()

            assert np.isfinite(score).all()

            scores[
                f"depth{depth}_{name(mask)}"
            ] = score

    # Marginal next-goal and local-peak
    # predictive distributions.

    goal_prob = (
        mode[..., None] * predicted_goal
    ).sum(dim=1)

    peak_prob = (
        mode[..., None] * predicted_local
    ).sum(dim=1)

    # Conditional distributions given the ACTUAL
    # outcome mode. Hindsight diagnosis only.

    actual_mode = torch.as_tensor([
        r["mode"] for r in rows
    ], dtype=torch.long)

    i = torch.arange(b)

    conditional_goal = predicted_goal[
        i, actual_mode
    ]

    conditional_peak = predicted_local[
        i, actual_mode
    ]

    head_predictions = []

    for j, row in enumerate(rows):

        head_predictions.append({
            "seed": row["seed"],
            "priority": row["priority"],

            "true_goal":
                row["next_goal"],

            "true_peak":
                row["peak"],

            "goal_prob":
                goal_prob[j].tolist(),

            "peak_prob":
                peak_prob[j].tolist(),

            "conditional_goal":
                conditional_goal[j].tolist(),

            "conditional_peak":
                conditional_peak[j].tolist(),
        })

    return scores, head_predictions


def head_metrics(rows, field, truth):

    p = np.asarray([
        r[field] for r in rows
    ])

    y = np.asarray([
        r[truth] for r in rows
    ])

    i = np.arange(len(rows))

    return {
        "accuracy": float(
            (p.argmax(axis=1) == y).mean()
        ),

        "nll": float(
            -np.log(
                p[i, y].clip(1e-8)
            ).mean()
        ),

        "brier": float(
            np.square(
                p - np.eye(5)[y]
            ).sum(axis=1).mean()
        ),
    }


def correspondence(estimated, physical):

    e = np.asarray(
        estimated, dtype=np.float64
    )

    p = np.asarray(
        physical, dtype=np.float64
    )

    assert e.shape == p.shape == (4, 3)

    # Each permutation maps an estimated
    # object slot to a physical object index.

    distances = np.linalg.norm(
        e[None] - p[PERMS],
        axis=-1,
    )

    costs = distances.sum(axis=1)

    rank = np.argsort(
        costs, kind="stable"
    )

    k = rank[0]

    return {
        "mapping": PERMS[k].tolist(),

        "mean_error":
            float(distances[k].mean()),

        "max_error":
            float(distances[k].max()),

        "margin":
            float(costs[rank[1]] - costs[k]),
    }


def confident(match):

    return (
        match["max_error"]
            <= MAX_MATCH_ERROR
        and match["margin"]
            >= MIN_ASSIGNMENT_MARGIN
    )


def graph_fields(snapshot):

    f = snapshot["fields"]

    xyz = np.asarray(
        snapshot["xyz"]
    )

    support = np.asarray(
        f["object_support"]
    )

    table = np.asarray(
        f["object_table_support"]
    )

    assert xyz.shape == (4, 3)

    assert support.shape == (4, 4)
    assert table.shape == (4,)

    assert np.isin(
        support, [0, 1]
    ).all()

    assert np.isin(
        table, [0, 1]
    ).all()

    return (
        xyz,
        support.astype(bool),
        table.astype(bool),
    )


def audit_graph():

    protocol = v1.read(
        v1.DATA / "protocol.json"
    )

    training = set(
        protocol["training_seeds"]
    )

    reserved = set(
        protocol["reserved_seeds"]
    )

    index = v1.read(
        v1.DATA / "index.json"
    )

    scene_reports = []

    anchor_errors = []

    anchor_margins = []

    confident_checks = 0
    mapping_conflicts = 0

    graph_counts = Counter()

    identity_mappings = 0

    total_macro = 0

    for group in index:

        seed = int(group["seed"])

        if seed in reserved:

            assert group["partition"] == "reserved"
            continue

        assert seed in training
        assert group["partition"] == "train"

        mapping = None
        anchor_confident = None

        checks = 0
        conflicts = 0
        transitions = 0

        for option in v1.OPTIONS:

            relative = group["paths"][option]

            assert Path(relative).name == relative

            episode = v1.read(
                v1.DATA / relative
            )

            assert int(episode["seed"]) == seed

            macro = episode["macro_transitions"]

            first = macro[0]

            match = correspondence(
                first["initial"]["xyz"],
                first["physical_initial"]["xyz"],
            )

            if mapping is None:

                mapping = match["mapping"]

                anchor_confident = confident(
                    match
                )

                anchor_errors.append(
                    100. * match["mean_error"]
                )

                anchor_margins.append(
                    100. * match["margin"]
                )

                if mapping == list(range(4)):

                    identity_mappings += 1

            else:

                # Matched foundations must
                # imply the same correspondence.
                assert mapping == (
                    match["mapping"]
                )

                assert anchor_confident == (
                    confident(match)
                )

            for tr in macro:

                transitions += 1
                total_macro += 1

                # Audit stable correspondence
                # across later states.
                states = [(
                    tr["initial"],
                    tr["physical_initial"],
                )]

                if tr["successor_available"]:

                    states.append((
                        tr["successor"],
                        tr["physical_successor"],
                    ))

                for belief, physical in states:

                    current = correspondence(
                        belief["xyz"],
                        physical["xyz"],
                    )

                    if confident(current):

                        checks += 1

                        if current["mapping"] != mapping:

                            conflicts += 1

                # Inspect physical graph convention
                # without assuming slot identity.

                xyz, support, table = graph_fields(
                    tr["physical_successor"]
                )

                graph_counts["snapshots"] += 1

                graph_counts["edges"] += int(
                    support.sum()
                )

                graph_counts["self_edges"] += int(
                    np.trace(support)
                )

                graph_counts["reciprocal_edges"] += int(
                    np.triu(
                        support & support.T,
                        k=1,
                    ).sum()
                )

                graph_counts["table_support"] += int(
                    table.sum()
                )

                graph_counts[
                    "snapshots_with_object_support"
                ] += int(
                    support.any()
                )

                # Determine which endpoint of
                # observed directed edges is higher.

                for i, j in np.argwhere(support):

                    if i == j:
                        continue

                    dz = xyz[i, 2] - xyz[j, 2]

                    if dz > .005:

                        graph_counts[
                            "row_higher_than_column"
                        ] += 1

                    elif dz < -.005:

                        graph_counts[
                            "row_lower_than_column"
                        ] += 1

                    else:

                        graph_counts[
                            "similar_height_edges"
                        ] += 1

        confident_checks += checks
        mapping_conflicts += conflicts

        scene_reports.append({
            "seed": seed,

            "mapping": mapping,

            "anchor_confident":
                bool(anchor_confident),

            "confident_boundary_checks":
                checks,

            "mapping_conflicts":
                conflicts,

            "macro_transitions":
                transitions,

            "provisionally_consistent":
                bool(
                    anchor_confident
                    and conflicts == 0
                ),
        })

    assert len(scene_reports) == 72

    assert total_macro == 1570

    consistent = [
        r for r in scene_reports
        if r["provisionally_consistent"]
    ]

    report = {
        "training_scenes": len(scene_reports),

        "training_macro_transitions":
            total_macro,

        "identity_assignment_at_anchor":
            identity_mappings,

        "confident_anchor_assignments": sum(
            r["anchor_confident"]
            for r in scene_reports
        ),

        "confident_boundary_checks":
            confident_checks,

        "conflicting_boundary_assignments":
            mapping_conflicts,

        "provisionally_consistent_scenes":
            len(consistent),

        "provisionally_consistent_transitions":
            sum(
                r["macro_transitions"]
                for r in consistent
            ),

        "anchor_position_error_cm":
            stats(anchor_errors),

        "anchor_assignment_margin_cm":
            stats(anchor_margins),

        "graph_fields":
            dict(graph_counts),

        "mapping_histogram":
            dict(Counter(
                str(r["mapping"])
                for r in scene_reports
            )),

        "confidence_criteria": {
            "max_match_error_m":
                MAX_MATCH_ERROR,

            "minimum_assignment_margin_m":
                MIN_ASSIGNMENT_MARGIN,
        },

        "semantic_identity_verified": False,
    }

    return report, scene_reports


def main():

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    assert not OUT.exists(), (
        "Diagnostic output already exists",
        OUT,
    )

    rows, seeds, opened = v1.load_training()

    original_protocol = v1.read(
        diag.SOURCE / "protocol.json"
    )

    value_protocol = v1.read(
        diag.OUT / "protocol.json"
    )

    assert original_protocol["training_files"] == (
        opened
    )

    assert original_protocol["script_sha256"] == (
        v1.digest(v1.__file__)
    )

    assert value_protocol["script_sha256"] == (
        v1.digest(diag.__file__)
    )

    assert (
        original_protocol["fold_test_seeds"]
        == value_protocol["folds"]
    )

    hashes = value_protocol[
        "checkpoint_hashes"
    ]

    assert hashes == {
        p.name: v1.digest(p)
        for p in sorted(diag.SOURCE.glob("*.pt"))
    }

    readout_hashes = {
        p.name: v1.digest(p)
        for p in sorted(diag.OUT.glob("*.npz"))
    }

    first = [
        r for r in rows
        if r["foundation"]
    ]

    assert len(first) == 288

    names = [
        f"depth{depth}_{name(mask)}"
        for depth in (1, 2)
        for mask in range(8)
    ]

    scores = {
        key: np.full(len(first), np.nan)
        for key in names
    }

    head_rows = []

    for fold, test in enumerate(
        original_protocol["fold_test_seeds"]
    ):

        test = set(test)
        train = set(seeds) - test

        assert len(test) == 18
        assert len(train) == 54

        model, norm = diag.load_dynamics(
            "full", fold, train, test
        )

        readout = load_readout(
            fold, train
        )

        ids = [
            i for i, r in enumerate(first)
            if r["seed"] in test
        ]

        assert len(ids) == 72

        for start in range(0, len(ids), 16):

            selected = ids[start:start+16]

            batch = [
                first[i] for i in selected
            ]

            pred, heads = component_scores(
                model, norm, readout, batch
            )

            for key in names:

                scores[key][selected] = pred[key]

            head_rows.extend(heads)

        print("[PASS FOLD]", fold)

    assert all(
        np.isfinite(s).all()
        for s in scores.values()
    )

    assert len(head_rows) == 288

    previous = v1.read(
        diag.OUT / "predictions.json"
    )

    assert len(previous) == len(first)

    for a, b in zip(first, previous):

        assert a["seed"] == b["seed"]
        assert a["priority"] == b["priority"]

    # Validate that the factorial experiment
    # reproduces the earlier scoring endpoints.

    regression = {
        "depth1_none":
            "full_readout_one",

        "depth2_none":
            "full_readout_two",

        "depth1_SPG":
            "actual_successor",

        "depth2_SPG":
            "actual_first_then_model",
    }

    for new, old in regression.items():

        expected = np.asarray([
            r["scores"][old]
            for r in previous
        ])

        np.testing.assert_allclose(
            scores[new],
            expected,
            rtol=0,
            atol=2e-5,
        )

        print("[PASS SCORE REGRESSION]", new)

    # Include the original two-observed-successor
    # diagnostic for reference.

    scores["actual_two_successors"] = np.asarray([
        r["scores"]["actual_two_successors"]
        for r in previous
    ])

    # Every hybrid except 'none' contains actual
    # future information and is nondeployable.

    named_scores = {
        (
            key if key.endswith("_none")
            or key.startswith("actual_")
            else "actual_" + key
        ): value
        for key, value in scores.items()
    }

    metrics = diag.summarize(
        first, named_scores
    )

    print("\n========== COMPONENT SWAP RESULTS ==========")

    print(
        f'{"Depth":>6}'
        f'{"Observed components":>24}'
        f'{"Peak":>9}'
        f'{"Gain":>9}'
        f'{"Rank":>9}'
        f'{"Effect MAE":>13}'
    )

    swap_report = {}

    for depth in (1, 2):

        for mask in range(8):

            label = name(mask)

            key = f"depth{depth}_{label}"

            if mask:
                key = "actual_" + key

            m = metrics[key + "_raw"]

            swap_report[
                f"depth{depth}_{label}"
            ] = m

            print(
                f'{depth:>6}'
                f'{label:>24}'
                f'{m["mean_peak"]:>9.3f}'
                f'{m["gain_over_nominal"]:>9.3f}'
                f'{m["pairwise_accuracy"]:>9.3f}'
                f'{m["peak_effect_mae"]:>13.3f}'
            )

    # Average marginal contribution of replacing
    # each component, across the other substitutions.

    marginal = {}

    for depth in (1, 2):

        for bit, letter in enumerate("SPG"):

            gain = []

            rank = []

            for mask in range(8):

                if mask & (1 << bit):
                    continue

                a = swap_report[
                    f"depth{depth}_{name(mask)}"
                ]

                b = swap_report[
                    f"depth{depth}_{name(mask | (1 << bit))}"
                ]

                gain.append(
                    b["mean_peak"]
                    - a["mean_peak"]
                )

                rank.append(
                    b["pairwise_accuracy"]
                    - a["pairwise_accuracy"]
                )

            marginal[
                f"depth{depth}_{letter}"
            ] = {
                "mean_marginal_peak_change":
                    float(np.mean(gain)),

                "mean_marginal_rank_change":
                    float(np.mean(rank)),
            }

    print("\n========== MARGINAL COMPONENT CONTRIBUTIONS ==========")

    print(json.dumps(
        marginal, indent=2
    ))

    heads = {
        "next_goal":
            head_metrics(
                head_rows,
                "goal_prob",
                "true_goal",
            ),

        "next_goal_given_actual_mode":
            head_metrics(
                head_rows,
                "conditional_goal",
                "true_goal",
            ),

        "local_peak":
            head_metrics(
                head_rows,
                "peak_prob",
                "true_peak",
            ),

        "local_peak_given_actual_mode":
            head_metrics(
                head_rows,
                "conditional_peak",
                "true_peak",
            ),
    }

    print("\n========== PREDICTION HEAD DIAGNOSTICS ==========")

    print(json.dumps(
        heads, indent=2
    ))

    graph, scene_graph = audit_graph()

    print("\n========== PHYSICAL GRAPH AND IDENTITY AUDIT ==========")

    print(json.dumps(
        graph, indent=2
    ))

    OUT.mkdir(
        parents=True, exist_ok=False
    )

    v1.write(
        OUT / "summary.json",
        {
            "component_swaps": swap_report,

            "marginal_contributions":
                marginal,

            "head_metrics":
                heads,

            "graph_audit":
                graph,

            "reserved_files_opened": 0,
        }
    )

    v1.write(
        OUT / "graph_scene_audit.json",
        scene_graph,
    )

    v1.write(
        OUT / "predictions.json",
        [
            {
                "seed": row["seed"],

                "priority": row["priority"],

                "scores": {
                    key: float(value[i])
                    for key, value in scores.items()
                },
            }
            for i, row in enumerate(first)
        ],
    )

    assert hashes == {
        p.name: v1.digest(p)
        for p in sorted(diag.SOURCE.glob("*.pt"))
    }

    assert readout_hashes == {
        p.name: v1.digest(p)
        for p in sorted(diag.OUT.glob("*.npz"))
    }

    print("[PASS] Existing dynamics unchanged")
    print("[PASS] Existing readouts unchanged")
    print("[PASS] Reserved trajectory files unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
