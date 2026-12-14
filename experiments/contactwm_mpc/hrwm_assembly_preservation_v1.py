"""
Frozen-model assembly preservation diagnostic.

No training, simulation, controller changes or
planning-weight optimization.

All physical and future outcome labels are used
exclusively for offline evaluation.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_branch_compositional_v1 as v
from . import hrwm_probabilistic_v1 as p
from . import hrwm_structured_contact_v1 as s


ROOT = Path("experiments/contactwm_mpc/runs")

STRUCTURED = ROOT / "hrwm_structured_contact_v1"
COMPACT = ROOT / "hrwm_probabilistic_v1"

OUT = ROOT / "hrwm_assembly_preservation_v1"

MODES = ("matched", "structured", "masked", "compact")

DEV = torch.device("cpu")

VALUES = np.arange(5, dtype=np.float64)

OFF = ~np.eye(4, dtype=bool)

NBOOT = 20000


def save(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def mean(values):
    values = list(values)

    return float(np.mean(values)) if values else None


def protected_manifest():

    result = s.manifest()

    for directory in (STRUCTURED, COMPACT):

        for path in directory.iterdir():

            if path.is_file():
                result[str(path)] = v.sha(path)

    for path in (
        Path(s.__file__),
        Path(p.__file__),
        Path(v.__file__)
    ):
        result[str(path)] = v.sha(path)

    return result


def bootstrap(values):

    a = np.asarray(values, dtype=np.float64)

    if not len(a):
        return None

    rng = np.random.default_rng(20261211)

    samples = a[
        rng.integers(len(a), size=(NBOOT, len(a)))
    ].mean(1)

    return dict(
        mean=float(a.mean()),
        ci95=np.quantile(samples, [.025, .975]).tolist(),
        scenes=len(a)
    )


def load_models(fold):

    models = {}

    for mode in MODES[:-1]:

        model = s.Model(mode).to(DEV)

        path = STRUCTURED / f"fold{fold}_{mode}.pt"

        model.load_state_dict(
            torch.load(
                path,
                map_location=DEV,
                weights_only=True
            ),
            strict=True
        )

        models[mode] = model.eval()

    model = p.Model("compact1").to(DEV)

    path = COMPACT / f"fold{fold}_compact1.pt"

    ck = torch.load(
        path, map_location=DEV, weights_only=True
    )

    model.load_state_dict(ck["state_dict"], strict=True)

    models["compact"] = model.eval()

    return models


@torch.no_grad()
def predict(model, mode, rec, extra, index):

    x, g, action = rec["x"], rec["g"], rec["a"]

    if mode == "compact":

        o = p.predict(
            model, x, g,
            np.asarray(extra["r"][index]),
            np.asarray(extra["u"][index]),
            [action], DEV
        )

        assert model.k == 1

        return dict(
            y=o["y"][0, 0],
            count=o["count"][0, 0],
            peak=o["peak"][0, 0],
            duration=float(o["duration"][0, 0]),
            graph=None
        )

    xx = torch.as_tensor(x, device=DEV)[None]
    gg = torch.as_tensor(g, device=DEV)[None]

    aa = torch.as_tensor(
        [action], device=DEV, dtype=torch.long
    )

    o = model(xx, gg, aa)

    return dict(
        y=o["y"][0].cpu().numpy(),
        count=o["count"][0].softmax(-1).cpu().numpy(),
        peak=o["peak"][0].softmax(-1).cpu().numpy(),
        duration=float(o["duration"][0]),
        graph=o["graph"][0].cpu().numpy()
    )


def predicted_metrics(rec, o):

    stable = np.asarray(rec["x"][:, 12], dtype=float)

    future = np.clip(
        np.asarray(o["y"][:, 12], dtype=float),
        0, 1
    )

    assert np.all((stable == 0) | (stable == 1))

    n = int(stable.sum())

    prob = np.asarray(o["count"], dtype=float)
    peak_prob = np.asarray(o["peak"], dtype=float)

    assert prob.shape == peak_prob.shape == (5,)

    np.testing.assert_allclose(
        prob.sum(), 1., atol=1e-6
    )

    expected_count = float(prob @ VALUES)

    # Expected number of NEW assembly members.
    growth = float(((1-stable)*future).sum())

    # Expected number of LOST original members.
    loss = float((stable*(1-future)).sum())

    # Probability of fewer endpoint boxes than
    # the initial estimated assembly size.
    count_risk = float(prob[:n].sum())

    expected_shortfall = float(
        prob @ np.maximum(n-VALUES, 0)
    )

    expected_growth = float(
        prob @ np.maximum(VALUES-n, 0)
    )

    # Preserve our existing utility for reference.
    current_utility = float(
        max(n, peak_prob @ VALUES)
        + .1*expected_count
        - .02*o["duration"]
    )

    out = dict(
        growth=growth,
        loss=loss,
        membership=float(future.sum()),
        count=expected_count,
        count_risk=count_risk,
        count_shortfall=expected_shortfall,
        count_growth=expected_growth,
        peak=float(peak_prob @ VALUES),
        duration=float(o["duration"]),
        current_utility=current_utility,
        stable_probabilities=future.tolist(),
        count_distribution=prob.tolist()
    )

    if o["graph"] is not None:

        graph = np.asarray(o["graph"], dtype=float)

        assert graph.shape == (4, 4)

        # Directed support connectivity among
        # objects that were already in the assembly.
        #
        # Diagnostic only: this is not a calibrated
        # probability that the entire tower survives.

        mask = (
            np.outer(stable, stable).astype(bool)
            & OFF
        )

        out["existing_graph_mass"] = float(
            graph[mask].sum()
        )

        out["graph_mass"] = float(
            graph[OFF].sum()
        )

    return out


def actual_metrics(rec):

    stable = rec["x"][:, 12]

    n = int(stable.sum())

    c = int(rec["count"])

    out = dict(
        count=c,
        peak=int(rec["peak"]),
        count_risk=int(c < n),
        count_shortfall=max(0, n-c),
        count_growth=max(0, c-n),
        duration=float(rec["duration"]),
        growth=None,
        loss=None,
        membership=None,
        existing_graph_mass=None,
        graph_mass=None
    )

    # Do not interpret an absent successor as
    # evidence that every object was lost.

    if rec["valid"]:

        future = rec["y"][:, 12]

        out.update(
            growth=float(((1-stable)*future).sum()),
            loss=float((stable*(1-future)).sum()),
            membership=float(future.sum())
        )

    # Physical graph supervision only for
    # geometrically confident correspondences.

    if rec["support_valid"]:

        mask = (
            np.outer(stable, stable).astype(bool)
            & OFF
        )

        graph = rec["support_target"]

        out["existing_graph_mass"] = float(
            graph[mask].sum()
        )

        out["graph_mass"] = float(graph[OFF].sum())

    return out


def rank_accuracy(pred, truth):

    if abs(truth) < 1e-10:
        return None

    if abs(pred) < 1e-7:
        return .5

    return float(np.sign(pred) == np.sign(truth))


def grouped_metrics(groups, predictions, records):

    keys = (
        "growth",
        "loss",
        "count",
        "count_risk",
        "count_shortfall",
        "count_growth",
        "existing_graph_mass",
        "graph_mass"
    )

    result = {}

    for mode in MODES:

        result[mode] = {}

        for key in keys:

            scene_mae = {}
            scene_rank = {}
            scene_zero = {}

            num_pairs = 0

            for group in groups:

                seed = records[group[0]]["seed"]

                for i in group:

                    true = actual_metrics(records[i]).get(key)

                    pred = predictions[i][mode].get(key)

                    if true is None or pred is None:
                        continue

                    scene_mae.setdefault(seed, []).append(
                        abs(pred-true)
                    )

                for i, j in itertools.combinations(group, 2):

                    actual_i = actual_metrics(records[i]).get(key)
                    actual_j = actual_metrics(records[j]).get(key)

                    pred_i = predictions[i][mode].get(key)
                    pred_j = predictions[j][mode].get(key)

                    if any(x is None for x in (
                        actual_i, actual_j, pred_i, pred_j
                    )):
                        continue

                    dy = actual_j-actual_i
                    dp = pred_j-pred_i

                    if abs(dy) > 1e-10:

                        hit = rank_accuracy(dp, dy)

                        scene_rank.setdefault(seed, []).append(hit)

                        scene_zero.setdefault(seed, []).append(
                            abs(dp-dy)-abs(dy)
                        )

                        num_pairs += 1

            result[mode][key] = dict(
                mae=mean(
                    np.mean(x) for x in scene_mae.values()
                ),
                rank=bootstrap([
                    np.mean(x) for x in scene_rank.values()
                ]),
                cf_mae_minus_zero=bootstrap([
                    np.mean(x) for x in scene_zero.values()
                ]),
                informative_pairs=num_pairs
            )

    return result


def risk_calibration(groups, predictions, records):

    ids = sorted(set(
        i for group in groups for i in group
    ))

    out = {}

    for mode in MODES:

        per_scene = {}
        pos = []
        neg = []

        for i in ids:

            rec = records[i]

            risk = predictions[i][mode]["count_risk"]

            target = actual_metrics(rec)["count_risk"]

            seed = rec["seed"]

            per_scene.setdefault(seed, []).append(
                (risk-target)**2
            )

            (pos if target else neg).append(risk)

        out[mode] = dict(
            brier=bootstrap([
                np.mean(x) for x in per_scene.values()
            ]),
            actual_loss_examples=len(pos),
            actual_nonloss_examples=len(neg),
            mean_predicted_risk_actual_loss=mean(pos),
            mean_predicted_risk_actual_nonloss=mean(neg)
        )

    return out


def episode_groups(records, trees):

    """
    Root comparisons hold the subsequent branch
    priority at zero (nominal continuation).

    Child comparisons share the same executed
    root option and actual observed child state.

    These are recorded outcomes, not imagined
    future states supplied to the model.
    """

    groups = []

    for seed, tree in trees.items():

        roots = sorted(r for r, c in tree if c == 0)

        root_group = [
            dict(
                id=tree[r, 0]["ids"][0],
                peak=tree[r, 0]["peak"],
                final=tree[r, 0]["final"]
            )
            for r in roots
        ]

        if len(root_group) > 1:

            groups.append(dict(
                seed=seed,
                stage="root",
                candidates=root_group
            ))

        for r in roots:

            children = sorted(
                c for rr, c in tree if rr == r
            )

            if len(children) < 2:
                continue

            assert all(
                len(tree[r, c]["ids"]) >= 2
                for c in children
            )

            group = [
                dict(
                    id=tree[r, c]["ids"][1],
                    peak=tree[r, c]["peak"],
                    final=tree[r, c]["final"]
                )
                for c in children
            ]

            groups.append(dict(
                seed=seed,
                stage="child",
                candidates=group
            ))

    for group in groups:

        ids = [a["id"] for a in group["candidates"]]

        first = records[ids[0]]

        for i in ids[1:]:

            np.testing.assert_array_equal(
                first["x"], records[i]["x"]
            )

            np.testing.assert_array_equal(
                first["g"], records[i]["g"]
            )

    return groups


def outcome_relevance(groups, predictions, records):

    """
    Does a candidate's predicted preservation
    or growth distinguish eventual task outcomes?

    No new fitted value function.
    No search over objective weights.
    """

    signals = {
        "growth": 1,
        "loss": -1,
        "count": 1,
        "count_risk": -1,
        "count_shortfall": -1,
        "count_growth": 1,
        "peak": 1,
        "duration": -1,
        "existing_graph_mass": 1,
        "graph_mass": 1,
        "current_utility": 1
    }

    result = {}

    for stage in ("root", "child", "all"):

        result[stage] = {}

        relevant = [
            g for g in groups
            if stage == "all" or g["stage"] == stage
        ]

        for mode in (*MODES, "actual_local"):

            result[stage][mode] = {}

            for key, direction in signals.items():

                scores = {
                    "peak": {},
                    "final": {}
                }

                counts = {
                    "peak": 0,
                    "final": 0
                }

                for group in relevant:

                    for a, b in itertools.combinations(
                        group["candidates"], 2
                    ):

                        def get(row):

                            i = row["id"]

                            if mode == "actual_local":
                                return actual_metrics(
                                    records[i]
                                ).get(key)

                            return predictions[i][mode].get(key)

                        pa, pb = get(a), get(b)

                        if pa is None or pb is None:
                            continue

                        delta = direction*(pb-pa)

                        for metric in ("peak", "final"):

                            true = b[metric]-a[metric]

                            hit = rank_accuracy(delta, true)

                            if hit is None:
                                continue

                            scores[metric].setdefault(
                                group["seed"], []
                            ).append(hit)

                            counts[metric] += 1

                result[stage][mode][key] = {
                    metric: dict(
                        rank=bootstrap([
                            np.mean(values)
                            for values in scores[metric].values()
                        ]),
                        informative_pairs=counts[metric]
                    )
                    for metric in ("peak", "final")
                }

    return result


def print_metrics(report):

    for mode in MODES:

        print("\n[MODEL]", mode)

        for key, row in report[mode].items():

            r = row["rank"]

            print(
                key,
                "MAE",
                None if row["mae"] is None
                else round(row["mae"], 4),
                "ranking",
                None if r is None
                else round(r["mean"], 4),
                "informative_pairs",
                row["informative_pairs"]
            )


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    protected = protected_manifest()

    try:

        records, trees, seq, pairs, seeds = s.load()

        # Reuse the original compact loader so that
        # history/context shapes cannot be guessed.

        old, old_trees, _, _, old_seeds, extra = p.load()

        assert set(old_seeds) == set(seeds)

        assert len(old) == len(records)

        for a, b in zip(records, old):

            for key, value in b.items():

                assert np.array_equal(
                    a[key], value
                ), key

        assert old_trees == trees

        protocol = v.read(STRUCTURED/"protocol.json")
        compact_protocol = v.read(COMPACT/"protocol.json")

        folds = protocol["folds"]

        assert folds == compact_protocol["folds"]

        assert len(sum(folds, [])) == 46
        assert set(sum(folds, [])) == set(seeds)

        cfg = v.read(v.CFG)
        source_protocol = v.read(v.PROTO)

        forbidden = (
            set(cfg["macro_validation"])
            | set(source_protocol["reserved_seeds"])
        )

        assert not set(seeds) & forbidden

        predictions = {}

        for fold, held in enumerate(folds):

            models = load_models(fold)

            ids = [
                i for i, r in enumerate(records)
                if r["seed"] in held
            ]

            for i in ids:

                assert i not in predictions

                rec = records[i]

                predictions[i] = {}

                for mode, model in models.items():

                    o = predict(
                        model, mode, rec, extra, i
                    )

                    predictions[i][mode] = (
                        predicted_metrics(rec, o)
                    )

            print(
                "[PASS FOLD]",
                fold,
                "held-out development scenes", len(held),
                "transitions", len(ids),
                flush=True
            )

        assert len(predictions) == len(records)

        # Evaluate only states with an existing
        # assembly. Starting from zero boxes gives
        # a trivial preservation target.

        groups = []

        for group in pairs:

            first = records[group[0]]

            for i in group[1:]:

                np.testing.assert_array_equal(
                    first["x"], records[i]["x"]
                )

                np.testing.assert_array_equal(
                    first["g"], records[i]["g"]
                )

            if first["x"][:, 12].sum() >= 1:

                groups.append(group)

        assert groups

        # Exact masked output audit, independent
        # candidate inference from a shared belief.

        for group in groups:

            first = predictions[group[0]]["masked"]

            for i in group[1:]:

                other = predictions[i]["masked"]

                for key in first:

                    np.testing.assert_allclose(
                        first[key], other[key],
                        atol=1e-7, rtol=0
                    )

        print("[PASS] Masked-action invariance")

        print(
            "[COVERAGE]", len(groups),
            "matched groups with existing assemblies"
        )

        by_size = {}

        for n in (1, 2, 3):

            subset = [
                g for g in groups
                if int(records[g[0]]["x"][:,12].sum()) == n
            ]

            if subset:

                by_size[str(n)] = dict(
                    groups=len(subset),
                    metrics=grouped_metrics(
                        subset, predictions, records
                    )
                )

                print(
                    "[STACK SIZE]", n,
                    "matched groups", len(subset)
                )

        local = grouped_metrics(
            groups, predictions, records
        )

        print("\n========== LOCAL ASSEMBLY PREDICTION ==========")

        print_metrics(local)

        calibration = risk_calibration(
            groups, predictions, records
        )

        print("\n========== COUNT-LOSS RISK CALIBRATION ==========")

        print(json.dumps(calibration, indent=2))

        branches = episode_groups(records, trees)

        branches = [
            b for b in branches
            if records[
                b["candidates"][0]["id"]
            ]["x"][:, 12].sum() >= 1
        ]

        relevance = outcome_relevance(
            branches, predictions, records
        )

        print("\n========== EVENTUAL TASK OUTCOME RELEVANCE ==========")

        print(
            "Root groups",
            sum(b["stage"] == "root" for b in branches),
            "child groups",
            sum(b["stage"] == "child" for b in branches)
        )

        for stage in ("root", "child", "all"):

            print("\n[STAGE]", stage)

            for mode in (*MODES, "actual_local"):

                print("\n[MODEL]", mode)

                for key, result in relevance[stage][mode].items():

                    final = result["final"]["rank"]
                    peak = result["peak"]["rank"]

                    if final is None and peak is None:
                        continue

                    print(
                        key,
                        "peak_rank",
                        None if peak is None
                        else round(peak["mean"], 4),
                        "final_rank",
                        None if final is None
                        else round(final["mean"], 4),
                        "final_pairs",
                        result["final"]["informative_pairs"]
                    )

        # Save candidate-level evidence so subsequent
        # analysis never needs repeated inference.

        rows = []

        for i, rec in enumerate(records):

            rows.append(dict(
                id=i,
                seed=rec["seed"],
                target=int(rec["a"]),
                initial_membership=rec["x"][:,12].tolist(),
                initial_count=int(rec["x"][:,12].sum()),
                actual=actual_metrics(rec),
                predicted=predictions[i]
            ))

        assert all(
            v.sha(path) == expected
            for path, expected in protected.items()
        )

        OUT.mkdir(parents=True, exist_ok=False)

        save(OUT/"predictions.json", rows)
        save(OUT/"matched_groups.json", groups)
        save(OUT/"episode_groups.json", branches)

        save(OUT/"summary.json", dict(
            scenes=len(seeds),
            transitions=len(records),
            matched_groups=len(groups),
            local=local,
            risk_calibration=calibration,
            by_initial_stack_size=by_size,
            episode_outcome_relevance=relevance,
            folds=folds,
            simulations=0,
            training_runs=0,
            protected_scenes_opened=0,
            source_hashes=protected,
            limitations=[
                "Assembly membership is controller-estimated.",
                "Count-loss target uses initial estimated membership size.",
                "Graph labels require geometrically confident identity.",
                "Local outcomes are not final episode outcomes.",
                "Bootstrap intervals are scene-balanced and pointwise.",
                "Development scenes have been reused adaptively.",
                "No new planner or live improvement established."
            ]
        ))

        print("\n[PASS] Existing research artifacts unchanged")
        print("[PASS] Training runs: 0")
        print("[PASS] Simulator runs: 0")
        print("[PASS] Protected scene overlap: 0")
        print("[SAVED]", OUT/"summary.json")

    finally:

        assert all(
            v.sha(path) == expected
            for path, expected in protected.items()
        )


if __name__ == "__main__":
    main()
