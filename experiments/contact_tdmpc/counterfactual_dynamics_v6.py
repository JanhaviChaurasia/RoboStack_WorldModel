import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import afterstate_value_v5 as v5
from . import paired_value_v4 as v4
from . import planner as pl
from . import live_paired_v1 as lp
from . import train as tr

from .dataset import (
    OUT, read, dump, sha, verify, scaling,
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/counterfactual_dynamics_v6"

SEED = 20261213
UPDATES = 1200
BATCH = 64
PAIR_BATCH = 32
LR = 2e-4

ARMS = (
    "ordinary",
    "effect",
    "blind",
)


def load_v5(base):

    path = v5.RESULT / "conditioned.pt"

    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert ck["arm"] == "conditioned"

    assert ck["protocol_sha256"] == sha(
        v5.RESULT / "protocol.json"
    )

    model = v5.AfterstateModel(
        base, blind=False
    )

    model.load_state_dict(
        ck["model"], strict=True
    )

    return model.eval().requires_grad_(False)


def matched_successor_groups(d, groups):

    result = []

    for g in groups:

        pairs = [
            (int(i), int(j))
            for i, j, _ in g["pairs"]
            if bool(d["dynamics_valid"][i])
            and bool(d["dynamics_valid"][j])
        ]

        if not pairs:
            continue

        for i, j in pairs:

            assert torch.equal(
                d["x"][i], d["x"][j]
            )

            assert torch.equal(
                d["g"][i], d["g"][j]
            )

            assert d["a"][i] != d["a"][j]

        result.append(dict(
            seed=g["seed"],
            kind=g["kind"],
            pairs=pairs,
        ))

    assert result

    print(
        "[MATCHED SUCCESSORS]",
        json.dumps({
            "groups": len(result),
            "pairs": sum(
                len(g["pairs"])
                for g in result
            ),
            "root_pairs": sum(
                len(g["pairs"])
                for g in result
                if g["kind"] == "root"
            ),
            "child_pairs": sum(
                len(g["pairs"])
                for g in result
                if g["kind"] == "child"
            ),
        }),
    )

    return result


def sample_pairs(groups, rng):

    result = []

    for _ in range(PAIR_BATCH):

        g = groups[
            int(rng.integers(
                len(groups)
            ))
        ]

        pair = g["pairs"][
            int(rng.integers(
                len(g["pairs"])
            ))
        ]

        result.append(pair)

    return (
        torch.tensor(
            [i for i, j in result],
            dtype=torch.long,
        ),
        torch.tensor(
            [j for i, j in result],
            dtype=torch.long,
        ),
    )


def train_arm(
    arm, initial, d, zs, ys,
    observed_values, groups,
):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    pair_rng = np.random.default_rng(
        SEED + 1
    )

    model = copy.deepcopy(initial)

    model.blind = arm == "blind"

    # Only the transition network may change.
    model.requires_grad_(False)

    model.base.dynamics.requires_grad_(True)
    model.base.dynamics.train()

    params = list(
        model.base.dynamics.parameters()
    )

    optimizer = torch.optim.AdamW(
        params,
        lr=LR,
        weight_decay=1e-4,
    )

    train_ids = d["train_ids"]

    train_ids = train_ids[
        d["dynamics_valid"][train_ids]
    ]

    history = []

    for step in range(1, UPDATES + 1):

        ids = train_ids[
            torch.as_tensor(
                rng.choice(
                    len(train_ids),
                    BATCH,
                    replace=False,
                )
            )
        ]

        predicted = model.transition(
            zs[ids], d["a"][ids]
        )

        predicted_value = model.value(
            predicted
        )

        latent_loss = F.mse_loss(
            predicted,
            ys[ids],
        )

        value_loss = F.smooth_l1_loss(
            predicted_value,
            observed_values[ids],
            beta=.25,
        )

        physical_loss = tr.physical_loss(
            model.base,
            predicted,
            d["y"][ids],
            d["z"][ids],
        )

        i, j = sample_pairs(
            groups, pair_rng
        )

        pi = model.transition(
            zs[i], d["a"][i]
        )

        pj = model.transition(
            zs[j], d["a"][j]
        )

        actual_delta = ys[j] - ys[i]

        predicted_delta = pj - pi

        effect_loss = F.mse_loss(
            predicted_delta,
            actual_delta,
        )

        vi = model.value(pi)
        vj = model.value(pj)

        actual_value_delta = (
            observed_values[j]
            - observed_values[i]
        )

        predicted_value_delta = vj - vi

        value_effect_loss = F.smooth_l1_loss(
            predicted_value_delta,
            actual_value_delta,
            beta=.25,
        )

        # Same individual losses in every arm.
        loss = (
            latent_loss
            + value_loss
            + .5 * physical_loss
        )

        # Isolate counterfactual supervision.
        if arm != "ordinary":

            loss = (
                loss
                + effect_loss
                + 2. * value_effect_loss
            )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(
            params, 5.
        )

        assert torch.isfinite(norm)

        optimizer.step()

        history.append(dict(
            total=float(loss.detach()),
            latent=float(latent_loss.detach()),
            value=float(value_loss.detach()),
            physical=float(physical_loss.detach()),
            effect=float(effect_loss.detach()),
            value_effect=float(
                value_effect_loss.detach()
            ),
        ))

        if step % 100 == 0:

            print(
                "[TRAIN]", arm, step,
                json.dumps({
                    k: float(np.mean([
                        row[k]
                        for row in history[-100:]
                    ]))
                    for k in history[-1]
                }),
                flush=True,
            )

    model.eval().requires_grad_(False)

    for key, tensor in initial.state_dict().items():

        if not key.startswith("base.dynamics."):

            assert torch.equal(
                tensor,
                model.state_dict()[key],
            ), key

    print(
        "[PASS] Encoder, reward, value and critic unchanged"
    )

    return model, history


@torch.no_grad()
def effect_metrics(
    model, d, zs, ys,
    observed_values, groups,
):

    results = {}

    for kind in ("all", "root", "child"):

        pairs = [
            pair
            for group in groups
            if kind == "all"
            or group["kind"] == kind
            for pair in group["pairs"]
        ]

        if not pairs:
            continue

        i = torch.tensor(
            [p[0] for p in pairs]
        )

        j = torch.tensor(
            [p[1] for p in pairs]
        )

        pi = model.transition(
            zs[i], d["a"][i]
        )

        pj = model.transition(
            zs[j], d["a"][j]
        )

        dz = ys[j] - ys[i]
        dp = pj - pi

        vi = model.value(pi)
        vj = model.value(pj)

        true_dv = (
            observed_values[j]
            - observed_values[i]
        )

        pred_dv = vj - vi

        # Evaluate each of the five prefix values.
        informative = true_dv.abs() > 1e-6

        correct = (
            (true_dv * pred_dv > 0)
            & informative
        )

        ties = (
            (pred_dv.abs() <= 1e-6)
            & informative
        )

        n = int(informative.sum())

        results[kind] = dict(
            pairs=len(pairs),
            latent_effect_mse=float(
                F.mse_loss(dp, dz)
            ),
            zero_effect_mse=float(
                dz.square().mean()
            ),
            predicted_effect_rms=float(
                dp.square().mean().sqrt()
            ),
            observed_effect_rms=float(
                dz.square().mean().sqrt()
            ),
            value_effect_mae=float(
                (pred_dv - true_dv)
                .abs().mean()
            ),
            zero_value_effect_mae=float(
                true_dv.abs().mean()
            ),
            value_effect_sign_accuracy=(
                float(
                    correct.sum()
                    + .5 * ties.sum()
                ) / n if n else None
            ),
            informative_value_components=n,
        )

    return results


class HybridPlanner(v5.AfterstatePlanner):

    @torch.no_grad()
    def score(
        self, i, mode,
        reference, child=False,
    ):

        # Preserve V4 at the actual second decision.
        # Thus every comparison isolates root planning.
        if child or mode == "direct":

            return super().score(
                i,
                "frozen_v4",
                reference,
                child=child,
            )

        return super().score(
            i,
            mode,
            reference,
            child=False,
        )


def evaluate(
    name, model, base, d,
    zs, ys, observed_values,
    val_groups, val_pairs,
):

    metrics = effect_metrics(
        model, d, zs, ys,
        observed_values, val_pairs,
    )

    print(
        "[EFFECT METRICS]", name,
        json.dumps(metrics)
    )

    validation = v5.validation(
        model, d,
        TARGETS, zs, ys,
    )

    print(
        "[VALIDATION]", name,
        json.dumps(validation)
    )

    planner = HybridPlanner(
        model, base, d, zs, ys
    )

    modes = [
        "direct",
        "imagined",
        "observed",
    ]

    if not model.blind:
        modes.append("masked")

    methods = {}
    ranks = {}

    for mode in modes:

        ranks[mode] = v5.ranking(
            planner, val_groups, mode
        )

        print(
            "[RANKING]", name, mode,
            json.dumps(ranks[mode])
        )

        result = pl.evaluate(
            planner, mode
        )

        assert result["scenes"] == 40

        methods[mode] = result

        print(
            "[PLANNING]", name, mode,
            json.dumps({
                k: v
                for k, v in result.items()
                if k != "decisions"
            }),
        )

    return dict(
        effects=metrics,
        validation=validation,
        ranking=ranks,
        methods=methods,
    )


def main():

    global TARGETS

    assert not RESULT.exists()

    torch.set_num_threads(2)

    assert read(
        v5.RESULT / "results.json"
    )["complete"]

    hashes = dict(
        read(
            v5.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for path in (
        Path(__file__),
        Path(v5.__file__),
        Path(v4.__file__),
        Path(pl.__file__),
        Path(tr.__file__),
        Path(lp.__file__),
        OUT / "replay.npz",
        OUT / "evaluation_trees.json",
        v4.RESULT / "paired.pt",
        v5.RESULT / "conditioned.pt",
        v5.RESULT / "blind.pt",
        v5.RESULT / "protocol.json",
        v5.RESULT / "results.json",
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    d = pl.load_data()

    records, trees, sequences, pairs, \
        old_seeds, branchable = scaling.load()

    assert len(records) == len(d["x"])

    train_seeds = set(
        d["seeds"][d["train_ids"]].tolist()
    )

    val_seeds = set(
        d["seeds"][d["val_ids"]].tolist()
    )

    assert len(train_seeds) == 140
    assert len(val_seeds) == 40

    assert not train_seeds & val_seeds

    train_groups, _, train_report = (
        v4.build_groups(
            d, trees, train_seeds
        )
    )

    val_groups, _, val_report = (
        v4.build_groups(
            d, trees, val_seeds
        )
    )

    assert len(train_groups) == 459
    assert len(val_groups) == 124

    print("\n========== TRAINING PAIRS ==========")

    train_pairs = matched_successor_groups(
        d, train_groups
    )

    print("\n========== VALIDATION PAIRS ==========")

    val_pairs = matched_successor_groups(
        d, val_groups
    )

    TARGETS = v5.build_targets(
        d, trees
    )

    base = lp.load_paired()

    initial = load_v5(base)

    zs, ys = v5.encode_all(
        base, d
    )

    with torch.no_grad():

        observed_values = torch.cat([
            initial.value(ys[i:i+256])
            for i in range(
                0, len(ys), 256
            )
        ])

    assert zs.shape == (3639, 128)
    assert observed_values.shape == (3639, 5)

    # Preflight each training arm without creating
    # checkpoints or changing the full training budget.
    global UPDATES

    full_updates = UPDATES

    try:

        UPDATES = 1

        for arm in ARMS:

            smoke, history = train_arm(
                arm, initial, d, zs, ys,
                observed_values,
                train_pairs,
            )

            assert len(history) == 1

            print(
                "[SMOKE]", arm,
                json.dumps(history[-1])
            )

    finally:

        UPDATES = full_updates

    verify(hashes)

    RESULT.mkdir(parents=True)

    protocol = dict(
        source_hashes=hashes,
        seed=SEED,
        updates=UPDATES,
        batch=BATCH,
        pair_batch=PAIR_BATCH,
        learning_rate=LR,
        arms=list(ARMS),
        train_seeds=sorted(train_seeds),
        validation_seeds=sorted(val_seeds),
        frozen_encoder=True,
        frozen_reward=True,
        frozen_afterstate_value=True,
        frozen_v4_child=True,
        effect_weight=1.,
        value_effect_weight=2.,
        simulator=False,
        development_validation=True,
    )

    dump(
        RESULT / "protocol.json",
        protocol,
    )

    results = dict(
        complete=False,
        arms={},
    )

    print("\n========== FROZEN REFERENCE ==========")

    results["arms"]["frozen_v5"] = evaluate(
        "frozen_v5",
        initial, base, d,
        zs, ys, observed_values,
        val_groups, val_pairs,
    )

    reference = results["arms"][
        "frozen_v5"
    ]["methods"]

    assert abs(
        reference["direct"]["peak"] - 2.925
    ) < 1e-8

    assert abs(
        reference["direct"]["final"] - 2.375
    ) < 1e-8

    for arm in ARMS:

        print(
            "\n========== ARM",
            arm, "=========="
        )

        model, history = train_arm(
            arm, initial, d, zs, ys,
            observed_values,
            train_pairs,
        )

        checkpoint = RESULT / f"{arm}.pt"

        torch.save(dict(
            model=model.state_dict(),
            arm=arm,
            blind=model.blind,
            protocol_sha256=sha(
                RESULT / "protocol.json"
            ),
        ), checkpoint)

        dump(
            RESULT / f"{arm}_history.json",
            history,
        )

        results["arms"][arm] = evaluate(
            arm, model, base, d,
            zs, ys, observed_values,
            val_groups, val_pairs,
        )

        results["arms"][arm][
            "checkpoint"
        ] = str(checkpoint)

        dump(
            RESULT / "results.json",
            results,
        )

        verify(hashes)

    comparisons = {}

    def compare(a, am, b, bm):

        x = results["arms"][a]["methods"][am]
        y = results["arms"][b]["methods"][bm]

        key = f"{a}_{am}_vs_{b}_{bm}"

        comparisons[key] = pl.compare(x, y)

        print(
            "[PAIRED]", key,
            json.dumps(comparisons[key])
        )

    compare(
        "effect", "imagined",
        "ordinary", "imagined",
    )

    compare(
        "effect", "imagined",
        "blind", "imagined",
    )

    compare(
        "effect", "imagined",
        "effect", "masked",
    )

    compare(
        "effect", "imagined",
        "effect", "direct",
    )

    compare(
        "effect", "imagined",
        "frozen_v5", "imagined",
    )

    compare(
        "effect", "observed",
        "effect", "imagined",
    )

    # The V4 direct path and actual-successor path
    # must be identical across all arms because
    # encoder, reward and value are frozen.
    for arm in ARMS:

        methods = results["arms"][arm]["methods"]

        for mode in ("direct", "observed"):

            actual = methods[mode]
            expected = reference[mode]

            assert actual["peak"] == expected["peak"]
            assert actual["final"] == expected["final"]

            diff = pl.compare(
                actual, expected
            )

            assert diff["changed_roots"] == 0
            assert diff["changed_decisions"] == 0

    print(
        "[PASS] Frozen control decisions identical"
    )

    print("\n========== FINAL TABLE ==========")

    for arm, data in results["arms"].items():

        print(
            "[FINAL EFFECT]", arm,
            json.dumps(data["effects"])
        )

        for mode, row in data["methods"].items():

            print(
                "[SUMMARY]",
                arm, mode,
                "peak", row["peak"],
                "final", row["final"],
                "four_peak", row["four_peak"],
                "four_final", row["four_final"],
                "root_rank",
                data["ranking"][mode]["root"][
                    "accuracy"
                ],
            )

    results["comparisons"] = comparisons

    verify(hashes)

    results["complete"] = True

    dump(
        RESULT / "results.json",
        results,
    )

    print("[PASS] V6 complete")
    print("[PASS] No new simulation")
    print("[PASS] Only transition parameters trained")
    print("[PASS] Equal training budgets")
    print("[PASS] Existing datasets unchanged")
    print("[PASS] Existing checkpoints unchanged")


if __name__ == "__main__":
    main()
