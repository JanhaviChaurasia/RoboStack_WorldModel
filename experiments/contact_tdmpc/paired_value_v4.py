import copy
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train as tr
from . import planner as pl
from . import train_imagination_v2 as v2
from . import graph_value_v3 as v3

from .dataset import (
    OUT, read, dump, sha, verify, scaling
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/paired_value_v4"
)

SEED = v3.SEED
UPDATES = v3.UPDATES
BATCH = v3.BATCH
LR = v3.LR
PAIR_WEIGHT = 1.0


def actual_utility(row):
    return (
        float(row["peak"])
        + .25 * float(row["final"])
    )


def build_groups(d, trees, seeds):
    groups = []
    informative = []

    def add(seed, kind, ids, utility):
        ids = list(map(int, ids))

        assert len(ids) == len(utility)

        if len(ids) < 2:
            return

        first = ids[0]

        assert len(set(ids)) == len(ids)

        assert len(set(
            int(d["a"][i])
            for i in ids
        )) == len(ids)

        for i in ids:
            assert int(d["seeds"][i]) == seed

            assert torch.equal(
                d["x"][first], d["x"][i]
            ), (seed, kind, "x")

            assert torch.equal(
                d["g"][first], d["g"][i]
            ), (seed, kind, "g")

        pairs = []

        for i, j in itertools.combinations(
            range(len(ids)), 2
        ):
            delta = utility[j] - utility[i]

            pairs.append((
                ids[i],
                ids[j],
                float(delta),
            ))

        item = dict(
            seed=seed,
            kind=kind,
            ids=ids,
            utility=list(map(float, utility)),
            pairs=pairs,
        )

        groups.append(item)

        if np.ptp(utility) > 0:
            informative.append(item)

    for seed in sorted(seeds):
        branches = trees[seed]

        roots = sorted({
            rp for rp, cp in branches
        })

        root_ids = []
        root_values = []

        for rp in roots:
            nominal_child = branches[rp, 0]

            root_ids.append(
                nominal_child["ids"][0]
            )

            choices = [
                row
                for (r, c), row in branches.items()
                if r == rp
            ]

            # Best recorded continuation after
            # choosing this root action.
            root_values.append(max(
                actual_utility(row)
                for row in choices
            ))

            if len(choices) > 1:
                assert all(
                    len(row["ids"]) >= 2
                    for row in choices
                )

                add(
                    seed,
                    "child",
                    [
                        row["ids"][1]
                        for row in choices
                    ],
                    [
                        actual_utility(row)
                        for row in choices
                    ],
                )

        add(
            seed,
            "root",
            root_ids,
            root_values,
        )

    assert informative

    report = dict(
        scenes=len(seeds),
        matched_groups=len(groups),
        informative_groups=len(informative),
        root_groups=sum(
            g["kind"] == "root"
            for g in groups
        ),
        child_groups=sum(
            g["kind"] == "child"
            for g in groups
        ),
        all_pairs=sum(
            len(g["pairs"])
            for g in groups
        ),
        unequal_pairs=sum(
            abs(p[2]) > 1e-8
            for g in groups
            for p in g["pairs"]
        ),
    )

    return groups, informative, report


def utility(model, z, a):
    q = model.q(
        z, a
    ).softmax(-1).mean(1)

    value = tr.expected(q)

    return (
        value[:, 0]
        + .25 * value[:, 1]
    )


@torch.no_grad()
def pair_metrics(
    model, d, latents, groups
):
    u = utility(
        model, latents, d["a"]
    ).numpy()

    results = {}

    for kind in (
        "all", "root", "child"
    ):
        correct = wrong = ties = 0
        errors = []
        regrets = []

        for g in groups:
            if (
                kind != "all"
                and g["kind"] != kind
            ):
                continue

            ids = g["ids"]
            actual = np.asarray(
                g["utility"]
            )

            selected = int(
                np.argmax(u[ids])
            )

            regrets.append(float(
                actual.max()
                - actual[selected]
            ))

            for i, j, delta in g["pairs"]:
                pred = float(u[j] - u[i])

                errors.append(
                    abs(pred - delta)
                )

                if abs(delta) < 1e-8:
                    continue

                if abs(pred) < 1e-6:
                    ties += 1

                elif pred * delta > 0:
                    correct += 1

                else:
                    wrong += 1

        n = correct + wrong + ties

        results[kind] = dict(
            comparisons=n,
            correct=correct,
            wrong=wrong,
            ties=ties,
            accuracy=(
                (correct + .5 * ties)
                / max(n, 1)
            ),
            delta_mae=(
                float(np.mean(errors))
                if errors else None
            ),
            selection_regret=(
                float(np.mean(regrets))
                if regrets else None
            ),
        )

    return results


def train_paired(
    base, d, latents,
    targets, train_groups
):
    torch.manual_seed(SEED)

    # Independent pair sampling RNG preserves
    # V3's original graph-target batch sequence.
    rng = np.random.default_rng(SEED)
    pair_rng = np.random.default_rng(
        SEED + 1
    )

    model = copy.deepcopy(base)

    model.requires_grad_(False)
    model.critics.requires_grad_(True)
    model.critics.train()

    optimizer = torch.optim.AdamW(
        model.critics.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    ids = d["train_ids"]
    ids = ids[d["td_valid"][ids]]

    history = []

    for step in range(1, UPDATES + 1):

        batch = ids[
            torch.as_tensor(
                rng.choice(
                    len(ids),
                    BATCH,
                    replace=False,
                )
            )
        ]

        # Exact graph-return supervision,
        # identical to V3.
        q = model.q(
            latents[batch],
            d["a"][batch],
        )

        graph_loss = (
            tr.cross_entropy_soft(
                q,
                targets[batch, None]
                    .expand_as(q),
            )
        )

        # Sample matched groups uniformly rather
        # than over-weighting large branch groups.
        sampled = []

        for _ in range(BATCH):

            g = train_groups[
                int(pair_rng.integers(
                    len(train_groups)
                ))
            ]

            p = g["pairs"][
                int(pair_rng.integers(
                    len(g["pairs"])
                ))
            ]

            sampled.append(p)

        i = torch.tensor(
            [p[0] for p in sampled],
            dtype=torch.long,
        )

        j = torch.tensor(
            [p[1] for p in sampled],
            dtype=torch.long,
        )

        delta = torch.tensor(
            [p[2] for p in sampled],
            dtype=torch.float32,
        )

        ui = utility(
            model,
            latents[i],
            d["a"][i],
        )

        uj = utility(
            model,
            latents[j],
            d["a"][j],
        )

        pair_loss = F.smooth_l1_loss(
            uj - ui,
            delta,
            beta=.25,
        )

        loss = (
            graph_loss
            + PAIR_WEIGHT * pair_loss
        )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        norm = torch.nn.utils.clip_grad_norm_(
            model.critics.parameters(), 5.
        )

        assert torch.isfinite(norm)

        optimizer.step()

        history.append([
            float(graph_loss.detach()),
            float(pair_loss.detach()),
        ])

        if step % 100 == 0:

            mean = np.mean(
                history[-100:],
                axis=0,
            )

            print(
                "[TRAIN]", step,
                "graph", float(mean[0]),
                "paired", float(mean[1]),
            )

    model.eval().requires_grad_(False)

    for k, value in model.state_dict().items():

        if not k.startswith("critics."):

            assert torch.equal(
                value,
                base.state_dict()[k],
            ), k

    print(
        "[PASS] Encoder, dynamics and reward unchanged"
    )

    return model


def load_v3_exact():

    path = v3.RESULT / "exact_graph.pt"

    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert ck["arm"] == "exact_graph"

    assert ck["protocol_sha256"] == sha(
        v3.RESULT / "protocol.json"
    )

    model = pl.ContactTDModel()

    model.load_state_dict(
        ck["model"], strict=True
    )

    return model.eval().requires_grad_(False)


def main():
    torch.set_num_threads(2)

    assert not RESULT.exists()

    assert read(
        v3.RESULT / "results.json"
    )["complete"]

    hashes = dict(
        read(
            v3.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for folder in (
        OUT,
        pl.RESULT,
        v2.RESULT,
        v3.RESULT,
    ):
        for path in folder.rglob("*"):
            if path.is_file():
                hashes[str(path)] = sha(path)

    for path in Path(
        __file__
    ).parent.glob("*.py"):

        hashes[str(path)] = sha(path)

    verify(hashes)

    try:
        d = pl.load_data()

        v2.close_replay_graph(d)

        labels, support, supported = (
            pl.prepare_support(d)
        )

        targets, known, values, graph = (
            v3.build_exact_returns(d)
        )

        (
            records,
            trees,
            sequences,
            pairs,
            old_seeds,
            branchable,
        ) = scaling.load()

        assert len(records) == len(d["x"])

        # Verify archive IDs are identical to
        # the replay dataset's record IDs.
        for i, r in enumerate(records):

            assert np.array_equal(
                r["x"],
                d["x"][i].numpy(),
            )

            assert np.array_equal(
                r["g"],
                d["g"][i].numpy(),
            )

            assert int(r["a"]) == int(
                d["a"][i]
            )

        train_seeds = set(
            d["seeds"][
                d["train_ids"]
            ].tolist()
        )

        val_seeds = set(
            d["seeds"][
                d["val_ids"]
            ].tolist()
        )

        assert len(train_seeds) == 140
        assert len(val_seeds) == 40

        assert not train_seeds & val_seeds

        train_groups, informative, train_report = (
            build_groups(
                d, trees, train_seeds
            )
        )

        val_groups, _, val_report = (
            build_groups(
                d, trees, val_seeds
            )
        )

        print("\n========== MATCHED GROUPS ==========")

        print(json.dumps(dict(
            train=train_report,
            validation=val_report,
        ), indent=2))

        base = v3.load_corrected()
        exact = load_v3_exact()

        critic = pl.load_model(
            "critic_only"
        )

        head = pl.ContinuationHead()

        head.load_state_dict(
            torch.load(
                v2.RESULT /
                    "corrected_td_head.pt",
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )

        head.eval().requires_grad_(False)

        latents = pl.encode_all(base, d)

        for k, v in base.state_dict().items():
            if not k.startswith("critics."):
                assert torch.equal(
                    v, exact.state_dict()[k]
                )

        RESULT.mkdir(
            parents=True,
            exist_ok=False,
        )

        dump(
            RESULT / "protocol.json",
            dict(
                seed=SEED,
                updates=UPDATES,
                batch=BATCH,
                lr=LR,
                pair_weight=PAIR_WEIGHT,
                training="critic_heads_only",
                pair_targets=(
                    "matched actual episode "
                    "utility differences"
                ),
                utility="peak + .25 * final",
                simulation=False,
                source_hashes=hashes,
            )
        )

        paired = train_paired(
            base, d, latents,
            targets, informative,
        )

        torch.save(
            dict(
                model=paired.state_dict(),
                arm="paired",
                protocol_sha256=sha(
                    RESULT / "protocol.json"
                ),
            ),
            RESULT / "paired.pt",
        )

        results = dict(
            complete=False,
            train_groups=train_report,
            validation_groups=val_report,
            arms={},
        )

        for name, model in (
            ("frozen_corrected", base),
            ("exact_graph", exact),
            ("paired", paired),
        ):

            print(
                "\n========== ARM",
                name, "=========="
            )

            metrics = pair_metrics(
                model, d, latents,
                val_groups,
            )

            print(
                "[MATCHED DECISIONS]",
                name,
                json.dumps(metrics),
            )

            arm = v3.evaluate_arm(
                name,
                model, critic, head,
                d, support, supported,
                latents, known, values,
            )

            arm["pair_metrics"] = metrics

            results["arms"][name] = arm

            dump(
                RESULT / "results.json",
                results,
            )

        comparisons = {}

        arms = results["arms"]

        for mode in v3.MODES:

            comparisons[mode] = (
                pl.compare(
                    arms["paired"][
                        "methods"
                    ][mode],
                    arms["exact_graph"][
                        "methods"
                    ][mode],
                )
            )

            print(
                "[PAIRED VS EXACT]",
                mode,
                json.dumps(
                    comparisons[mode]
                ),
            )

        results["comparisons"] = comparisons
        results["complete"] = True

        dump(
            RESULT / "results.json",
            results,
        )

        print("\n========== FINAL TABLE ==========")

        for name, arm in arms.items():

            print(
                "[PAIR METRICS]", name,
                json.dumps(
                    arm["pair_metrics"]
                ),
            )

            for mode, m in (
                arm["methods"].items()
            ):
                print(
                    "[SUMMARY]",
                    name, mode,
                    "peak", m["peak"],
                    "final", m["final"],
                )

        print("[PASS] V4 complete")
        print("[PASS] No simulation")
        print("[PASS] Separate checkpoint")

    finally:
        verify(hashes)

        print("[PASS] Previous experiments unchanged")
        print("[PASS] Inherited datasets unchanged")
        print("[PASS] Inherited checkpoints unchanged")


if __name__ == "__main__":
    main()
