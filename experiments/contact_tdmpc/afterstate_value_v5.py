import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import train as tr
from . import planner as pl
from . import paired_value_v4 as v4
from . import live_paired_v1 as lp
from . import train_imagination_v2 as v2

from .dataset import (
    OUT, read, dump, sha, verify, scaling,
)

ROOT = Path("experiments/contact_tdmpc")
RESULT = ROOT / "runs/afterstate_value_v5"

SEED = 20261213
UPDATES = 1500
BATCH = 64
PAIR_BATCH = 32
LR = 2e-4

VALUES = torch.arange(5).float()

ARMS = (
    "conditioned",
    "blind",
)

MODES = (
    "direct",
    "imagined",
    "masked",
    "observed",
    "frozen_v4",
)


def mlp(n, out):
    return nn.Sequential(
        nn.Linear(n, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, out),
    )


def utility_vector(peak, final):
    assert 0 <= final <= 4
    assert 0 <= peak <= 4

    return (
        torch.maximum(
            VALUES,
            torch.tensor(float(peak)),
        ) + .25 * final
    )


def build_targets(d, trees):

    n = len(d["x"])

    tail = torch.full((n, 5), -1.)
    total = torch.full((n, 5), -1.)

    local = torch.full(
        (n,), -1, dtype=torch.long
    )

    occurrences = torch.zeros(
        n, dtype=torch.long
    )

    endpoints = {}

    index = read(
        scaling.SOURCE / "branch_index.json"
    )

    allowed = set(
        d["seeds"].tolist()
    )

    for entry in index:

        path = Path(entry["file"])

        assert sha(path) == entry["sha256"]

        row = read(path)
        seed = int(row["seed"])

        if seed not in allowed:
            continue

        branch = trees[seed][
            int(row["root_priority"]),
            int(row["child_priority"]),
        ]

        ts = row["macro_transitions"]

        assert len(branch["ids"]) == len(ts)

        for i, t in zip(branch["ids"], ts):

            i = int(i)

            assert int(d["seeds"][i]) == seed

            p = int(t["local_peak"])
            f = int(t["episode_final"])
            future = int(t["continuation_peak"])

            reason = t["endpoint_reason"]

            assert 0 <= p <= 4
            assert 0 <= future <= 4
            assert 0 <= f <= 4

            if occurrences[i]:

                assert int(local[i]) == p
                assert endpoints[i] == reason

            local[i] = p
            endpoints[i] = reason
            occurrences[i] += 1

            v = utility_vector(future, f)

            q = utility_vector(
                max(p, future), f
            )

            tail[i] = torch.maximum(
                tail[i], v
            )

            total[i] = torch.maximum(
                total[i], q
            )

    assert (occurrences > 0).all()
    assert (local >= 0).all()
    assert torch.equal(
        local, d["peak"].long()
    )

    prefix = torch.maximum(
        VALUES.long()[None, :],
        local[:, None],
    )

    reconstructed = tail.gather(
        1, prefix
    )

    assert torch.allclose(
        total, reconstructed
    )

    terminal_tail = torch.tensor([
        endpoints[i] != "selection"
        for i in range(n)
    ])

    report = {}

    for name, ids in (
        ("train", d["train_ids"]),
        ("validation", d["val_ids"]),
    ):

        report[name] = dict(
            records=len(ids),
            return_targets=len(ids),
            observed_successors=int(
                d["dynamics_valid"][ids].sum()
            ),
            controller_stop=sum(
                endpoints[int(i)]
                == "controller_stop"
                for i in ids
            ),
            episode_end=sum(
                endpoints[int(i)]
                == "episode_end"
                for i in ids
            ),
            mean_target_utility=float(
                total[ids, 0].mean()
            ),
            duplicate_occurrences=int(
                occurrences[ids].sum()
                - len(ids)
            ),
        )

    print(
        "\n========== RETURN SUPERVISION =========="
    )

    print(json.dumps(report, indent=2))

    return dict(
        tail=tail,
        total=total,
        local=local,
        terminal_tail=terminal_tail,
        report=report,
    )


class AfterstateModel(nn.Module):

    def __init__(self, base, blind=False):

        super().__init__()

        self.base = copy.deepcopy(base)
        self.blind = bool(blind)

        # Freeze the inherited representation.
        self.base.requires_grad_(False)

        # Refine transition and local predictions.
        self.base.dynamics.requires_grad_(True)
        self.base.reward.requires_grad_(True)
        self.base.physical.requires_grad_(True)

        # V(z, m) and Q(z, a, m), m=0,...,4.
        self.value_head = mlp(128, 5)
        self.direct_head = mlp(132, 5)

    def encode(self, x, g):

        return self.base.encode(x, g)

    def transition(
        self, z, a, reference=None
    ):

        if self.blind:

            action = torch.zeros(
                (len(z), 4),
                dtype=z.dtype,
                device=z.device,
            )

        else:

            if reference is not None:
                a = reference

            action = F.one_hot(
                a, 4
            ).float()

        inp = torch.cat([
            z, action
        ], dim=-1)

        return self.base.normalize(
            z + self.base.dynamics(inp)
        )

    @staticmethod
    def bounded_value(h):

        p = VALUES.to(h.device)

        # Given prefix m, utility is at least m
        # and at most 5.
        return p + (5. - p) * h.sigmoid()

    def value(self, z):

        return self.bounded_value(
            self.value_head(z)
        )

    def direct(self, z, a):

        h = self.base.action_input(z, a)

        return self.bounded_value(
            self.direct_head(h)
        )

    def compose(self, local_prob, value):

        # Return value for every incoming prefix.
        # For incoming m and local outcome k,
        # continuation prefix is max(m,k).
        p = torch.arange(
            5, device=value.device
        )

        index = torch.maximum(
            p[:, None],
            p[None, :],
        )

        v = value[:, index]

        return (
            v * local_prob[:, None, :]
        ).sum(dim=-1)

    def imagined(
        self, z, a,
        reference=None,
        observed=None,
    ):

        reward = self.base.immediate(z, a)

        local_prob = reward[
            "peak"
        ].softmax(-1)

        successor = (
            self.transition(z, a, reference)
            if observed is None
            else observed
        )

        tail = self.value(successor)

        score = self.compose(
            local_prob, tail
        )

        return score, tail, successor


@torch.no_grad()
def encode_all(base, d):

    zs = []
    ys = []

    for i in range(0, len(d["x"]), 256):

        sl = slice(i, i + 256)

        zs.append(
            base.encode(
                d["x"][sl], d["g"][sl]
            )
        )

        ys.append(
            base.encode(
                d["y"][sl], d["z"][sl]
            )
        )

    return (
        torch.cat(zs),
        torch.cat(ys),
    )


def sample_pairs(groups, rng):

    pairs = []

    for _ in range(PAIR_BATCH):

        g = groups[
            int(rng.integers(len(groups)))
        ]

        pairs.append(
            g["pairs"][
                int(rng.integers(
                    len(g["pairs"])
                ))
            ]
        )

    i = torch.tensor(
        [p[0] for p in pairs],
        dtype=torch.long,
    )

    j = torch.tensor(
        [p[1] for p in pairs],
        dtype=torch.long,
    )

    return i, j


def train_arm(
    arm, base, d, targets,
    zs, ys, groups,
):

    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)
    pair_rng = np.random.default_rng(
        SEED + 1
    )

    model = AfterstateModel(
        base,
        blind=(arm == "blind"),
    )

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        params,
        lr=LR,
        weight_decay=1e-4,
    )

    train_ids = d["train_ids"]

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

        z = zs[ids]
        a = d["a"][ids]

        actual = targets["total"][ids]
        tail_target = targets["tail"][ids]

        direct = model.direct(z, a)

        planned, tail, predicted = (
            model.imagined(z, a)
        )

        q_loss = F.smooth_l1_loss(
            direct, actual, beta=.25
        )

        plan_loss = F.smooth_l1_loss(
            planned, actual, beta=.25
        )

        imagined_value_loss = (
            F.smooth_l1_loss(
                tail, tail_target, beta=.25
            )
        )

        reward_loss = v2.reward_loss(
            model.base, z, a, d, ids
        )

        valid = d["dynamics_valid"][ids]

        zero = predicted.sum() * 0.

        consistency = zero
        physical = zero
        observed_value_loss = zero

        if valid.any():

            vid = ids[valid]

            consistency = F.mse_loss(
                predicted[valid],
                ys[vid],
            )

            physical = tr.physical_loss(
                model.base,
                predicted[valid],
                d["y"][vid],
                d["z"][vid],
            )

            # Crucial grounding:
            # train V on actual successor beliefs,
            # not solely on imagined representations.
            observed_value_loss = (
                F.smooth_l1_loss(
                    model.value(ys[vid]),
                    targets["tail"][vid],
                    beta=.25,
                )
            )

        i, j = sample_pairs(
            groups, pair_rng
        )

        pi = model.imagined(
            zs[i], d["a"][i]
        )[0]

        pj = model.imagined(
            zs[j], d["a"][j]
        )[0]

        qi = model.direct(
            zs[i], d["a"][i]
        )

        qj = model.direct(
            zs[j], d["a"][j]
        )

        delta = (
            targets["total"][j]
            - targets["total"][i]
        )

        pair_plan = F.smooth_l1_loss(
            pj - pi, delta, beta=.25
        )

        pair_direct = F.smooth_l1_loss(
            qj - qi, delta, beta=.25
        )

        loss = (
            q_loss
            + plan_loss
            + imagined_value_loss
            + observed_value_loss
            + reward_loss
            + consistency
            + .5 * physical
            + pair_plan
            + pair_direct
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
            direct=float(q_loss.detach()),
            planning=float(plan_loss.detach()),
            imagined_value=float(
                imagined_value_loss.detach()
            ),
            observed_value=float(
                observed_value_loss.detach()
            ),
            reward=float(reward_loss.detach()),
            consistency=float(
                consistency.detach()
            ),
            physical=float(physical.detach()),
            paired_plan=float(
                pair_plan.detach()
            ),
            paired_direct=float(
                pair_direct.detach()
            ),
        ))

        if step % 100 == 0:

            print(
                "[TRAIN]", arm, step,
                json.dumps({
                    k: float(np.mean([
                        h[k]
                        for h in history[-100:]
                    ]))
                    for k in history[-1]
                }),
                flush=True,
            )

    model.eval().requires_grad_(False)

    for k, t in base.state_dict().items():

        if not k.startswith((
            "dynamics.",
            "reward.",
            "physical.",
        )):

            assert torch.equal(
                t,
                model.base.state_dict()[k],
            ), k

    print(
        "[PASS] Inherited encoder and V4 critic unchanged"
    )

    return model, history


class AfterstatePlanner(pl.Planner):

    def __init__(self, model, base, d, zs, ys):

        self.model = model
        self.base = base
        self.d = d
        self.zs = zs
        self.ys = ys
        self.calls = {}

    @torch.no_grad()
    def score(
        self, i, mode,
        reference, child=False,
    ):

        z = self.zs[i:i+1]
        a = self.d["a"][i:i+1]

        self.bump("queries")

        if mode == "frozen_v4":

            return float(
                v4.utility(
                    self.base, z, a
                )[0]
            )

        # Same root/child horizon convention
        # as our previous V4 experiments.
        if mode == "direct" or child:

            return float(
                self.model.direct(z, a)[0, 0]
            )

        observed = None
        ref = None

        if mode == "masked":

            ref = torch.full_like(
                a, int(reference)
            )

        elif mode == "observed":

            if self.d["dynamics_valid"][i]:

                observed = self.ys[i:i+1]

                self.bump(
                    "observed_expansions"
                )

            else:

                # No available observed successor:
                # use exactly the same imagined path.
                self.bump(
                    "observed_unavailable"
                )

        self.bump("imagined_expansions")

        score = self.model.imagined(
            z, a,
            reference=ref,
            observed=observed,
        )[0]

        value = float(score[0, 0])

        assert np.isfinite(value)

        return value


@torch.no_grad()
def validation(
    model, d, targets, zs, ys
):

    ids = d["val_ids"]

    z = zs[ids]
    a = d["a"][ids]

    direct = model.direct(z, a)

    score, tail, predicted = (
        model.imagined(z, a)
    )

    valid = d["dynamics_valid"][ids]
    vid = ids[valid]

    observed_tail = model.value(
        ys[vid]
    )

    observed_score = model.imagined(
        zs[vid],
        d["a"][vid],
        observed=ys[vid],
    )[0]

    report = dict(
        direct_utility_mae=float(
            (direct[:, 0] -
             targets["total"][ids, 0])
            .abs().mean()
        ),
        imagined_utility_mae=float(
            (score[:, 0] -
             targets["total"][ids, 0])
            .abs().mean()
        ),
        imagined_observed_tail_gap=float(
            (tail[valid] - observed_tail)
            .abs().mean()
        ),
        observed_tail_mae=float(
            (observed_tail -
             targets["tail"][vid])
            .abs().mean()
        ),
        imagined_tail_mae=float(
            (tail[valid] -
             targets["tail"][vid])
            .abs().mean()
        ),
        successor_latent_mse=float(
            F.mse_loss(
                predicted[valid],
                ys[vid],
            )
        ),
        matched_observed_utility_mae=float(
            (observed_score[:, 0] -
             targets["total"][vid, 0])
            .abs().mean()
        ),
        matched_imagined_utility_mae=float(
            (score[valid, 0] -
             targets["total"][vid, 0])
            .abs().mean()
        ),
    )

    return report


@torch.no_grad()
def ranking(planner, groups, mode):

    report = {}

    for kind in (
        "all", "root", "child"
    ):

        correct = wrong = ties = 0
        regrets = []

        for group in groups:

            if (
                kind != "all"
                and group["kind"] != kind
            ):
                continue

            ids = list(
                map(int, group["ids"])
            )

            if not ids:
                continue

            # Common reference for all actions.
            reference = int(
                planner.d["a"][ids[0]]
            )

            scores = np.asarray([
                planner.score(
                    i, mode, reference,
                    child=(
                        group["kind"] == "child"
                    ),
                )
                for i in ids
            ])

            truth = np.asarray(
                group["utility"]
            )

            lookup = dict(
                zip(ids, scores)
            )

            regrets.append(float(
                truth.max()
                - truth[np.argmax(scores)]
            ))

            for i, j, delta in group["pairs"]:

                if abs(delta) < 1e-8:
                    continue

                pred = (
                    lookup[int(j)]
                    - lookup[int(i)]
                )

                if abs(pred) < 1e-6:
                    ties += 1

                elif pred * delta > 0:
                    correct += 1

                else:
                    wrong += 1

        n = correct + wrong + ties

        report[kind] = dict(
            comparisons=n,
            accuracy=(
                (correct + .5 * ties)
                / max(n, 1)
            ),
            regret=float(np.mean(regrets))
                if regrets else None,
        )

    return report



def unpack_groups(result):

    groups, informative, report = result

    required = {
        "ids", "utility", "kind", "pairs"
    }

    assert isinstance(groups, list)
    assert isinstance(informative, list)
    assert isinstance(report, dict)

    assert len(groups) == report["matched_groups"]
    assert len(informative) == report["informative_groups"]

    assert all(
        isinstance(g, dict)
        and required.issubset(g)
        for g in groups
    )

    assert all(
        g in groups for g in informative
    )

    print(
        "[PASS GROUP INTERFACE]",
        len(groups),
        "matched groups;",
        len(informative),
        "informative groups",
        flush=True,
    )

    # Preserve V5's intended use of all groups,
    # including equal-outcome action pairs.
    return groups



def main():

    assert not RESULT.exists()

    torch.set_num_threads(2)

    source_hashes = dict(
        read(
            v4.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for path in (
        Path(__file__),
        Path(pl.__file__),
        Path(tr.__file__),
        Path(v2.__file__),
        Path(v4.__file__),
        Path(lp.__file__),
        OUT / "replay.npz",
        OUT / "evaluation_trees.json",
        v4.RESULT / "paired.pt",
        v4.RESULT / "protocol.json",
    ):

        source_hashes[str(path)] = sha(path)

    verify(source_hashes)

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

    assert not train_seeds & val_seeds

    train_groups = unpack_groups(
        v4.build_groups(d, trees, train_seeds)
    )

    val_groups = unpack_groups(
        v4.build_groups(d, trees, val_seeds)
    )

    train_groups = [
        g for g in train_groups
        if len(g["pairs"])
    ]

    assert train_groups
    assert val_groups

    targets = build_targets(d, trees)

    base = lp.load_paired()

    zs, ys = encode_all(base, d)

    assert zs.shape[-1] == 128

    RESULT.mkdir(parents=True)

    protocol = dict(
        source_hashes=source_hashes,
        seed=SEED,
        updates=UPDATES,
        batch=BATCH,
        pair_batch=PAIR_BATCH,
        learning_rate=LR,
        arms=list(ARMS),
        train_seeds=sorted(train_seeds),
        validation_seeds=sorted(val_seeds),
        candidate_gate=False,
        direct_q_blending=False,
        encoder_frozen=True,
        validation_is_development=True,
        simulator=False,
    )

    dump(
        RESULT / "protocol.json",
        protocol,
    )

    results = dict(
        complete=False,
        targets=targets["report"],
        arms={},
    )

    for arm in ARMS:

        print(
            "\n========== ARM",
            arm, "=========="
        )

        model, history = train_arm(
            arm, base, d, targets,
            zs, ys, train_groups,
        )

        path = RESULT / f"{arm}.pt"

        torch.save(dict(
            model=model.state_dict(),
            arm=arm,
            protocol_sha256=sha(
                RESULT / "protocol.json"
            ),
        ), path)

        dump(
            RESULT / f"{arm}_history.json",
            history,
        )

        metrics = validation(
            model, d, targets, zs, ys
        )

        print(
            "[VALIDATION]", arm,
            json.dumps(metrics)
        )

        planner = AfterstatePlanner(
            model, base, d, zs, ys
        )

        methods = {}
        ranks = {}

        for mode in MODES:

            if arm == "blind" and mode == "masked":
                continue

            ranks[mode] = ranking(
                planner, val_groups, mode
            )

            print(
                "[RANKING]", arm, mode,
                json.dumps(ranks[mode])
            )

            result = pl.evaluate(
                planner, mode
            )

            methods[mode] = result

            print(
                "[PLANNING]", arm, mode,
                json.dumps({
                    k: v
                    for k, v in result.items()
                    if k != "decisions"
                }),
            )

        comparisons = {}

        for a, b in (
            ("imagined", "direct"),
            ("imagined", "masked"),
            ("observed", "imagined"),
            ("imagined", "frozen_v4"),
        ):

            if a not in methods or b not in methods:
                continue

            key = f"{a}_vs_{b}"

            comparisons[key] = pl.compare(
                methods[a], methods[b]
            )

            print(
                "[PAIRED]", arm, key,
                json.dumps(comparisons[key])
            )

        results["arms"][arm] = dict(
            checkpoint=str(path),
            validation=metrics,
            ranking=ranks,
            methods=methods,
            comparisons=comparisons,
        )

        dump(
            RESULT / "results.json",
            results,
        )

        verify(source_hashes)

    conditioned = results["arms"][
        "conditioned"
    ]["methods"]

    blind = results["arms"][
        "blind"
    ]["methods"]

    comparison = pl.compare(
        conditioned["imagined"],
        blind["imagined"],
    )

    results["conditioned_vs_blind"] = comparison

    print(
        "\n========== TRAINED DYNAMICS ABLATION =========="
    )

    print(json.dumps(
        comparison, indent=2
    ))

    print("\n========== FINAL TABLE ==========")

    for arm, data in results["arms"].items():

        print(
            "[VALIDATION]", arm,
            json.dumps(data["validation"])
        )

        for mode, r in data["methods"].items():

            print(
                "[SUMMARY]", arm, mode,
                "peak", r["peak"],
                "final", r["final"],
                "four_peak", r["four_peak"],
                "four_final", r["four_final"],
            )

    verify(source_hashes)

    results["complete"] = True

    dump(
        RESULT / "results.json",
        results,
    )

    print("[PASS] V5 experiment complete")
    print("[PASS] Candidate-free latent planning")
    print("[PASS] Independently trained blind dynamics")
    print("[PASS] Equal training budgets")
    print("[PASS] Existing checkpoints unchanged")
    print("[PASS] Existing datasets unchanged")


if __name__ == "__main__":
    main()
