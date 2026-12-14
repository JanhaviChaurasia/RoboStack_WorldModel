import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train as tr
from . import planner as pl
from . import train_imagination_v2 as v2

from .dataset import (
    OUT, read, dump, sha, verify
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/graph_value_v3"
)

SEED = 20261213
UPDATES = 600
BATCH = 64
LR = 1e-4
TAU = .01

MODES = (
    "joint_d0",
    "joint_d1",
    "masked_d1",
    "matched_predicted",
    "matched_masked",
    "matched_observed",
)


def build_exact_returns(d):
    """
    Compute all reachable peak/final pairs
    through terminal-grounded recorded edges.

    This is exact for the recorded graph,
    not the full physical environment.
    """

    n = len(d["x"])
    local = d["peak"].tolist()
    terminal = d["terminal"].tolist()
    final = d["terminal_final"].tolist()
    edges = d["next_ids"].tolist()
    seeds = d["seeds"].tolist()

    cache = {}
    visiting = set()

    def solve(i):
        if i in cache:
            return cache[i]

        assert i not in visiting, (
            "Cycle in finite-horizon graph", i
        )

        visiting.add(i)

        if terminal[i]:

            assert 0 <= final[i] <= local[i] <= 4

            result = {
                (local[i], final[i])
            }

        else:
            result = set()

            for j in edges[i]:

                if j < 0:
                    continue

                assert seeds[i] == seeds[j]

                assert torch.equal(
                    d["y"][i], d["x"][j]
                )

                assert torch.equal(
                    d["z"][i], d["g"][j]
                )

                for p, f in solve(j):
                    result.add((
                        max(local[i], p), f
                    ))

        visiting.remove(i)

        cache[i] = frozenset(result)

        return cache[i]

    targets = torch.zeros(
        n, 2, 5, dtype=torch.float32
    )

    known = torch.zeros(
        n, dtype=torch.bool
    )

    values = torch.full(
        (n, 2), -1., dtype=torch.float32
    )

    for i in range(n):

        reachable = solve(i)

        if not reachable:
            continue

        # Match the existing planner utility.
        # Break exact utility ties by peak.
        p, f = max(
            reachable,
            key=lambda x: (
                x[0] + .25 * x[1],
                x[0],
                x[1],
            ),
        )

        known[i] = True

        values[i] = torch.tensor([
            p, f
        ]).float()

        targets[i, 0, p] = 1.
        targets[i, 1, f] = 1.

    assert torch.equal(
        known, d["td_valid"]
    )

    def stats(ids):
        good = ids[known[ids]]

        return dict(
            records=len(ids),
            grounded=len(good),
            grounded_fraction=(
                len(good) / len(ids)
            ),
            mean_graph_peak=float(
                values[good, 0].mean()
            ),
            mean_graph_final=float(
                values[good, 1].mean()
            ),
            multiple_reachable_returns=sum(
                len(cache[int(i)]) > 1
                for i in good
            ),
        )

    summary = dict(
        train=stats(d["train_ids"]),
        validation=stats(d["val_ids"]),
    )

    print("\n========== EXACT RETURN GRAPH ==========")
    print(json.dumps(summary, indent=2))

    return targets, known, values, summary


def load_corrected():
    path = v2.RESULT / "corrected_td.pt"

    ck = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert ck["arm"] == "corrected_td"

    assert ck["protocol_sha256"] == sha(
        v2.RESULT / "protocol.json"
    )

    model = pl.ContactTDModel()

    model.load_state_dict(
        ck["model"], strict=True
    )

    model.eval().requires_grad_(False)

    return model


@torch.no_grad()
def graph_prediction_error(
    model, d, latents, known, values
):
    ids = d["val_ids"]
    ids = ids[known[ids]]

    p = model.q(
        latents[ids],
        d["a"][ids],
    ).softmax(-1).mean(1)

    q = tr.expected(p)

    error = (
        q - values[ids]
    ).abs().mean(0)

    return dict(
        grounded_records=len(ids),
        graph_peak_mae=float(error[0]),
        graph_final_mae=float(error[1]),
    )


@torch.no_grad()
def graph_ranking(
    model, d, latents, known, values
):
    ids = d["val_ids"].tolist()

    groups = {}

    for i in ids:
        if not known[i]:
            continue

        key = (
            int(d["seeds"][i]),
            d["x"][i].numpy().tobytes(),
            d["g"][i].numpy().tobytes(),
        )

        groups.setdefault(key, []).append(i)

    q = tr.expected(
        model.q(
            latents, d["a"]
        ).softmax(-1).mean(1)
    )

    predicted = q[:, 0] + .25 * q[:, 1]

    actual = (
        values[:, 0]
        + .25 * values[:, 1]
    )

    correct = wrong = ties = 0

    for group in groups.values():

        for pos, i in enumerate(group):
            for j in group[pos+1:]:

                if d["a"][i] == d["a"][j]:
                    continue

                dy = float(
                    actual[i] - actual[j]
                )

                if abs(dy) < 1e-8:
                    continue

                dp = float(
                    predicted[i] - predicted[j]
                )

                if abs(dp) < 1e-6:
                    ties += 1

                elif dp * dy > 0:
                    correct += 1

                else:
                    wrong += 1

    total = correct + wrong + ties

    return dict(
        correct=correct,
        wrong=wrong,
        predicted_ties=ties,
        comparisons=total,
        accuracy=(
            (correct + .5 * ties)
            / max(1, total)
        ),
    )


class GraphOracle(v2.MatchedPlanner):
    """
    Privileged diagnostic.

    Uses exact recorded graph returns when
    available. Falls back to the frozen
    critic for ungrounded records.
    """

    def __init__(
        self, *args, known, values, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.known = known
        self.values = values

    @torch.no_grad()
    def score(
        self, i, mode, reference,
        child=False,
    ):
        if self.known[i]:

            self.bump("exact_graph_queries")

            p, f = self.values[i]

            return float(p + .25 * f)

        self.bump("ungrounded_fallback")

        return super().score(
            i, "joint_d0", reference,
            child=child,
        )


def train_critic(
    base, d, latents, targets, arm
):
    torch.manual_seed(SEED)

    rng = np.random.default_rng(SEED)

    model = copy.deepcopy(base)

    model.requires_grad_(False)

    model.critics.requires_grad_(True)
    model.critics.train()

    target = copy.deepcopy(model)

    target.eval().requires_grad_(False)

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

        if arm == "continued_td":

            yt, valid = tr.td_targets(
                target, d, batch
            )

            assert valid.all()

        elif arm == "exact_graph":

            yt = targets[batch]

        else:
            raise ValueError(arm)

        q = model.q(
            latents[batch],
            d["a"][batch],
        )

        loss = tr.cross_entropy_soft(
            q,
            yt[:, None].expand_as(q),
        )

        assert torch.isfinite(loss)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.critics.parameters(), 5.
        )

        optimizer.step()

        with torch.no_grad():

            for p, t in zip(
                model.critics.parameters(),
                target.critics.parameters(),
            ):
                t.lerp_(p, TAU)

        history.append(
            float(loss.detach())
        )

        if step % 100 == 0:

            print(
                "[TRAIN]", arm, step,
                "loss",
                float(np.mean(history[-100:])),
            )

    model.eval().requires_grad_(False)

    for name, tensor in (
        model.state_dict().items()
    ):
        if not name.startswith("critics."):

            assert torch.equal(
                tensor,
                base.state_dict()[name],
            ), name

    print(
        "[PASS] Encoder, dynamics and reward "
        "exactly unchanged", arm
    )

    return model


def evaluate_arm(
    name, model, critic, head,
    d, support, supported,
    latents, known, values,
):
    errors = graph_prediction_error(
        model, d, latents, known, values
    )

    ranking = graph_ranking(
        model, d, latents, known, values
    )

    print(
        "[GRAPH ERROR]", name,
        json.dumps(errors)
    )

    print(
        "[GRAPH RANKING]", name,
        json.dumps(ranking)
    )

    planner = v2.MatchedPlanner(
        model, critic, head,
        d, support, supported,
    )

    methods = {}

    for mode in MODES:

        result = pl.evaluate(
            planner, mode
        )

        methods[mode] = result

        print(
            "[PLANNING]", name, mode,
            json.dumps({
                k: v
                for k, v in result.items()
                if k != "decisions"
            })
        )

    return dict(
        errors=errors,
        ranking=ranking,
        methods=methods,
    )


def main():
    torch.set_num_threads(2)

    assert not RESULT.exists()

    v2_results = read(
        v2.RESULT / "results.json"
    )

    assert v2_results["complete"]

    hashes = dict(
        read(
            v2.RESULT / "protocol.json"
        )["source_hashes"]
    )

    for folder in (
        OUT, pl.RESULT, v2.RESULT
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

        closure = v2.close_replay_graph(d)

        labels, support, supported = (
            pl.prepare_support(d)
        )

        targets, known, values, graph = (
            build_exact_returns(d)
        )

        base = load_corrected()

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

        # Graph upper-bound diagnostic.
        # Not a deployable planner.
        oracle = GraphOracle(
            base, critic, head,
            d, support, supported,
            known=known,
            values=values,
        )

        graph_oracle = pl.evaluate(
            oracle, "graph_oracle"
        )

        print(
            "\n========== GRAPH ORACLE =========="
        )

        print(json.dumps({
            k: v
            for k, v in graph_oracle.items()
            if k != "decisions"
        }, indent=2))

        RESULT.mkdir(
            parents=True, exist_ok=False
        )

        dump(
            RESULT / "protocol.json",
            dict(
                seed=SEED,
                updates=UPDATES,
                batch=BATCH,
                lr=LR,
                initialization=(
                    "V2 corrected_td"
                ),
                training="critic_heads_only",
                utility="peak + .25 * final",
                terminal_reachable_only=True,
                simulation=False,
                source_hashes=hashes,
            )
        )

        results = dict(
            complete=False,
            closure=closure,
            graph=graph,
            graph_oracle=graph_oracle,
            arms={},
        )

        for name in (
            "frozen_corrected",
            "continued_td",
            "exact_graph",
        ):
            print(
                "\n========== ARM",
                name, "=========="
            )

            if name == "frozen_corrected":
                model = base

            else:
                model = train_critic(
                    base, d, latents,
                    targets, name,
                )

                torch.save(
                    dict(
                        model=model.state_dict(),
                        arm=name,
                        protocol_sha256=sha(
                            RESULT /
                            "protocol.json"
                        ),
                    ),
                    RESULT / f"{name}.pt",
                )

            r = evaluate_arm(
                name, model, critic, head,
                d, support, supported,
                latents, known, values,
            )

            results["arms"][name] = r

            dump(
                RESULT / "results.json",
                results,
            )

        frozen = results["arms"][
            "frozen_corrected"
        ]["methods"]

        old = v2_results["arms"][
            "corrected_td"
        ]["methods"]

        for mode in MODES:

            for key in ("peak", "final"):

                assert np.isclose(
                    frozen[mode][key],
                    old[mode][key],
                ), (
                    "V2 reproduction failed",
                    mode, key,
                )

        print(
            "[PASS] Frozen V2 reproduced"
        )

        comparisons = {}

        for mode in MODES:

            a = results["arms"][
                "exact_graph"
            ]["methods"][mode]

            b = results["arms"][
                "continued_td"
            ]["methods"][mode]

            comparisons[mode] = pl.compare(
                a, b
            )

            print(
                "[EXACT GRAPH VS TD]", mode,
                json.dumps(comparisons[mode]),
            )

        results["comparisons"] = comparisons
        results["complete"] = True

        dump(
            RESULT / "results.json",
            results,
        )

        print("\n========== FINAL TABLE ==========")

        for name, r in results["arms"].items():

            print(
                "[ERROR]", name,
                json.dumps(r["errors"])
            )

            print(
                "[RANK]", name,
                json.dumps(r["ranking"])
            )

            for mode, m in r["methods"].items():

                print(
                    "[SUMMARY]", name, mode,
                    "peak", m["peak"],
                    "final", m["final"],
                )

        print(
            "[GRAPH ORACLE]",
            graph_oracle["peak"],
            graph_oracle["final"],
            graph_oracle["rollout_calls"],
        )

        print("[PASS] Experiment complete")
        print("[PASS] No simulator collection")
        print("[PASS] Independent V3 results")

    finally:
        verify(hashes)

        print("[PASS] All previous results unchanged")
        print("[PASS] Inherited checkpoints unchanged")
        print("[PASS] Existing datasets unchanged")


if __name__ == "__main__":
    main()
