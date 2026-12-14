"""Hierarchical ContactWM belief-space planning.

Frozen model composition:
  compact1: continuous dynamics and physical outcomes
  relational: distribution over ordered assembly chains

Exact marginalization from 65 ordered chains to 16
membership sets, because the frozen compact model
does not explicitly consume directed support graphs.

Development-only, out-of-fold archived evaluation.
No simulator, training, or protected evaluation scenes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import hrwm_probabilistic_v1 as p
from . import hrwm_relational_global_v1 as rel

v = p.v

BASE = v.ROOT / "hrwm_probabilistic_v1"
REL = v.ROOT / "hrwm_relational_global_v1"

ORIGINAL_SCORES = p.scores

MODES = (
    "frozen",
    "relational",
    "hybrid_mean",
    "hybrid_fixed",
    "hybrid_adaptive",
)

HYBRID = MODES[2:]

# Exact finite membership hypothesis space.
SETS = np.asarray([
    [(mask >> i) & 1 for i in range(4)]
    for mask in range(16)
], dtype=np.float32)

CHAIN_TO_SET = np.asarray([
    sum(1 << i for i in chain)
    for chain in rel.CHAINS
], dtype=np.int64)

assert len(CHAIN_TO_SET) == 65

VALUES = np.arange(5, dtype=np.float64)


def membership_distribution(chain_prob):

    chain_prob = np.asarray(
        chain_prob, dtype=np.float64
    )

    assert chain_prob.shape == (65,)
    assert np.isfinite(chain_prob).all()
    assert (chain_prob >= 0).all()

    prob = np.bincount(
        CHAIN_TO_SET,
        weights=chain_prob,
        minlength=16,
    )

    assert abs(prob.sum()-1) < 1e-5

    prob /= prob.sum()

    # Verify that marginalization preserves membership.
    np.testing.assert_allclose(
        prob @ SETS,
        chain_prob @ rel.MEMBERS,
        atol=1e-6,
    )

    return prob


def sha(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024*1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load_models(fold, dev):

    compact = p.Model("compact1")

    ck = torch.load(
        BASE / f"fold{fold}_compact1.pt",
        map_location="cpu",
        weights_only=True,
    )

    compact.load_state_dict(
        ck["state_dict"], strict=True
    )

    relational = rel.RelationalModel()

    ck = torch.load(
        REL / f"fold{fold}_relational.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert ck["fold"] == fold

    relational.load_state_dict(
        ck["state_dict"], strict=True
    )

    compact = compact.to(dev).eval()
    relational = relational.to(dev).eval()

    for m in (compact, relational):
        for param in m.parameters():
            param.requires_grad_(False)

    return compact, relational


@torch.no_grad()
def batched_predict(m, x, g, r, u, a, dev):

    def f(z):
        return torch.as_tensor(
            z, dtype=torch.float32, device=dev
        )

    a = torch.as_tensor(
        a, dtype=torch.long, device=dev
    )

    o = m(f(x), f(g), f(r), f(u), a)

    assert m.k == 1

    result = {
        "peak": o["peak"][:, 0].softmax(-1),
        "count": o["count"][:, 0].softmax(-1),
        "duration": o["duration"][:, 0],
    }

    return {
        k: z.cpu().numpy()
        for k, z in result.items()
    }


def valid_continuations(y, z):

    # Same planner interface as inherited compact D2.
    # Remove impossible fallback choices consistently
    # from every hybrid arm.

    aa = v.next_targets(y, z)

    return [
        int(i) for i in aa
        if y[i, 12] < .5
        and y[i, 16] >= .5
        and y[i, 15] <= .625
    ]


def condition_state(y, members):

    # Keep inherited continuous successor dynamics.
    # Replace only assembly membership.
    #
    # This is a belief-conditioning approximation;
    # not a hypothesis-specific physical rollout.

    yy = y.copy()

    yy[:, 12] = members

    return yy


def continuation_matrix(
    compact, y, z, r, u,
    parent_peak, parent_count, parent_duration,
    prefix, hypotheses, dev,
):

    # Each row: successor membership hypothesis.
    # Each column: next manipulation target.
    #
    # A fifth action means no further manipulation
    # in this two-step planning approximation.

    stop = float(p.value(
        parent_peak,
        parent_count,
        parent_duration,
        prefix,
    ))

    matrix = np.full(
        (len(hypotheses), 5),
        stop,
        dtype=np.float64,
    )

    available = np.zeros(
        (len(hypotheses), 5),
        dtype=bool,
    )

    available[:, 4] = True

    xs, gs, rs, us, actions, indices = (
        [], [], [], [], [], []
    )

    for h, members in enumerate(hypotheses):

        yy = condition_state(y, members)

        aa = valid_continuations(yy, z)

        for a in aa:

            available[h, a] = True

            xs.append(yy)
            gs.append(z)
            rs.append(r)
            us.append(u)
            actions.append(a)
            indices.append((h, a))

    if actions:

        o = batched_predict(
            compact,
            np.stack(xs),
            np.stack(gs),
            np.stack(rs),
            np.stack(us),
            actions,
            dev,
        )

        vals = p.value(
            o["peak"],
            o["count"],
            parent_duration + o["duration"],
            prefix,
            parent_peak,
        )

        for (h, a), val in zip(indices, vals):
            matrix[h, a] = float(val)

    assert np.isfinite(matrix).all()

    return matrix, available


class Planner:

    def __init__(self, compact, relational, mode):

        self.compact = compact
        self.relational = relational
        self.mode = mode

        self.stats = {
            "root_calls": 0,
            "candidate_evaluations": 0,
            "entropy_sum": 0.,
            "adaptive_gap_sum": 0.,
            "mean_fixed_gap_sum": 0.,
            "mean_adaptive_gap_sum": 0.,
        }

    @torch.no_grad()
    def __call__(
        self, model, x, g, r, u,
        actions, dev, depth,
    ):

        if self.mode == "frozen":

            return ORIGINAL_SCORES(
                self.compact,
                x, g, r, u,
                actions, dev, depth,
            )

        if self.mode == "relational":

            return rel.scores(
                self.relational,
                x, g, r, u,
                actions, dev, depth,
            )

        assert self.mode in HYBRID

        # Preserve the same D1 feedback decision
        # across every hybrid method.

        if depth == 1:

            return ORIGINAL_SCORES(
                self.compact,
                x, g, r, u,
                actions, dev, depth,
            )

        assert depth == 2

        self.stats["root_calls"] += 1

        base = rel.predict(
            self.compact,
            x, g, r, u, actions, dev,
        )

        structured = rel.predict(
            self.relational,
            x, g, r, u, actions, dev,
        )

        prefix = float(x[:, 12].sum())

        result = []

        for j in range(len(actions)):

            y = base["y"][j, 0]
            z = base["z"][j, 0]

            rr = base["r"][j, 0]
            uu = base["u"][j, 0]

            peak = base["peak"][j, 0]
            count = base["count"][j, 0]
            duration = base["duration"][j, 0]

            prob = membership_distribution(
                structured["chain_prob"][j, 0]
            )

            mean_membership = prob @ SETS

            # Matched mean-state control.
            mean_matrix, mean_available = (
                continuation_matrix(
                    self.compact,
                    y, z, rr, uu,
                    peak, count, duration,
                    prefix,
                    mean_membership[None],
                    dev,
                )
            )

            mean_value = float(
                mean_matrix[0, mean_available[0]].max()
            )

            # Preserve all nonzero hypotheses.
            # There is no top-K selection or truncation.
            matrix, available = continuation_matrix(
                self.compact,
                y, z, rr, uu,
                peak, count, duration,
                prefix,
                SETS,
                dev,
            )

            # Fixed continuation:
            # A target which is unavailable in a
            # hypothesis receives the stop fallback.
            #
            # This is a conservative execution model
            # for a shared proposed action, not a
            # guarantee of actual closed-loop value.

            fixed_values = prob @ matrix

            fixed_value = float(fixed_values.max())

            # Adaptive continuation:
            # Assume the next observation distinguishes
            # the relevant membership hypothesis.

            feasible = np.where(
                available, matrix, -np.inf
            )

            adaptive_value = float(
                prob @ feasible.max(axis=1)
            )

            assert (
                adaptive_value + 1e-7 >= fixed_value
            ), (adaptive_value, fixed_value)

            entropy = float(
                -np.sum(
                    prob * np.log(
                        prob.clip(1e-12)
                    )
                )
            )

            self.stats["candidate_evaluations"] += 1

            self.stats["entropy_sum"] += entropy

            self.stats["adaptive_gap_sum"] += (
                adaptive_value-fixed_value
            )

            self.stats["mean_fixed_gap_sum"] += (
                fixed_value-mean_value
            )

            self.stats["mean_adaptive_gap_sum"] += (
                adaptive_value-mean_value
            )

            values = {
                "hybrid_mean": mean_value,
                "hybrid_fixed": fixed_value,
                "hybrid_adaptive": adaptive_value,
            }

            result.append(values[self.mode])

        return result


@torch.no_grad()
def archived_choose(
    compact, relational,
    mode, records, extra, tree, dev,
):

    planner = Planner(
        compact, relational, mode
    )

    original = p.scores
    p.scores = planner

    try:

        model = (
            relational
            if mode == "relational"
            else compact
        )

        result = p.choose(
            model,
            records,
            extra,
            tree,
            dev,
            depth=2,
        )

    finally:
        p.scores = original

    result["planner_stats"] = planner.stats

    return result


def compare(rows, mode, against):

    result = v.metrics(rows, mode, against)

    dp = np.asarray([
        r[mode]["peak"]-r[against]["peak"]
        for r in rows
    ])

    df = np.asarray([
        r[mode]["final"]-r[against]["final"]
        for r in rows
    ])

    result.update({
        "peak_wins": int((dp > 0).sum()),
        "peak_losses": int((dp < 0).sum()),
        "final_wins": int((df > 0).sum()),
        "final_losses": int((df < 0).sum()),
        "four_box_final": int(sum(
            r[mode]["final"] == 4
            for r in rows
        )),
    })

    if against != "nominal":

        result["root_changes"] = int(sum(
            r[mode]["choice"][0]
            != r[against]["choice"][0]
            for r in rows
        ))

        result["sequence_changes"] = int(sum(
            r[mode]["choice"]
            != r[against]["choice"]
            for r in rows
        ))

    return result


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--device", default="cpu"
    )

    ap.add_argument(
        "--out", type=Path, required=True
    )

    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_num_threads(2)

    base_proto = v.read(BASE/"protocol.json")
    rel_proto = v.read(REL/"protocol.json")

    folds = base_proto["folds"]

    assert folds == rel_proto["folds"]

    records, trees, seq, pairs, seeds = v.load()

    assert sorted(sum(folds, [])) == sorted(seeds)

    assert base_proto["source_index_sha256"] == (
        v.sha(v.DATA/"branch_index.json")
    )

    assert len(seeds) == 46

    cfg = v.read(v.CFG)
    orig = v.read(v.PROTO)

    assert not set(seeds).intersection(
        cfg["macro_validation"]
    )

    assert not set(seeds).intersection(
        orig["reserved_seeds"]
    )

    old = {
        int(r["seed"]): r
        for r in v.read(BASE/"rows.json")
    }

    relational_rows = {
        int(r["seed"]): r
        for r in v.read(REL/"rows.json")
    }

    assert set(old) == set(seeds)
    assert set(relational_rows) == set(seeds)

    protected_paths = [
        Path(p.__file__),
        Path(v.__file__),
        Path(rel.__file__),
        v.DATA/"branch_index.json",
        BASE/"protocol.json",
        BASE/"rows.json",
        BASE/"summary.json",
        REL/"protocol.json",
        REL/"rows.json",
        REL/"summary.json",
    ]

    for f in range(len(folds)):

        protected_paths.extend([
            BASE/f"fold{f}_compact1.pt",
            REL/f"fold{f}_relational.pt",
            REL/f"fold{f}_continued.pt",
        ])

    protected = {
        path: sha(path)
        for path in protected_paths
    }

    args.out.mkdir(
        parents=True, exist_ok=False
    )

    v.dump(args.out/"protocol.json", {
        "folds": folds,
        "modes": list(MODES),
        "ordered_chains": 65,
        "membership_hypotheses": 16,
        "hypothesis_truncation": False,
        "continuous_successor": "frozen_compact",
        "assembly_distribution": "relational",
        "physical_outcome": "frozen_compact",
        "depth": 2,
        "second_decision": "frozen_compact_d1",
        "stop_fallback": True,
        "candidate_rule": (
            "original_next_targets_with_"
            "membership_queue_retry_filter"
        ),
        "development_only": True,
        "training": False,
        "simulator": False,
        "source_hashes": {
            str(k): z
            for k, z in protected.items()
        },
        "script_sha256": sha(Path(__file__)),
    })

    extra = {
        "r": torch.zeros(
            len(records), 4, p.R, device=dev
        ),
        "u": torch.zeros(
            len(records), p.U, device=dev
        ),
    }

    rows = []

    for fold, held in enumerate(folds):

        compact, relational = load_models(
            fold, dev
        )

        print(
            "\n========== FOLD",
            fold,
            "==========",
            flush=True,
        )

        for seed in held:

            row = {
                "seed": seed,
                "fold": fold,
                "nominal": old[seed]["nominal"],
            }

            for mode in MODES:

                row[mode] = archived_choose(
                    compact,
                    relational,
                    mode,
                    records,
                    extra,
                    trees[seed],
                    dev,
                )

            # Reproduce both existing methods exactly.

            for name, ref in (
                (
                    "frozen",
                    old[seed]["compact1_d2"],
                ),
                (
                    "relational",
                    relational_rows[seed][
                        "relational_d2"
                    ],
                ),
            ):

                for k in (
                    "choice", "peak", "final"
                ):

                    assert row[name][k] == ref[k], (
                        seed, name, k,
                        row[name], ref,
                    )

                np.testing.assert_allclose(
                    row[name]["root_values"],
                    ref["root_values"],
                    atol=1e-5,
                    rtol=0,
                )

            # Fixed and adaptive must use identical
            # underlying root evaluations.

            fixed = np.asarray(
                row["hybrid_fixed"]["root_values"]
            )

            adaptive = np.asarray(
                row["hybrid_adaptive"]["root_values"]
            )

            assert np.all(
                adaptive + 1e-7 >= fixed
            )

            rows.append(row)

            print(
                "[SCENE]",
                json.dumps({
                    "seed": seed,
                    **{
                        mode: {
                            "peak": row[mode]["peak"],
                            "final": row[mode]["final"],
                            "choice": row[mode]["choice"],
                        }
                        for mode in MODES
                    },
                }),
                flush=True,
            )

        del compact, relational

        v.dump(
            args.out/"partial_rows.json",
            rows,
        )

        print("[PASS FOLD]", fold, flush=True)

    assert len(rows) == 46

    report = {
        mode: compare(rows, mode, "nominal")
        for mode in MODES
    }

    report["vs_frozen"] = {
        mode: compare(rows, mode, "frozen")
        for mode in MODES[1:]
    }

    report["hypothesis_contribution"] = {
        mode: compare(rows, mode, "hybrid_mean")
        for mode in (
            "hybrid_fixed",
            "hybrid_adaptive",
        )
    }

    report["adaptive_vs_fixed"] = compare(
        rows,
        "hybrid_adaptive",
        "hybrid_fixed",
    )

    sums = {}

    for row in rows:

        stats = row["hybrid_adaptive"][
            "planner_stats"
        ]

        for k, value in stats.items():
            sums[k] = sums.get(k, 0.) + value

    n = sums["candidate_evaluations"]

    assert n > 0

    report["belief_statistics"] = {
        "candidate_evaluations": int(n),
        "mean_membership_entropy": (
            sums["entropy_sum"]/n
        ),
        "mean_adaptive_minus_fixed_value": (
            sums["adaptive_gap_sum"]/n
        ),
        "mean_fixed_minus_mean_value": (
            sums["mean_fixed_gap_sum"]/n
        ),
        "mean_adaptive_minus_mean_value": (
            sums["mean_adaptive_gap_sum"]/n
        ),
    }

    changed = []

    for row in rows:

        if any(
            row[m]["choice"]
            != row["frozen"]["choice"]
            for m in HYBRID
        ):

            changed.append({
                "seed": row["seed"],
                **{
                    m: {
                        "choice": row[m]["choice"],
                        "peak": row[m]["peak"],
                        "final": row[m]["final"],
                        "root_values": row[m][
                            "root_values"
                        ],
                    }
                    for m in MODES
                },
            })

    report.update({
        "scenes": len(rows),
        "training": False,
        "simulator": False,
        "closed_loop_tested": False,
        "original_validation_opened": 0,
        "reserved_opened": 0,
    })

    for path, digest in protected.items():

        assert sha(path) == digest, path

    v.dump(args.out/"rows.json", rows)

    v.dump(
        args.out/"changed_scenes.json",
        changed,
    )

    v.dump(
        args.out/"summary.json",
        report,
    )

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("\n========== CHANGED DECISIONS ==========")

    for row in changed:
        print(json.dumps(row))

    print("[PASS] Frozen baseline reproduced")
    print("[PASS] Relational baseline reproduced")
    print("[PASS] Exact hypothesis marginalization")
    print("[PASS] Existing checkpoints unchanged")
    print("[PASS] No new training")
    print("[PASS] No simulator execution")
    print("[PASS] Protected scenes unopened")


if __name__ == "__main__":
    main()
