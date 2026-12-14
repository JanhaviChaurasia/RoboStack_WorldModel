"""Frozen ContactWM continuation-value learning.

Learn complete episode outcomes under an existing
continuation policy, NOT hindsight-optimal outcomes.

All evaluation is scene-wise out-of-fold.
No physical simulator execution.
No world-model weight modification.
"""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import hrwm_probabilistic_v1 as p

v = p.v
BASE = v.ROOT / "hrwm_probabilistic_v1"

MODES = ("direct", "wm", "augmented")

# Fixed regularization. No held-out-scene tuning.
RIDGE = 10.0


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load_model(fold):
    m = p.Model("compact1")

    ck = torch.load(
        BASE / f"fold{fold}_compact1.pt",
        map_location="cpu",
        weights_only=True,
    )

    m.load_state_dict(
        ck["state_dict"], strict=True
    )

    m.eval()

    for z in m.parameters():
        z.requires_grad_(False)

    return m


def inputs(record):
    return (
        record["x"],
        record["g"],
        np.zeros((4, p.R), np.float32),
        np.zeros(p.U, np.float32),
    )


@torch.no_grad()
def continuation(m, records, tree, root):
    """Choose the second action with frozen D1.

    The true observed successor is used at this
    subsequent decision boundary, as it would be
    during feedback deployment.

    No true successor is supplied to the root
    predictor or root value head.
    """

    children = sorted(
        s for r, s in tree if r == root
    )

    assert children

    child = children[0]

    if len(children) > 1:
        rows = [
            tree[root, s] for s in children
        ]

        actions = rows[0]["candidates"][1]

        assert actions == [
            row["targets"][1] for row in rows
        ]

        rec = records[rows[0]["ids"][1]]

        scores = p.scores(
            m, *inputs(rec),
            actions, "cpu", 1,
        )

        child = children[p.pick(scores)]

    row = tree[root, child]

    return {
        "choice": [root, child],
        "peak": int(row["peak"]),
        "final": int(row["final"]),
    }


@torch.no_grad()
def root_features(m, rec, actions):
    x, g, r, u = inputs(rec)

    captured = []

    def tap(module, args, result):
        captured.append(
            result.detach().cpu().numpy().copy()
        )

    handle = m.scene.register_forward_hook(tap)

    try:
        o = p.predict(
            m, x, g, r, u,
            actions, "cpu",
        )
    finally:
        handle.remove()

    assert len(captured) == 1
    scene = captured[0]

    assert scene.shape[0] == len(actions)
    assert m.k == 1

    direct, wm, augmented = [], [], []

    for j, action in enumerate(actions):
        a = np.eye(4)[action]

        # Observation-only state/action baseline.
        d = np.concatenate([
            x.reshape(-1),
            g.reshape(-1),
            a,
        ])

        # Learned action-conditioned representation.
        # No future observations or simulator truth.
        z = np.concatenate([
            scene[j].reshape(-1),
            o["y"][j, 0].reshape(-1),
            o["z"][j, 0].reshape(-1),
            o["peak"][j, 0].reshape(-1),
            o["count"][j, 0].reshape(-1),
            np.atleast_1d(o["duration"][j, 0]),
        ])

        direct.append(d)
        wm.append(z)
        augmented.append(np.concatenate([d, z]))

    result = {
        "direct": np.stack(direct),
        "wm": np.stack(wm),
        "augmented": np.stack(augmented),
    }

    assert all(
        np.isfinite(z).all()
        for z in result.values()
    )

    return result


@torch.no_grad()
def make_group(m, records, tree, seed):
    roots = sorted(
        r for r, s in tree if s == 0
    )

    rows = [tree[r, 0] for r in roots]

    actions = rows[0]["candidates"][0]

    assert actions == [
        row["targets"][0] for row in rows
    ]

    rec = records[rows[0]["ids"][0]]

    for row in rows:
        rr = records[row["ids"][0]]

        assert np.array_equal(
            rec["x"], rr["x"]
        )
        assert np.array_equal(
            rec["g"], rr["g"]
        )

    features = root_features(
        m, rec, actions
    )

    scores = p.scores(
        m, *inputs(rec),
        actions, "cpu", 2,
    )

    outcomes = [
        continuation(m, records, tree, root)
        for root in roots
    ]

    y = np.asarray([
        [z["peak"], z["final"]]
        for z in outcomes
    ], dtype=np.float64)

    assert len(y) == len(actions)

    return {
        "seed": int(seed),
        "roots": roots,
        "actions": actions,
        "features": features,
        "targets": y,
        "outcomes": outcomes,
        "frozen_scores": scores,
        "frozen": outcomes[p.pick(scores)],
    }


def fit(groups, mode):
    """Regularized continuation-value regression.

    Give each scene equal total training weight.

    Include within-scene action contrasts so that
    the fit learns action-dependent outcome changes,
    not merely scene difficulty.
    """

    x = np.concatenate([
        g["features"][mode]
        for g in groups
    ]).astype(np.float64)

    y = np.concatenate([
        g["targets"]
        for g in groups
    ])

    w = np.concatenate([
        np.full(
            len(g["targets"]),
            1. / len(g["targets"]),
        )
        for g in groups
    ])

    mu = np.average(x, axis=0, weights=w)

    sd = np.sqrt(np.average(
        (x-mu)**2,
        axis=0,
        weights=w,
    )).clip(.01)

    def normalize(a):
        return np.clip(
            (a-mu)/sd, -8., 8.
        )

    x = normalize(x)

    x = np.column_stack([
        x, np.ones(len(x))
    ])

    weighted_x = [
        x * np.sqrt(w[:, None])
    ]

    weighted_y = [
        y * np.sqrt(w[:, None])
    ]

    # Pairwise contrasts remove scene-level offsets.
    # The same coefficient vector must explain
    # individual outcomes and within-scene effects.

    for g in groups:
        gx = normalize(g["features"][mode])
        gy = g["targets"]
        n = len(gy)

        pairs = [
            (i, j)
            for i in range(n)
            for j in range(i+1, n)
        ]

        if not pairs:
            continue

        dx = np.stack([
            gx[i]-gx[j]
            for i, j in pairs
        ])

        dy = np.stack([
            gy[i]-gy[j]
            for i, j in pairs
        ])

        dx = np.column_stack([
            dx, np.zeros(len(dx))
        ])

        weight = np.sqrt(1./len(pairs))

        weighted_x.append(dx*weight)
        weighted_y.append(dy*weight)

    X = np.concatenate(weighted_x)
    Y = np.concatenate(weighted_y)

    regularizer = np.eye(X.shape[1])*RIDGE
    regularizer[-1, -1] = 0.

    beta = np.linalg.solve(
        X.T @ X + regularizer,
        X.T @ Y,
    )

    assert np.isfinite(beta).all()

    return {
        "mu": mu,
        "sd": sd,
        "beta": beta,
    }


def predict_value(head, features):
    x = np.clip(
        (features-head["mu"])/head["sd"],
        -8., 8.,
    )

    x = np.column_stack([
        x, np.ones(len(x))
    ])

    return np.clip(
        x @ head["beta"], 0., 4.
    )


def utility(y):
    # Preserve the existing priority on peak boxes.
    # Final count is secondary.
    return y[:, 0] + .1*y[:, 1]


def diagnostics(pred, target):
    err = np.abs(pred-target)

    yp = utility(pred)
    yt = utility(target)

    ranks = []
    effect_error = []
    zero_error = []

    for i in range(len(target)):
        for j in range(i+1, len(target)):
            actual = yt[i]-yt[j]
            imagined = yp[i]-yp[j]

            effect_error.append(
                abs(actual-imagined)
            )
            zero_error.append(abs(actual))

            if abs(actual) > 1e-6:
                ranks.append(
                    .5 if abs(imagined) <= 1e-6
                    else float(
                        actual*imagined > 0
                    )
                )

    return {
        "peak_mae": float(err[:, 0].mean()),
        "final_mae": float(err[:, 1].mean()),
        "rank_accuracy": (
            float(np.mean(ranks))
            if ranks else None
        ),
        "effect_mae": (
            float(np.mean(effect_error))
            if effect_error else None
        ),
        "zero_effect_mae": (
            float(np.mean(zero_error))
            if zero_error else None
        ),
        "regret": float(
            yt.max()-yt[p.pick(yp)]
        ),
    }


def metrics(rows, name, against):
    out = v.metrics(rows, name, against)

    df = np.asarray([
        r[name]["final"]-r[against]["final"]
        for r in rows
    ])

    out.update({
        "final_wins": int((df > 0).sum()),
        "final_losses": int((df < 0).sum()),
        "four_box_final": sum(
            r[name]["final"] == 4
            for r in rows
        ),
    })

    return out


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out", type=Path, required=True
    )

    args = ap.parse_args()

    torch.set_num_threads(2)

    records, trees, seq, pairs, seeds = v.load()

    protocol = v.read(BASE/"protocol.json")
    folds = protocol["folds"]

    assert len(seeds) == 46

    assert sorted(sum(folds, [])) == sorted(seeds)

    assert protocol["source_index_sha256"] == (
        v.sha(v.DATA/"branch_index.json")
    )

    cfg = v.read(v.CFG)
    original = v.read(v.PROTO)

    assert not set(seeds) & set(
        cfg["macro_validation"]
    )

    assert not set(seeds) & set(
        original["reserved_seeds"]
    )

    old = {
        int(r["seed"]): r
        for r in v.read(BASE/"rows.json")
    }

    paths = [
        Path(p.__file__),
        Path(v.__file__),
        BASE/"protocol.json",
        BASE/"rows.json",
        BASE/"summary.json",
        v.DATA/"branch_index.json",
        v.DATA/"protocol.json",
    ]

    paths.extend([
        BASE/f"fold{f}_compact1.pt"
        for f in range(len(folds))
    ])

    protected = {
        path: sha(path) for path in paths
    }

    args.out.mkdir(
        parents=True, exist_ok=False
    )

    v.dump(args.out/"protocol.json", {
        "folds": folds,
        "ridge": RIDGE,
        "modes": list(MODES),
        "world_model": "frozen_compact1",
        "target": "actual_episode_peak_and_final",
        "continuation": "frozen_compact_d1",
        "hindsight_optimal_targets": False,
        "scene_weighting": True,
        "within_scene_contrast_loss": True,
        "utility": "peak_plus_0.1_final",
        "simulator": False,
        "world_model_training": False,
        "development_only": True,
        "source_hashes": {
            str(k): z
            for k, z in protected.items()
        },
        "script_sha256": sha(Path(__file__)),
    })

    rows = []

    for fold, held in enumerate(folds):
        print(
            "\n========== FOLD",
            fold,
            "==========",
            flush=True,
        )

        train = sorted(set(seeds)-set(held))

        assert not set(train) & set(held)

        model = load_model(fold)

        groups = {
            seed: make_group(
                model, records,
                trees[seed], seed,
            )
            for seed in seeds
        }

        training = [
            groups[s] for s in train
        ]

        heads = {
            mode: fit(training, mode)
            for mode in MODES
        }

        # Save reproducible new value heads only.
        for mode, head in heads.items():
            np.savez_compressed(
                args.out/f"fold{fold}_{mode}.npz",
                **head,
                train_seeds=np.asarray(train),
                held_seeds=np.asarray(held),
            )

        for seed in held:
            group = groups[seed]

            reference = old[seed]["compact1_d2"]

            for k in ("peak", "final", "choice"):
                assert (
                    group["frozen"][k]
                    == reference[k]
                ), (seed, k)

            np.testing.assert_allclose(
                group["frozen_scores"],
                reference["root_values"],
                atol=1e-5,
                rtol=0,
            )

            target = group["targets"]

            # Evaluation-only upper bound:
            # best root with the SAME frozen D1
            # continuation policy.
            oracle_index = p.pick(
                utility(target)
            )

            row = {
                "seed": seed,
                "fold": fold,
                "nominal": old[seed]["nominal"],
                "frozen": group["frozen"],
                "fixed_policy_oracle": (
                    group["outcomes"][oracle_index]
                ),
                "candidate_targets": group["actions"],
                "candidate_outcomes": (
                    group["outcomes"]
                ),
                "diagnostics": {},
            }

            for mode in MODES:
                pred = predict_value(
                    heads[mode],
                    group["features"][mode],
                )

                scores = utility(pred)
                selected = p.pick(scores)

                row[mode] = {
                    **group["outcomes"][selected],
                    "predicted_outcomes": (
                        pred.tolist()
                    ),
                    "root_values": scores.tolist(),
                }

                row["diagnostics"][mode] = (
                    diagnostics(pred, target)
                )

            rows.append(row)

            print(
                "[SCENE]",
                json.dumps({
                    "seed": seed,
                    **{
                        k: {
                            "peak": row[k]["peak"],
                            "final": row[k]["final"],
                            "choice": row[k]["choice"],
                        }
                        for k in (
                            "frozen",
                            *MODES,
                            "fixed_policy_oracle",
                        )
                    },
                }),
                flush=True,
            )

        print(
            "[PASS] Frozen decisions reproduced",
            flush=True,
        )

        v.dump(
            args.out/"partial_rows.json",
            rows,
        )

        print("[PASS FOLD]", fold, flush=True)

    assert len(rows) == 46

    report = {
        mode: metrics(
            rows, mode, "nominal"
        )
        for mode in (
            "frozen",
            *MODES,
            "fixed_policy_oracle",
        )
    }

    report["vs_frozen"] = {
        mode: metrics(
            rows, mode, "frozen"
        )
        for mode in MODES
    }

    report["representation_contribution"] = {
        mode: metrics(
            rows, mode, "direct"
        )
        for mode in ("wm", "augmented")
    }

    report["diagnostics"] = {}

    for mode in MODES:
        ds = [
            r["diagnostics"][mode]
            for r in rows
        ]

        report["diagnostics"][mode] = {
            key: float(np.mean([
                d[key]
                for d in ds
                if d[key] is not None
            ]))
            for key in ds[0]
            if any(
                d[key] is not None
                for d in ds
            )
        }

    report.update({
        "scenes": len(rows),
        "closed_loop_tested": False,
        "original_validation_opened": 0,
        "reserved_opened": 0,
        "simulator": False,
    })

    for path, digest in protected.items():
        assert sha(path) == digest, path

    v.dump(args.out/"rows.json", rows)
    v.dump(args.out/"summary.json", report)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("\n========== CHANGED DECISIONS ==========")

    for row in rows:
        if any(
            row[m]["choice"]
            != row["frozen"]["choice"]
            for m in MODES
        ):
            print(json.dumps({
                "seed": row["seed"],
                **{
                    k: row[k]
                    for k in (
                        "frozen",
                        *MODES,
                        "fixed_policy_oracle",
                    )
                },
            }))

    print("[PASS] Existing world-model checkpoints unchanged")
    print("[PASS] Frozen D2 decisions reproduced")
    print("[PASS] Scene-wise out-of-fold evaluation")
    print("[PASS] No hindsight-oracle training targets")
    print("[PASS] No simulator execution")
    print("[PASS] Protected scenes unopened")


if __name__ == "__main__":
    main()
