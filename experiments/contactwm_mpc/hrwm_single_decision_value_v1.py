"""Cross-fitted single-intervention action selection.

Only the current belief and the first candidate motor block
are supplied to deployable selectors.

Subsequent executed actions and physical labels are excluded
from deployable features.

No simulator construction or dynamics-model training.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    hrwm_deliberate_intervention_v2 as d,
    hrwm_fine_counterfactual_v2 as cf,
)

from assignment.training.planning import structured_agent as wm


ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

DATA = RUNS / "hrwm_single_intervention_v1"
OLD_DATA = RUNS / "hrwm_full_episode_dataset_v1"
OUT = RUNS / "hrwm_single_decision_value_v1"

METHODS = ("nominal", "explore_a", "explore_b")

SEEDS = [
    9393, 13656, 23558, 23694, 28131, 28177,
    34260, 38972, 44807, 46067, 48027, 56672,
    58514, 58968, 59140, 60028, 86038, 86738,
    90881, 91535, 91590, 95593,
]

# Fixed before looking at the selection outcomes.
# No regularization or feature-weight sweeps.
RIDGE = 1.0

torch.set_num_threads(2)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for chunk in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def read(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, obj):

    with Path(path).open("x") as f:

        json.dump(
            obj, f, indent=2, allow_nan=False
        )


def verify_population():

    protocol = read(DATA / "protocol.json")

    assert set(protocol["seeds"]) == set(SEEDS)

    assert protocol["intervention_ticks"] == 5

    assert not protocol[
        "later_deliberate_perturbations"
    ]

    old = read(OLD_DATA / "protocol.json")

    models = read(
        d.MODELS / "protocol.json"
    )

    forbidden = (
        set(old["validation"])
        | set(old["reserved_seeds"])
        | set(sum(models["folds"], []))
        | set(d.v.read(d.v.PROTO)["reserved_seeds"])
        | set(d.v.read(d.v.CFG)["macro_validation"])
    )

    assert set(SEEDS) <= set(old["train"])
    assert not set(SEEDS) & forbidden

    print("[PASS] Accepted development scenes:", len(SEEDS))
    print("[PASS] Protected scene overlap: 0")


def load_models():

    action = []
    masked = []
    hashes = {}

    for fold in range(4):

        for mode in ("action", "masked"):

            model, digest = cf.load_model(
                fold, mode
            )

            model.eval()

            for p in model.parameters():
                p.requires_grad_(False)

            hashes[f"fold{fold}_{mode}"] = digest

            if mode == "action":
                action.append(model)
            else:
                masked.append(model)

    return action, masked, hashes


def flat(*arrays):

    out = np.concatenate([
        np.asarray(z, dtype=np.float64).reshape(-1)
        for z in arrays
    ])

    assert np.isfinite(out).all()

    return out


def prediction_delta(pred):

    return flat(
        pred["belief"][1] - pred["belief"][0],
        pred["physical"][1] - pred["physical"][0],
        pred["edge"][1] - pred["edge"][0],
        pred["contacts"][1] - pred["contacts"][0],
    )


@torch.inference_mode()
def extract_scene(seed, action_models, masked_models):

    directory = DATA / "development" / str(seed)

    group = read(
        directory / "verified_group.json"
    )

    assert group["verified"]
    assert group["seed"] == seed

    outcome = {
        r["method"]: r
        for r in group["episodes"]
    }

    assert set(outcome) == set(METHODS)

    episodes = {
        method: d.load_episode(directory, method)
        for method in METHODS
    }

    a = episodes["nominal"]
    t = int(outcome["nominal"]["anchor_tick"])

    x, g = d.c.observed(
        a, a["_ot"][t]
    )

    nominal = np.asarray(
        a["executed_actions"][t:t+5],
        dtype=np.float32,
    )

    assert nominal.shape == (5, 25)

    perm, good, strict, error, margin = (
        cf.start_identity(a, t, x)
    )

    assert good, (
        "Unexpected ambiguous anchor", seed
    )

    # Privileged label for diagnostic selector ONLY.
    true_nominal = cf.physical_endpoint(
        a, t+5, perm
    )

    context = flat(x, g)

    rows = []

    for method in METHODS:

        b = episodes[method]

        assert outcome[method]["anchor_tick"] == t

        assert b["_meta"]["npz_sha256"] == (
            outcome[method]["npz_sha256"]
        )

        assert b["_meta"]["peak"] == (
            outcome[method]["peak"]
        )

        assert b["_meta"]["final"] == (
            outcome[method]["final"]
        )

        if method != "nominal":

            ok, reason = d.verify_anchor(a, b, t)

            assert ok, (seed, method, reason)

        changed = np.asarray(
            b["modified_ticks"]
        )

        if method == "nominal":

            assert len(changed) == 0

        else:

            assert len(changed) > 0
            assert np.all(changed >= t)
            assert np.all(changed < t+5)

        candidate = np.asarray(
            b["executed_actions"][t:t+5],
            dtype=np.float32,
        )

        assert candidate.shape == (5, 25)

        # This is the ENTIRE action input.
        # Shape: two branches, one camera interval,
        # five motor ticks, 25 motor dimensions.
        motors = np.stack([
            nominal, candidate
        ])[:, None, :, :]

        assert motors.shape == (2, 1, 5, 25)

        residual = (
            candidate.astype(np.float64)
            - nominal.astype(np.float64)
        )

        # Direct model must be able to learn
        # state-dependent action preferences.
        #
        # No scene ID, future trajectory, final count
        # or privileged label enters these features.
        direct = flat(
            residual,
            np.outer(
                context,
                residual.mean(axis=0)
            ),
            np.outer(
                nominal.mean(axis=0),
                residual.mean(axis=0)
            ),
        )

        pa = d.ensemble(
            action_models, x, g, motors
        )

        pm = d.ensemble(
            masked_models, x, g, motors
        )

        assert all(
            np.array_equal(z[0], z[1])
            for z in pm.values()
        )

        original, rigid = cf.original_rollout(
            wm, a, t, motors
        )

        features = {
            "direct": direct,

            "rigid": flat(
                rigid[1]-rigid[0]
            ),

            "original": flat(
                original[1]-original[0]
            ),

            "fine": prediction_delta(pa),

            "masked": prediction_delta(pm),
        }

        assert np.count_nonzero(
            features["masked"]
        ) == 0

        # Privileged successor diagnostic.
        # Never included in a deployable selector.
        true_candidate = cf.physical_endpoint(
            b, t+5, perm
        )

        features["true_successor"] = flat(
            *[
                np.asarray(u, dtype=np.float64)
                - np.asarray(v, dtype=np.float64)
                for u, v in zip(
                    true_candidate, true_nominal
                )
            ]
        )

        if method == "nominal":

            for name, value in features.items():

                assert np.max(np.abs(value)) < 1e-4, (
                    seed, name,
                    np.max(np.abs(value))
                )

                # Remove numerical residue from
                # nominal-minus-nominal comparisons.
                features[name] = np.zeros_like(value)

        rows.append({
            "seed": seed,
            "phase": group["phase"],
            "method": method,
            "peak": int(outcome[method]["peak"]),
            "final": int(outcome[method]["final"]),
            "strict_identity": bool(strict),
            "features": features,
        })

    print(
        "[FEATURES]", seed, group["phase"],
        "outcomes",
        [
            (r["method"], r["peak"], r["final"])
            for r in rows
        ],
        flush=True,
    )

    return rows


# =========================================================
# Cross-fitted value regression
# =========================================================

SELECTORS = {
    "direct": ("direct",),

    "rigid": ("direct", "rigid"),

    "original": ("direct", "original"),

    "fine": ("direct", "fine"),

    "masked": ("direct", "masked"),

    "true_successor": (
        "direct", "true_successor"
    ),
}


def make_design(train, test, blocks):

    train_parts = []
    test_parts = []

    for block in blocks:

        tr = np.stack([
            r["features"][block]
            for r in train
        ])

        te = np.stack([
            r["features"][block]
            for r in test
        ])

        # Statistics are fitted using training scenes only.
        #
        # Remove constant columns. This ensures that
        # action-masked dynamics cannot manufacture a
        # difference through numerical normalization.
        sd = tr.std(axis=0)

        keep = sd > 1e-8

        if not keep.any():

            assert np.max(np.abs(te)) < 1e-7

            continue

        tr = tr[:, keep]
        te = te[:, keep]

        scale = np.maximum(
            tr.std(axis=0), .01
        )

        # Preserve zero residual for the nominal action.
        # Normalize each feature block by its dimension.
        scale *= np.sqrt(tr.shape[1])

        train_parts.append(tr / scale)
        test_parts.append(te / scale)

    assert train_parts

    return (
        np.concatenate(train_parts, axis=1),
        np.concatenate(test_parts, axis=1),
    )


def fit_predict(train, test, blocks):

    X, Xt = make_design(
        train, test, blocks
    )

    baseline = {
        r["seed"]: r["final"]
        for r in train
        if r["method"] == "nominal"
    }

    # Learn advantage relative to the nominal action.
    # The held-out scene's actual nominal outcome
    # is NEVER used in fitting or action selection.
    y = np.asarray([
        r["final"] - baseline[r["seed"]]
        for r in train
    ], dtype=np.float64)

    # Dual ridge regression. No sklearn dependency.
    K = X @ X.T

    dual = np.linalg.solve(
        K + RIDGE * np.eye(len(X)),
        y
    )

    prediction = Xt @ X.T @ dual

    assert np.isfinite(prediction).all()

    assert abs(prediction[0]) < 1e-10

    return prediction


def select(rows):

    decisions = []

    for seed in SEEDS:

        train = [
            r for r in rows
            if r["seed"] != seed
        ]

        test = [
            r for r in rows
            if r["seed"] == seed
        ]

        assert len(train) == 63
        assert len(test) == 3

        assert tuple(
            r["method"] for r in test
        ) == METHODS

        assert seed not in {
            r["seed"] for r in train
        }

        record = {
            "seed": seed,
            "phase": test[0]["phase"],
            "strict_identity": test[0]["strict_identity"],
            "methods": {},
        }

        predictions = {}

        for name, blocks in SELECTORS.items():

            scores = fit_predict(
                train, test, blocks
            )

            predictions[name] = scores

        np.testing.assert_allclose(
            predictions["masked"],
            predictions["direct"],
            rtol=0,
            atol=1e-10,
            err_msg="Action-masked selection changed"
        )

        for name, scores in predictions.items():

            # Fixed tie-breaking:
            # nominal first, then A, then B.
            chosen = int(np.argmax(scores))

            row = test[chosen]

            record["methods"][name] = {
                "chosen": row["method"],
                "scores": scores.tolist(),
                "peak": row["peak"],
                "final": row["final"],
            }

        for i, name in enumerate(METHODS):

            record["methods"]["fixed_"+name] = {
                "chosen": name,
                "peak": test[i]["peak"],
                "final": test[i]["final"],
            }

        record["methods"]["random"] = {
            "chosen": "uniform_expected_value",
            "peak": float(np.mean([
                r["peak"] for r in test
            ])),
            "final": float(np.mean([
                r["final"] for r in test
            ])),
        }

        oracle = max(
            test,
            key=lambda r: (
                r["final"],
                r["peak"],
                r["method"] == "nominal"
            )
        )

        record["methods"]["oracle"] = {
            "chosen": oracle["method"],
            "peak": oracle["peak"],
            "final": oracle["final"],
        }

        decisions.append(record)

        print(
            "[SELECTION]", seed,
            {
                name: (
                    m["chosen"], m["peak"], m["final"]
                )
                for name, m in record["methods"].items()
            },
            flush=True,
        )

    return decisions


def summarize(decisions):

    names = list(
        decisions[0]["methods"]
    )

    def values(name, metric):

        return {
            r["seed"]: float(
                r["methods"][name][metric]
            )
            for r in decisions
        }

    nominal_final = values(
        "fixed_nominal", "final"
    )

    nominal_peak = values(
        "fixed_nominal", "peak"
    )

    oracle_final = values(
        "oracle", "final"
    )

    available = sum(
        oracle_final[s]-nominal_final[s]
        for s in nominal_final
    )

    result = {}

    for name in names:

        final = values(name, "final")
        peak = values(name, "peak")

        delta = [
            final[s]-nominal_final[s]
            for s in nominal_final
        ]

        m = {
            "mean_peak": float(
                np.mean(list(peak.values()))
            ),
            "mean_final": float(
                np.mean(list(final.values()))
            ),
            "peak_vs_nominal": cf.paired(
                peak, nominal_peak
            ),
            "final_vs_nominal": cf.paired(
                final, nominal_final
            ),
            "headroom_fraction": (
                float(sum(delta)/available)
                if available > 0 else None
            ),
        }

        if name != "random":

            m.update({
                "improved_final": sum(
                    d > 0 for d in delta
                ),
                "harmed_final": sum(
                    d < 0 for d in delta
                ),
                "unchanged_final": sum(
                    d == 0 for d in delta
                ),
                "four_final": float(np.mean([
                    z == 4 for z in final.values()
                ])),
                "interventions": sum(
                    r["methods"][name]["chosen"]
                    != "nominal"
                    for r in decisions
                ),
            })

        else:

            # Expected success under uniform
            # random branch selection.
            m["four_final"] = float(np.mean([
                np.mean([
                    r["methods"]["fixed_"+b]["final"] == 4
                    for b in METHODS
                ])
                for r in decisions
            ]))

        result[name] = m

    comparisons = {}

    for candidate in (
        "rigid", "original", "fine",
        "masked", "true_successor"
    ):

        for reference in (
            "direct", "rigid", "fixed_nominal"
        ):

            if candidate == reference:
                continue

            key = candidate + "_vs_" + reference

            comparisons[key] = {
                metric: cf.paired(
                    values(candidate, metric),
                    values(reference, metric)
                )
                for metric in ("peak", "final")
            }

    return {
        "scenes": len(decisions),
        "selectors": result,
        "paired_selector_comparisons": comparisons,
    }


def main():

    assert not OUT.exists(), OUT

    verify_population()

    protected = {}

    for directory in (
        DATA,
        RUNS / "hrwm_fine_repair_v1",
        RUNS / "hrwm_physical_prior_v1",
        RUNS / "hrwm_physical_prior_followup_v1",
        RUNS / "hrwm_task_decision_audit_v1",
    ):

        for path in directory.rglob("*"):

            if path.is_file():

                protected[str(path)] = sha(path)

    action, masked, hashes = load_models()

    wm.load_components()

    try:

        rows = []

        for seed in SEEDS:

            rows.extend(
                extract_scene(
                    seed, action, masked
                )
            )

        assert len(rows) == 66

        decisions = select(rows)

        report = summarize(decisions)

        strict = [
            r for r in decisions
            if r["strict_identity"]
        ]

        if strict:
            report["strict_identity"] = summarize(strict)

        report["protocol"] = {
            "value_training": "leave_one_scene_out",
            "candidate_horizon_ticks": 5,
            "ridge": RIDGE,
            "dynamics_training": False,
            "simulations": 0,
            "protected_scene_overlap": 0,
            "target": "final_count_advantage",
            "checkpoint_hashes": hashes,
            "source_summary_sha256": sha(
                DATA / "summary.json"
            ),
            "limitations": [
                "Previously examined development scenes.",
                "Retrospective action selection.",
                "Only 22 independent scene groups.",
                "Bootstrap intervals conditional on "
                "cross-fitted predictions.",
                "Future motor commands excluded.",
                "Candidate generation not yet deployed.",
                "True successor selector is privileged.",
                "Different model feature representations "
                "are not identical-capacity dynamics comparisons."
            ],
        }

        OUT.mkdir(parents=True)

        save(
            OUT / "decisions.json", decisions
        )

        save(
            OUT / "summary.json", report
        )

        print("\n========== ACTION SELECTION RESULTS ==========")

        for name, m in report["selectors"].items():

            print(
                name,
                "peak", round(m["mean_peak"], 4),
                "final", round(m["mean_final"], 4),
                "four_final", round(m["four_final"], 4),
                "headroom", m["headroom_fraction"],
                "improved", m.get("improved_final"),
                "harmed", m.get("harmed_final"),
            )

        print("\n========== WORLD MODEL CONTRIBUTION ==========")

        for name, m in (
            report["paired_selector_comparisons"].items()
        ):

            print(name, json.dumps(m))

        print("\n========== STRICT IDENTITY RESULTS ==========")

        for name, m in (
            report.get("strict_identity", {})
            .get("selectors", {}).items()
        ):

            print(
                name,
                "peak", round(m["mean_peak"], 4),
                "final", round(m["mean_final"], 4),
            )

    finally:

        for path, expected in protected.items():

            assert sha(path) == expected, (
                "Protected artifact modified", path
            )

        print("[PASS] Existing research artifacts unchanged")

    print("[PASS] Simulator runs: 0")
    print("[PASS] Dynamics training runs: 0")
    print("[PASS] Held-out scene exclusion verified")
    print("[PASS] Future commands excluded from model inputs")
    print("[PASS] Direct and masked selectors identical")
    print("[SAVED]", OUT / "summary.json")


if __name__ == "__main__":
    main()
