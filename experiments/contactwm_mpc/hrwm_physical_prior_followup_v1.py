import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    hrwm_physical_prior_v1 as p,
    hrwm_deliberate_intervention_v2 as d,
    hrwm_fine_counterfactual_v2 as cf,
)
from assignment.training.planning import structured_agent as wm

ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

SOURCE = RUNS / "hrwm_physical_prior_v1"
OUT = RUNS / "hrwm_physical_prior_followup_v1"

HORIZONS = (1, 8, 16)
ARMS = (
    "frozen",
    "exact_q",
    "dynamic_rigid",
    "anchored_fine",
    "fixed_rigid",
    "persistence",
)

torch.set_num_threads(2)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    with Path(path).open("x") as f:
        json.dump(
            data, f, indent=2,
            allow_nan=False,
        )


def scene_mean(rows, metric):
    by = defaultdict(list)

    for row in rows:
        if metric in row:
            by[row["seed"]].append(row[metric])

    return {
        s: float(np.mean(z))
        for s, z in by.items()
    }


def average(rows):
    keys = sorted({
        k for r in rows for k in r
        if k not in (
            "seed", "h", "phase",
            "method", "subset",
            "strict_identity"
        )
    })

    result = {}

    for key in keys:
        means = scene_mean(rows, key)
        if means:
            result[key] = float(
                np.mean(list(means.values()))
            )

    return result


def paired(rows, a, b, metric):
    aa = scene_mean(
        [r for r in rows if r["method"] == a],
        metric,
    )
    bb = scene_mean(
        [r for r in rows if r["method"] == b],
        metric,
    )

    if not set(aa) & set(bb):
        return None

    return cf.paired(aa, bb)


# =========================================================
# A. Residual attribution using saved prediction vectors.
# No model inference.
# =========================================================

def residual_attribution(rows):

    result = []

    for row in rows:

        actual = np.asarray(
            row["actual_displacement_mm"],
            dtype=np.float64,
        )

        predictions = {
            "frozen": np.asarray(
                row["predicted_displacement_mm"],
                dtype=np.float64,
            ),
            **{
                k: np.asarray(v, dtype=np.float64)
                for k, v in row[
                    "intervention_predictions_mm"
                ].items()
            },
        }

        rigid = predictions["dynamic_rigid"]

        assert actual.shape == rigid.shape == (4, 3)

        target_residual = actual-rigid

        active = (
            np.linalg.norm(actual, axis=-1) > 5
        )

        for method in (
            "frozen",
            "exact_q",
            "anchored_fine",
        ):

            pred = predictions[method]

            learned_residual = pred-rigid

            # Exact decomposition:
            #
            # ||pred-truth||^2 - ||rigid-truth||^2
            # = ||learned_residual||^2
            #   - 2 * learned_residual · target_residual

            cost = (
                learned_residual**2
            ).sum(-1)

            benefit = 2*(
                learned_residual*target_residual
            ).sum(-1)

            difference = cost-benefit

            direct = (
                ((pred-actual)**2).sum(-1)
                - ((rigid-actual)**2).sum(-1)
            )

            np.testing.assert_allclose(
                difference, direct,
                rtol=1e-9, atol=1e-8,
            )

            for subset, mask in (
                ("all", np.ones(4, dtype=bool)),
                ("active", active),
                ("inactive", ~active),
            ):

                if not mask.any():
                    continue

                lr = np.linalg.norm(
                    learned_residual, axis=-1
                )

                tr = np.linalg.norm(
                    target_residual, axis=-1
                )

                cosine = (
                    (learned_residual
                     * target_residual).sum(-1)
                    / np.maximum(lr*tr, 1e-8)
                )

                result.append({
                    "seed": row["seed"],
                    "h": row["h"],
                    "phase": row["phase"],
                    "strict_identity": row[
                        "strict_identity"
                    ],
                    "method": method,
                    "subset": subset,
                    "residual_mm": float(
                        lr[mask].mean()
                    ),
                    "needed_residual_mm": float(
                        tr[mask].mean()
                    ),
                    "residual_cosine": float(
                        cosine[mask].mean()
                    ),
                    "residual_energy_mm2": float(
                        cost[mask].mean()
                    ),
                    "alignment_benefit_mm2": float(
                        benefit[mask].mean()
                    ),
                    "squared_error_delta_mm2": float(
                        difference[mask].mean()
                    ),
                    "improved_object_fraction": float(
                        (difference[mask] < 0).mean()
                    ),
                })

    return result


def summarize_residual(rows):

    report = {}

    for strict in (False, True):

        subset_name = (
            "strict" if strict else "all"
        )

        report[subset_name] = {}

        for h in HORIZONS:

            report[subset_name][str(h)] = {}

            for method in (
                "frozen",
                "exact_q",
                "anchored_fine",
            ):

                report[subset_name][str(h)][method] = {}

                for subset in (
                    "all", "active", "inactive"
                ):

                    selected = [
                        r for r in rows
                        if r["h"] == h
                        and r["method"] == method
                        and r["subset"] == subset
                        and (
                            not strict
                            or r["strict_identity"]
                        )
                    ]

                    if not selected:
                        continue

                    rec = average(selected)

                    values = scene_mean(
                        selected,
                        "squared_error_delta_mm2",
                    )

                    rec["paired_vs_dynamic_rigid"] = (
                        cf.paired(
                            values,
                            {s: 0.0 for s in values},
                        )
                    )

                    report[
                        subset_name
                    ][str(h)][method][subset] = rec

    return report


# =========================================================
# B. Absolute nominal forecasting.
# Reuse the original scene loader, frozen models and
# previously accepted anchors.
# =========================================================

def set_distance(pred, truth):

    dist = np.linalg.norm(
        pred[:, None, :]-truth[None, :, :],
        axis=-1,
    )

    return float(
        .5*(
            dist.min(0).mean()
            + dist.min(1).mean()
        )
    )


@torch.inference_mode()
def nominal_retention(reference, models):

    protocol = d.v.read(
        d.DATA/"protocol.json"
    )

    model_protocol = d.v.read(
        d.MODELS/"protocol.json"
    )

    forbidden = (
        set(protocol["validation"])
        | set(protocol["reserved_seeds"])
        | set(
            d.v.read(d.v.PROTO)["reserved_seeds"]
        )
        | set(
            d.v.read(d.v.CFG)["macro_validation"]
        )
        | set(sum(model_protocol["folds"], []))
    )

    seeds = sorted({
        int(r["seed"]) for r in reference
    })

    assert set(seeds) == p.EXPECTED
    assert not set(seeds) & forbidden
    assert set(seeds) <= set(protocol["train"])

    rows = []

    for seed in seeds:

        previous = [
            r for r in reference
            if r["seed"] == seed
        ]

        anchors = {r["t"] for r in previous}
        phases = {r["phase"] for r in previous}

        assert len(anchors) == len(phases) == 1

        t = next(iter(anchors))
        phase = next(iter(phases))

        directory = d.DATA/"train"/str(seed)

        a = d.load_episode(
            directory, "nominal"
        )

        assert a["_meta"]["seed"] == seed
        assert a["_meta"]["anchor_tick"] == t

        x, g = d.c.observed(
            a, a["_ot"][t]
        )

        perm, good, strict, _, _ = (
            cf.start_identity(a, t, x)
        )

        assert good

        for h in HORIZONS:

            end = t+5*h

            assert end in a["_ot"]
            assert end in a["_pt"]

            blocks = np.asarray(
                a["executed_actions"][t:end],
                dtype=np.float32,
            ).reshape(h, 5, 25)

            # Identical duplicated branches:
            # reuse the audited rollout interface.
            motors = np.stack(
                [blocks, blocks]
            )

            observed_end = np.asarray(
                a["filter_x"][a["_ot"][end]],
                dtype=np.float64,
            )*100

            actual_end, _, _ = (
                cf.physical_endpoint(
                    a, end, perm
                )
            )

            actual_end = np.asarray(
                actual_end,
                dtype=np.float64,
            )

            initial = x[:, :3]*100

            moving = (
                np.linalg.norm(
                    observed_end-initial,
                    axis=-1,
                ) > 5
            )

            predictions = {}

            for method in (
                "frozen",
                "exact_q",
                "dynamic_rigid",
                "anchored_fine",
            ):

                outputs = []

                for model in models:

                    if method == "frozen":
                        pred = p.BASE_ROLLOUT(
                            model, x, g, motors
                        )
                    else:
                        pred = p.rollout(
                            model, x, g,
                            motors, method,
                        )

                    for key, value in pred.items():

                        np.testing.assert_array_equal(
                            value[0], value[1],
                            err_msg=(
                                method+" identical "
                                "command mismatch: "+key
                            ),
                        )

                    outputs.append(pred)

                predictions[method] = {
                    key: np.mean(
                        np.stack([
                            z[key][0]
                            for z in outputs
                        ]),
                        axis=0,
                        dtype=np.float64,
                    )
                    for key in ("belief", "physical")
                }

            # Fixed initial-probability rigid prior.
            q = np.asarray(
                g[:25], dtype=np.float64
            ).copy()

            start_q = q.copy()

            for block in blocks:
                q = p.command_step(q, block)

            recorded_q = np.asarray(
                a["filter_q"][a["_ot"][end]],
                dtype=np.float64,
            )

            command_error = float(
                np.max(np.abs(q-recorded_q))
            )

            # Float32 anchor initialization may cause
            # tiny differences from recorded float64 q.
            assert command_error < 2e-6, (
                seed, h, command_error
            )

            rigid = (
                x[:, :3]
                + x[:, 7:8]
                * (
                    (q[:3]-start_q[:3])
                    / float(wm.SCALE)
                )[None, :]
            )*100

            predictions["fixed_rigid"] = {
                "belief": rigid,
                "physical": rigid,
            }

            predictions["persistence"] = {
                "belief": initial,
                "physical": initial,
            }

            for method, pred in predictions.items():

                err = np.linalg.norm(
                    pred["belief"]-observed_end,
                    axis=-1,
                )

                rec = {
                    "seed": seed,
                    "phase": phase,
                    "h": h,
                    "method": method,
                    "strict_identity": bool(strict),
                    "belief_mm": float(err.mean()),
                    "physical_set_mm": set_distance(
                        pred["physical"], actual_end
                    ),
                    "physical_aligned_mm": float(
                        np.linalg.norm(
                            pred["physical"]-actual_end,
                            axis=-1,
                        ).mean()
                    ),
                }

                if moving.any():
                    rec["moving_belief_mm"] = float(
                        err[moving].mean()
                    )

                if (~moving).any():
                    rec["static_belief_mm"] = float(
                        err[~moving].mean()
                    )

                rows.append(rec)

        print(
            "[RETENTION]", seed, phase,
            "complete",
            flush=True,
        )

    return rows


def summarize_retention(rows):

    result = {}

    for strict in (False, True):

        key = "strict" if strict else "all"
        result[key] = {}

        for h in HORIZONS:

            selected = [
                r for r in rows
                if r["h"] == h
                and (
                    not strict
                    or r["strict_identity"]
                )
            ]

            means = {
                method: average([
                    r for r in selected
                    if r["method"] == method
                ])
                for method in ARMS
            }

            comparisons = {}

            for method in ARMS:

                if method == "frozen":
                    continue

                comparisons[method] = {}

                for metric in (
                    "belief_mm",
                    "physical_set_mm",
                    "physical_aligned_mm",
                    "moving_belief_mm",
                    "static_belief_mm",
                ):

                    if metric not in means[method]:
                        continue

                    if metric not in means["frozen"]:
                        continue

                    comparisons[method][metric] = {
                        "paired": paired(
                            selected,
                            method,
                            "frozen",
                            metric,
                        ),
                        "relative_change_percent": (
                            100*(
                                means[method][metric]
                                / max(
                                    means["frozen"][metric],
                                    1e-8,
                                )
                                - 1
                            )
                        ),
                    }

            result[key][str(h)] = {
                "means": means,
                "comparisons": comparisons,
            }

    return result


def main():

    assert not OUT.exists(), OUT

    before = p.protected_manifest()

    for path in SOURCE.rglob("*"):
        if path.is_file():
            before[str(path)] = sha(path)

    reference = read(SOURCE/"rows.json")

    p.verify_reference(reference)

    OUT.mkdir(parents=True, exist_ok=False)

    save(OUT/"protocol.json", {
        "seeds": sorted(p.EXPECTED),
        "horizons_ticks": [5, 40, 80],
        "residual_reference": "dynamic_rigid",
        "forecast_population": (
            "nominal trajectories of the same "
            "22 accepted development scenes"
        ),
        "forecast_margin_percent": 10,
        "training": False,
        "new_simulations": 0,
        "protected_manifest": before,
        "limitations": [
            "Adaptive development evidence.",
            "Residual is an output difference, not "
            "an isolated neural-network component.",
            "Residual analysis uses squared error.",
            "Nominal anchor forecasting is not the "
            "original full-path retention benchmark.",
            "Physical aligned metric assumes fixed "
            "object identity after initial matching.",
            "Set distance does not certify identity."
        ],
    })

    try:

        residual = residual_attribution(reference)
        residual_summary = summarize_residual(
            residual
        )

        save(
            OUT/"residual_rows.json", residual
        )

        save(
            OUT/"residual_summary.json",
            residual_summary,
        )

        print("\n========== RESIDUAL ATTRIBUTION ==========")

        for h, methods in residual_summary[
            "all"
        ].items():

            print("\n[HORIZON]", int(h)*5)

            for method, subsets in methods.items():

                for subset, rec in subsets.items():

                    print(
                        method, subset,
                        "energy",
                        round(
                            rec["residual_energy_mm2"], 4
                        ),
                        "benefit",
                        round(
                            rec["alignment_benefit_mm2"], 4
                        ),
                        "net",
                        round(
                            rec[
                                "squared_error_delta_mm2"
                            ], 4
                        ),
                        "cosine",
                        round(
                            rec["residual_cosine"], 4
                        ),
                        "paired",
                        json.dumps(
                            rec[
                                "paired_vs_dynamic_rigid"
                            ]
                        ),
                        flush=True,
                    )

        models = []

        for fold in range(4):
            model, _ = cf.load_model(
                fold, "action"
            )
            models.append(model.eval())

        print("\n========== NOMINAL FORECAST RETENTION ==========")

        retention = nominal_retention(
            reference, models
        )

        assert len(retention) == (
            22*3*len(ARMS)
        )

        retention_summary = (
            summarize_retention(retention)
        )

        save(
            OUT/"retention_rows.json",
            retention,
        )

        save(
            OUT/"retention_summary.json",
            retention_summary,
        )

        for subset, horizons in (
            retention_summary.items()
        ):

            print("\n[SUBSET]", subset)

            for h, rec in horizons.items():

                print(
                    "\n[HORIZON]", int(h)*5
                )

                for method, metrics in (
                    rec["means"].items()
                ):

                    print(
                        method,
                        "belief",
                        round(metrics["belief_mm"], 4),
                        "physical_set",
                        round(
                            metrics["physical_set_mm"], 4
                        ),
                        "physical_aligned",
                        round(
                            metrics["physical_aligned_mm"],
                            4,
                        ),
                    )

                    if method == "frozen":
                        continue

                    comparisons = rec[
                        "comparisons"
                    ][method]

                    for metric in (
                        "belief_mm",
                        "physical_set_mm",
                    ):

                        print(
                            "[RETENTION CHANGE]",
                            method, metric,
                            json.dumps(
                                comparisons[metric]
                            ),
                        )

    finally:

        for path, expected in before.items():
            assert sha(path) == expected, (
                "Protected artifact modified",
                path,
            )

        print(
            "[PASS] Existing research artifacts unchanged"
        )

    print("[PASS] Training runs: 0")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Protected evaluation scenes opened: 0")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
