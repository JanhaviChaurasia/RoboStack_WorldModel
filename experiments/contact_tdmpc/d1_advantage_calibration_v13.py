"""Calibrate whether to accept the original D1 root choice.

Frozen D1 forecasts, fixed recovery guard, matched
counterfactual policy outcomes, regularized linear fit.
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import repair_expanded_d1_v11 as r
from . import continuation_hrwm_v10 as v10
from . import expanded_hrwm_v9 as v9

from .dataset import read, sha, verify

OUT = Path(
    "experiments/contact_tdmpc/runs/"
    "d1_advantage_calibration_v13"
)

V12 = OUT.parent / "stage_aware_d1_v12"

RIDGE = .20
FINAL_WEIGHT = .25

ARMS = (
    "nominal",
    "d1_recovery",
    "d1_defer",
    "context_gate",
    "wm_gate",
    "binary_oracle",
)


def features(b, candidates, f, priority):

    x, g = r.v.encode(b)

    x = np.asarray(x, dtype=np.float64)

    a = int(candidates[priority])
    n = int(candidates[0])

    # Observed context only.
    # First six object fields are position and size.
    context = np.concatenate([
        np.asarray([
            float(b["remaining"]) / 1795.,
            len(b["stable"]),
            len(candidates),
            priority,
        ]),
        x[a, :6] - x[n, :6],
    ])

    # Frozen D1 predictions.
    values = np.asarray(f["values"])
    members = np.asarray(f["members"])

    member_delta = (
        members[:, priority] - members[:, 0]
    )

    wm = np.asarray([
        values[0],
        values[priority] - values[0],
        f["peak"][0],
        f["peak"][priority] - f["peak"][0],
        f["count"][0],
        f["count"][priority] - f["count"][0],
        f["progress"][0],
        f["progress"][priority] - f["progress"][0],
        member_delta.std(),
        np.mean(member_delta > 0),
    ])

    assert np.isfinite(context).all()
    assert np.isfinite(wm).all()

    return dict(
        context_gate=context.tolist(),
        wm_gate=np.concatenate([
            context, wm
        ]).tolist(),
    )


def branch_outcome(
    branches, root_priority, root_stable, models
):

    base = branches[(root_priority, 0)]

    cp = 0

    candidates = r.eligible_candidates(base, 1)

    if candidates:

        child = base["events"][1]
        belief = child["belief"]

        for j in range(len(candidates)):

            r.check_prefix(
                base,
                branches[(root_priority, j)],
                1,
            )

        f = r.forecast(
            models, belief, candidates
        )

        cp = r.select_priority(
            "d1_recovery",
            f,
            belief["stable"],
            root_stable,
        )

    chosen = branches[(root_priority, cp)]

    result = chosen["result"]

    return dict(
        peak=int(result["max_placed"]),
        final=int(result["final_count"]),
        root=int(root_priority),
        child=int(cp),
        interventions=(
            int(root_priority != 0)
            + int(cp != 0)
        ),
        action_sha256=chosen[
            "executed_action_sha256"
        ],
    )


def collect(seed, branches, models):

    nominal = branches[(0, 0)]

    event = nominal["events"][0]
    belief = event["belief"]

    candidates = r.eligible_candidates(nominal, 0)

    assert len(candidates) >= 2

    for rp in range(len(candidates)):

        r.check_prefix(
            nominal,
            branches[(rp, 0)],
            0,
        )

    f = r.forecast(
        models, belief, candidates
    )

    priority = r.select_priority(
        "d1_recovery",
        f,
        belief["stable"],
    )

    defer = branch_outcome(
        branches, 0,
        belief["stable"], models,
    )

    accept = (
        branch_outcome(
            branches, priority,
            belief["stable"], models,
        )
        if priority else defer
    )

    target = [
        accept["peak"] - defer["peak"],
        accept["final"] - defer["final"],
    ]

    return dict(
        seed=int(seed),
        root_priority=int(priority),
        features=(
            features(
                belief, candidates,
                f, priority,
            )
            if priority else None
        ),
        target=target,
        accept=accept,
        defer=defer,
        nominal=dict(
            peak=int(
                nominal["result"]["max_placed"]
            ),
            final=int(
                nominal["result"]["final_count"]
            ),
            root=0,
            child=0,
            interventions=0,
            action_sha256=nominal[
                "executed_action_sha256"
            ],
        ),
    )


def fit(rows, arm):

    active = [
        row for row in rows
        if row["root_priority"] != 0
    ]

    assert len(active) >= 40

    x = np.asarray([
        row["features"][arm]
        for row in active
    ], dtype=np.float64)

    y = np.asarray([
        row["target"] for row in active
    ], dtype=np.float64)

    mean = x.mean(0)
    std = x.std(0).clip(min=.03)

    z = (x - mean) / std

    # Unregularized intercept.
    ymean = y.mean(0)

    coef = np.linalg.solve(
        z.T @ z / len(z)
        + RIDGE * np.eye(z.shape[1]),
        z.T @ (y - ymean) / len(z),
    )

    predicted = ymean + z @ coef

    print(
        "[FIT]", arm,
        "scenes", len(active),
        "coefficients", coef.size + ymean.size,
        "target_mean", ymean.tolist(),
        "train_mae",
        np.abs(predicted-y).mean(0).tolist(),
    )

    return dict(
        mean=mean.tolist(),
        std=std.tolist(),
        intercept=ymean.tolist(),
        coefficients=coef.tolist(),
    )


def predict(model, x):

    x = np.asarray(x, dtype=np.float64)

    mean = np.asarray(model["mean"])
    std = np.asarray(model["std"])

    return (
        np.asarray(model["intercept"])
        + ((x - mean) / std)
        @ np.asarray(model["coefficients"])
    )


def accept_override(delta):

    peak, final = map(float, delta)

    # Fixed zero-benefit rule.
    # No threshold search on development scenes.
    return (
        peak > 0.
        and peak + FINAL_WEIGHT * final > 0.
    )


def evaluate(rows, fitted):

    evaluated = []

    for row in rows:

        accept = row["accept"]
        defer = row["defer"]

        arms = dict(
            nominal=row["nominal"],
            d1_recovery=accept,
            d1_defer=defer,
        )

        predictions = {}

        for arm, model in fitted.items():

            take = False

            if row["root_priority"]:

                delta = predict(
                    model,
                    row["features"][arm],
                )

                predictions[arm] = delta.tolist()

                take = accept_override(delta)

            arms[arm] = accept if take else defer

        # Diagnostic ceiling restricted to these
        # TWO policies, not arbitrary branch search.
        arms["binary_oracle"] = max(
            (defer, accept),
            key=lambda z: (
                z["peak"], z["final"]
            ),
        )

        evaluated.append(dict(
            seed=row["seed"],
            root_priority=row["root_priority"],
            target=row["target"],
            predictions=predictions,
            arms=arms,
        ))

    summaries = {}
    outcomes = {}

    for arm in ARMS:

        outcomes[arm] = [
            [
                row["arms"][arm]["peak"],
                row["arms"][arm]["final"],
            ]
            for row in evaluated
        ]

        s = v10.summarize(outcomes[arm])

        s.update(
            root_interventions=sum(
                row["arms"][arm]["root"] != 0
                for row in evaluated
            ),
            child_interventions=sum(
                row["arms"][arm]["child"] != 0
                for row in evaluated
            ),
        )

        summaries[arm] = s

    comparisons = {}

    for arm in (
        "context_gate",
        "wm_gate",
        "binary_oracle",
    ):

        for reference in (
            "nominal",
            "d1_recovery",
            "d1_defer",
        ):

            comparisons[f"{arm}_vs_{reference}"] = (
                v10.compare(
                    outcomes[arm],
                    outcomes[reference],
                )
            )

    comparisons["wm_gate_vs_context_gate"] = (
        v10.compare(
            outcomes["wm_gate"],
            outcomes["context_gate"],
        )
    )

    return dict(
        summaries=summaries,
        comparisons=comparisons,
        records=evaluated,
    )


def main():

    torch.set_num_threads(1)

    parent = read(
        r.OUT / "protocol.json"
    )

    tp = read(
        v9.RESULT / "protocol.json"
    )

    previous = read(
        V12 / "archive_results.json"
    )

    assert previous["complete"]

    train = set(map(
        int, tp["arms"]["expanded_220"]
    ))

    val = set(map(
        int, tp["validation_scenes"]
    ))

    assert len(train) == 220
    assert len(val) == 40
    assert not train & val

    assert val == set(
        parent["development_scenes"]
    )

    assert max(train | val) < 100000

    assert not (
        (train | val)
        & set(parent["fresh_seeds"])
    )

    hashes = dict(parent["source_hashes"])

    for path in (
        Path(__file__),
        Path(r.__file__),
        Path(v10.__file__),
        r.OUT / "protocol.json",
        r.OUT / "archive_results.json",
        r.OUT / "live_summary.json",
        v9.RESULT / "protocol.json",
        V12 / "archive_results.json",
        *sorted(v9.RESULT.glob("fold*.pt")),
    ):

        hashes[str(path)] = sha(path)

    verify(hashes)

    archive = r.load_archive(
        train | val, hashes
    )

    verify(hashes)

    protocol = dict(
        training_scenes=sorted(train),
        validation_scenes=sorted(val),
        ridge=RIDGE,
        final_weight=FINAL_WEIGHT,
        target="accept_D1_vs_defer_root",
        recovery_guard="unchanged",
        threshold_search=False,
        world_model_training=False,
        simulation=False,
        official_scenes_used=0,
        source_hashes=hashes,
    )

    OUT.mkdir(parents=True, exist_ok=True)

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol

    else:

        assert not any(OUT.iterdir())
        v10.save(pp, protocol)

    try:

        _, models = r.research.load_models()

        assert len(models) == 4

        for m in models:
            m.eval().requires_grad_(False)

        print("[PASS] Four frozen expanded HRWMs")

        data = []

        for i, (seed, branches) in enumerate(
            sorted(archive.items())
        ):

            data.append(
                collect(seed, branches, models)
            )

            if (i+1) % 20 == 0:

                print(
                    "[MATCHED POLICY BRANCHES]",
                    i+1, "/", len(archive),
                    flush=True,
                )

        train_rows = [
            z for z in data
            if z["seed"] in train
        ]

        val_rows = [
            z for z in data
            if z["seed"] in val
        ]

        refs = {
            int(z["seed"]): z
            for z in previous["records"]
        }

        for row in val_rows:

            ref = refs[row["seed"]]["arms"]

            for a, b in (
                ("accept", "d1_recovery"),
                ("defer", "d1_defer"),
                ("nominal", "nominal"),
            ):

                for key in (
                    "peak", "final",
                    "root", "child",
                    "action_sha256",
                ):

                    assert (
                        row[a][key] == ref[b][key]
                    ), (row["seed"], a, key)

        print("[PASS] Exact V12 policy replay")

        fitted = {
            arm: fit(train_rows, arm)
            for arm in (
                "context_gate",
                "wm_gate",
            )
        }

        v10.save(
            OUT / "calibrators.json",
            fitted,
        )

        training_report = evaluate(
            train_rows, fitted
        )

        validation_report = evaluate(
            val_rows, fitted
        )

        result = dict(
            complete=True,
            independent_live=False,
            training=training_report,
            validation=validation_report,
        )

        v10.save(
            OUT / "results.json",
            result,
        )

        print(
            "\n========== TRAINING POLICY RESULTS =========="
        )

        print(json.dumps(
            training_report["summaries"],
            indent=2,
        ))

        print(
            "\n========== VALIDATION POLICY RESULTS =========="
        )

        print(json.dumps(
            validation_report["summaries"],
            indent=2,
        ))

        print(
            "\n========== VALIDATION PAIRED COMPARISONS =========="
        )

        print(json.dumps(
            validation_report["comparisons"],
            indent=2,
        ))

        print(
            "\n========== MATCHED ROOT ADVANTAGES =========="
        )

        for row in validation_report["records"]:

            if row["root_priority"]:

                print(json.dumps(dict(
                    seed=row["seed"],
                    actual_advantage=row["target"],
                    predicted=row["predictions"],
                    choices={
                        a: z["root"]
                        for a, z in row["arms"].items()
                    },
                )))

        s = validation_report["summaries"]

        wm = s["wm_gate"]
        recovery = s["d1_recovery"]
        context = s["context_gate"]

        accepted = (
            wm["peak"] >= recovery["peak"] + .025 - 1e-9
            and wm["final"] >= recovery["final"] - .05 - 1e-9
            and wm["peak"] >= context["peak"]
            and wm["root_interventions"] > 0
        )

        v10.save(
            OUT / "selection.json",
            dict(
                accepted=bool(accepted),
                candidate="wm_gate" if accepted else None,
                independent_live_required=True,
            ),
        )

        print(
            "[ACCEPTANCE]",
            "PASS" if accepted else "FAIL",
        )

        print("[PASS] No simulation")
        print("[PASS] No world-model retraining")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")


if __name__ == "__main__":
    main()
