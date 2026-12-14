import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from . import hrwm_branch_compositional_v1 as v
from . import hrwm_structured_contact_v1 as s
from . import hrwm_augmented_structured_v1 as aug

ROOT = Path("experiments/contactwm_mpc/runs")

BASE = ROOT / "hrwm_structured_contact_v1"
AUG = ROOT / "hrwm_augmented_structured_v1"

RETRY = ROOT / "hrwm_retry_opportunity_v1"
MATCH = ROOT / "hrwm_recovery_branch_matching_v1"
PHYSICS = ROOT / "hrwm_recovery_physics_v1"

OUT = ROOT / "hrwm_recovery_prediction_v1"

DEV = torch.device("cpu")

MODES = (
    "matched",
    "structured",
    "masked",
    "augmented",
    "augmented_masked",
)

protected = {}


def protect(path):

    p = Path(path)
    assert p.is_file(), p

    protected[str(p)] = v.sha(p)

    return p


def read(path):

    return v.read(protect(path))


def save(path, value):

    with Path(path).open("x") as f:

        json.dump(
            value, f,
            indent=2,
            allow_nan=False
        )


def scalar(value):

    a = np.asarray(value)

    assert a.size == 1, a.shape

    x = float(a.reshape(-1)[0])

    assert np.isfinite(x)

    return x


def tick(record):

    return int(round(
        v.H * (
            1.0-float(record["g"][25])
        )
    ))


def same_state(a,b):

    return (
        int(a["seed"]) == int(b["seed"])
        and np.array_equal(a["x"],b["x"])
        and np.array_equal(a["g"],b["g"])
    )


def truth(record):

    duration = scalar(record["duration"])

    assert 0 <= duration <= 1.01

    return dict(
        count=scalar(record["count"]),
        peak=scalar(record["peak"]),
        duration=duration,
        duration_ticks=float(duration*v.H),
        valid_successor=bool(record["valid"])
    )


def prediction(output):

    result = dict(
        count=scalar(output["count"]),
        peak=scalar(output["peak"]),
        duration=scalar(output["duration"])
    )

    result["duration_ticks"] = (
        result["duration"]*v.H
    )

    if "graph" in output:

        graph = np.asarray(
            output["graph"],dtype=float
        )

        assert np.isfinite(graph).all()

        result["predicted_graph"] = graph.tolist()

    if "y" in output:

        y = np.asarray(
            output["y"],dtype=float
        )

        assert y.shape == (4,20)

        result.update(
            successor_xyz_mm=(
                y[:,:3]*100.
            ).tolist(),
            successor_contact_channels=(
                y[:,6:9].tolist()
            ),
            successor_membership_channel=(
                y[:,12].tolist()
            ),
            successor_visibility_channel=(
                y[:,13].tolist()
            )
        )

    return result


def load_model(fold,mode,train,held):

    if mode in (
        "matched","structured","masked"
    ):

        path = protect(
            BASE/f"fold{fold}_{mode}.pt"
        )

        model = s.Model(
            mode,w=64
        ).to(DEV)

        state = torch.load(
            path,
            map_location=DEV,
            weights_only=True
        )

        model.load_state_dict(
            state,strict=True
        )

    else:

        path = protect(
            AUG/f"fold{fold}_{mode}.pt"
        )

        ck = torch.load(
            path,
            map_location=DEV,
            weights_only=True
        )

        assert ck["mode"] == mode
        assert ck["fold"] == fold
        assert ck["width"] == 64

        assert set(
            ck["training_seeds"]
        ) == train

        assert set(
            ck["heldout_seeds"]
        ) == held

        for aux_mode in (
            "endpoint","transition"
        ):

            protect(
                aug.CORR
                / f"fold{fold}_{aux_mode}.pt"
            )

        protect(
            aug.READ/f"fold{fold}_endpoint.pt"
        )

        endpoint,transition,readout = (
            aug.load_auxiliary(
                fold,train,held
            )
        )

        model = aug.AugmentedModel(
            mode,
            endpoint,
            transition,
            readout
        ).to(DEV)

        model.load_state_dict(
            ck["state_dict"],
            strict=True
        )

        aug.verify_frozen_auxiliary(
            model,fold
        )

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    print(
        "[LOADED]",
        fold,mode,path.name,
        flush=True
    )

    return model


def infer(model,mode,x,g,actions):

    with torch.inference_mode():

        if mode.startswith("augmented"):

            outputs = aug.predict(
                model,x,g,actions
            )

        else:

            outputs = s.predict(
                model,x,g,actions,DEV
            )

    assert len(outputs) == len(actions)

    result = [
        prediction(o) for o in outputs
    ]

    if "masked" in mode:

        for key in (
            "count","peak","duration"
        ):

            assert abs(
                result[0][key]
                - result[1][key]
            ) < 1e-6

    return result


def utility(outcome,prefix):

    # Original hierarchical planner objective.
    # No new objective is tuned on this cohort.

    return float(v.score(
        max(prefix,outcome["peak"]),
        outcome["count"],
        outcome["duration"]
    ))


def choose(delta,tolerance=1e-6):

    # Action 0 = retry.
    # Action 1 = switch.
    # Preserve nominal behavior on ties.

    return int(delta>tolerance)


def make_pairs(records,attempts,verified):

    by_scene = defaultdict(list)

    for i,r in enumerate(records):

        by_scene[int(r["seed"])].append(i)

    pairs = {}

    for attempt in attempts:

        i = int(attempt["edge_id"])

        r = records[i]

        seed = int(r["seed"])

        assert seed == int(attempt["seed"])

        target = int(r["a"])

        assert target == int(attempt["target"])

        if bool(attempt["target_visible"]):

            continue

        if float(r["x"][target,13]) >= .5:

            continue

        alternatives = set(map(
            int,
            attempt["observed_alternatives"]
        ))

        if not alternatives:

            continue

        for j in by_scene[seed]:

            q = records[j]

            other = int(q["a"])

            if other == target:

                continue

            if other not in alternatives:

                continue

            if float(q["x"][other,13]) < .5:

                continue

            if not same_state(r,q):

                continue

            key = (i,j)

            pairs[key] = dict(
                seed=seed,
                retry_edge=i,
                switch_edge=j,
                retry_target=target,
                switch_target=other,
                tick=tick(r),
                physical_before=int(
                    attempt["physical_before"]
                ),
                physically_verified=(
                    key in verified
                )
            )

    # The six verified pairs must appear in
    # the broader matched-recovery dataset.

    assert verified <= set(pairs), (
        "Missing verified pairs",
        sorted(verified-set(pairs))
    )

    return list(pairs.values())


def scene_bootstrap(rows,fn):

    groups = defaultdict(list)

    for r in rows:

        groups[r["seed"]].append(
            float(fn(r))
        )

    if not groups:

        return None

    values = np.asarray([
        np.mean(groups[seed])
        for seed in sorted(groups)
    ])

    rng = np.random.default_rng(20261211)

    boot = values[
        rng.integers(
            len(values),
            size=(10000,len(values))
        )
    ].mean(axis=1)

    return dict(
        mean=float(values.mean()),
        ci95=np.quantile(
            boot,[.025,.975]
        ).tolist(),
        scenes=len(values)
    )


def rank_result(rows,mode,key):

    informative = []

    for r in rows:

        real = r["true_delta"][key]
        pred = r["models"][mode]["delta"][key]

        if abs(real)<=1e-6:

            continue

        if abs(pred)<=1e-6:

            correct = .5

        else:

            correct = float(
                np.sign(real)==np.sign(pred)
            )

        informative.append(dict(
            seed=r["seed"],
            correct=correct
        ))

    return dict(
        informative_pairs=len(informative),
        scene_balanced_accuracy=scene_bootstrap(
            informative,
            lambda r:r["correct"]
        )
    )


def summarize(rows):

    if not rows:

        return dict(pairs=0)

    result = dict(
        pairs=len(rows),
        unique_states=len({
            r["retry_edge"] for r in rows
        }),
        scenes=len({
            r["seed"] for r in rows
        }),
        switch_count_wins=sum(
            r["true_delta"]["count"]>0
            for r in rows
        ),
        switch_count_losses=sum(
            r["true_delta"]["count"]<0
            for r in rows
        ),
        switch_count_ties=sum(
            r["true_delta"]["count"]==0
            for r in rows
        ),
        actual_switch_effect={
            key:scene_bootstrap(
                rows,
                lambda r:r["true_delta"][key]
            )
            for key in (
                "count","peak","duration_ticks",
                "utility"
            )
        },
        count_oracle_gain=scene_bootstrap(
            rows,
            lambda r:max(
                0.,r["true_delta"]["count"]
            )
        ),
        utility_oracle_gain=scene_bootstrap(
            rows,
            lambda r:max(
                0.,r["true_delta"]["utility"]
            )
        ),
        models={}
    )

    for mode in MODES:

        report = dict(
            counterfactual_mae={},
            rankings={},
            decisions={}
        )

        for key in (
            "count","peak","duration_ticks",
            "utility"
        ):

            report["counterfactual_mae"][key] = (
                scene_bootstrap(
                    rows,
                    lambda r:abs(
                        r["models"][mode]["delta"][key]
                        - r["true_delta"][key]
                    )
                )
            )

            report["rankings"][key] = rank_result(
                rows,mode,key
            )

        for selector in (
            "count","utility"
        ):

            def actual_gain(r,key):

                selected = r["models"][mode][
                    "decisions"
                ][selector]

                return (
                    r["true_delta"][key]
                    if selected else 0.
                )

            report["decisions"][selector] = dict(
                switches=sum(
                    r["models"][mode]["decisions"][
                        selector
                    ]
                    for r in rows
                ),
                count_gain_vs_retry=scene_bootstrap(
                    rows,
                    lambda r:actual_gain(r,"count")
                ),
                count_gain_vs_always_switch=(
                    scene_bootstrap(
                        rows,
                        lambda r:(
                            actual_gain(r,"count")
                            - r["true_delta"]["count"]
                        )
                    )
                ),
                utility_gain_vs_retry=scene_bootstrap(
                    rows,
                    lambda r:actual_gain(r,"utility")
                ),
                utility_gain_vs_always_switch=(
                    scene_bootstrap(
                        rows,
                        lambda r:(
                            actual_gain(r,"utility")
                            - r["true_delta"]["utility"]
                        )
                    )
                ),
                duration_gain_vs_retry_ticks=(
                    scene_bootstrap(
                        rows,
                        lambda r:actual_gain(
                            r,"duration_ticks"
                        )
                    )
                )
            )

        result["models"][mode] = report

    result["paired_model_comparisons"] = {}

    for left,right in (
        ("structured","matched"),
        ("structured","masked"),
        ("augmented","structured"),
        ("augmented","augmented_masked")
    ):

        name = f"{left}_minus_{right}"

        result["paired_model_comparisons"][name] = {
            key:scene_bootstrap(
                rows,
                lambda r:(
                    abs(
                        r["models"][left]["delta"][key]
                        -r["true_delta"][key]
                    )
                    -abs(
                        r["models"][right]["delta"][key]
                        -r["true_delta"][key]
                    )
                )
            )
            for key in (
                "count","peak","duration_ticks",
                "utility"
            )
        }

    return result


def main():

    assert not OUT.exists()

    torch.set_num_threads(2)

    for module in (v,s,aug):

        protect(module.__file__)

    protect(v.DATA/"branch_index.json")

    records,trees,seq,old_pairs,seeds = v.load()

    assert len(records)==1026
    assert len(seeds)==46

    universe = set(map(int,seeds))

    protocol = read(BASE/"protocol.json")
    folds = protocol["folds"]

    assert len(folds)==4

    flat = [
        int(seed)
        for fold in folds
        for seed in fold
    ]

    assert len(flat)==len(set(flat))==46
    assert set(flat)==universe

    aug_protocol = read(AUG/"protocol.json")

    if "folds" in aug_protocol:

        assert aug_protocol["folds"]==folds

    assert read(
        aug.CORR/"protocol.json"
    )["folds"]==folds

    assert read(
        aug.READ/"protocol.json"
    )["folds"]==folds

    cfg = read(v.CFG)
    proto = read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(proto["reserved_seeds"])
    )

    assert not universe & forbidden

    matches = read(MATCH/"matches.json")
    physics = read(PHYSICS/"rows.json")

    physics_by_seed = {
        int(r["seed"]):r
        for r in physics
    }

    verified = set()

    for r in matches:

        seed = int(r["seed"])

        if seed not in physics_by_seed:

            continue

        p = physics_by_seed[seed]

        assert p["physical_boundary_equal"]

        assert p["command_comparison"][
            "live_nominal_prefix_matches"
        ]

        assert p["command_comparison"][
            "live_switch_prefix_matches"
        ]

        assert len(r["continuation_pairs"])==1

        q = r["continuation_pairs"][0]

        verified.add((
            int(q["nominal_edge"]),
            int(q["alternative_edge"])
        ))

    assert len(verified)==6

    attempts = read(RETRY/"attempts.json")

    pairs = make_pairs(
        records,attempts,verified
    )

    assert len(pairs)>=6

    assert {
        p["seed"] for p in pairs
    } <= universe

    print("[PASS] Protected scene overlap: 0")

    print(
        "[RECOVERY PAIRS]",
        len(pairs),
        "scenes",
        len({p["seed"] for p in pairs})
    )

    print(
        "[PHYSICALLY VERIFIED PAIRS]",
        len(verified)
    )

    for p in pairs:

        print("[PAIR]",json.dumps(p))

    OUT.mkdir(
        parents=True,exist_ok=False
    )

    save(OUT/"protocol.json",dict(
        folds=folds,
        modes=list(MODES),
        pairs=pairs,
        original_objective=True,
        no_threshold_tuning=True,
        development_only=True,
        training_runs=0,
        simulator_runs=0,
        protected_scene_overlap=0,
        source_hashes=protected.copy()
    ))

    rows = []

    try:

        for fold,held_list in enumerate(folds):

            held = set(map(int,held_list))

            train = universe-held

            selected = [
                p for p in pairs
                if p["seed"] in held
            ]

            if not selected:

                continue

            print(
                "\n========== FOLD",
                fold,"=========="
            )

            assert not train & held

            models = {
                mode:load_model(
                    fold,mode,train,held
                )
                for mode in MODES
            }

            for pair in selected:

                seed = pair["seed"]

                assert seed in held
                assert seed not in train

                i = pair["retry_edge"]
                j = pair["switch_edge"]

                a = records[i]
                b = records[j]

                assert same_state(a,b)

                x = np.asarray(a["x"])
                g = np.asarray(a["g"])

                actions = [
                    int(a["a"]),
                    int(b["a"])
                ]

                prefix = float(
                    x[:,12].sum()
                )

                actual = [
                    truth(a),
                    truth(b)
                ]

                for t in actual:

                    t["utility"] = utility(
                        t,prefix
                    )

                keys = (
                    "count","peak","duration_ticks",
                    "utility"
                )

                real_delta = {
                    key:(
                        actual[1][key]
                        -actual[0][key]
                    )
                    for key in keys
                }

                row = dict(
                    **pair,
                    fold=fold,
                    estimated_start_count=prefix,
                    actual=actual,
                    true_delta=real_delta,
                    models={}
                )

                for mode,model in models.items():

                    pred = infer(
                        model,mode,x,g,actions
                    )

                    for o in pred:

                        o["utility"] = utility(
                            o,prefix
                        )

                    delta = {
                        key:(
                            pred[1][key]
                            -pred[0][key]
                        )
                        for key in keys
                    }

                    decisions = {
                        key:choose(delta[key])
                        for key in (
                            "count","utility"
                        )
                    }

                    if "masked" in mode:

                        assert decisions == dict(
                            count=0,utility=0
                        )

                    row["models"][mode] = dict(
                        prediction=pred,
                        delta=delta,
                        decisions=decisions
                    )

                rows.append(row)

                print(
                    "[PREDICTION]",
                    json.dumps(dict(
                        seed=seed,
                        tick=pair["tick"],
                        actions=actions,
                        verified=pair[
                            "physically_verified"
                        ],
                        true_count_effect=(
                            real_delta["count"]
                        ),
                        true_duration_effect_ticks=(
                            real_delta["duration_ticks"]
                        ),
                        predicted_effects={
                            mode:{
                                "count":row["models"][
                                    mode
                                ]["delta"]["count"],
                                "utility":row["models"][
                                    mode
                                ]["delta"]["utility"],
                                "duration_ticks":row[
                                    "models"
                                ][mode]["delta"][
                                    "duration_ticks"
                                ]
                            }
                            for mode in MODES
                        }
                    )),
                    flush=True
                )

            del models

        assert len(rows)==len(pairs)

        verified_rows = [
            r for r in rows
            if r["physically_verified"]
        ]

        other_rows = [
            r for r in rows
            if not r["physically_verified"]
        ]

        assert len(verified_rows)==6

        summary = dict(
            verified=summarize(verified_rows),
            other_matched=summarize(other_rows),
            all_matched=summarize(rows),
            training_runs=0,
            simulator_runs=0,
            inference_pairs=len(rows),
            model_types=len(MODES),
            protected_scene_overlap=0,
            source_hashes=protected.copy(),
            limitations=[
                "Development-scene diagnostic only.",
                "Scene-disjoint checkpoints, but recovery analysis was selected retrospectively.",
                "Multiple alternatives may share one recovery state.",
                "Statistics are scene balanced, not independent per pair.",
                "The broader matched cohort uses encoded-state equality, not independently verified simulator snapshots.",
                "Predicted graph and successor channels are saved but not interpreted as calibrated event probabilities.",
                "Local manipulation outcomes are not final closed-loop outcomes.",
                "No new model or decision threshold was fitted."
            ]
        )

        print(
            "\n========== VERIFIED PAIRS =========="
        )

        for r in verified_rows:

            print(json.dumps(dict(
                seed=r["seed"],
                retry=r["retry_target"],
                switch=r["switch_target"],
                true_count=r["true_delta"]["count"],
                true_utility=r["true_delta"]["utility"],
                predictions={
                    mode:r["models"][mode]["delta"][
                        "count"
                    ]
                    for mode in MODES
                },
                decisions={
                    mode:r["models"][mode]["decisions"]
                    for mode in MODES
                }
            )))

        for cohort in (
            "verified","other_matched","all_matched"
        ):

            result = summary[cohort]

            print(
                "\n==========",
                cohort.upper(),
                "=========="
            )

            if not result["pairs"]:

                print("[NO PAIRS]")
                continue

            print(
                "[COVERAGE]",
                json.dumps({
                    key:result[key]
                    for key in (
                        "pairs","unique_states","scenes",
                        "switch_count_wins",
                        "switch_count_losses",
                        "switch_count_ties",
                        "actual_switch_effect",
                        "count_oracle_gain",
                        "utility_oracle_gain"
                    )
                })
            )

            for mode,report in (
                result["models"].items()
            ):

                print(
                    "[MODEL]",
                    mode,
                    json.dumps(report)
                )

            print(
                "[PAIRED MODEL COMPARISONS]",
                json.dumps(
                    result[
                        "paired_model_comparisons"
                    ]
                )
            )

        save(OUT/"rows.json",rows)
        save(OUT/"summary.json",summary)

        print("\n========== COMPLETE ==========")
        print("[PASS] No training")
        print("[PASS] No simulation")
        print("[PASS] Scene-disjoint inference")
        print("[SAVED]",OUT/"summary.json")

    finally:

        for path,expected in protected.items():

            assert v.sha(path)==expected,path

        print("[PASS] Existing artifacts unchanged")


if __name__=="__main__":
    main()
