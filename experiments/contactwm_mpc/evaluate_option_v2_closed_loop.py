"""Closed-loop evaluation of the frozen OptionWM V2 selector.

Reuse the validated recovery intervention.
No training, threshold tuning, or frozen controller changes.
"""

import argparse
import contextlib
import hashlib
import inspect
import json
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import grasp_correction_eval as base
from experiments.contactwm_mpc import recovery_grasp_options as exp
from experiments.contactwm_mpc import recovery_grasp_audited as audit
from experiments.contactwm_mpc import train_option_world_model as v1
from experiments.contactwm_mpc import train_option_residual_v2 as v2


ROOT = Path("experiments/contactwm_mpc/runs")

OUT = ROOT / "option_v2_closed_loop_val48_v1"

OPTIONS = (
    "nominal",
    "x_minus_20",
    "y_minus_20",
)

METHOD = "v2_guarded"
METHODS = (*OPTIONS, METHOD)

OFFSET = 120
SCENES = 48

MARGIN = 0.10

assert tuple(v1.OPTIONS) == OPTIONS
assert tuple(v2.OPTIONS) == OPTIONS
assert set(exp.OPTIONS) == set(OPTIONS)
assert v2.MARGIN == MARGIN


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


class Selector:

    def __init__(self):

        self.models = []

        self.paths = sorted(
            v2.OUT.glob("fold_*.npz")
        )

        assert len(self.paths) == 5

        protocol = v1.read(
            v2.OUT / "protocol.json"
        )

        assert protocol["margin"] == MARGIN

        assert protocol["primary"] == (
            "v2_local_guarded"
        )

        assert protocol["local_objective"] == (
            "count+0.1*local_peak-0.01*seconds"
        )

        for path in self.paths:

            with np.load(
                path, allow_pickle=False
            ) as f:

                model = {
                    k: f[k].copy()
                    for k in f.files
                }

            assert model["mu"].shape == (50,)
            assert model["sigma"].shape == (50,)
            assert model["weights"].shape == (2, 50, 15)
            assert model["bias"].shape == (2, 15)
            assert model["prior"].shape == (2, 15)
            assert model["train_seeds"].shape == (76,)

            assert np.all(model["sigma"] > 0)

            for key in model:

                assert np.isfinite(
                    model[key]
                ).all(), (path, key)

            self.models.append(model)

        self.training_seeds = set().union(*[
            set(map(int, m["train_seeds"]))
            for m in self.models
        ])

        assert len(self.training_seeds) == 95

    def predict(self, anchor):

        # This is the same feature extractor used
        # during both V1 and V2 training.
        x = v1.features(anchor)

        assert x.shape == (50,)

        x = x.astype(np.float64)[None, :]

        # The nominal transition cancels from the
        # linear utility comparison.
        effects = np.stack([
            v2.predict(model, x)[0][0]
            for model in self.models
        ])

        assert effects.shape == (5, 3, 15)

        mean_effect = effects.mean(axis=0)

        scores = v2.local_utility(mean_effect)

        model_scores = v2.local_utility(effects)

        assert scores.shape == (3,)
        assert np.isfinite(scores).all()
        assert scores[0] == 0.

        best = int(np.argmax(scores))

        if scores[best] - scores[0] <= MARGIN:

            best = 0

        return {
            "selected": OPTIONS[best],
            "selected_index": best,

            "scores": scores.tolist(),

            "ensemble_scores":
                model_scores.tolist(),

            "ensemble_score_std":
                model_scores.std(axis=0).tolist(),

            "predicted_count_effect_boxes":
                (mean_effect[:, 12] * 4).tolist(),

            "predicted_peak_effect_boxes":
                (mean_effect[:, 13] * 4).tolist(),

            "predicted_duration_effect_seconds":
                (mean_effect[:, 14] * 50).tolist(),

            "predicted_gain":
                float(scores[best] - scores[0]),

            "margin": MARGIN,
        }


def verify_offline(selector):

    """Reproduce the saved V2 development decisions."""

    print("\n========== OFFLINE INFERENCE REGRESSION ==========")

    records = v1.read(
        v1.DEV / "records.json"
    )

    selections = v1.read(
        v2.OUT / "selections.json"
    )

    saved_choices = selections["dev_choices"][
        "v2_local_guarded"
    ]

    assert tuple(selections["options"]) == OPTIONS
    assert len(records) == len(saved_choices) == 24

    with np.load(
        v2.OUT / "dev_transitions.npz",
        allow_pickle=False,
    ) as f:

        old_seeds = f["seeds"].copy()
        old_transitions = f["v2"].copy()
        eligible = f["eligible"].copy()

    n_eligible = 0

    for i, row in enumerate(records):

        nominal = row["nominal"]
        seed = int(nominal["seed"])

        assert seed == int(old_seeds[i])

        assert seed == int(
            selections["dev_seeds"][i]
        )

        anchor = nominal["anchor"]

        if anchor is None:

            assert not eligible[i]
            assert int(saved_choices[i]) == 0

            continue

        assert eligible[i]

        n_eligible += 1

        result = selector.predict(anchor)

        old_score = v2.local_utility(
            old_transitions[i]
        )

        old_score = old_score - old_score[0]

        # Algebraic cancellation of the V1 nominal
        # transition must preserve utility differences.
        np.testing.assert_allclose(
            result["scores"],
            old_score,
            atol=1e-10,
            rtol=0,
        )

        assert result["selected_index"] == int(
            saved_choices[i]
        ), (
            "Offline decision regression",
            seed,
            result,
            saved_choices[i],
        )

        print(
            "[PASS SELECTOR REGRESSION]",
            seed,
            result["selected"],
            result["scores"],
            flush=True,
        )

    assert n_eligible == 21

    print(
        "[PASS] All 24 development decisions reproduced"
    )

    return set(map(int, old_seeds))


def build_learned_runner(selector):

    """Adapt only option selection in the validated harness.

    The original experiment source is not modified.
    Exact source-pattern assertions prevent silent changes
    if the harness implementation has changed.
    """

    original = textwrap.dedent(
        inspect.getsource(exp.run)
    )

    replacements = [
        (
            'OPTIONS[option],',
            'OPTIONS["nominal" if option == '
            '"v2_guarded" else option],',
        ),
        (
            '        if option != "nominal":',
            '        selected_option = (\n'
            '            select_learned(anchor)\n'
            '            if option == "v2_guarded"\n'
            '            else option\n'
            '        )\n'
            '        delta = np.asarray(\n'
            '            OPTIONS[selected_option],\n'
            '            dtype=np.float64,\n'
            '        )\n'
            '        if selected_option != "nominal":',
        ),
        (
            '"option": option,',
            '"option": selected_option,',
        ),
    ]

    modified = original

    for old, new in replacements:

        assert modified.count(old) == 1, (
            "Unexpected source pattern",
            old,
            modified.count(old),
        )

        modified = modified.replace(old, new)

    compiled = compile(
        modified,
        "<isolated_learned_recovery_runner>",
        "exec",
    )

    # Save the actual adapted function source
    # for inspection and reproducibility.
    adapted_path = OUT / "adapted_runner.txt"

    if adapted_path.exists():

        assert (
            adapted_path.read_text()
            == modified
        )

    else:

        adapted_path.write_text(modified)

    def learned_run(seed, option):

        assert option == METHOD

        decisions = []

        def select_learned(anchor):

            assert not decisions, (
                "More than one learned intervention"
            )

            decision = selector.predict(anchor)

            decisions.append(decision)

            print(
                "[LEARNED OPTION]",
                json.dumps(decision),
                flush=True,
            )

            return decision["selected"]

        # Private namespace. Do not modify the
        # original experiment's globals.
        namespace = dict(exp.__dict__)

        namespace["select_learned"] = (
            select_learned
        )

        exec(compiled, namespace)

        result = namespace["run"](
            seed, option
        )

        if result["anchor"] is None:

            assert not decisions

            result["decision"] = None

        else:

            assert len(decisions) == 1

            result["decision"] = decisions[0]

        assert result["variant"] == METHOD

        return result

    return learned_run


def run_learned(seed, runner):

    original = exp.run

    exp.run = runner

    try:

        return audit.audited_run(
            seed, METHOD
        )

    finally:

        exp.run = original


def logged_run(seed, method, runner):

    path = OUT / f"{seed}_{method}.json"

    if path.exists():

        result = base.read(path)

        assert int(result["seed"]) == seed
        assert result["variant"] == method
        assert "audit" in result

        if method == METHOD:

            assert "decision" in result

        print("[RESUME]", seed, method)

        return result

    print("[RUN]", seed, method, flush=True)

    with (
        OUT / f"{seed}_{method}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            if method == METHOD:

                result = run_learned(
                    seed, runner
                )

            else:

                result = audit.audited_run(
                    seed, method
                )

    base.write(path, result)

    chosen = method

    if method == METHOD:

        chosen = (
            result["decision"]["selected"]
            if result["decision"] is not None
            else "nominal"
        )

    print(
        "[COMPLETE]", seed,
        method,
        "selected", chosen,
        "eligible", result["anchor"] is not None,
        "peak", result["max_placed"],
        "final", result["final_count"],
        "agent_s", result.get("agent_s"),
        flush=True,
    )

    return result


def check_decision(result, selector):

    anchor = result["anchor"]

    if anchor is None:

        assert result["decision"] is None

        return "nominal"

    expected = selector.predict(anchor)

    actual = result["decision"]

    assert actual["selected"] == (
        expected["selected"]
    )

    assert actual["selected_index"] == (
        expected["selected_index"]
    )

    np.testing.assert_allclose(
        actual["scores"],
        expected["scores"],
        atol=1e-10,
        rtol=0,
    )

    return actual["selected"]


def verify_selected_execution(row, selected):

    # V2 physically executed one of the same
    # three candidate controllers.
    #
    # A matching choice should therefore produce
    # the corresponding fixed-option outcome.
    #
    # This is checked only AFTER all simulations
    # have finished, never during action selection.

    learned = row[METHOD]
    reference = row[selected]

    fields = (
        "max_placed",
        "final_count",
        "steps",
        "success",
    )

    differences = {
        key: {
            "learned": learned[key],
            "fixed": reference[key],
        }
        for key in fields
        if learned[key] != reference[key]
    }

    if differences:

        print(
            "[EXECUTION MISMATCH]",
            json.dumps(differences),
            flush=True,
        )

    assert not differences, (
        "Same selected option produced different outcome",
        learned["seed"],
        selected,
        differences,
    )

    print(
        "[PASS SELECTED OPTION EXECUTION]",
        learned["seed"],
        selected,
        flush=True,
    )


def fallback(nominal, method):

    result = {
        **nominal,
        "variant": method,
        "fallback": True,
    }

    if method == METHOD:

        result["decision"] = None

    return result


def summarize_group(rows):

    n = len(rows)

    if n == 0:

        return {"scenes": 0}

    nominal = np.asarray([
        r["nominal"]["max_placed"]
        for r in rows
    ])

    nominal_final = np.asarray([
        r["nominal"]["final_count"]
        for r in rows
    ])

    fixed_y = np.asarray([
        r["y_minus_20"]["max_placed"]
        for r in rows
    ])

    rng = np.random.default_rng(20261208)

    boot = rng.integers(
        0, n, size=(10000, n)
    )

    def ci(diff):

        return np.percentile(
            diff[boot].mean(axis=1),
            [2.5, 97.5],
        ).tolist()

    oracle_options = [
        max(
            OPTIONS,
            key=lambda o: (
                row[o]["max_placed"],
                row[o]["final_count"],
                o == "nominal",
            ),
        )
        for row in rows
    ]

    oracle_peak = np.asarray([
        r[o]["max_placed"]
        for r, o in zip(
            rows, oracle_options
        )
    ])

    metrics = {}

    for method in (*METHODS, "oracle"):

        if method == "oracle":

            selected = oracle_options

            episodes = [
                r[o]
                for r, o in zip(
                    rows, selected
                )
            ]

        else:

            episodes = [
                r[method] for r in rows
            ]

            if method == METHOD:

                selected = [
                    r[METHOD]["decision"]["selected"]
                    if r[METHOD]["decision"] is not None
                    else "nominal"
                    for r in rows
                ]

            else:

                selected = [
                    method
                    if r["nominal"]["anchor"] is not None
                    else "nominal"
                    for r in rows
                ]

        peak = np.asarray([
            e["max_placed"]
            for e in episodes
        ])

        final = np.asarray([
            e["final_count"]
            for e in episodes
        ])

        gain = peak - nominal

        gain_y = peak - fixed_y

        final_gain = final - nominal_final

        stats = {
            "mean_peak": float(peak.mean()),

            "mean_final": float(final.mean()),

            "peak_gain": float(gain.mean()),

            "peak_gain_ci95": ci(gain),

            "gain_over_fixed_y":
                float(gain_y.mean()),

            "gain_over_fixed_y_ci95":
                ci(gain_y),

            "final_gain":
                float(final_gain.mean()),

            "final_gain_ci95":
                ci(final_gain),

            "peak_wins": int((gain > 0).sum()),
            "peak_losses": int((gain < 0).sum()),
            "peak_ties": int((gain == 0).sum()),

            "final_wins":
                int((final_gain > 0).sum()),

            "final_losses":
                int((final_gain < 0).sum()),

            "oracle_regret":
                float((oracle_peak - peak).mean()),

            "choices": dict(Counter(selected)),

            "interventions": sum(
                o != "nominal"
                for o in selected
            ),

            "success_rate": float(np.mean([
                bool(e["success"])
                for e in episodes
            ])),

            "mean_steps": float(np.mean([
                e["steps"] for e in episodes
            ])),

            "reached": {
                str(k): float((peak >= k).mean())
                for k in range(1, 5)
            },

            "improved_scenes": [
                int(e["seed"])
                for e, d in zip(episodes, gain)
                if d > 0
            ],

            "regressed_scenes": [
                int(e["seed"])
                for e, d in zip(episodes, gain)
                if d < 0
            ],
        }

        # Include controller statistics when exposed
        # by the existing evaluation harness.
        for key in (
            "agent_s",
            "controller_failed_grasps",
            "recoveries",
            "failed_grasp_phase_ticks",
        ):

            if all(
                isinstance(
                    e.get(key), (int, float)
                )
                for e in episodes
            ):

                stats["mean_" + key] = float(
                    np.mean([
                        e[key] for e in episodes
                    ])
                )

        metrics[method] = stats

    best_fixed = max(
        OPTIONS,
        key=lambda o: metrics[o]["mean_peak"],
    )

    best_fixed_peak = np.asarray([
        r[best_fixed]["max_placed"]
        for r in rows
    ])

    learned_peak = np.asarray([
        r[METHOD]["max_placed"]
        for r in rows
    ])

    diff_fixed = (
        learned_peak - best_fixed_peak
    )

    oracle_gain = float(
        (oracle_peak - nominal).mean()
    )

    learned_gain = float(
        (learned_peak - nominal).mean()
    )

    if all(
        "mean_agent_s" in metrics[m]
        for m in METHODS
    ):

        t0 = metrics["nominal"]["mean_agent_s"]

        if t0 > 0:

            for m in METHODS:

                metrics[m][
                    "agent_compute_ratio_to_nominal"
                ] = (
                    metrics[m]["mean_agent_s"] / t0
                )

    return {
        "scenes": n,

        "eligible": sum(
            r["nominal"]["anchor"] is not None
            for r in rows
        ),

        "metrics": metrics,

        "best_fixed": best_fixed,

        "learned_gain_over_best_fixed":
            float(diff_fixed.mean()),

        "learned_gain_over_best_fixed_ci95":
            ci(diff_fixed),

        "oracle_advantage_over_best_fixed":
            float(
                (
                    oracle_peak
                    - best_fixed_peak
                ).mean()
            ),

        "oracle_improvement_recovered": (
            learned_gain / oracle_gain
            if oracle_gain > 0
            else None
        ),
    }


def summarize(rows):

    return {
        "all_scenes": summarize_group(rows),

        "eligible_only": summarize_group([
            r for r in rows
            if r["nominal"]["anchor"] is not None
        ]),
    }


def print_summary(rows):

    report = summarize(rows)

    print(
        "\n========== CLOSED-LOOP PERFORMANCE =========="
    )

    metrics = report["all_scenes"]["metrics"]

    print(
        f'{"Method":>16}'
        f'{"Peak":>10}'
        f'{"Final":>10}'
        f'{"Gain":>10}'
        f'{"Wins":>8}'
        f'{"Losses":>8}'
    )

    for method, m in metrics.items():

        print(
            f'{method:>16}'
            f'{m["mean_peak"]:>10.3f}'
            f'{m["mean_final"]:>10.3f}'
            f'{m["peak_gain"]:>10.3f}'
            f'{m["peak_wins"]:>8}'
            f'{m["peak_losses"]:>8}'
        )

    print(
        "\n========== LEARNED SELECTOR =========="
    )

    print(json.dumps(
        metrics[METHOD], indent=2
    ))

    print(
        "Best fixed:",
        report["all_scenes"]["best_fixed"]
    )

    print(
        "Gain over best fixed:",
        report["all_scenes"][
            "learned_gain_over_best_fixed"
        ]
    )

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    args = parser.parse_args()

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    selector = Selector()

    dev_seeds = verify_offline(selector)

    runner = build_learned_runner(selector)

    archive = base.read(base.ARCHIVE)

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        OFFSET:OFFSET + SCENES
    ]

    assert len(episodes) == SCENES

    seeds = [
        int(r["scene_seed"])
        for r in episodes
    ]

    assert len(set(seeds)) == SCENES

    assert not set(seeds) & dev_seeds

    assert not (
        set(seeds)
        & selector.training_seeds
    )

    protocol = {
        "offset": OFFSET,
        "scenes": SCENES,
        "seeds": seeds,
        "methods": list(METHODS),
        "options": list(OPTIONS),
        "sample_seed": 0,
        "margin": MARGIN,

        "min_remaining": exp.MIN_REMAINING,

        "horizon": base.HORIZON,

        "primary_comparisons": [
            "v2_guarded_vs_nominal",
            "v2_guarded_vs_fixed_y",
        ],

        "model_sha256": {
            p.name: digest(p)
            for p in selector.paths
        },

        "script_sha256": {
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path(v1.__file__),
                Path(v2.__file__),
                Path(exp.__file__),
                Path(audit.__file__),
                Path(base.__file__),
            )
        },

        "archive_sha256": digest(base.ARCHIVE),

        "matching_protocol":
            "independent_physics_commands_belief",
    }

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():

        assert (
            base.read(protocol_path)
            == protocol
        )

    else:

        base.write(protocol_path, protocol)

    print("\n[PASS] Evaluation protocol fixed")
    print("[PASS] Training and development separation")
    print("[VALIDATION SEEDS]", seeds)

    if args.preflight_only:

        print("[COMPLETE] Preflight only")
        return

    wm.load_components()

    records = []

    for i, expected in enumerate(episodes):

        seed = int(expected["scene_seed"])

        print(
            "\n[SCENE]",
            i+1, "/", SCENES, seed,
            flush=True,
        )

        nominal = logged_run(
            seed, "nominal", runner
        )

        audit.check_nominal(
            nominal, expected
        )

        row = {"nominal": nominal}

        if nominal["anchor"] is None:

            for method in METHODS[1:]:

                row[method] = fallback(
                    nominal, method
                )

            print("[NO ELIGIBLE RECOVERY]", seed)

        else:

            # Execute the learned policy BEFORE
            # evaluating either fixed alternative.
            learned = logged_run(
                seed, METHOD, runner
            )

            selected = check_decision(
                learned, selector
            )

            comparison = audit.compare(
                nominal, learned
            )

            base.write(
                OUT / f"{seed}_{METHOD}_audit.json",
                comparison,
            )

            row[METHOD] = learned

            for method in OPTIONS[1:]:

                alternative = logged_run(
                    seed, method, runner
                )

                comparison = audit.compare(
                    nominal, alternative
                )

                base.write(
                    OUT / f"{seed}_{method}_audit.json",
                    comparison,
                )

                row[method] = alternative

            # Cross-check physical execution;
            # never replace learned outcomes
            # with hindsight-selected outcomes.
            verify_selected_execution(
                row, selected
            )

        records.append(row)

        base.write(
            OUT / "records.json",
            records,
        )

        base.write(
            OUT / "partial_summary.json",
            summarize(records),
        )

        print(
            "[PAIRED RESULT]",
            seed,
            "nominal",
            nominal["max_placed"],
            "fixed_x",
            row["x_minus_20"]["max_placed"],
            "fixed_y",
            row["y_minus_20"]["max_placed"],
            "learned",
            row[METHOD]["max_placed"],
            flush=True,
        )

        if (i+1) % 12 == 0:

            print_summary(records)

    assert len(records) == SCENES

    report = print_summary(records)

    base.write(
        OUT / "summary.json",
        report,
    )

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
