import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    hrwm_physical_prior_v1 as p,
    hrwm_deliberate_intervention_v2 as d,
    hrwm_fine_counterfactual_v2 as cf,
)

ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

SOURCE = RUNS / "hrwm_physical_prior_v1"
FOLLOWUP = RUNS / "hrwm_physical_prior_followup_v1"

OUT = RUNS / "hrwm_task_decision_audit_v1"

METHODS = (
    "nominal",
    "explore_a",
    "explore_b",
)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)

    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    with Path(path).open("x") as f:
        json.dump(
            obj,
            f,
            indent=2,
            allow_nan=False,
        )


def mean(z):
    return float(np.mean(z)) if len(z) else None


def protect():
    result = p.protected_manifest()

    for directory in (SOURCE, FOLLOWUP):

        for path in directory.rglob("*"):

            if path.is_file():
                result[str(path)] = sha(path)

    return result


def check_population(reference):

    p.verify_reference(reference)

    data = d.v.read(d.DATA / "protocol.json")
    model = d.v.read(d.MODELS / "protocol.json")

    forbidden = (
        set(data["validation"])
        | set(data["reserved_seeds"])
        | set(
            d.v.read(d.v.PROTO)["reserved_seeds"]
        )
        | set(
            d.v.read(d.v.CFG)["macro_validation"]
        )
        | set(sum(model["folds"], []))
    )

    seeds = {
        int(r["seed"]) for r in reference
    }

    assert seeds == p.EXPECTED
    assert seeds <= set(data["train"])
    assert not seeds & forbidden

    return sorted(seeds)


def extract_count_trace(raw):

    candidates = (
        "official_count_ticks",
        "official_placed_ticks",
    )

    available = []

    for name in candidates:

        if name not in raw:
            continue

        z = np.asarray(raw[name])

        if not len(z):
            continue

        if z.ndim != 1:
            continue

        if not np.isfinite(z).all():
            continue

        if np.min(z) < 0 or np.max(z) > 4:
            continue

        if not np.allclose(z, np.rint(z)):
            continue

        available.append(
            (name, z.astype(np.int64))
        )

    assert available, (
        "No verified one-dimensional count trace",
        list(raw),
    )

    name, trace = available[0]

    if len(available) > 1:

        for other_name, other_trace in available[1:]:

            np.testing.assert_array_equal(
                trace,
                other_trace,
                err_msg=(
                    "Official count trace disagreement: "
                    + name + " vs " + other_name
                )
            )

        print(
            "[COUNT FIELD AUDIT]",
            [
                (
                    key,
                    len(value),
                    int(value.max()),
                    int(value[-1]),
                )
                for key, value in available
            ],
            flush=True,
        )

    return name, trace


def episode_metrics(seed, phase, anchor, method):

    directory = d.DATA / "train" / str(seed)

    path = directory / f"{method}.npz"
    meta = d.v.read(
        directory / f"{method}.json"
    )

    assert meta["seed"] == seed
    assert meta["anchor_tick"] == anchor
    assert meta["method"] == method
    assert meta["executed_actions_verified"]
    assert meta["official_episode_score_verified"]
    assert sha(path) == meta["npz_sha256"]

    required = (
        "executed_actions",
        "modified_ticks",
        "tick",
    )

    with np.load(path, allow_pickle=False) as raw:

        assert all(
            key in raw.files for key in required
        )

        count_field, count = extract_count_trace(raw)

        actions = raw["executed_actions"]
        ticks = raw["tick"]
        modified = raw["modified_ticks"]

        assert actions.ndim == 2
        assert actions.shape[1] == 25
        assert len(actions) == meta["executed_ticks"]

        modified = np.asarray(
            modified, dtype=np.int64
        ).reshape(-1)

        assert np.all(modified >= 0)

        scheduled_modified = np.unique(modified)

        unexecuted_modified = scheduled_modified[
            scheduled_modified >= len(actions)
        ]

        modified = scheduled_modified[
            scheduled_modified < len(actions)
        ]

        if len(unexecuted_modified):

            print(
                "[EARLY TERMINATION AUDIT]",
                seed, method,
                "executed_ticks", len(actions),
                "scheduled_modifications",
                len(scheduled_modified),
                "in_horizon_modifications",
                len(modified),
                "beyond_horizon",
                len(unexecuted_modified),
                "first_beyond_horizon",
                int(unexecuted_modified.min()),
                flush=True,
            )

        assert np.all(modified < len(actions))

        if method == "nominal":
            assert len(modified) == 0
        else:
            assert np.any(
                (modified >= anchor)
                & (modified < anchor + 5)
            )

        # Distinguish motor-tick traces from
        # camera-boundary traces.
        #
        # Do not invent timestamps for an
        # unrecognized recording format.

        if len(count) == len(actions):

            count_time = np.arange(len(count))

        elif len(count) == len(actions) + 1:

            count_time = np.arange(len(count))

        elif len(count) == len(ticks):

            count_time = np.asarray(ticks)

        else:
            raise AssertionError(
                (
                    "Unknown count trace alignment",
                    seed,
                    method,
                    len(count),
                    len(actions),
                    len(ticks),
                )
            )

        record = {
            "seed": seed,
            "phase": phase,
            "method": method,
            "anchor_tick": anchor,
            "count_field": count_field,
            "count_trace_length": len(count),
            "executed_ticks": len(actions),
            "peak_count": int(count.max()),
            "final_count": int(count[-1]),
            "four_reached": bool(count.max() == 4),
            "four_final": bool(count[-1] == 4),
            "modified_ticks_total": int(len(modified)),
            "scheduled_modified_ticks_total": int(
                len(scheduled_modified)
            ),
            "unexecuted_modified_ticks": int(
                len(unexecuted_modified)
            ),
            "modified_first_block": int(np.sum(
                (modified >= anchor)
                & (modified < anchor + 5)
            )),
            "modified_after_first_block": int(np.sum(
                modified >= anchor + 5
            )),
            "modified_after_80_ticks": int(np.sum(
                modified >= anchor + 80
            )),
            "npz_sha256": meta["npz_sha256"],
        }

        for h in (5, 40, 80):

            valid = count_time <= anchor + h

            if valid.any():

                record[f"count_h{h}"] = int(
                    count[np.flatnonzero(valid)[-1]]
                )

        for level in range(1, 5):

            reached = np.flatnonzero(count >= level)

            if len(reached):

                record[
                    f"first_count{level}_tick"
                ] = int(
                    count_time[reached[0]]
                )

        return record


def oracle(rows, metric, alternative):

    by = defaultdict(list)

    for r in rows:
        by[r["seed"]].append(r)

    nominal_values = {}
    chosen_values = {}

    choices = []

    for seed, group in sorted(by.items()):

        assert len(group) == 3

        nominal = next(
            r for r in group
            if r["method"] == "nominal"
        )

        if alternative == "oracle":

            # Prefer nominal on ties.
            best = max(
                group,
                key=lambda r: (
                    r[metric],
                    r["method"] == "nominal",
                )
            )

        else:

            best = next(
                r for r in group
                if r["method"] == alternative
            )

        a = float(nominal[metric])
        b = float(best[metric])

        nominal_values[seed] = a
        chosen_values[seed] = b

        choices.append({
            "seed": seed,
            "phase": nominal["phase"],
            "chosen": best["method"],
            "nominal": a,
            "alternative": b,
            "gain": b-a,
            "later_modified_ticks": best[
                "modified_after_first_block"
            ],
        })

    return {
        "nominal": mean(
            list(nominal_values.values())
        ),
        "selected": mean(
            list(chosen_values.values())
        ),
        "paired": cf.paired(
            chosen_values,
            nominal_values,
        ),
        "improved_scenes": sum(
            r["gain"] > 0 for r in choices
        ),
        "worsened_scenes": sum(
            r["gain"] < 0 for r in choices
        ),
        "unchanged_scenes": sum(
            r["gain"] == 0 for r in choices
        ),
        "choices": choices,
    }


def headroom_report(rows):

    result = {}

    subsets = {
        "all": rows,
        **{
            phase: [
                r for r in rows
                if r["phase"] == phase
            ]
            for phase in sorted({
                r["phase"] for r in rows
            })
        },
    }

    for phase, subset in subsets.items():

        rec = {
            "scenes": len({
                r["seed"] for r in subset
            }),
            "methods": {},
        }

        for method in METHODS:

            selected = [
                r for r in subset
                if r["method"] == method
            ]

            rec["methods"][method] = {
                "peak": mean([
                    r["peak_count"]
                    for r in selected
                ]),
                "final": mean([
                    r["final_count"]
                    for r in selected
                ]),
                "four_reached": mean([
                    r["four_reached"]
                    for r in selected
                ]),
                "four_final": mean([
                    r["four_final"]
                    for r in selected
                ]),
                "modified_after_first_block": mean([
                    r["modified_after_first_block"]
                    for r in selected
                ]),
            }

        for metric in (
            "peak_count",
            "final_count",
        ):

            rec[metric] = {
                choice: oracle(
                    subset, metric, choice
                )
                for choice in (
                    "explore_a",
                    "explore_b",
                    "oracle",
                )
            }

        result[phase] = rec

    return result


def compare_existing_predictions(reference, episodes):

    index = {
        (r["seed"], r["method"]): r
        for r in episodes
    }

    rows = []

    for r in reference:

        a_name, b_name = r["branches"]

        a = index[r["seed"], a_name]
        b = index[r["seed"], b_name]

        rows.append({
            "seed": r["seed"],
            "phase": r["phase"],
            "h": r["h"],
            "strict_identity": r["strict_identity"],
            "branches": r["branches"],
            "peak_difference": (
                b["peak_count"]-a["peak_count"]
            ),
            "final_difference": (
                b["final_count"]-a["final_count"]
            ),
            "actual_effect_mm": float(np.mean(
                np.linalg.norm(
                    np.asarray(
                        r["actual_displacement_mm"]
                    ),
                    axis=-1,
                )
            )),
            "metrics": {
                name: r["metrics"][name]
                for name in (
                    "zero",
                    "rigid",
                    "original",
                    "action",
                    "exact_q",
                    "dynamic_rigid",
                    "anchored_fine",
                )
            },
        })

    return rows


def summarize_relevance(rows):

    result = {}

    for h in (1, 8, 16):

        result[str(h)] = {}

        horizon = [
            r for r in rows
            if r["h"] == h
        ]

        for metric in (
            "peak_difference",
            "final_difference",
        ):

            outcome_changed = [
                r for r in horizon
                if r[metric] != 0
            ]

            outcome_same = [
                r for r in horizon
                if r[metric] == 0
            ]

            rec = {}

            for label, subset in (
                ("outcome_changed", outcome_changed),
                ("outcome_same", outcome_same),
            ):

                by = defaultdict(list)

                for row in subset:

                    for method, metrics in (
                        row["metrics"].items()
                    ):

                        for key in (
                            "error_mm",
                            "active_error_mm",
                            "inactive_error_mm",
                        ):

                            if key in metrics:

                                by[
                                    method,
                                    key,
                                    row["seed"],
                                ].append(metrics[key])

                method_summary = {}

                for method in (
                    "zero",
                    "rigid",
                    "original",
                    "action",
                    "exact_q",
                    "dynamic_rigid",
                    "anchored_fine",
                ):

                    method_summary[method] = {}

                    for key in (
                        "error_mm",
                        "active_error_mm",
                        "inactive_error_mm",
                    ):

                        values = [
                            mean(z)
                            for (m, k, seed), z
                            in by.items()
                            if m == method and k == key
                        ]

                        method_summary[
                            method
                        ][key] = mean(values)

                rec[label] = {
                    "pairs": len(subset),
                    "scenes": len({
                        r["seed"] for r in subset
                    }),
                    "methods": method_summary,
                }

            result[str(h)][metric] = rec

    return result


def main():

    assert not OUT.exists(), OUT

    before = protect()

    reference = read(SOURCE / "rows.json")

    seeds = check_population(reference)

    print("[PASS] Accepted scenes:", len(seeds))
    print("[PASS] Protected scene overlap: 0")

    episodes = []

    try:

        for seed in seeds:

            selected = [
                r for r in reference
                if r["seed"] == seed
            ]

            anchors = {
                int(r["t"]) for r in selected
            }

            phases = {
                r["phase"] for r in selected
            }

            assert len(anchors) == 1
            assert len(phases) == 1

            anchor = next(iter(anchors))
            phase = next(iter(phases))

            group = d.v.read(
                d.DATA / "train"
                / str(seed) / "group.json"
            )

            assert group["verified"]
            assert group["partition"] == "train"
            assert group["matched_anchor"]

            for method in METHODS:

                row = episode_metrics(
                    seed,
                    phase,
                    anchor,
                    method,
                )

                episodes.append(row)

            print(
                "[SCENE]", seed, phase,
                [
                    (
                        r["method"],
                        r["peak_count"],
                        r["final_count"],
                        r["modified_after_first_block"],
                    )
                    for r in episodes[-3:]
                ],
                flush=True,
            )

        assert len(episodes) == 66

        headroom = headroom_report(episodes)

        relevance_rows = (
            compare_existing_predictions(
                reference, episodes
            )
        )

        relevance = summarize_relevance(
            relevance_rows
        )

        OUT.mkdir(parents=True, exist_ok=False)

        save(OUT / "episodes.json", episodes)
        save(OUT / "headroom.json", headroom)

        save(
            OUT / "prediction_relevance_rows.json",
            relevance_rows,
        )

        save(
            OUT / "prediction_relevance.json",
            relevance,
        )

        save(
            OUT / "protocol.json",
            {
                "seeds": seeds,
                "episodes": len(episodes),
                "training": False,
                "new_simulations": 0,
                "new_model_rollouts": 0,
                "protected_scenes_opened": 0,
                "source_rows_sha256": sha(
                    SOURCE / "rows.json"
                ),
                "protected_manifest": before,
                "limitations": [
                    "Adaptive development scenes.",
                    "Branch outcomes include subsequent "
                    "feedback and motor interventions.",
                    "Oracle branch selection is not "
                    "deployable planning.",
                    "Peak and final oracles are "
                    "separate optimistic bounds.",
                    "Association of prediction error "
                    "with outcome changes is not "
                    "an action-ranking evaluation.",
                    "Per-phase subsets are small.",
                    "Modification indices beyond the "
                    "executed horizon are counted separately "
                    "and excluded from executed-horizon counts.",
                    "In-horizon indices do not independently "
                    "prove the perturbation magnitude.",
                ],
            },
        )

        print("\n========== TASK-LEVEL HEADROOM ==========")

        for phase, rec in headroom.items():

            print(
                "\n[PHASE]", phase,
                "scenes", rec["scenes"]
            )

            for method, values in (
                rec["methods"].items()
            ):

                print(
                    method,
                    json.dumps(values),
                )

            for metric in (
                "peak_count",
                "final_count",
            ):

                for choice in (
                    "explore_a",
                    "explore_b",
                    "oracle",
                ):

                    values = rec[metric][choice]

                    print(
                        "[HEADROOM]",
                        metric,
                        choice,
                        json.dumps({
                            k: v
                            for k, v in values.items()
                            if k != "choices"
                        }),
                    )

                for r in rec[metric][
                    "oracle"
                ]["choices"]:

                    if r["gain"] > 0:

                        print(
                            "[ORACLE WIN]",
                            metric,
                            json.dumps(r),
                        )

        print(
            "\n========== PREDICTION RELEVANCE =========="
        )

        for h, metrics in relevance.items():

            for metric, subsets in metrics.items():

                print(
                    "\n[HORIZON]", int(h)*5,
                    metric,
                )

                for name, rec in subsets.items():

                    print(
                        name,
                        "pairs", rec["pairs"],
                        "scenes", rec["scenes"],
                        json.dumps(rec["methods"]),
                    )

    finally:

        for path, expected in before.items():

            assert sha(path) == expected, (
                "Protected artifact changed",
                path,
            )

        print(
            "[PASS] Existing research artifacts unchanged"
        )

    print("[PASS] New simulations: 0")
    print("[PASS] New training runs: 0")
    print("[PASS] New model rollouts: 0")
    print("[PASS] Protected scenes opened: 0")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
