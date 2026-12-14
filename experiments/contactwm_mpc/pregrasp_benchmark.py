"""Complete paired pre-grasp development benchmark.

Reuse previously measured failed-state counterfactuals.
Evaluate remaining successful-state counterfactuals.
No training and no modification of the frozen controller.
"""

import argparse
import contextlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import pregrasp_oracle as oracle
from experiments.contactwm_mpc import pregrasp_ranking as rank

ROOT = Path("experiments/contactwm_mpc/runs")

SOURCE = ROOT / "grasp_20261208T170104Z"

OLD_PHYSICAL = ROOT / "pregrasp_20261208T184404Z"

OLD_RANKING = ROOT / "pregrasp_ranking_20261208T185332Z"


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            obj, indent=2, allow_nan=False
        )
    )

    tmp.replace(path)


def key(record):
    return int(record["seed"]), int(record["step"])


def collect(record, out):

    seed, step = key(record)

    with np.load(
        SOURCE / f"{seed}_{step}_anchor.npz",
        allow_pickle=False,
    ) as saved:

        data = {
            k: saved[k]
            for k in saved.files
        }

    with (
        out / f"{seed}_{step}_capture.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            anchor = oracle.locate_pregrasp(
                record, data
            )

    print(
        "[ANCHOR]", seed, step,
        "pregrasp_step", anchor["step"],
        flush=True,
    )

    # Original outcome is already known exactly from
    # the earlier matched lift experiment.
    # locate_pregrasp verified the original prefix
    # and the lift-start physical state.
    branches = {
        "original": {
            "requested_offset_mm": [0., 0., 0.],
            "applied_offset_mm": [0., 0., 0.],
            "lift_command_offset_mm": [0., 0., 0.],
            "prelift": record["initial_truth"],
            "result": record["branches"]["nominal"]["20"],
            "reused": True,
        }
    }

    for name, offset in oracle.OFFSETS.items():

        result = oracle.branch(
            record, data, anchor,
            name, offset
        )

        branches[name] = result

        print(
            "[PHYSICS]", seed, step, name,
            "success",
            result["result"]["lift_success"],
            "rise_mm",
            round(
                1000*result["result"]["rise_m"], 2
            ),
            flush=True,
        )

    row = {
        "seed": seed,
        "lift_step": step,
        "pregrasp_step": anchor["step"],
        "target": record["target"],
        "branches": branches,
        "rescued_by": [
            n for n, r in branches.items()
            if r["result"]["lift_success"]
        ],
    }

    return row


def summarize(rows):

    print("\n========== COMPLETE PREGRASP BENCHMARK ==========")

    if not rows:
        return {"anchors": 0}

    nominal = np.asarray([
        r["truth"]["original"]
        for r in rows
    ], dtype=int)

    names = list(rows[0]["truth"])

    assert all(
        set(r["truth"]) == set(names)
        for r in rows
    )

    result = {
        "anchors": len(rows),
        "scenes": len({
            r["seed"] for r in rows
        }),
        "nominal_successes": int(nominal.sum()),
        "nominal_failures": int(
            len(rows) - nominal.sum()
        ),
        "informative_anchors": sum(
            len(set(r["truth"].values())) > 1
            for r in rows
        ),
        "methods": {},
    }

    def evaluate(method, selector):

        chosen = [selector(r) for r in rows]

        success = np.asarray([
            r["truth"][n]
            for r, n in zip(rows, chosen)
        ], dtype=int)

        rescued = (success > nominal)
        regressed = (success < nominal)

        stats = {
            "successes": int(success.sum()),
            "success_rate": float(success.mean()),
            "rescues": int(rescued.sum()),
            "regressions": int(regressed.sum()),
            "net_gain": int(
                success.sum() - nominal.sum()
            ),
            "choices": dict(Counter(chosen)),
            "rescued_states": [
                [r["seed"], r["step"]]
                for r, yes in zip(rows, rescued)
                if yes
            ],
            "regressed_states": [
                [r["seed"], r["step"]]
                for r, yes in zip(rows, regressed)
                if yes
            ],
        }

        result["methods"][method] = stats

        print(
            method,
            json.dumps(stats),
            flush=True,
        )

        return stats

    evaluate(
        "original",
        lambda r: "original",
    )

    for model in (
        "contactwm", "backbone", "rigid"
    ):

        for mode in (
            "raw", "guarded", "equal_duration"
        ):

            evaluate(
                model + "_" + mode,
                lambda r, m=model, k=mode:
                    r["choices"][m][k],
            )

    fixed = {}

    for name in names:

        fixed[name] = evaluate(
            "fixed_" + name,
            lambda r, n=name: n,
        )

    evaluate(
        "oracle",
        lambda r: max(
            names,
            key=lambda n: (
                r["truth"][n],
                n == "original",
            ),
        ),
    )

    # Ranking compares candidates with equal durations.
    # Original is five actions shorter than offsets.
    result["ranking"] = {}

    for model in (
        "contactwm", "backbone", "rigid"
    ):

        correct = sum(
            r["ranking"][model]["correct"]
            for r in rows
        )

        pairs = sum(
            r["ranking"][model]["pairs"]
            for r in rows
        )

        result["ranking"][model] = {
            "informative_pairs": pairs,
            "accuracy": (
                correct/pairs if pairs else None
            ),
        }

    random_rate = float(np.mean([
        np.mean(list(r["truth"].values()))
        for r in rows
    ]))

    best_fixed = max(
        fixed,
        key=lambda n: fixed[n]["successes"],
    )

    result["best_fixed"] = best_fixed
    result["random_success_rate"] = random_rate

    result["oracle_advantage_over_best_fixed"] = (
        result["methods"]["oracle"]["successes"]
        - fixed[best_fixed]["successes"]
    )

    print(
        "\nInformative anchors:",
        result["informative_anchors"],
    )

    print("Ranking:", result["ranking"])
    print("Random success rate:", random_rate)
    print("Best fixed:", best_fixed)

    print(
        "Oracle advantage over best fixed:",
        result["oracle_advantage_over_best_fixed"],
        "additional successful grasps",
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    rank.OUT = out / "ranking"
    rank.OUT.mkdir(exist_ok=True)

    wm.load_components()

    records = read(SOURCE / "records.json")

    old_physical = {
        (r["seed"], r["lift_step"]): r
        for r in read(
            OLD_PHYSICAL / "records.json"
        )
    }

    old_ranking = {
        key(r): r
        for r in read(
            OLD_RANKING / "records.json"
        )
    }

    assert len(records) == 24
    assert len(old_physical) == 3
    assert set(old_physical) == set(old_ranking)

    completed = []

    for record in records:

        seed, step = key(record)

        physical_path = (
            out / f"{seed}_{step}_physical.json"
        )

        ranked_path = (
            out / f"{seed}_{step}_ranked.json"
        )

        if (seed, step) in old_physical:

            print(
                "[REUSE FAILED ANCHOR]",
                seed, step,
                flush=True,
            )

            physical = old_physical[(seed, step)]
            ranked = old_ranking[(seed, step)]

            write(physical_path, physical)
            write(ranked_path, ranked)

        elif ranked_path.exists():

            print(
                "[RESUME COMPLETED]",
                seed, step,
                flush=True,
            )

            ranked = read(ranked_path)

        else:

            if physical_path.exists():

                physical = read(physical_path)

                print(
                    "[RESUME PHYSICAL]",
                    seed, step,
                    flush=True,
                )

            else:

                print(
                    "[NEW SUCCESSFUL ANCHOR]",
                    seed, step,
                    flush=True,
                )

                assert record["controller_trace"]["20"][
                    "lift_success"
                ]

                physical = collect(record, out)

                write(physical_path, physical)

            # Existing ranking function reconstructs
            # belief using exact nominal replay.
            # Saved physical outcomes do not enter
            # model inference or candidate scores.
            ranked = rank.evaluate(
                record, physical
            )

            write(ranked_path, ranked)

        completed.append(ranked)

        write(
            out / "records.json",
            completed,
        )

    report = summarize(completed)

    write(
        out / "summary.json",
        report,
    )

    print("[SAVED]", out)


if __name__ == "__main__":
    main()
