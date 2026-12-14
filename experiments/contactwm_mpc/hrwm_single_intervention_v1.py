import ast
import gc
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    collect_hrwm_v1 as collector,
    hrwm_physical_prior_v1 as prior,
    hrwm_fine_counterfactual_v2 as cf,
    hrwm_deliberate_intervention_v2 as d,
)

from assignment.training.planning import structured_agent as wm


ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

DATA = RUNS / "hrwm_full_episode_dataset_v1"
OUT = RUNS / "hrwm_single_intervention_v1"

AUDIT = RUNS / "hrwm_task_decision_audit_v1"

METHODS = ("nominal", "explore_a", "explore_b")

EXPECTED_COLLECTOR_SHA = (
    "770911eafcaafec6429218a82e3d5f696cd0ef7e771489ffe8938c959d7d990e"
)

# Pilot selected before looking at isolated-intervention
# outcomes. It is not an oracle-winning scene.
PILOT = 9393

torch.set_num_threads(2)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)

    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)

    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def protect():

    files = prior.protected_manifest()

    for directory in (
        RUNS / "hrwm_physical_prior_v1",
        RUNS / "hrwm_physical_prior_followup_v1",
        AUDIT,
    ):

        for path in directory.rglob("*"):
            if path.is_file():
                files[str(path)] = sha(path)

    for path in (
        Path(collector.__file__),
        Path(wm.__file__),
        DATA / "protocol.json",
    ):
        files[str(path)] = sha(path)

    return files


def population():

    data = read(DATA / "protocol.json")

    model = d.v.read(d.MODELS / "protocol.json")

    forbidden = (
        set(data["validation"])
        | set(data["reserved_seeds"])
        | set(d.v.read(d.v.PROTO)["reserved_seeds"])
        | set(d.v.read(d.v.CFG)["macro_validation"])
        | set(sum(model["folds"], []))
    )

    episodes = read(AUDIT / "episodes.json")

    seeds = sorted({
        int(r["seed"]) for r in episodes
    })

    assert set(seeds) == prior.EXPECTED
    assert set(seeds) <= set(data["train"])
    assert not set(seeds) & forbidden
    assert len(seeds) == 22
    assert PILOT in seeds

    return seeds, data


# =========================================================
# Compile an isolated version of the verified collector.
#
# No original source files are modified.
#
# The original policy-action hook must consult "method"
# when deciding whether to perturb commands.
#
# Once the first block ends, that hook sees "nominal".
# The outer episode retains its real experimental label.
# =========================================================

def build_single_intervention_collector():

    source_path = Path(collector.__file__)

    actual_sha = sha(source_path)

    assert actual_sha == EXPECTED_COLLECTOR_SHA, (
        "Collector source differs from verified version",
        actual_sha,
    )

    source = inspect.getsource(collector.run_episode)
    tree = ast.parse(source)

    hooks = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "tapped_action"
    ]

    assert len(hooks) == 1
    hook = hooks[0]

    expected = ast.parse(
        "block_tick != anchor_tick and rng.random() >= .25",
        mode="eval",
    ).body

    matches = [
        node for node in ast.walk(hook)
        if isinstance(node, ast.If)
        and ast.dump(node.test) == ast.dump(expected)
    ]

    assert len(matches) == 1, (
        "Expected exactly one subsequent-exploration gate",
        len(matches),
    )

    gate = matches[0]

    assert len(gate.body) == 1
    assert isinstance(gate.body[0], ast.Return)
    assert ast.unparse(gate.body[0]) == "return (a, label)"
    assert not gate.orelse

    print("\n========== ORIGINAL EXPLORATION GATE ==========")
    print(ast.unparse(gate))

    # Preserve the original first-block intervention.
    # Disable every subsequent deliberate perturbation.

    gate.test = ast.copy_location(
        ast.parse(
            "block_tick != anchor_tick",
            mode="eval",
        ).body,
        gate.test,
    )

    ast.fix_missing_locations(tree)

    print("\n========== ISOLATED EXPLORATION GATE ==========")
    print(ast.unparse(gate))

    namespace = dict(vars(collector))

    exec(
        compile(
            tree,
            "<single_intervention_collector>",
            "exec",
        ),
        namespace,
    )

    print("[PASS] Only subsequent-exploration gate modified")
    print("[PASS] Original intervention direction preserved")
    print("[PASS] Original intervention magnitude preserved")
    print("[PASS] Original feedback controller preserved")

    return namespace["run_episode"], ast.unparse(tree)


# =========================================================
# Validate against original archives.
# =========================================================

def archived_episode(seed, method):

    return collector.load_episode(
        DATA / "train" / str(seed),
        method,
    )


def get_anchor_row(arrays, anchor):

    i = np.flatnonzero(
        arrays["tick"] == anchor
    )

    assert len(i) == 1, (
        "Missing or duplicate anchor", anchor
    )

    return int(i[0])


def verify_nominal(arrays, meta, old, oldmeta):

    assert meta["seed"] == oldmeta["seed"]
    assert meta["anchor_tick"] == oldmeta["anchor_tick"]
    assert meta["peak"] == oldmeta["peak"]
    assert meta["final"] == oldmeta["final"]
    assert meta["executed_ticks"] == oldmeta["executed_ticks"]

    assert meta["action_hash"] == oldmeta["action_hash"]

    for key in (
        "executed_actions",
        "official_count_ticks",
        "official_placed_ticks",
        "tick",
        "frame_hash",
        "action_prefix_hash",
    ):

        np.testing.assert_array_equal(
            arrays[key],
            old[key],
            err_msg="Nominal replay mismatch: " + key,
        )

    assert len(arrays["modified_ticks"]) == 0

    print(
        "[PASS] Archived nominal reproduced exactly",
        meta["seed"],
        flush=True,
    )


def verify_alternative(
    arrays,
    meta,
    old,
    oldmeta,
    nominal,
):

    t = int(oldmeta["anchor_tick"])

    assert meta["anchor_tick"] == t
    assert meta["seed"] == oldmeta["seed"]
    assert meta["method"] == oldmeta["method"]

    assert len(arrays["executed_actions"]) >= t+5

    new_i = get_anchor_row(arrays, t)
    old_i = get_anchor_row(old, t)
    nom_i = get_anchor_row(nominal, t)

    # The initial intervention must reproduce the
    # commands already studied in the frozen diagnostic.

    np.testing.assert_array_equal(
        arrays["executed_actions"][:t+5],
        old["executed_actions"][:t+5],
        err_msg="Original intervention replay mismatch",
    )

    np.testing.assert_array_equal(
        arrays["action_block"][new_i],
        old["action_block"][old_i],
    )

    np.testing.assert_array_equal(
        arrays["executed_actions"][:t],
        nominal["executed_actions"][:t],
    )

    assert not np.array_equal(
        arrays["action_block"][new_i],
        nominal["action_block"][nom_i],
    )

    changed = np.asarray(
        arrays["modified_ticks"],
        dtype=np.int64,
    ).reshape(-1)

    assert len(changed) > 0

    assert np.all(changed >= t)
    assert np.all(changed < t+5), (
        "Intervention isolation failed",
        meta["seed"],
        meta["method"],
        changed.tolist(),
    )

    assert len(np.unique(changed)) <= 5

    # Verify identical information available
    # to the original controller at the branch point.

    for key in nominal:

        if (
            key.startswith("obs_")
            or key.startswith("controller_")
            or key in (
                "frame_hash",
                "action_prefix_hash",
                "label_object_pose",
                "label_object_velocity",
                "label_object_support",
                "label_object_hand_contacts",
                "label_current_count",
                "label_running_peak",
            )
        ):

            np.testing.assert_array_equal(
                nominal[key][nom_i],
                arrays[key][new_i],
                err_msg="Initial-state mismatch: " + key,
            )

    print(
        "[PASS] Exact initial intervention",
        meta["seed"],
        meta["method"],
        "anchor", t,
        "modified_ticks", changed.tolist(),
        flush=True,
    )

    print(
        "[PASS] No recorded deliberate modification "
        "after the anchor block",
        flush=True,
    )


def verify_score(arrays, meta):

    count = np.asarray(
        arrays["official_count_ticks"]
    )

    placed = np.asarray(
        arrays["official_placed_ticks"]
    )

    assert count.ndim == placed.ndim == 1
    assert len(count) == meta["executed_ticks"]
    assert len(placed) == meta["executed_ticks"]

    assert int(placed.max()) == meta["peak"]
    assert int(count[-1]) == meta["final"]

    assert 0 <= meta["final"] <= 4
    assert 0 <= meta["peak"] <= 4

    assert meta["official_episode_score_verified"]
    assert meta["executed_actions_verified"]


# =========================================================
# Collect one matched scene.
# =========================================================

def collect_scene(run, seed, phase):

    directory = OUT / "development" / str(seed)
    directory.mkdir(parents=True, exist_ok=True)

    episodes = {}

    for method in METHODS:

        print(
            "\n[RUN]", seed, phase, method,
            flush=True,
        )

        old, oldmeta = archived_episode(
            seed, method
        )

        path = directory / f"{method}.npz"
        metadata = directory / f"{method}.json"

        if path.exists() or metadata.exists():

            assert path.exists() and metadata.exists(), (
                "Incomplete saved episode", path
            )

            arrays, meta = collector.load_episode(
                directory, method
            )

            print("[RESUME]", seed, method)

        else:

            arrays, meta = run(
                seed, method, phase
            )

        verify_score(arrays, meta)

        if method == "nominal":

            verify_nominal(
                arrays, meta,
                old, oldmeta,
            )

        else:

            verify_alternative(
                arrays, meta,
                old, oldmeta,
                episodes["nominal"][0],
            )

        if not path.exists():

            collector.save_episode(
                directory,
                method,
                arrays,
                meta,
            )

        episodes[method] = arrays, meta

        print(
            "[OUTCOME]",
            seed,
            method,
            "peak", meta["peak"],
            "final", meta["final"],
            "ticks", meta["executed_ticks"],
            flush=True,
        )

        del old, oldmeta
        gc.collect()

    group = collector.verify_group(episodes)

    assert group["verified"]
    assert group["matched_anchor"]

    rows = []

    for method, (arrays, meta) in episodes.items():

        t = int(meta["anchor_tick"])

        count = arrays["official_count_ticks"]

        row = {
            "seed": seed,
            "phase": phase,
            "method": method,
            "anchor_tick": t,
            "peak": int(meta["peak"]),
            "final": int(meta["final"]),
            "executed_ticks": int(meta["executed_ticks"]),
            "four_reached": bool(meta["peak"] == 4),
            "four_final": bool(meta["final"] == 4),
            "modified_ticks": int(
                len(arrays["modified_ticks"])
            ),
            "npz_sha256": sha(
                directory / f"{method}.npz"
            ),
        }

        for horizon in (5, 40, 80, 160):

            endpoint = t+horizon-1

            if endpoint < len(count):

                row[f"count_h{horizon}"] = int(
                    count[endpoint]
                )

        rows.append(row)

    result_path = directory / "verified_group.json"

    result = {
        "seed": seed,
        "phase": phase,
        "verified": True,
        "episodes": rows,
    }

    if result_path.exists():

        assert read(result_path) == result

    else:

        save(result_path, result)

    print(
        "[PASS GROUP]", seed,
        [(r["method"], r["peak"], r["final"])
         for r in rows],
        flush=True,
    )

    del episodes
    gc.collect()

    return rows


# =========================================================
# Actual task-outcome analysis.
# =========================================================

def summarize(rows):

    groups = {}

    for r in rows:
        groups.setdefault(r["seed"], {})[
            r["method"]
        ] = r

    assert all(
        set(group) == set(METHODS)
        for group in groups.values()
    )

    report = {
        "scenes": len(groups),
        "methods": {},
        "comparisons": {},
        "oracles": {},
    }

    for method in METHODS:

        selected = [
            group[method]
            for group in groups.values()
        ]

        report["methods"][method] = {
            key: float(np.mean([
                row[key] for row in selected
            ]))
            for key in (
                "peak",
                "final",
                "four_reached",
                "four_final",
                "executed_ticks",
            )
        }

    for metric in ("peak", "final"):

        nominal = {
            seed: float(group["nominal"][metric])
            for seed, group in groups.items()
        }

        report["comparisons"][metric] = {}

        for method in METHODS[1:]:

            selected = {
                seed: float(group[method][metric])
                for seed, group in groups.items()
            }

            gains = [
                selected[s]-nominal[s]
                for s in nominal
            ]

            report["comparisons"][metric][method] = {
                "paired": cf.paired(
                    selected, nominal
                ),
                "improved": sum(g > 0 for g in gains),
                "harmed": sum(g < 0 for g in gains),
                "unchanged": sum(g == 0 for g in gains),
            }

        best = {
            seed: max(
                group.values(),
                key=lambda row: (
                    row[metric],
                    row["method"] == "nominal",
                ),
            )
            for seed, group in groups.items()
        }

        selected = {
            seed: float(row[metric])
            for seed, row in best.items()
        }

        gains = {
            seed: selected[seed]-nominal[seed]
            for seed in nominal
        }

        report["oracles"][metric] = {
            "nominal_mean": float(
                np.mean(list(nominal.values()))
            ),
            "oracle_mean": float(
                np.mean(list(selected.values()))
            ),
            "paired": cf.paired(
                selected, nominal
            ),
            "improved_scenes": sum(
                g > 0 for g in gains.values()
            ),
            "winning_interventions": [
                {
                    "seed": seed,
                    "phase": best[seed]["phase"],
                    "method": best[seed]["method"],
                    "gain": gain,
                }
                for seed, gain in gains.items()
                if gain > 0
            ],
        }

    # One consistent retrospective selection strategy:
    # final count first, then peak, then nominal.
    # This avoids presenting separate optimistic bounds
    # as one achievable policy.

    chosen = [
        max(
            group.values(),
            key=lambda r: (
                r["final"],
                r["peak"],
                r["method"] == "nominal",
            ),
        )
        for group in groups.values()
    ]

    report["final_priority_oracle"] = {
        key: float(np.mean([
            r[key] for r in chosen
        ]))
        for key in (
            "peak", "final", "four_final"
        )
    }

    return report


def main():

    seeds, protocol = population()

    before = protect()

    run, modified_source = (
        build_single_intervention_collector()
    )

    OUT.mkdir(parents=True, exist_ok=True)

    protocol_path = OUT / "protocol.json"

    manifest = {
        "experiment": "isolated_first_motor_block",
        "seeds": seeds,
        "pilot": PILOT,
        "methods": list(METHODS),
        "collector_sha256": sha(
            collector.__file__
        ),
        "source_protocol_sha256": sha(
            DATA / "protocol.json"
        ),
        "intervention_ticks": 5,
        "later_deliberate_perturbations": False,
        "training": False,
        "protected_scene_overlap": 0,
        "protected_manifest": before,
        "headroom_targets": {
            "peak_gain": 0.15,
            "final_gain": 0.25,
        },
        "limitations": [
            "Previously examined development scenes.",
            "Exact first-block replay, not online "
            "candidate generation.",
            "Subsequent nominal-controller actions "
            "may differ because the state has changed.",
            "Oracle is retrospective and not deployable.",
        ],
    }

    if protocol_path.exists():

        assert read(protocol_path) == manifest

    else:

        save(protocol_path, manifest)

    source_path = OUT / "compiled_collector.txt"

    if source_path.exists():

        assert source_path.read_text() == modified_source

    else:

        with source_path.open("x") as f:
            f.write(modified_source)

    for name in ("rows.json", "summary.json"):

        assert not (OUT / name).exists(), (
            "Experiment already finalized", name
        )

    try:

        wm.load_components()

        order = [PILOT] + [
            seed for seed in seeds
            if seed != PILOT
        ]

        rows = []

        for i, seed in enumerate(order, 1):

            phase = protocol[
                "phase_by_seed"
            ][str(seed)]

            print(
                "\n========== SCENE",
                i, "/", len(order),
                seed, phase,
                "==========",
                flush=True,
            )

            rows.extend(
                collect_scene(run, seed, phase)
            )

            if i == 1:

                print(
                    "\n[PASS] Three-episode regression "
                    "test complete. Continuing all "
                    "development scenes.",
                    flush=True,
                )

                for path, expected in before.items():
                    assert sha(path) == expected, path

        assert len(rows) == 66

        report = summarize(rows)

        report["by_phase"] = {
            phase: summarize([
                r for r in rows
                if r["phase"] == phase
            ])
            for phase in sorted({
                r["phase"] for r in rows
            })
        }

        save(OUT / "rows.json", rows)
        save(OUT / "summary.json", report)

        print("\n========== FINAL TASK RESULTS ==========")

        for method, values in report["methods"].items():

            print(
                method,
                json.dumps(values),
            )

        print("\n========== PAIRED COMPARISONS ==========")

        print(json.dumps(
            report["comparisons"],
            indent=2,
        ))

        print("\n========== ISOLATED INTERVENTION HEADROOM ==========")

        print(json.dumps(
            report["oracles"],
            indent=2,
        ))

        print("\n========== FINAL-PRIORITY ORACLE ==========")

        print(json.dumps(
            report["final_priority_oracle"],
            indent=2,
        ))

        print("\n========== PHASE HEADROOM ==========")

        for phase, values in report["by_phase"].items():

            print(
                phase,
                "scenes", values["scenes"],
                "peak_gain",
                values["oracles"]["peak"]["paired"]["delta"],
                "final_gain",
                values["oracles"]["final"]["paired"]["delta"],
            )

    finally:

        for path, expected in before.items():

            assert sha(path) == expected, (
                "Protected artifact modified",
                path,
            )

        print(
            "[PASS] Protected research artifacts unchanged"
        )

    print("[PASS] Training runs: 0")
    print("[PASS] Protected scene overlap: 0")
    print("[PASS] Matched scene groups: 22")
    print("[SAVED]", OUT / "summary.json")


if __name__ == "__main__":
    main()
