"""Controlled phase/confidence ablation of integrated ContactWM.

Preserve all existing models, candidates, objectives,
controller code, checkpoints and completed evaluations.

Only change the eligibility of local MPC.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import hrwm_integrated_mpc_v1 as m

ROOT = Path("experiments/contactwm_mpc/runs")
SOURCE = ROOT / "hrwm_integrated_mpc_v1"
OUT = ROOT / "hrwm_selective_mpc_v1"

THRESHOLD = .90

ARMS = {
    "lift_analytical": ("analytical", False),
    "lift_learned": ("learned", False),
    "selective_analytical": ("analytical", True),
    "selective_learned": ("learned", True),
}

REFERENCES = (
    "nominal",
    "global",
    "analytical",
    "learned",
)

COMPARISONS = (
    ("lift_learned", "learned"),
    ("lift_analytical", "analytical"),
    ("lift_learned", "lift_analytical"),
    ("selective_learned", "lift_learned"),
    ("selective_analytical", "lift_analytical"),
    ("selective_learned", "selective_analytical"),
    ("lift_learned", "global"),
    ("selective_learned", "global"),
    ("selective_learned", "nominal"),
)


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return m.sha(p)


def save(p, obj):
    m.save(p, obj)


def release_check():
    m.release_check()


def inventory():

    proto = read(SOURCE/"protocol.json")
    summary = read(SOURCE/"summary.json")

    assert summary["complete"]
    assert summary["complete_paired_scenes"] == 12

    seeds = list(map(int, proto["seeds"]))

    assert len(seeds) == len(set(seeds)) == 12

    hashes = dict(proto["source_hashes"])

    # Verify the entire previous experiment.
    for path, digest in hashes.items():
        assert sha(path) == digest, path

    references = {}

    for seed in seeds:

        references[seed] = {}

        for arm in REFERENCES:

            path = SOURCE/f"{seed}_{arm}.json"
            row = read(path)

            assert row["seed"] == seed
            assert row["mode"] == arm

            references[seed][arm] = row
            hashes[str(path)] = sha(path)

    for path in (
        SOURCE/"protocol.json",
        SOURCE/"summary.json",
        SOURCE/"rows.json",
        Path(__file__),
        Path(m.__file__),
    ):
        hashes[str(path)] = sha(path)

    assert len(references) == 12

    print("[PASS] Existing 48 evaluations verified")
    print("[PASS] Existing model and source hashes verified")

    return seeds, references, hashes


@contextlib.contextmanager
def restricted_planner(selective):

    old_phases = m.PHASES
    old_plan = m.plan

    stats = Counter()

    confidence = []

    # Lift-only restriction.
    m.PHASES = ("lift",)

    def plan(
        policy, detached, core,
        mode, models, tick,
        original_action
    ):

        assert str(policy.phase) == "lift"

        x, g = m.belief(core)

        target = int(policy.index)

        held = float(x[target, 7])

        assert 0. <= held <= 1.00001

        stats["lift_opportunities"] += 1

        confidence.append(held)

        if selective and held >= THRESHOLD:

            stats["confident_grasp_skipped"] += 1

            return None, "confident_grasp"

        if held < .10:

            stats["very_low_confidence"] += 1

        # Unchanged original MPC implementation.
        selected, reason = old_plan(
            policy,
            detached,
            core,
            mode,
            models,
            tick,
            original_action
        )

        if selected is not None:

            assert selected["phase"] == "lift"

            selected["report"][
                "initial_held_probability"
            ] = held

            stats["planned"] += 1

            if selected["report"]["selected"] != "nominal":
                stats["changed"] += 1

        else:
            stats[str(reason)] += 1

        return selected, reason

    m.plan = plan

    try:

        yield stats, confidence

    finally:

        m.plan = old_plan
        m.PHASES = old_phases


def run(seed, arm, global_models, local_models):

    backend, selective = ARMS[arm]

    with restricted_planner(selective) as state:

        stats, confidence = state

        row = m.run(
            seed,
            backend,
            global_models,
            local_models
        )

    assert m.PHASES == ("lift", "transport")

    assert all(
        e["phase"] == "lift"
        for e in row["local_events"]
    )

    assert row["verified_local_commands"] == (
        5 * row["local_plans"]
    )

    if selective:

        assert all(
            e["initial_held_probability"] < THRESHOLD

            for e in row["local_events"]
        )

    assert stats["changed"] == (
        row["local_interventions"]
    )

    row["mode"] = arm
    row["backend"] = backend
    row["selective"] = selective

    row["selective_gates"] = dict(stats)

    row["lift_confidence"] = {
        "count": len(confidence),
        "mean": (
            float(np.mean(confidence))
            if confidence else None
        ),
        "below_threshold": sum(
            x < THRESHOLD for x in confidence
        ),
    }

    return row


def summarize(groups):

    modes = REFERENCES + tuple(ARMS)

    result = {
        "means": {},
        "paired": {},
        "scene_results": [],
    }

    for arm in modes:

        rows = [
            group[arm]
            for group in groups.values()
            if arm in group
        ]

        if not rows:
            continue

        n = len(rows)

        def average(values):
            return float(np.mean(values))

        choices = Counter()
        gates = Counter()

        for row in rows:

            choices.update(
                row["local_choices"]
            )

            gates.update(
                row.get("selective_gates", {})
            )

        peak = [r["peak"] for r in rows]
        final = [r["final"] for r in rows]

        result["means"][arm] = {
            "episodes": n,
            "peak": average(peak),
            "final": average(final),
            "peak_final_gap": average([
                p-f for p,f in zip(peak,final)
            ]),
            "four_peak": sum(p == 4 for p in peak),
            "four_final": sum(f == 4 for f in final),
            "failed_grasps": average([
                r["result"]["controller_failed_grasps"]
                for r in rows
            ]),
            "recoveries": average([
                r["result"]["recoveries"]
                for r in rows
            ]),
            "agent_s": average([
                r["result"]["agent_s"]
                for r in rows
            ]),
            "local_planning_s": average([
                r["local_planning_s"]
                for r in rows
            ]),
            "plans": sum(
                r["local_plans"] for r in rows
            ),
            "interventions": sum(
                r["local_interventions"] for r in rows
            ),
            "choices": dict(choices),
            "gates": dict(gates),
        }

    for a,b in COMPARISONS:

        matched = [
            g for g in groups.values()
            if a in g and b in g
        ]

        if not matched:
            continue

        comparison = {}

        for key in (
            "peak",
            "final",
            "peak_final_gap",
            "failed_grasps",
            "recoveries",
        ):

            def metric(r):

                if key == "peak_final_gap":
                    return r["peak"] - r["final"]

                if key == "failed_grasps":
                    return r["result"][
                        "controller_failed_grasps"
                    ]

                if key == "recoveries":
                    return r["result"]["recoveries"]

                return r[key]

            aa = [metric(g[a]) for g in matched]
            bb = [metric(g[b]) for g in matched]

            info = m.fine.paired(aa,bb)

            info.update(
                higher=sum(
                    x > y for x,y in zip(aa,bb)
                ),
                lower=sum(
                    x < y for x,y in zip(aa,bb)
                ),
                equal=sum(
                    x == y for x,y in zip(aa,bb)
                ),
            )

            comparison[key] = info

        result["paired"][a+"_vs_"+b] = comparison

    for seed, group in groups.items():

        result["scene_results"].append({
            "seed": seed,
            "outcomes": {
                arm: [r["peak"],r["final"]]

                for arm,r in group.items()
            }
        })

    result["complete_scenes"] = sum(
        all(a in g for a in modes)
        for g in groups.values()
    )

    return result


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--max-scenes", type=int, default=12
    )

    args = ap.parse_args()

    assert 1 <= args.max_scenes <= 12

    release_check()
    torch.set_num_threads(2)

    seeds, references, hashes = inventory()

    m.wm.load_components()

    gm, lm, gp, lp = m.load_models()

    protected = set(read(
        ROOT/"hrwm_development200_v1/protocol.json"
    )["protected_seeds"])

    assert not set(seeds) & protected

    assert set(seeds) <= set(gp["evaluation"])

    assert not set(seeds) & (
        set(gp["expanded_train"])
        | set(lp["expanded_train"])
        | set(lp["local_validation"])
    )

    protocol = {
        "seeds": seeds,
        "arms": {
            k:list(z)
            for k,z in ARMS.items()
        },
        "references": list(REFERENCES),
        "phases": ["lift"],
        "selective_initial_held_threshold": THRESHOLD,
        "source_hashes": hashes,
        "objective_unchanged": True,
        "candidate_generator_unchanged": True,
        "model_weights_unchanged": True,
        "training": False,
        "dataset_collection": False,
        "development_only": True,
    }

    OUT.mkdir(parents=True,exist_ok=True)

    pp = OUT/"protocol.json"

    if pp.exists():
        assert read(pp) == protocol
    else:
        assert not any(OUT.iterdir())
        save(pp, protocol)

    print("[DEVICE]", m.DEV)
    print("[FIXED COHORT]", seeds)
    print("[PHASES]", ["lift"])
    print("[SELECTIVE THRESHOLD]", THRESHOLD)
    print("[PASS] Original objectives unchanged")
    print("[PASS] Original candidates unchanged")
    print("[PASS] Protected overlap zero")

    groups = {}

    for i,seed in enumerate(
        seeds[:args.max_scenes],1
    ):

        groups[seed] = dict(references[seed])

        print(
            "\n========== SCENE",
            i,"/12",seed,
            "==========",
            flush=True
        )

        for arm in ARMS:

            path = OUT/f"{seed}_{arm}.json"

            if path.exists():

                row = read(path)

                assert row["seed"] == seed
                assert row["mode"] == arm

                label = "RESUME"

            else:

                print("[RUN]",seed,arm,flush=True)

                with (
                    OUT/f"{seed}_{arm}.log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(log):

                        row = run(seed,arm,gm,lm)

                save(path,row)

                label = "RESULT"

            groups[seed][arm] = row

            print(
                f"[{label}]",
                seed,arm,
                "peak/final",
                row["peak"],row["final"],
                "plans",row["local_plans"],
                "changed",row["local_interventions"],
                "failed_grasps",
                row["result"]["controller_failed_grasps"],
                "gates",row["selective_gates"],
                flush=True
            )

        report = summarize(groups)

        save(
            OUT/"partial_summary.json",
            report
        )

        print("[RUNNING MEANS]")

        for arm, z in report["means"].items():

            print(
                arm,
                "peak",round(z["peak"],3),
                "final",round(z["final"],3),
                "failed_grasps",
                round(z["failed_grasps"],3),
                "changed",z["interventions"],
                flush=True
            )

    for path,digest in hashes.items():
        assert sha(path) == digest, path

    release_check()

    report = summarize(groups)

    report.update(
        complete=args.max_scenes == 12,
        training=False,
        dataset_collection=False,
        protected_overlap=0,
        models_unchanged=True,
        existing_results_preserved=True,
        limitations=[
            "Reused development cohort.",
            "Phase restriction and confidence gating "
            "are experimental design choices.",
            "Held belief is not calibrated certainty.",
            "No physical failure causality established.",
        ]
    )

    save(OUT/"summary.json",report)

    save(
        OUT/"rows.json",
        [
            row
            for group in groups.values()
            for row in group.values()
        ]
    )

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(report,indent=2))

    print("[PASS] All source hashes unchanged")
    print("[PASS] All checkpoints unchanged")
    print("[PASS] Existing evaluation results preserved")
    print("[PASS] No training")
    print("[PASS] No additional collection")
    print("[PASS] Frozen 2.82 release intact")


if __name__ == "__main__":

    try:
        main()
    finally:
        release_check()
