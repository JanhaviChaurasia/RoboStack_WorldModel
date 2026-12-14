"""Extend the frozen selective MPC to remaining global development scenes.

No threshold tuning.
No new models.
No training or dataset collection.
"""

import contextlib
import json
from pathlib import Path

import torch

from . import hrwm_selective_mpc_v1 as s

m = s.m

ROOT = Path("experiments/contactwm_mpc/runs")

SOURCE = ROOT/"hrwm_selective_mpc_v1"
GLOBAL_LIVE = ROOT/"hrwm_expanded_global_live_v1"
OUT = ROOT/"hrwm_selective_mpc_extension_v1"

ARMS = (
    "selective_analytical",
    "selective_learned",
)

REFS = (
    "nominal",
    "global",
)


def read(p):
    return json.loads(Path(p).read_text())


def main():

    m.release_check()
    torch.set_num_threads(2)

    previous = read(SOURCE/"protocol.json")
    previous_summary = read(SOURCE/"summary.json")

    assert previous_summary["complete"]
    assert previous_summary["complete_scenes"] == 12

    assert previous[
        "selective_initial_held_threshold"
    ] == s.THRESHOLD == .90

    hashes = dict(previous["source_hashes"])

    for path,digest in hashes.items():
        assert m.sha(path)==digest,path

    for path in (
        SOURCE/"protocol.json",
        SOURCE/"summary.json",
        SOURCE/"rows.json",
        Path(__file__),
    ):
        hashes[str(path)] = m.sha(path)

    for path in sorted(SOURCE.glob("[0-9]*_*.json")):
        hashes[str(path)] = m.sha(path)

    print("[PASS] Selective controller frozen")
    print("[PASS] All original source hashes verified")

    m.wm.load_components()

    gm,lm,gp,lp = m.load_models()

    development = set(map(int,gp["evaluation"]))

    prior = set(map(int,previous["seeds"]))

    assert len(development)==40
    assert len(prior)==12
    assert prior <= development

    seeds = sorted(development-prior)

    assert len(seeds)==28

    protected = set(read(
        ROOT/"hrwm_development200_v1/protocol.json"
    )["protected_seeds"])

    excluded = (
        protected
        | set(gp["expanded_train"])
        | set(lp["expanded_train"])
        | set(lp["local_validation"])
        | prior
    )

    assert not set(seeds)&excluded

    # Discover the archived global-live records.
    # Accept only identifiable per-episode rows.
    # Stop before simulation if any reference
    # is missing or inconsistent.

    refs = {}

    def register(row,path):

        if not isinstance(row,dict):
            return

        required = {"seed","mode","peak","final"}

        if not required <= set(row):
            return

        seed = int(row["seed"])
        mode = row["mode"]

        if seed not in seeds:
            return

        if mode not in ("nominal","expanded"):
            return

        key = (seed,mode)

        if key in refs:

            assert (
                refs[key]["peak"],
                refs[key]["final"]
            ) == (
                row["peak"],row["final"]
            ),key

        else:
            refs[key] = row

        hashes[str(path)] = m.sha(path)

    def scan(obj,path):

        if isinstance(obj,list):

            for item in obj:
                scan(item,path)

        elif isinstance(obj,dict):

            register(obj,path)

            for value in obj.values():

                if isinstance(value,(dict,list)):
                    scan(value,path)

    for path in sorted(GLOBAL_LIVE.rglob("*.json")):

        scan(read(path),path)

    missing = [
        (seed,mode)

        for seed in seeds
        for mode in ("nominal","expanded")

        if (seed,mode) not in refs
    ]

    if missing:

        print("[MISSING REFERENCE RECORDS]",missing)

        print("[AVAILABLE KEYS]",sorted(refs))

        raise RuntimeError(
            "Archived global reference schema "
            "requires inspection. No simulation started."
        )

    groups = {}

    for seed in seeds:

        groups[seed]={}

        for original,alias in (
            ("nominal","nominal"),
            ("expanded","global"),
        ):

            row=dict(refs[(seed,original)])

            # Normalize archived global references
            # to the integrated evaluation schema.

            assert "result" in row,(seed,original)

            row["mode"]=alias

            for key,default in (
                ("local_choices",{}),
                ("local_planning_s",0.),
                ("local_plans",0),
                ("local_interventions",0),
            ):
                row[key]=default

            groups[seed][alias]=row

    print("[PASS] All 56 archived references found")
    print("[NEW COHORT]",seeds)
    print("[PREVIOUS LOCAL DEVELOPMENT OVERLAP] 0")
    print("[PROTECTED OVERLAP] 0")
    print("[TRAINING OVERLAP] 0")

    protocol = {
        "seeds":seeds,
        "arms":list(ARMS),
        "references":list(REFS),
        "threshold":s.THRESHOLD,
        "source_hashes":hashes,
        "training":False,
        "dataset_collection":False,
        "development_only":True,
    }

    OUT.mkdir(parents=True,exist_ok=True)

    pp=OUT/"protocol.json"

    if pp.exists():
        assert read(pp)==protocol
    else:
        assert not any(OUT.iterdir())
        m.save(pp,protocol)

    # Reuse existing summarizer with comparisons
    # restricted to the arms in this extension.

    old_refs=s.REFERENCES
    old_arms=s.ARMS
    old_comparisons=s.COMPARISONS

    s.REFERENCES=REFS

    s.ARMS={
        k:old_arms[k]
        for k in ARMS
    }

    s.COMPARISONS=(
        ("global","nominal"),
        ("selective_analytical","global"),
        ("selective_learned","global"),
        ("selective_learned","selective_analytical"),
        ("selective_learned","nominal"),
    )

    completed={}

    try:

        for i,seed in enumerate(seeds,1):

            print(
                "\n========== SCENE",
                i,"/28",seed,
                "==========",
                flush=True
            )

            group=groups[seed]

            for arm in ARMS:

                path=OUT/f"{seed}_{arm}.json"

                if path.exists():

                    row=read(path)

                    assert row["seed"]==seed
                    assert row["mode"]==arm

                    label="RESUME"

                else:

                    print("[RUN]",seed,arm,flush=True)

                    with (
                        OUT/f"{seed}_{arm}.log"
                    ).open("w") as log:

                        with contextlib.redirect_stdout(log):

                            row=s.run(seed,arm,gm,lm)

                    m.save(path,row)

                    label="RESULT"

                group[arm]=row

                print(
                    f"[{label}]",
                    seed,arm,
                    "peak/final",
                    row["peak"],row["final"],
                    "plans",row["local_plans"],
                    "changed",row["local_interventions"],
                    "failed_grasps",
                    row["result"]["controller_failed_grasps"],
                    flush=True
                )

            completed[seed]=group

            report=s.summarize(completed)

            m.save(
                OUT/"partial_summary.json",
                report
            )

            print("[RUNNING MEANS]")

            for arm,z in report["means"].items():

                print(
                    arm,
                    "peak",round(z["peak"],3),
                    "final",round(z["final"],3),
                    "failed_grasps",
                    round(z["failed_grasps"],3),
                    flush=True
                )

        report=s.summarize(completed)

        assert report["complete_scenes"]==28

        for path,digest in hashes.items():
            assert m.sha(path)==digest,path

        m.release_check()

        report.update(
            complete=True,
            previous_local_development_overlap=0,
            protected_overlap=0,
            training_overlap=0,
            training=False,
            dataset_collection=False,
            models_unchanged=True,
        )

        m.save(OUT/"summary.json",report)

        m.save(
            OUT/"rows.json",
            [
                row
                for group in completed.values()
                for row in group.values()
            ]
        )

        print("\n========== EXTENSION SUMMARY ==========")
        print(json.dumps(report,indent=2))

        print("[PASS] Original experiments preserved")
        print("[PASS] All model checkpoints unchanged")
        print("[PASS] No training")
        print("[PASS] Frozen 2.82 release intact")

    finally:

        s.REFERENCES=old_refs
        s.ARMS=old_arms
        s.COMPARISONS=old_comparisons


if __name__=="__main__":

    try:
        main()
    finally:
        m.release_check()
