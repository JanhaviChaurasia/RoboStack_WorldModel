"""Expand ContactWM development experience without changing frozen models."""

import contextlib
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    hrwm_intermediate_branch_pilot_v1 as p,
    hrwm_branch_compositional_v1 as v,
)

ROOT = p.ROOT
OUT = ROOT / "hrwm_development200_v1"
SOURCE = v.DATA

TARGET = 200
RNG_SEED = 20261212


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, default=str)
    )
    os.replace(tmp, path)


def collect_seed_lists(obj, result):
    if isinstance(obj, dict):
        for key, val in obj.items():
            key = key.lower()

            if key in (
                "protected_manifest", "hashes"
            ):
                continue

            if (
                "seed" in key
                or key in (
                    "folds", "macro_train",
                    "macro_validation", "reserved"
                )
            ) and isinstance(val, list):

                def flatten(x):
                    if isinstance(x, list):
                        for y in x:
                            yield from flatten(y)
                    elif type(x) is int:
                        yield x

                result.update(flatten(val))

            if isinstance(val, (dict, list)):
                collect_seed_lists(val, result)

    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                collect_seed_lists(item, result)


def main():
    cfg = v.read(v.CFG)
    proto = v.read(v.PROTO)
    old = v.read(SOURCE / "protocol.json")
    old_index = v.read(SOURCE / "branch_index.json")

    old_seeds = list(map(int, old["seeds"]))
    existing = set(old_seeds)

    train = set(map(int, cfg["macro_train"]))
    protected = set(map(int, cfg["macro_validation"]))
    protected.update(map(int, cfg.get("reserved", [])))
    protected.update(map(int, proto["reserved_seeds"]))

    assert len(existing) == 46
    assert len(old_index) == 286
    assert existing <= train
    assert not train & protected

    remaining = sorted(train - existing)

    assert len(remaining) == 8

    # Verify existing dataset before collection.
    source_files = {
        str(SOURCE / "protocol.json"):
            p.sha(SOURCE / "protocol.json"),
        str(SOURCE / "branch_index.json"):
            p.sha(SOURCE / "branch_index.json"),
        str(v.CFG): p.sha(v.CFG),
        str(v.PROTO): p.sha(v.PROTO),
        str(p.__file__): p.sha(p.__file__),
    }

    for entry in old_index:
        assert int(entry["seed"]) in existing
        assert p.sha(entry["file"]) == entry["sha256"]
        source_files[str(entry["file"])] = entry["sha256"]

    if (OUT / "protocol.json").exists():
        manifest = v.read(OUT / "protocol.json")

        assert manifest["source_files"] == source_files
        assert manifest["script_sha256"] == p.sha(__file__)

        fresh = manifest["fresh_seeds"]
        new_seeds = manifest["new_seeds"]

        print("[RESUME] Existing protocol", flush=True)

    else:
        previous = set()

        for pattern in (
            "protocol.json",
            "configuration.json"
        ):
            for path in sorted(ROOT.rglob(pattern)):
                if OUT in path.parents:
                    continue

                collect_seed_lists(
                    json.loads(path.read_text()),
                    previous,
                )

        pool = [
            seed
            for seed in range(1, 100000)
            if seed not in previous
            and seed not in protected
            and seed not in train
            and p.f.scene_split(seed) == "train"
        ]

        rng = np.random.default_rng(RNG_SEED)

        fresh = list(map(int, rng.choice(
            pool,
            size=TARGET-len(existing)-len(remaining),
            replace=False,
        )))

        new_seeds = remaining + fresh

        assert not set(fresh) & previous

        manifest = {
            "target_scenes": TARGET,
            "reused_seeds": old_seeds,
            "remaining_original_train": remaining,
            "fresh_seeds": fresh,
            "new_seeds": new_seeds,
            "seeds": old_seeds + new_seeds,
            "selection_seed": RNG_SEED,
            "protected_seeds": sorted(protected),
            "source_files": source_files,
            "script_sha256": p.sha(__file__),
            "development_only": True,
            "training": False,
        }

        OUT.mkdir(parents=True, exist_ok=False)
        atomic_json(OUT / "protocol.json", manifest)

    assert len(existing | set(new_seeds)) == TARGET
    assert len(new_seeds) == 154
    assert not set(new_seeds) & protected
    assert not set(new_seeds) & existing

    for seed in new_seeds:
        assert p.f.scene_split(seed) == "train"

    print("\n========== COLLECTION ==========")
    print("[REUSED SCENES]", len(existing))
    print("[REUSED BRANCHES]", len(old_index))
    print("[NEW SCENES]", len(new_seeds))
    print("[PROTECTED OVERLAP]", 0)

    p.wm.load_components()

    sources = list(old_index)
    groups = []

    for n, seed in enumerate(new_seeds, 1):

        print(
            "\n========== SCENE",
            n, "/", len(new_seeds), seed,
            "==========",
            flush=True,
        )

        scene_sources = []

        def logged(r, s):
            path = OUT / f"{seed}_r{r}_s{s}.json"

            if path.exists():
                row = p.read(path)
                print("[RESUME BRANCH]", seed, r, s,
                      flush=True)
            else:
                with path.with_suffix(".log").open("w") as log:
                    with contextlib.redirect_stdout(log):
                        row = p.run(seed, r, s)

                atomic_json(path, row)

            assert (
                row["seed"],
                row["root_priority"],
                row["child_priority"],
            ) == (seed, r, s)

            scene_sources.append({
                "seed": seed,
                "root_priority": r,
                "child_priority": s,
                "file": str(path),
                "sha256": p.sha(path),
            })

            print(
                "[BRANCH]", seed, r, s,
                p.episode_score(row),
                flush=True,
            )

            return row

        # Independent nominal regression.
        baseline_path = OUT / f"{seed}_baseline.json"

        if baseline_path.exists():
            baseline = p.read(baseline_path)
        else:
            with baseline_path.with_suffix(".log").open("w") as log:
                with contextlib.redirect_stdout(log):
                    raw, digest = p.baseline(seed)

            baseline = {
                "result": raw,
                "executed_action_sha256": digest,
            }

            atomic_json(baseline_path, baseline)

        exclusion_path = (
            OUT / f"{seed}_nonbranchable.json"
        )

        if exclusion_path.exists():
            exclusion = p.read(exclusion_path)

            assert exclusion["seed"] == seed
            assert exclusion["episodes"] == 0

            assert (
                exclusion["executed_action_sha256"]
                == baseline["executed_action_sha256"]
            )

            groups.append(exclusion)

            atomic_json(
                OUT / "new_groups.json", groups
            )

            atomic_json(
                OUT / "branch_index.json", sources
            )

            print(
                "[RESUME NONBRANCHABLE]", seed,
                flush=True,
            )

            continue

        try:
            nom = logged(0, 0)

        except AssertionError as exc:
            import traceback

            frame = traceback.extract_tb(
                exc.__traceback__
            )[-1]

            expected = (
                frame.filename.endswith(
                    "hrwm_intermediate_branch_pilot_v1.py"
                )
                and frame.name == "run"
                and frame.line is not None
                and "assert events and events[0]" in frame.line
                and "goal" in frame.line
            )

            if not expected:
                raise

            print(
                "[NONBRANCHABLE]", seed,
                "No valid global selection boundary",
                flush=True,
            )

            exclusion = {
                "seed": seed,
                "eligible": False,
                "episodes": 0,
                "macro_transitions": 0,
                "reason": "no_valid_global_selection_boundary",
                "nominal_result": baseline["result"],
                "executed_action_sha256":
                    baseline["executed_action_sha256"],
                "local_collection_pending": True,
            }

            atomic_json(
                OUT / f"{seed}_nonbranchable.json",
                exclusion,
            )

            groups.append(exclusion)

            atomic_json(
                OUT / "new_groups.json", groups
            )

            atomic_json(
                OUT / "branch_index.json", sources
            )

            print(
                "[PASS SCENE]", json.dumps(exclusion),
                flush=True,
            )

            print(
                "[PROGRESS]",
                len(existing)+len(groups), "/", TARGET,
                "scenes;",
                len(sources), "branch episodes",
                flush=True,
            )

            continue

        assert all(
            baseline["result"][k] == nom["result"][k]
            for k in p.base.REGRESSION_KEYS
        )

        assert (
            baseline["executed_action_sha256"]
            == nom["executed_action_sha256"]
        )

        print("[PASS NOMINAL ACTION REGRESSION]",
              seed, flush=True)

        leaves = [nom]

        # Keep nominal-only scenes instead of excluding
        # difficult or unbranchable trajectories.
        events = nom["events"]

        eligible = bool(
            events
            and events[0]["goal"] is not None
            and events[0]["step"] < nom["result"]["steps"]
            and len(events[0]["candidates"]) >= 2
        )

        if eligible:
            for r in range(len(events[0]["candidates"])):
                first = nom if r == 0 else logged(r, 0)

                p.compare(nom, first, 0)

                if r != 0:
                    leaves.append(first)

                ev = first["events"]

                if (
                    len(ev) > 1
                    and ev[1]["goal"] is not None
                    and ev[1]["step"] < first["result"]["steps"]
                ):
                    for s in range(
                        1, len(ev[1]["candidates"])
                    ):
                        child = logged(r, s)

                        p.compare(nom, child, 0)
                        p.compare(first, child, 1)

                        leaves.append(child)

        else:
            print("[NOMINAL ONLY]", seed, flush=True)

        best = max(leaves, key=p.episode_score)

        row = {
            "seed": seed,
            "eligible": eligible,
            "episodes": len(leaves),
            "macro_transitions": sum(
                len(x["macro_transitions"])
                for x in leaves
            ),
            "nominal": list(p.episode_score(nom)),
            "oracle": list(p.episode_score(best)),
        }

        assert len(scene_sources) == len(leaves)

        groups.append(row)
        sources.extend(scene_sources)

        atomic_json(OUT / "new_groups.json", groups)
        atomic_json(OUT / "branch_index.json", sources)

        print("[PASS SCENE]", json.dumps(row), flush=True)

        print(
            "[PROGRESS]",
            len(existing)+len(groups), "/", TARGET,
            "scenes;",
            len(sources), "branch episodes",
            flush=True,
        )

    assert len(groups) == 154
    branch_seeds = {e["seed"] for e in sources}

    nonbranchable_seeds = {
        g["seed"] for g in groups
        if g["episodes"] == 0
    }

    assert not branch_seeds & nonbranchable_seeds

    assert len(
        branch_seeds | nonbranchable_seeds
    ) == TARGET

    print(
        "[GLOBAL BRANCH SCENES]", len(branch_seeds),
        flush=True,
    )

    print(
        "[NONBRANCHABLE SCENES]",
        len(nonbranchable_seeds),
        flush=True,
    )

    keys = [
        (
            e["seed"],
            e["root_priority"],
            e["child_priority"],
        )
        for e in sources
    ]

    assert len(keys) == len(set(keys))

    for e in sources:
        assert p.sha(e["file"]) == e["sha256"]

    for path, digest in source_files.items():
        assert p.sha(path) == digest

    summary = {
        "complete": True,
        "scenes": TARGET,
        "reused_scenes": len(existing),
        "new_scenes": len(groups),
        "branchable_new_scenes": sum(
            g["eligible"] for g in groups
        ),
        "nominal_only_new_scenes": sum(
            not g["eligible"] for g in groups
        ),
        "reused_episodes": len(old_index),
        "new_episodes": len(sources)-len(old_index),
        "total_episodes": len(sources),
        "global_branch_scenes": len(branch_seeds),
        "nonbranchable_scenes": sorted(
            nonbranchable_seeds
        ),
        "local_collection_pending": sorted(
            nonbranchable_seeds
        ),
        "protected_overlap": 0,
        "training": False,
    }

    atomic_json(OUT / "summary.json", summary)

    print("\n========== FINAL SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("[PASS] Existing dataset unchanged")
    print("[PASS] All branch hashes verified")


if __name__ == "__main__":
    main()
