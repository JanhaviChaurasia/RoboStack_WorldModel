"""Expand fine-scale ContactWM experience using exact branch replay.

Reuse all original fine-scale archives.
Collect only expanded global training scenes.
Keep evaluation and protected scenes unopened.
"""

import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import hrwm_cross_scale_bridge_v3 as bridge
from . import hrwm_cross_scale_expand_v1 as expand
from . import hrwm_global_scaling_v1 as scaling

v = scaling.v
h = bridge.h

ROOT = v.ROOT

DATA = ROOT / "hrwm_development200_v1"
GLOBAL = ROOT / "hrwm_global_scaling_v1"
LIVE = ROOT / "hrwm_expanded_global_live_v1"
OLD = ROOT / "hrwm_cross_scale_bridge46_v1"
OUT = ROOT / "hrwm_local_expansion_v1"

MB = 1024**2
GB = 1024**3


def release_check():
    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS",
        ],
        check=True,
    )


def sha(path):
    return scaling.sha(Path(path))


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):

    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(value, indent=2)
    )

    os.replace(tmp, path)


def key(e):
    return (
        int(e["seed"]),
        int(e["root_priority"]),
        int(e["child_priority"]),
    )


def stem(e):
    s,r,c = key(e)
    return f"{s}_r{r}_s{c}"


def verify_record(record, entry, reference):

    path = Path(record["archive"])
    metadata = Path(record["metadata"])

    assert record["entry"] == entry

    assert metadata == path.with_suffix(".json")

    assert sha(metadata) == record["metadata_sha256"]

    raw = read(metadata)

    verified = expand.audit_record(
        raw,
        entry,
        path,
        reference,
    )

    assert verified == record, (
        "Archive metadata mismatch",
        path,
    )

    return verified


def get_totals(records):

    return {
        "episodes":len(records),
        "scenes":len({
            r["entry"]["seed"]
            for r in records
        }),
        "macro_intervals":sum(
            len(r["macro_intervals"])
            for r in records
        ),
        **expand.totals(records),
    }


def main():

    release_check()

    dp = read(DATA/"protocol.json")
    ds = read(DATA/"summary.json")
    gp = read(GLOBAL/"protocol.json")
    ls = read(LIVE/"summary.json")

    old_protocol = read(OLD/"protocol.json")
    old_summary = read(OLD/"summary.json")

    index = read(DATA/"branch_index.json")
    old_records = read(OLD/"bridge_index.json")

    assert ds["complete"]
    assert ls["complete"]
    assert ls["episodes"] == 120
    assert old_summary["exact_replay"]

    assert len(index) == 994
    assert len(old_records) == 286

    assert sha(OLD/"bridge_index.json") == (
        old_summary["bridge_index_sha256"]
    )

    # Verify the recorder and original collector have
    # not changed since the earlier verified collection.
    assert sha(bridge.__file__) == (
        old_protocol["bridge_sha256"]
    )

    assert sha(h.__file__) == (
        old_protocol["collector_sha256"]
    )

    assert sha(v.CFG) == (
        old_protocol["configuration_sha256"]
    )

    assert sha(v.PROTO) == (
        old_protocol["source_macro_protocol_sha256"]
    )

    train = set(map(int,gp["expanded_train"]))
    evaluation = set(map(int,gp["evaluation"]))
    protected = set(map(int,dp["protected_seeds"]))

    difficult = set(
        map(int,ds["nonbranchable_scenes"])
    )

    forbidden = evaluation | protected

    assert len(train) == 140
    assert len(evaluation) == 40
    assert len(difficult) == 20

    assert not train & forbidden
    assert not difficult & forbidden
    assert not difficult & train

    assert all(
        h.f.scene_split(s) == "train"
        for s in train | difficult
    )

    training = [
        e for e in index
        if int(e["seed"]) in train
    ]

    excluded = [
        e for e in index
        if int(e["seed"]) in evaluation
    ]

    assert len(training) == 782
    assert len(excluded) == 212

    assert len({
        key(e) for e in training
    }) == 782

    assert len(training)+len(excluded) == len(index)

    reused = {
        key(r["entry"]):r
        for r in old_records
    }

    assert len(reused) == 286

    entries = {
        key(e):e
        for e in training
    }

    assert set(reused) <= set(entries)

    new_entries = [
        e for e in training
        if key(e) not in reused
    ]

    assert len(new_entries) == 496

    assert len({
        e["seed"] for e in new_entries
    }) == 94

    # Preserve original scene order, completing
    # each scene before proceeding to the next.
    training.sort(
        key=lambda e:(
            int(e["seed"]),
            int(e["root_priority"]),
            int(e["child_priority"]),
        )
    )

    print("\n========== SOURCE AUDIT ==========")

    source_paths = [
        Path(__file__),
        Path(bridge.__file__),
        Path(expand.__file__),
        Path(h.__file__),
        Path(h.rich.__file__),
        Path(h.f.__file__),
        Path(h.base.__file__),
        Path(v.CFG),
        Path(v.PROTO),
        DATA/"protocol.json",
        DATA/"summary.json",
        DATA/"branch_index.json",
        GLOBAL/"protocol.json",
        GLOBAL/"summary.json",
        LIVE/"summary.json",
        OLD/"protocol.json",
        OLD/"summary.json",
        OLD/"bridge_index.json",
    ]

    source_paths.extend(
        sorted(GLOBAL.glob("fold*.pt"))
    )

    assert len(
        list(GLOBAL.glob("fold*.pt"))
    ) == 16

    hashes = {
        str(path):sha(path)
        for path in source_paths
    }

    # Verify only permitted training references.
    # Do not read evaluation episode contents.
    for entry in training:

        assert int(entry["seed"]) not in forbidden

        path = Path(entry["file"])

        assert path.name == stem(entry)+".json"

        digest = sha(path)

        assert digest == entry["sha256"],path

        hashes[str(path)] = digest

    for seed in sorted(difficult):

        path = DATA/f"{seed}_nonbranchable.json"

        row = read(path)

        assert row["seed"] == seed

        hashes[str(path)] = sha(path)

    # Audit every existing fine-scale recording.
    # This does not execute the simulator.
    for i,(k,record) in enumerate(
        reused.items(),1
    ):

        entry = entries[k]

        assert entry == record["entry"]

        reference = read(entry["file"])

        verify_record(
            record,entry,reference
        )

        hashes[record["archive"]] = (
            record["npz_sha256"]
        )

        hashes[record["metadata"]] = (
            record["metadata_sha256"]
        )

        if i%50 == 0 or i==286:
            print(
                "[VERIFIED REUSE]",
                i,"/ 286",
                flush=True,
            )

    assert expand.totals(old_records) == {
        "observed_frames":91773,
        "full_motor_blocks":68046,
        "observed_transition_blocks":67889,
    }

    print("[PASS] All 286 existing archives verified")
    print("[PASS] Global checkpoints protected")
    print("[PASS] Training-only references verified")

    manifest = {
        "source_hashes":hashes,
        "training_seeds":sorted(train),
        "evaluation_seeds":sorted(evaluation),
        "protected_seeds":sorted(protected),
        "local_only_pending":sorted(difficult),
        "entries":training,
        "reused_episodes":286,
        "new_episodes":496,
        "target_branch_episodes":782,
        "policy":"exact unchanged branch replay",
        "physical_labels":"offline_only",
        "training":False,
        "evaluation_trajectories_opened":0,
        "protected_trajectories_opened":0,
    }

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    protocol = OUT/"protocol.json"

    if protocol.exists():

        assert read(protocol) == manifest, (
            "Resume protocol differs"
        )

        print("[RESUME] Protocol verified")

    else:

        assert not any(OUT.iterdir())

        atomic_json(protocol,manifest)

    # Estimate disk requirements from actual
    # compressed source archive sizes.
    sizes = np.asarray([
        Path(r["archive"]).stat().st_size
        for r in old_records
    ],dtype=np.int64)

    missing = sum(
        not (OUT/(stem(e)+".json")).exists()
        for e in new_entries
    )

    average = float(sizes.mean())
    largest = int(sizes.max())

    estimated = int(average*missing)

    required = int(
        estimated*1.5 + 512*MB
    )

    free = shutil.disk_usage(OUT).free

    print("\n========== STORAGE ==========")

    print(
        "Mean archive MB:",
        round(average/MB,2),
    )

    print(
        "Remaining recordings:",
        missing,
    )

    print(
        "Estimated storage GB:",
        round(estimated/GB,3),
    )

    print(
        "Required with safety margin GB:",
        round(required/GB,3),
    )

    print(
        "Available storage GB:",
        round(free/GB,3),
    )

    assert free >= required, (
        "Insufficient estimated disk space",
        free,required,
    )

    print("\n========== COLLECTION ==========")

    print("[TRAINING SCENES]",len(train))
    print("[REUSE]",len(reused))
    print("[NEW RECORDINGS]",len(new_entries))
    print("[EXCLUDED EVALUATION EPISODES]",212)

    h.wm.load_components()

    records = []
    new_this_run = 0
    current_scene = None

    for i,entry in enumerate(training,1):

        k = key(entry)
        seed = k[0]

        assert seed in train
        assert seed not in forbidden

        if seed != current_scene:

            current_scene = seed

            print(
                "\n========== SCENE",
                seed,
                "==========",
                flush=True,
            )

        path = Path(entry["file"])

        assert sha(path) == entry["sha256"]

        reference = read(path)

        assert key(reference) == k

        if k in reused:

            record = reused[k]
            label = "REUSE"

        else:

            archive = OUT/(stem(entry)+".npz")
            metadata = archive.with_suffix(".json")

            if metadata.exists():

                record = expand.audit_record(
                    read(metadata),
                    entry,
                    archive,
                    reference,
                )

                label = "RESUME"

            else:

                # An archive without its metadata
                # may indicate an interrupted commit.
                # Preserve it rather than overwrite.
                if archive.exists():

                    incomplete = archive.with_suffix(
                        ".incomplete.npz"
                    )

                    assert not incomplete.exists()

                    archive.rename(incomplete)

                    print(
                        "[PRESERVED INCOMPLETE]",
                        incomplete,
                        flush=True,
                    )

                free = shutil.disk_usage(OUT).free

                assert free >= (
                    max(
                        int(average*3),
                        largest*2,
                    ) + 128*MB
                ), "Disk space low"

                with archive.with_suffix(
                    ".log"
                ).open("w") as log:

                    with contextlib.redirect_stdout(log):

                        arrays,intervals = bridge.replay(
                            entry,
                            reference,
                        )

                assert len(
                    arrays["executed_actions"]
                ) == reference["result"]["steps"]

                assert arrays[
                    "executed_actions"
                ].shape[1] == 25

                assert len(intervals) == len(
                    reference["macro_transitions"]
                )

                tmp = archive.with_suffix(
                    ".tmp.npz"
                )

                np.savez_compressed(
                    tmp,**arrays
                )

                os.replace(tmp,archive)

                raw = {
                    "entry":entry,
                    "npz_sha256":sha(archive),
                    "action_sha256":
                        reference["executed_action_sha256"],
                    "steps":len(
                        arrays["executed_actions"]
                    ),
                    "observed_frames":len(
                        arrays["obs_tick"]
                    ),
                    "physical_samples":len(
                        arrays["physical_tick"]
                    ),
                    "macro_intervals":intervals,
                    "full_motor_blocks":sum(
                        len(t["full_motor_blocks"])
                        for t in intervals
                    ),
                    "observed_transition_blocks":sum(
                        len(t["observed_transition_blocks"])
                        for t in intervals
                    ),
                }

                atomic_json(metadata,raw)

                record = expand.audit_record(
                    raw,entry,archive,reference
                )

                del arrays,intervals

                new_this_run += 1
                label = "PASS REPLAY"

        records.append(record)

        print(
            f"[{label}]",
            i,"/",len(training),
            *k,
            "frames",record["observed_frames"],
            "macro",len(record["macro_intervals"]),
            "aligned",record["observed_transition_blocks"],
            flush=True,
        )

        atomic_json(
            OUT/"bridge_index.json",
            records,
        )

        partial = {
            **get_totals(records),
            "new_replays_this_run":new_this_run,
            "target_episodes":782,
        }

        atomic_json(
            OUT/"partial_summary.json",
            partial,
        )

        if i%25==0:

            print(
                "[PROGRESS]",
                json.dumps(partial),
                flush=True,
            )

            release_check()

    assert len(records) == 782

    assert len({
        key(r["entry"])
        for r in records
    }) == 782

    assert {
        r["entry"]["seed"]
        for r in records
    } == train

    # Verify every generated archive and metadata.
    for r in records:

        assert sha(r["archive"]) == (
            r["npz_sha256"]
        )

        assert sha(r["metadata"]) == (
            r["metadata_sha256"]
        )

    print("[PASS] All completed archive hashes verified")

    # All original files and checkpoints must
    # remain byte-for-byte unchanged.
    for path,digest in hashes.items():

        assert sha(path) == digest,path

    release_check()

    summary = {
        "complete":True,
        **get_totals(records),
        "reused_episodes":286,
        "new_episodes":496,
        "new_replays_this_run":new_this_run,
        "local_only_pending":sorted(difficult),
        "evaluation_trajectories_opened":0,
        "protected_trajectories_opened":0,
        "exact_replay":True,
        "training":False,
        "bridge_index_sha256":sha(
            OUT/"bridge_index.json"
        ),
        "limitation":(
            "Shared trajectory prefixes require "
            "deduplication. Physical identities "
            "require independent association. "
            "These recordings are not matched "
            "local motor interventions."
        ),
    }

    atomic_json(
        OUT/"summary.json",
        summary,
    )

    print("\n========== FINAL SUMMARY ==========")

    print(
        json.dumps(summary,indent=2),
        flush=True,
    )

    print("[PASS] All 782 training branch recordings")
    print("[PASS] Original 286 recordings preserved")
    print("[PASS] Global checkpoints unchanged")
    print("[PASS] Evaluation trajectories unopened")
    print("[PASS] Protected trajectories unopened")
    print("[PASS] Frozen 2.82 release intact")


if __name__ == "__main__":

    try:
        main()

    finally:
        release_check()
