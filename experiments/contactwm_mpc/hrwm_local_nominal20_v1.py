"""Record difficult nominal ContactWM episodes.

Same temporal observation convention as bridge v3.
No global branching requirement.
Exact nominal executed-action regression.
Physical labels are offline supervision only.
"""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import hrwm_cross_scale_bridge_v3 as bridge
from . import hrwm_local_expansion_v1 as expansion

h = bridge.h
v = expansion.v

ROOT = v.ROOT
DATA = ROOT / "hrwm_development200_v1"
GLOBAL = ROOT / "hrwm_global_scaling_v1"
LOCAL = ROOT / "hrwm_local_expansion_v1"
OUT = ROOT / "hrwm_local_nominal20_v1"

sha = expansion.sha
read = expansion.read
atomic_json = expansion.atomic_json

MB = 1024**2


def release_check():

    subprocess.run(
        [
            "sha256sum", "--quiet", "-c",
            "releases/structured-wm-2.82/SHA256SUMS",
        ],
        check=True,
    )


def replay(seed, reference):

    base, wm = h.base, h.wm

    original_make = base.make_env
    original_step = wm.StructuredOfficialAgent.step

    tick = 0
    env = None

    physical = {}
    observations = []
    actions = []
    generated = {}

    def sample():

        if tick in physical:
            return

        state = h.rich.physical_snapshot(env)["fields"]

        physical[tick] = {
            k: np.array(state[k], copy=True)
            for k in bridge.FIELDS
        }

    def make_hook(*args, **kwargs):

        nonlocal env

        env = original_make(*args, **kwargs)

        step = env.step

        sample()

        def track(action):

            nonlocal tick

            actions.append(
                np.array(action, copy=True)
            )

            result = step(action)

            tick += 1

            if (
                tick % 5 == 0
                or result[2]
                or result[3]
                or tick == base.HORIZON
            ):
                sample()

            return result

        env.step = track

        return env

    def step_hook(agent, frame, *args, **kwargs):

        assert tick % 5 == 0

        before = getattr(agent.core, "t", None)

        if before is not None:
            before = int(before)

        block = original_step(
            agent, frame, *args, **kwargs
        )

        generated[tick] = np.array(
            block, copy=True
        )

        core = agent.core

        if (
            tick >= 160
            and getattr(core, "ready", False)
        ):

            front = core.stream.filter

            history = np.asarray(
                list(front.history),
                dtype=np.float32,
            )

            if history.shape == (8, 4, 164):

                assert before == tick

                assert int(core.t) == tick + 5

                snap = front.snapshot()

                row = {
                    "obs_tick":tick,
                    "core_tick_before":before,
                    "core_tick_after":int(core.t),
                    "history":history.copy(),
                    "visible":np.array(
                        front.visible, copy=True
                    ),
                    "ages":np.array(
                        front.ages, copy=True
                    ),
                }

                for k in ("x","p","v","size","q"):

                    row["filter_"+k] = np.array(
                        snap[k], copy=True
                    )

                observations.append(row)

        return block

    base.make_env = make_hook

    wm.StructuredOfficialAgent.step = step_hook

    try:

        actual, digest = h.baseline(seed)

        # Ensure the terminal state is recorded,
        # including non-block-aligned termination.
        sample()

    finally:

        base.make_env = original_make

        wm.StructuredOfficialAgent.step = original_step

    expected = reference["nominal_result"]

    assert actual["seed"] == seed

    assert (
        tick
        == len(actions)
        == actual["steps"]
        == expected["steps"]
    )

    assert digest == (
        reference["executed_action_sha256"]
    ), ("Nominal action regression", seed)

    for k in base.REGRESSION_KEYS:

        bridge.assert_exact(
            actual[k],
            expected[k],
            f"nominal.{k}",
        )

    aa = np.stack(actions)

    assert aa.shape == (tick,25)

    hh = hashlib.sha256()

    for action in actions:
        h.feed(hh, action)

    assert hh.hexdigest() == digest

    for t, block in generated.items():

        n = min(5,tick-t)

        assert np.array_equal(
            aa[t:t+n],
            block[:n],
        )

    assert observations

    od = bridge.stack_dict(observations)

    ot = od["obs_tick"]

    assert np.all(np.diff(ot) > 0)
    assert np.all(ot % 5 == 0)

    assert np.array_equal(
        od["core_tick_before"], ot
    )

    assert np.array_equal(
        od["core_tick_after"], ot+5
    )

    pt = np.asarray(
        sorted(physical),
        dtype=np.int64,
    )

    pd = bridge.stack_dict([
        physical[t] for t in pt
    ])

    assert set(ot) <= set(pt)

    assert pt[0] == 0
    assert pt[-1] == tick

    ots = set(map(int,ot))
    pts = set(map(int,pt))

    full = [
        int(t) for t in ot
        if t+5 <= tick and t+5 in pts
    ]

    aligned = [
        t for t in full
        if t+5 in ots
    ]

    arrays = dict(
        od,
        **{
            "physical_"+k:z
            for k,z in pd.items()
        },
        physical_tick=pt,
        executed_actions=aa,
        full_motor_ticks=np.asarray(
            full,dtype=np.int64
        ),
        aligned_motor_ticks=np.asarray(
            aligned,dtype=np.int64
        ),
    )

    assert all(
        np.isfinite(z).all()
        for z in arrays.values()
    )

    metadata = {
        "seed":seed,
        "steps":tick,
        "peak":int(actual["max_placed"]),
        "final":int(actual["final_count"]),
        "failed_grasps":int(
            actual["controller_failed_grasps"]
        ),
        "recoveries":int(actual["recoveries"]),
        "observed_frames":len(ot),
        "physical_samples":len(pt),
        "full_motor_blocks":len(full),
        "observed_transition_blocks":len(aligned),
        "action_sha256":digest,
        "result":bridge.json_normalize(actual),
        "source_type":"nominal_only",
        "macro_intervals_available":False,
        "exact_nominal_replay":True,
    }

    return arrays, metadata


def verify_record(record, seed, reference, archive):

    assert record["seed"] == seed

    assert record["exact_nominal_replay"]

    assert record["source_type"] == "nominal_only"

    assert record["action_sha256"] == (
        reference["executed_action_sha256"]
    )

    assert record["steps"] == (
        reference["nominal_result"]["steps"]
    )

    assert archive.is_file()

    assert sha(archive) == record["npz_sha256"]

    with np.load(archive, allow_pickle=False) as z:

        assert z["executed_actions"].shape == (
            record["steps"],25
        )

        assert len(z["obs_tick"]) == (
            record["observed_frames"]
        )

        assert len(z["aligned_motor_ticks"]) == (
            record["observed_transition_blocks"]
        )

        assert np.array_equal(
            z["core_tick_before"],z["obs_tick"]
        )

        assert np.array_equal(
            z["core_tick_after"],z["obs_tick"]+5
        )

    return dict(
        record,
        archive=str(archive),
        metadata=str(archive.with_suffix(".json")),
        metadata_sha256=sha(
            archive.with_suffix(".json")
        ),
    )


def totals(records):

    fields = (
        "observed_frames",
        "physical_samples",
        "full_motor_blocks",
        "observed_transition_blocks",
        "failed_grasps",
        "recoveries",
    )

    return {
        "episodes":len(records),
        **{
            k:sum(r[k] for r in records)
            for k in fields
        },
    }


def main():

    release_check()

    dp = read(DATA/"protocol.json")
    ds = read(DATA/"summary.json")
    gp = read(GLOBAL/"protocol.json")

    lp = read(LOCAL/"protocol.json")
    ls = read(LOCAL/"summary.json")

    assert ls["complete"]
    assert ls["episodes"] == 782
    assert ls["scenes"] == 140
    assert ls["exact_replay"]

    assert sha(LOCAL/"bridge_index.json") == (
        ls["bridge_index_sha256"]
    )

    seeds = sorted(
        map(int,ls["local_only_pending"])
    )

    assert len(seeds) == 20
    assert len(set(seeds)) == 20

    assert set(seeds) == set(
        ds["nonbranchable_scenes"]
    )

    train = set(gp["expanded_train"])

    evaluation = set(gp["evaluation"])

    protected = set(dp["protected_seeds"])

    assert not set(seeds) & (
        train | evaluation | protected
    )

    assert all(
        h.f.scene_split(s) == "train"
        for s in seeds
    )

    source_paths = [
        Path(__file__),
        Path(bridge.__file__),
        Path(h.__file__),
        Path(h.rich.__file__),
        Path(h.f.__file__),
        Path(h.base.__file__),
        DATA/"protocol.json",
        DATA/"summary.json",
        GLOBAL/"protocol.json",
        LOCAL/"protocol.json",
        LOCAL/"summary.json",
        LOCAL/"bridge_index.json",
    ]

    source_paths.extend(
        sorted(GLOBAL.glob("fold*.pt"))
    )

    references = {}

    for seed in seeds:

        path = DATA/f"{seed}_nonbranchable.json"

        reference = read(path)

        assert reference["seed"] == seed
        assert not reference["eligible"]
        assert reference["local_collection_pending"]

        references[seed] = reference

        source_paths.append(path)

    hashes = {
        str(path):sha(path)
        for path in source_paths
    }

    branch_index = read(
        LOCAL/"bridge_index.json"
    )

    assert len(branch_index) == 782

    # Preserve and verify every completed
    # branch archive and its metadata.
    for i,row in enumerate(branch_index,1):

        assert row["entry"]["seed"] in train

        for path,digest in (
            (
                row["archive"],
                row["npz_sha256"],
            ),
            (
                row["metadata"],
                row["metadata_sha256"],
            ),
        ):

            assert sha(path) == digest,path

            hashes[path] = digest

        if i%100 == 0 or i==782:

            print(
                "[VERIFIED BRANCH ARCHIVES]",
                i,"/ 782",
                flush=True,
            )

    manifest = {
        "seeds":seeds,
        "source_hashes":hashes,
        "policy":"unchanged nominal controller",
        "source_type":"nominal_only",
        "global_branch_requirement":False,
        "physical_labels":"offline_only",
        "evaluation_trajectories_opened":0,
        "protected_trajectories_opened":0,
        "training":False,
    }

    OUT.mkdir(
        parents=True,exist_ok=True
    )

    protocol = OUT/"protocol.json"

    if protocol.exists():

        assert read(protocol) == manifest

        print("[RESUME] Protocol verified")

    else:

        assert not any(OUT.iterdir())

        atomic_json(protocol,manifest)

    average = float(np.mean([
        Path(r["archive"]).stat().st_size
        for r in branch_index
    ]))

    missing = sum(
        not (OUT/f"{s}_nominal.json").exists()
        for s in seeds
    )

    assert shutil.disk_usage(OUT).free >= (
        int(average*missing*2)+256*MB
    )

    print("\n========== NOMINAL COLLECTION ==========")

    print("[SCENES]",len(seeds))
    print("[RECORDINGS REMAINING]",missing)

    h.wm.load_components()

    records = []

    for i,seed in enumerate(seeds,1):

        archive = OUT/f"{seed}_nominal.npz"

        meta = archive.with_suffix(".json")

        reference = references[seed]

        if meta.exists():

            record = verify_record(
                read(meta),
                seed,
                reference,
                archive,
            )

            label = "RESUME"

        else:

            if archive.exists():

                incomplete = archive.with_suffix(
                    ".incomplete.npz"
                )

                assert not incomplete.exists()

                archive.rename(incomplete)

            with archive.with_suffix(".log").open(
                "w"
            ) as log:

                with contextlib.redirect_stdout(log):

                    arrays,raw = replay(
                        seed,reference
                    )

            tmp = archive.with_suffix(".tmp.npz")

            np.savez_compressed(tmp,**arrays)

            os.replace(tmp,archive)

            raw["npz_sha256"] = sha(archive)

            atomic_json(meta,raw)

            record = verify_record(
                raw,
                seed,
                reference,
                archive,
            )

            label = "PASS NOMINAL REPLAY"

        records.append(record)

        print(
            f"[{label}]",
            i,"/ 20",
            seed,
            "peak/final",
            record["peak"],
            record["final"],
            "failed grasps",
            record["failed_grasps"],
            "frames",
            record["observed_frames"],
            "aligned",
            record["observed_transition_blocks"],
            flush=True,
        )

        atomic_json(
            OUT/"nominal_index.json",
            records,
        )

        atomic_json(
            OUT/"partial_summary.json",
            totals(records),
        )

    assert len(records) == 20

    for path,digest in hashes.items():

        assert sha(path) == digest,path

    for record in records:

        assert sha(record["archive"]) == (
            record["npz_sha256"]
        )

        assert sha(record["metadata"]) == (
            record["metadata_sha256"]
        )

    release_check()

    summary = {
        "complete":True,
        **totals(records),
        "scenes":20,
        "exact_nominal_replay":True,
        "existing_branch_episodes":782,
        "combined_local_episodes":802,
        "combined_local_scenes":160,
        "combined_observed_frames":(
            ls["observed_frames"]
            +sum(r["observed_frames"] for r in records)
        ),
        "nominal_index_sha256":sha(
            OUT/"nominal_index.json"
        ),
        "evaluation_trajectories_opened":0,
        "protected_trajectories_opened":0,
        "training":False,
        "limitation":(
            "Nominal recordings do not contain "
            "certified macro boundaries or matched "
            "counterfactual motor actions."
        ),
    }

    atomic_json(
        OUT/"summary.json",
        summary,
    )

    print("\n========== FINAL SUMMARY ==========")

    print(json.dumps(summary,indent=2))

    print("[PASS] All 20 difficult nominal episodes")
    print("[PASS] Existing 782 recordings unchanged")
    print("[PASS] Global checkpoints unchanged")
    print("[PASS] Evaluation scenes unopened")
    print("[PASS] Protected scenes unopened")
    print("[PASS] Frozen 2.82 release intact")


if __name__ == "__main__":

    try:
        main()

    finally:
        release_check()
