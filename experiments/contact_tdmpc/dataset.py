import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    hrwm_global_scaling_v1 as scaling,
    hrwm_expanded_global_live_v1 as gl,
)

ROOT = Path("experiments/contact_tdmpc")
OUT = ROOT / "runs/offline_v1"

V = scaling.v

SOURCE = scaling.SOURCE


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, indent=2)
    )


def verify(hashes):
    for path, digest in hashes.items():
        assert sha(path) == digest, (
            "Source changed", path
        )


def build():
    gp = read(gl.SOURCE / "protocol.json")
    dp = read(SOURCE / "protocol.json")

    train = set(map(int, gp["expanded_train"]))
    evaluation = set(map(int, gp["evaluation"]))
    protected = set(map(int, dp["protected_seeds"]))

    assert not train & evaluation
    assert not train & protected
    assert not evaluation & protected

    hashes = dict(gp["source_hashes"])

    for path in (
        SOURCE / "protocol.json",
        SOURCE / "branch_index.json",
        gl.SOURCE / "protocol.json",
        Path(scaling.__file__),
        Path(V.__file__),
    ):
        hashes[str(path)] = sha(path)

    for i in range(4):
        path = gl.SOURCE / f"fold{i}_expanded.pt"
        hashes[str(path)] = sha(path)

    verify(hashes)

    print("========== INHERITED ARCHIVE ==========")

    (
        records,
        trees,
        sequences,
        pairs,
        old_seeds,
        branchable,
    ) = scaling.load()

    n = len(records)

    print("[RECORDS]", n)
    print("[ADJACENT PAIRS]", len(sequences))
    print("[MATCHED ACTION GROUPS]", len(pairs))

    assert n == 3639, n
    assert len(sequences) == 3141

    valid_pairs = {
        tuple(map(int, pair))
        for pair in sequences
    }

    index = read(SOURCE / "branch_index.json")

    meta = {}
    neighbors = defaultdict(set)
    reasons = Counter()
    occurrence_count = 0

    for entry in index:
        path = Path(entry["file"])

        assert sha(path) == entry["sha256"], path

        hashes[str(path)] = entry["sha256"]

        raw = read(path)

        seed = int(raw["seed"])
        rp = int(raw["root_priority"])
        cp = int(raw["child_priority"])

        assert seed not in protected

        tree = trees[seed][rp, cp]

        ids = list(map(int, tree["ids"]))
        transitions = raw["macro_transitions"]

        assert len(ids) == len(transitions), path

        for j, (i, t) in enumerate(
            zip(ids, transitions)
        ):
            r = records[i]

            # Reconstruct the inherited record and
            # verify its archive-to-record mapping.
            ref = V.make_record(t)

            for key, value in ref.items():
                assert np.array_equal(
                    np.asarray(value),
                    np.asarray(r[key]),
                ), (seed, i, key)

            reason = str(t["endpoint_reason"])

            local_peak = int(t["local_peak"])
            count = int(t["endpoint_count"])
            duration = int(t["duration_ticks"])

            assert 0 <= local_peak <= 4
            assert 0 <= count <= 4
            assert duration > 0

            assert int(r["a"]) == int(
                t["goal"]["object"]
            )

            # Only genuine episode endings are
            # terminal. Missing continuation is not.
            terminal = reason == "episode_end"

            if terminal:
                assert j == len(ids) - 1

                final = int(
                    raw["result"]["final_count"]
                )

                assert 0 <= final <= local_peak

            else:
                final = -1

            selection = (
                reason == "selection"
                and bool(r["valid"])
                and not bool(r["terminal"])
            )

            item = dict(
                seed=seed,
                local_peak=local_peak,
                count=count,
                duration=duration,
                terminal=terminal,
                terminal_final=final,
                selection=selection,
                reason=reason,
            )

            if i in meta:
                assert meta[i] == item, (
                    "Conflicting record labels",
                    i, meta[i], item
                )
            else:
                meta[i] = item

            if j + 1 < len(ids) and selection:
                k = ids[j + 1]

                assert (i, k) in valid_pairs

                assert np.array_equal(
                    r["y"], records[k]["x"]
                )

                assert np.array_equal(
                    r["z"], records[k]["g"]
                )

                neighbors[i].add(k)

            reasons[reason] += 1
            occurrence_count += 1

    assert set(meta) == set(range(n))

    x = np.stack([r["x"] for r in records])
    g = np.stack([r["g"] for r in records])

    a = np.asarray([
        int(r["a"]) for r in records
    ])

    y = np.zeros_like(x)
    z = np.zeros_like(g)

    seeds = np.asarray([
        meta[i]["seed"] for i in range(n)
    ])

    peak = np.asarray([
        meta[i]["local_peak"] for i in range(n)
    ])

    count = np.asarray([
        meta[i]["count"] for i in range(n)
    ])

    duration = np.asarray([
        meta[i]["duration"] / float(V.H)
        for i in range(n)
    ], dtype=np.float32)

    terminal = np.asarray([
        meta[i]["terminal"] for i in range(n)
    ], dtype=bool)

    terminal_final = np.asarray([
        meta[i]["terminal_final"] for i in range(n)
    ])

    dynamics_valid = np.asarray([
        meta[i]["selection"] for i in range(n)
    ], dtype=bool)

    for i in np.flatnonzero(dynamics_valid):
        y[i] = records[i]["y"]
        z[i] = records[i]["z"]

    width = max(
        1, max(map(len, neighbors.values()), default=0)
    )

    successor_ids = np.full(
        (n, width), -1, dtype=np.int64
    )

    for i, ids in neighbors.items():
        ids = sorted(ids)

        for k in ids:
            assert seeds[i] == seeds[k]

        successor_ids[i, :len(ids)] = ids

    td_valid = (
        terminal
        | (successor_ids >= 0).any(axis=1)
    )

    censored = ~td_valid

    train_ids = np.flatnonzero(
        np.isin(seeds, list(train))
    )

    val_ids = np.flatnonzero(
        np.isin(seeds, list(evaluation))
    )

    assert len(train_ids)
    assert len(val_ids)

    assert terminal[train_ids].any()
    assert dynamics_valid[train_ids].any()

    assert set(seeds[val_ids]) == evaluation

    assert not set(seeds[train_ids]) & evaluation

    arrays = dict(
        x=x.astype(np.float32),
        g=g.astype(np.float32),
        a=a.astype(np.int64),
        y=y.astype(np.float32),
        z=z.astype(np.float32),
        peak=peak.astype(np.int64),
        count=count.astype(np.int64),
        duration=duration,
        terminal=terminal,
        terminal_final=terminal_final.astype(np.int64),
        dynamics_valid=dynamics_valid,
        td_valid=td_valid,
        next_ids=successor_ids,
        seeds=seeds,
        train_ids=train_ids,
        val_ids=val_ids,
    )

    assert x.shape == (n, 4, 20)
    assert g.shape == (n, 28)

    for name, arr in arrays.items():
        assert np.isfinite(arr).all(), name

    def stats(ids):
        return dict(
            scenes=len(set(seeds[ids])),
            transitions=len(ids),
            true_terminal=int(
                terminal[ids].sum()
            ),
            observed_successors=int(
                dynamics_valid[ids].sum()
            ),
            td_valid=int(td_valid[ids].sum()),
            censored=int(censored[ids].sum()),
            supported_edges=int(
                (successor_ids[ids] >= 0).sum()
            ),
        )

    summary = dict(
        archive_records=n,
        archive_occurrences=occurrence_count,
        archive_pairs=len(sequences),
        endpoint_reasons=dict(reasons),
        training=stats(train_ids),
        validation=stats(val_ids),
        protected_overlap=0,
        reward_type="local_peak_and_terminal_count",
        censored_bootstrapping=False,
        privileged_labels_as_inputs=False,
    )

    # Save archived action trees for direct-critic
    # evaluation, without using them as model inputs.
    evaluation_trees = {}

    for seed in sorted(evaluation):
        evaluation_trees[str(seed)] = [
            dict(
                root=int(rp),
                child=int(cp),
                ids=list(map(int, row["ids"])),
                peak=int(row["peak"]),
                final=int(row["final"]),
            )
            for (rp, cp), row in sorted(
                trees[seed].items()
            )
        ]

    verify(hashes)

    OUT.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        OUT / "replay.npz", **arrays
    )

    dump(
        OUT / "evaluation_trees.json",
        evaluation_trees,
    )

    dump(OUT / "source_hashes.json", hashes)
    dump(OUT / "dataset_summary.json", summary)

    print("\n========== REPLAY SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("[PASS] Source archives unchanged")
    print("[PASS] No protected scenes")
    print("[PASS] Terminal and censored separated")
    print("[PASS] Offline replay dataset created")


if __name__ == "__main__":
    build()
