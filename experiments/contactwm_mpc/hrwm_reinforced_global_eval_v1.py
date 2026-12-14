import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import hrwm_manipulation_strategy_v1 as pilot
from . import hrwm_expanded_global_live_v1 as gl
from . import hrwm_strategy_world_model_v1 as old


ROOT = old.ROOT
OUT = ROOT / "hrwm_reinforced_global_eval_v1"

ARCHIVE = Path(getattr(
    gl, "OUT",
    ROOT / "hrwm_expanded_global_live_v1"
))

STRATEGY = "reinforced_grasp"


def sha(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read(path):

    return json.loads(
        Path(path).read_text()
    )


def dump(path, obj):

    path = Path(path)

    tmp = path.with_suffix(
        path.suffix + ".tmp"
    )

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    os.replace(tmp, path)


def walk(obj, context=""):

    if isinstance(obj, dict):

        if all(k in obj for k in (
            "seed", "peak", "final",
            "action_sha256",
        )):

            yield context, obj

        for k, v in obj.items():

            if isinstance(v, (dict, list)):

                yield from walk(
                    v, f"{context}/{k}"
                )

    elif isinstance(obj, list):

        for v in obj:

            if isinstance(v, (dict, list)):

                yield from walk(v, context)


def load_archive(seeds):

    assert ARCHIVE.is_dir(), ARCHIVE

    found = {}
    hashes = {}
    examples = []

    for path in sorted(
        ARCHIVE.rglob("*.json")
    ):

        obj = read(path)

        for context, row in walk(obj):

            seed = int(row["seed"])

            if seed not in seeds:
                continue

            tag = " ".join([
                str(path.relative_to(ARCHIVE)),
                context,
                *[
                    str(row.get(k, ""))
                    for k in (
                        "arm", "mode", "method",
                        "planner", "policy",
                        "variant",
                    )
                ],
            ]).lower()

            if len(examples) < 15:
                examples.append((seed, tag))

            if "expanded" not in tag:
                continue

            if "frozen" in tag:
                continue

            record = dict(
                seed=seed,
                peak=int(row["peak"]),
                final=int(row["final"]),
                action_sha256=row[
                    "action_sha256"
                ],
            )

            if seed in found:

                assert found[seed] == record, (
                    "Conflicting archived rows",
                    seed, tag,
                )

            found[seed] = record
            hashes[str(path)] = sha(path)

    print("[ARCHIVE]", ARCHIVE)

    if set(found) != set(seeds):

        print("[ARCHIVE EXAMPLES]", examples)

        print(
            "[MISSING]",
            sorted(set(seeds) - set(found)),
        )

        raise RuntimeError(
            "Archived baseline incomplete. "
            "No simulation started."
        )

    peak = np.mean([
        found[s]["peak"] for s in seeds
    ])

    final = np.mean([
        found[s]["final"] for s in seeds
    ])

    assert np.isclose(peak, 2.85), peak
    assert np.isclose(final, 2.325), final

    print("[PASS] Archived 40-scene baseline")
    print("[BASELINE PEAK]", peak)
    print("[BASELINE FINAL]", final)

    return found, hashes


def check_replay(row, archived):

    for k in (
        "peak", "final", "action_sha256"
    ):

        assert row[k] == archived[k], (
            "Replay mismatch",
            row["seed"],
            k,
            row[k],
            archived[k],
        )


def paired_ci(d):

    d = np.asarray(
        d, dtype=np.float64
    )

    rng = np.random.default_rng(
        20261213
    )

    ids = rng.integers(
        0, len(d),
        size=(10000, len(d)),
    )

    return dict(
        gain=float(d.mean()),
        ci95=np.quantile(
            d[ids].mean(1),
            [.025, .975],
        ).tolist(),
        higher=int((d > 0).sum()),
        lower=int((d < 0).sum()),
        equal=int((d == 0).sum()),
    )


def summarize(rows, archived):

    bp = np.array([
        archived[r["seed"]]["peak"]
        for r in rows
    ])

    bf = np.array([
        archived[r["seed"]]["final"]
        for r in rows
    ])

    rp = np.array([
        r["peak"] for r in rows
    ])

    rf = np.array([
        r["final"] for r in rows
    ])

    return dict(
        complete=len(rows) == 40,
        scenes=len(rows),

        nominal=dict(
            peak=float(bp.mean()),
            final=float(bf.mean()),
            four_peak=int((bp == 4).sum()),
            four_final=int((bf == 4).sum()),
        ),

        reinforced=dict(
            peak=float(rp.mean()),
            final=float(rf.mean()),
            four_peak=int((rp == 4).sum()),
            four_final=int((rf == 4).sum()),

            failed_grasps=float(np.mean([
                r["result"][
                    "controller_failed_grasps"
                ]
                for r in rows
            ])),

            recoveries=float(np.mean([
                r["result"]["recoveries"]
                for r in rows
            ])),

            activated=sum(
                bool(
                    r["strategy_state"]["started"]
                )
                for r in rows
            ),

            interventions=sum(
                r["strategy_state"][
                    "modified_ticks"
                ] > 0
                for r in rows
            ),
        ),

        peak_difference=paired_ci(rp - bp),
        final_difference=paired_ci(rf - bf),

        improved_seeds=[
            r["seed"]
            for r, a, b in zip(rows, rf, bf)
            if a > b
        ],

        harmed_seeds=[
            r["seed"]
            for r, a, b in zip(rows, rf, bf)
            if a < b
        ],

        training=False,
        protected_overlap=0,
    )


def main():

    torch.set_num_threads(2)

    gp = read(
        gl.SOURCE / "protocol.json"
    )

    dp = read(
        ROOT / "hrwm_development200_v1"
        / "protocol.json"
    )

    sp = read(
        old.DATA / "protocol.json"
    )

    ss = read(
        old.DATA / "summary.json"
    )

    assert ss["complete"]
    assert ss["episodes"] == 240

    seeds = list(map(
        int, gp["evaluation"]
    ))

    assert len(seeds) == len(set(seeds)) == 40

    assert not set(seeds) & set(
        gp["expanded_train"]
    )

    assert not set(seeds) & set(
        dp["protected_seeds"]
    )

    assert not set(seeds) & set(
        sp["strategy_train"]
        + sp["strategy_validation"]
    )

    archived, archive_hashes = load_archive(
        seeds
    )

    hashes = dict(
        sp["source_hashes"]
    )

    hashes.update(archive_hashes)

    for path in (
        Path(__file__),
        Path(pilot.__file__),
        Path(gl.__file__),
        Path(pilot.live.__file__),
        old.DATA / "protocol.json",
        old.DATA / "summary.json",
        gl.SOURCE / "protocol.json",
        ROOT / "hrwm_paired_strategy_effect_v1"
        / "results.json",
    ):

        hashes[str(path)] = sha(path)

    for i in range(4):

        path = (
            gl.SOURCE
            / f"fold{i}_expanded.pt"
        )

        hashes[str(path)] = sha(path)

    pilot.verify(hashes)

    protocol = dict(
        seeds=seeds,
        strategy=STRATEGY,
        global_mode="compact_d2",
        nominal_replay_seeds=seeds[:2],
        archived_baseline=archived,
        source_hashes=hashes,
        protected_overlap=0,
        strategy_dataset_overlap=0,
        training=False,
        official_evaluation=False,
    )

    protocol = json.loads(
        json.dumps(protocol)
    )

    OUT.mkdir(
        parents=True, exist_ok=True
    )

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol

        print("[RESUME] Protocol verified")

    else:

        assert not any(OUT.iterdir())

        dump(pp, protocol)

    print("[OUTPUT]", OUT.resolve())
    print("[PASS] Strategy dataset overlap zero")
    print("[PASS] Protected scene overlap zero")

    try:

        pilot.wm.load_components()

        models = gl.load_models(gp)[
            "expanded"
        ]

        for model in models:

            model.eval().requires_grad_(False)

        print("\n========== EXACT REPLAY ==========")

        for seed in seeds[:2]:

            path = (
                OUT
                / f"{seed}_nominal_replay.json"
            )

            if path.exists():

                row = read(path)

            else:

                with torch.inference_mode():

                    row = pilot.run(
                        seed, "nominal", models
                    )

                check_replay(
                    row, archived[seed]
                )

                dump(path, row)

            check_replay(
                row, archived[seed]
            )

            print(
                "[PASS EXACT REPLAY]",
                seed,
                row["peak"],
                row["final"],
            )

        print("\n========== REINFORCED EVAL ==========")

        rows = []

        for i, seed in enumerate(seeds, 1):

            path = (
                OUT
                / f"{seed}_reinforced_grasp.json"
            )

            if path.exists():

                row = read(path)

                assert row["seed"] == seed
                assert row["strategy"] == STRATEGY

                print("[RESUME]", seed)

            else:

                print(
                    "[RUN]", i, "/ 40", seed,
                    flush=True,
                )

                with torch.inference_mode():

                    row = pilot.run(
                        seed, STRATEGY, models
                    )

                dump(path, row)

            state = row["strategy_state"]

            if state["modified_ticks"] == 0:

                check_replay(
                    row, archived[seed]
                )

            rows.append(row)

            print(
                "[RESULT]",
                json.dumps(dict(
                    seed=seed,
                    archived_peak=archived[seed]["peak"],
                    archived_final=archived[seed]["final"],
                    peak=row["peak"],
                    final=row["final"],
                    activated=state["started"],
                    modified_ticks=state["modified_ticks"],
                    modified_phases=state["modified_phases"],
                )),
                flush=True,
            )

            # Save a recoverable paired summary
            # after every completed episode.

            summary = summarize(
                rows, archived
            )

            dump(
                OUT / "summary.json",
                summary,
            )

            print(
                "[PROGRESS]",
                json.dumps(dict(
                    completed=len(rows),
                    total=40,
                    global_peak=summary["nominal"]["peak"],
                    global_final=summary["nominal"]["final"],
                    reinforced_peak=summary["reinforced"]["peak"],
                    reinforced_final=summary["reinforced"]["final"],
                )),
                flush=True,
            )

        assert summary["complete"]

        print("\n========== FINAL COMPARISON ==========")

        print(
            json.dumps(summary, indent=2)
        )

        print("[PASS] Reinforced evaluation complete")

    finally:

        pilot.verify(hashes)

        print("[PASS] Dataset unchanged")
        print("[PASS] Archived results unchanged")
        print("[PASS] Original checkpoints unchanged")


if __name__ == "__main__":
    main()
