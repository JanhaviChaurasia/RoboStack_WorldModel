import copy
import inspect
import json
from pathlib import Path

import torch

from . import expanded_hrwm_v9 as v9
from . import collect_balanced_v8 as v8

from .dataset import read, sha, verify

gl = v9.gl
live = gl.live

OUT = v9.ROOT / "runs/expanded_hrwm_live_v9"

DEVICE = torch.device("cpu")

ARMS = (
    "nominal",
    "original_d2",
    "expanded_220_d1",
    "expanded_220_d2",
)


def load_models():

    gp = read(gl.SOURCE / "protocol.json")

    original = gl.load_models(gp)["expanded"]

    expanded = []

    digest = sha(v9.RESULT / "protocol.json")

    for fold, base in enumerate(original):

        path = (
            v9.RESULT
            / f"fold{fold}_expanded_220.pt"
        )

        ck = torch.load(
            path,
            map_location=DEVICE,
            weights_only=True,
        )

        assert ck["arm"] == "expanded_220"
        assert ck["fold"] == fold
        assert ck["updates"] == v9.UPDATES

        assert (
            ck["protocol_sha256"] == digest
        )

        model = copy.deepcopy(base)

        model.load_state_dict(
            ck["model"],
            strict=True,
        )

        expanded.append(model)

    for m in original + expanded:

        m.to(DEVICE)
        m.eval()
        m.requires_grad_(False)

    return original, expanded


def run_one(seed, arm, original, expanded):

    original_scorer = live.ensemble_scores

    signature = inspect.signature(
        original_scorer
    )

    assert "depth" in signature.parameters

    calls = []

    def scorer(*args, **kwargs):

        bound = signature.bind(
            *args, **kwargs
        )

        depth = int(
            bound.arguments["depth"]
        )

        if arm == "expanded_220_d1":

            bound.arguments["depth"] = 1

        calls.append({
            "requested": depth,
            "executed": int(
                bound.arguments["depth"]
            ),
        })

        return original_scorer(
            *bound.args,
            **bound.kwargs,
        )

    models = (
        expanded
        if arm.startswith("expanded")
        else original
    )

    mode = (
        "nominal"
        if arm == "nominal"
        else "compact_d2"
    )

    live.ensemble_scores = scorer

    try:

        with torch.inference_mode():

            row = live.run(
                seed,
                mode,
                models,
                DEVICE,
            )

    finally:

        live.ensemble_scores = (
            original_scorer
        )

    assert int(row["seed"]) == seed

    assert 0 <= row["peak"] <= 4
    assert 0 <= row["final"] <= row["peak"]

    if arm == "nominal":

        assert not calls

    if arm == "expanded_220_d1":

        assert all(
            c["executed"] == 1
            for c in calls
        )

    row["evaluation_arm"] = arm
    row["planning_depth_calls"] = calls

    return row


def check_exact(row, expected):

    for key in (
        "peak",
        "final",
        "action_sha256",
    ):

        assert row[key] == expected[key], (
            "Exact replay mismatch",
            row["seed"],
            row["evaluation_arm"],
            key,
            row[key],
            expected[key],
        )


def smoke(original, expanded, archived):

    print("\n========== EXACT LIVE REPLAY ==========")

    old = archived["decisions"]["original_d2"]

    new = archived["decisions"]["expanded_220_d1"]

    # Choose a changed trajectory for the new
    # D1 replay check. This is a development
    # scene, not a reserved evaluation scene.

    pairs = list(zip(old, new))

    assert all(
        a["seed"] == b["seed"]
        for a, b in pairs
    )

    changed = [
        (a, b)
        for a, b in pairs
        if a["action_sha256"]
        != b["action_sha256"]
    ]

    expected_old, expected_new = (
        changed[0] if changed else pairs[0]
    )

    assert (
        expected_old["seed"]
        == expected_new["seed"]
    )

    seed = expected_old["seed"]

    for arm, expected in (
        ("original_d2", expected_old),
        ("expanded_220_d1", expected_new),
    ):

        path = OUT / f"smoke_{arm}.json"

        if path.exists():

            row = read(path)

        else:

            row = run_one(
                seed, arm,
                original, expanded,
            )

            check_exact(row, expected)

            v9.save(path, row)

        check_exact(row, expected)

        print(
            "[PASS EXACT LIVE REPLAY]",
            seed, arm,
            row["peak"], row["final"],
        )

    v9.save(
        OUT / "smoke_passed.json",
        {"passed": True},
    )


def report(rows):

    summaries = {
        arm: v9.summarize(rows[arm])
        for arm in ARMS
    }

    comparisons = {}

    for arm in ARMS[1:]:

        comparisons[
            f"{arm}_vs_nominal"
        ] = v9.paired(
            rows[arm],
            rows["nominal"],
        )

    for depth in (1, 2):

        arm = f"expanded_220_d{depth}"

        comparisons[
            f"{arm}_vs_original_d2"
        ] = v9.paired(
            rows[arm],
            rows["original_d2"],
        )

    comparisons[
        "expanded_lookahead_effect"
    ] = v9.paired(
        rows["expanded_220_d2"],
        rows["expanded_220_d1"],
    )

    n = len(rows["nominal"])

    return dict(
        complete=n == 24,
        scenes=n,
        total_episodes=n*len(ARMS),
        summaries=summaries,
        comparisons=comparisons,
        independent_live=True,
        training=False,
    )


def main():

    torch.set_num_threads(2)

    protocol9 = read(
        v9.RESULT / "protocol.json"
    )

    archived = read(
        v9.RESULT / "results.json"
    )

    protocol8 = read(
        v8.RESULT / "protocol.json"
    )

    assert archived["complete"]

    assert read(
        v9.RESULT / "training_complete.json"
    )["complete"]

    seeds = list(map(
        int,
        protocol8["reserved_live_scenes"],
    ))

    assert len(seeds) == len(set(seeds)) == 24

    assert set(seeds) == set(
        protocol9["reserved_live_scenes"]
    )

    for arm, train in protocol9["arms"].items():

        assert not set(seeds) & set(train)

    assert not set(seeds) & set(
        protocol9["validation_scenes"]
    )

    assert not set(seeds) & set(
        protocol8["training_draws"]
    )

    hashes = dict(
        protocol9["source_hashes"]
    )

    for path in (
        Path(__file__),
        v9.RESULT / "protocol.json",
        v9.RESULT / "results.json",
        v9.RESULT / "training_complete.json",
    ):

        hashes[str(path)] = sha(path)

    for fold in range(4):

        path = (
            v9.RESULT
            / f"fold{fold}_expanded_220.pt"
        )

        hashes[str(path)] = sha(path)

    verify(hashes)

    protocol = dict(
        seeds=seeds,
        arms=list(ARMS),
        source_hashes=hashes,
        reserved_overlap_with_training=0,
        reserved_overlap_with_development=0,
        training=False,
        official_evaluation=False,
        primary_candidate="expanded_220_d1",
        primary_baseline="nominal",
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pp = OUT / "protocol.json"

    if pp.exists():

        assert read(pp) == protocol

        print("[RESUME] Protocol verified")

    else:

        assert not any(OUT.iterdir())

        v9.save(pp, protocol)

    print("[PASS] Reserved evaluation split verified")
    print("[PASS] Training overlap zero")
    print("[PASS] Development overlap zero")
    print("[SCENES]", seeds)
    print("[ARMS]", ARMS)

    try:

        live.h.wm.load_components()

        original, expanded = load_models()

        smoke(
            original,
            expanded,
            archived,
        )

        rows = {
            arm: [] for arm in ARMS
        }

        print(
            "\n========== RESERVED LIVE EVALUATION =========="
        )

        for i, seed in enumerate(seeds, 1):

            for arm in ARMS:

                path = OUT / f"{seed}_{arm}.json"

                if path.exists():

                    row = read(path)

                    assert row["seed"] == seed

                    assert (
                        row["evaluation_arm"]
                        == arm
                    )

                    print(
                        "[RESUME]", seed, arm
                    )

                else:

                    print(
                        "[RUN]",
                        i, "/ 24",
                        seed, arm,
                        flush=True,
                    )

                    row = run_one(
                        seed, arm,
                        original, expanded,
                    )

                    v9.save(path, row)

                rows[arm].append(row)

                print(
                    "[RESULT]",
                    json.dumps({
                        "seed": seed,
                        "arm": arm,
                        "peak": row["peak"],
                        "final": row["final"],
                        "interventions": row.get(
                            "interventions"
                        ),
                        "planning_s": row.get(
                            "planning_s"
                        ),
                        "depth_calls": row[
                            "planning_depth_calls"
                        ],
                    }),
                    flush=True,
                )

            result = report(rows)

            v9.save(
                OUT / "summary.json",
                result,
            )

            print(
                "[PROGRESS]",
                json.dumps({
                    "completed_scenes": i,
                    "total_scenes": 24,
                    "summaries": result[
                        "summaries"
                    ],
                }),
                flush=True,
            )

        assert result["complete"]

        print("\n========== FINAL LIVE COMPARISON ==========")

        print(json.dumps(
            result,
            indent=2,
        ))

        print("[PASS] Reserved live evaluation complete")

    finally:

        verify(hashes)

        print("[PASS] Inherited artifacts unchanged")
        print("[PASS] Training checkpoints unchanged")


if __name__ == "__main__":
    main()
