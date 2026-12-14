import json
from pathlib import Path

import numpy as np
import torch

from . import planner as pl
from . import paired_value_v4 as v4
from . import live_paired_v1 as lp
from . import train_imagination_v2 as v2
from . import collect_online_v1 as collection
from . import online_learning_v1 as online

from .dataset import (
    OUT, scaling, read, sha, verify,
)

from experiments.contactwm_mpc import (
    hrwm_expanded_global_live_v1 as gl
)

RESULT = Path(
    "experiments/contact_tdmpc/runs/independent_live_v1"
)

SEED = 2026121302
N_SCENES = 16

ARMS = (
    "nominal",
    "hrwm_d2",
    "v4_d0",
    "v4_d1",
    "v4_masked_d1",
)

live = gl.live
wm = live.h.wm

dump = collection.dump


def choose_scenes():

    excluded = set()
    metadata = {}

    for root in (
        Path("experiments/contactwm_mpc"),
        Path("experiments/contact_tdmpc"),
    ):

        for path in sorted(
            root.rglob("protocol.json")
        ):

            if RESULT in path.parents:
                continue

            obj = read(path)

            excluded.update(
                collection.scene_ids(obj)
            )

            metadata[str(path)] = sha(path)

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    gp = read(
        gl.SOURCE / "protocol.json"
    )

    cp = read(
        collection.RESULT / "protocol.json"
    )

    protected = set(dp["protected_seeds"])

    excluded.update(protected)
    excluded.update(dp["seeds"])
    excluded.update(gp["expanded_train"])
    excluded.update(gp["evaluation"])
    excluded.update(cp["scenes"])

    pool = np.asarray([
        s for s in range(100000)
        if s not in excluded
    ])

    rng = np.random.default_rng(SEED)

    seeds = sorted(map(
        int,
        rng.choice(
            pool,
            N_SCENES,
            replace=False,
        )
    ))

    assert len(set(seeds)) == N_SCENES
    assert not set(seeds) & excluded
    assert not set(seeds) & protected

    print("[EXCLUDED IDS]", len(excluded))
    print("[PROTECTED IDS]", len(protected))
    print("[INDEPENDENT SCENES]", seeds)

    return seeds, metadata


def load_head():

    head = pl.ContinuationHead()

    head.load_state_dict(
        torch.load(
            v2.RESULT / "corrected_td_head.pt",
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )

    return head.eval().requires_grad_(False)


def make_scorer(model, head, mode):

    # Reuse the existing frozen rollout algorithm.
    # No archive data is supplied to this planner.
    planner = pl.Planner.__new__(pl.Planner)

    planner.joint = model
    planner.head = head
    planner.calls = {}

    @torch.no_grad()
    def scores(models, b, actions, depth, dev):

        x, g = live.v.encode(b)

        x = torch.as_tensor(
            x, dtype=torch.float32
        ).unsqueeze(0)

        g = torch.as_tensor(
            g, dtype=torch.float32
        ).unsqueeze(0)

        z = model.encode(x, g)

        prefix = torch.tensor([
            1., 0., 0., 0., 0.
        ])

        # Inherited live adapter supplies:
        #   depth=2 at first decision
        #   depth=1 at second decision
        #
        # Match V4 archive evaluation:
        #   D0 -> direct Q at both decisions
        #   D1 -> one imagined step at root,
        #         direct Q at child

        horizon = (
            0 if mode == "v4_d0"
            else max(0, depth - 1)
        )

        reference = int(actions[0])

        values = []

        for a in actions:

            p = planner.rollout(
                z,
                int(a),
                horizon,
                prefix,
                masked=(
                    mode == "v4_masked_d1"
                ),
                reference=reference,
            )

            values.append(
                float(pl.utility(p))
            )

        values = np.asarray(
            values, dtype=np.float64
        )

        assert values.shape == (len(actions),)
        assert np.isfinite(values).all()

        # Report one aggregated rollout score.
        # Do not misrepresent this as independent
        # per-critic imagined rollouts.
        return values, values[None, :]

    return scores, planner


def run_one(seed, arm, model, head, hrwm):

    original = live.ensemble_scores

    planner = None

    try:

        with torch.inference_mode():

            if arm == "nominal":

                row = live.run(
                    seed,
                    "nominal",
                    hrwm,
                    gl.DEVICE,
                )

            elif arm == "hrwm_d2":

                row = live.run(
                    seed,
                    "compact_d2",
                    hrwm,
                    gl.DEVICE,
                )

            else:

                scorer, planner = make_scorer(
                    model, head, arm
                )

                live.ensemble_scores = scorer

                row = live.run(
                    seed,
                    "compact_d2",
                    [model],
                    gl.DEVICE,
                )

        row["evaluation_arm"] = arm

        row["tdmpc_rollout_calls"] = (
            dict(planner.calls)
            if planner is not None
            else {}
        )

        assert int(row["seed"]) == seed

        assert (
            0 <= row["final"]
            <= row["peak"] <= 4
        )

        assert len(row["decisions"]) <= 2

        return row

    finally:

        live.ensemble_scores = original


def smoke_reference():

    methods = read(
        v4.RESULT / "results.json"
    )["arms"]["paired"]["methods"]

    d1 = {
        r["seed"]: r
        for r in methods["joint_d1"]["decisions"]
    }

    masked = {
        r["seed"]: r
        for r in methods["masked_d1"]["decisions"]
    }

    differing = sorted(
        seed for seed in d1
        if (
            d1[seed]["root"],
            d1[seed]["child"],
        ) != (
            masked[seed]["root"],
            masked[seed]["child"],
        )
    )

    assert differing

    # Deterministic integration scene.
    # Chosen by decision difference, not outcome.
    seed = int(differing[0])

    return seed, {
        "v4_d1": d1[seed],
        "v4_masked_d1": masked[seed],
    }


def smoke(model, head, hrwm):

    seed, refs = smoke_reference()

    archive = read(
        scaling.SOURCE / "branch_index.json"
    )

    for arm, ref in refs.items():

        expected_hashes = set()

        for entry in archive:

            p = Path(entry["file"])
            row = read(p)

            if (
                row["seed"] == seed
                and row["root_priority"] == ref["root"]
                and row["child_priority"] == ref["child"]
            ):

                assert sha(p) == entry["sha256"]

                expected_hashes.add(
                    row["executed_action_sha256"]
                )

        assert len(expected_hashes) == 1

        path = RESULT / f"smoke_{arm}.json"

        if path.exists():

            row = read(path)

        else:

            print("[SMOKE]", seed, arm)

            row = run_one(
                seed, arm,
                model, head, hrwm,
            )

        assert row["seed"] == seed
        assert row["evaluation_arm"] == arm

        assert row["action_sha256"] in (
            expected_hashes
        ), (
            "Latent planner integration mismatch",
            seed, arm,
        )

        assert row["peak"] == ref["peak"]
        assert row["final"] == ref["final"]

        priorities = [
            x["priority"]
            for x in row["decisions"]
        ]

        priorities += [0] * (
            2 - len(priorities)
        )

        assert priorities == [
            ref["root"],
            ref["child"],
        ]

        if not path.exists():

            dump(path, row)

        print(
            "[PASS EXACT REPLAY]",
            arm, seed,
            priorities,
            row["action_sha256"],
        )


def summarize(rows):

    result = {}

    for arm in ARMS:

        rr = [
            r for r in rows
            if r["evaluation_arm"] == arm
        ]

        assert len(rr) == N_SCENES

        result[arm] = dict(
            episodes=len(rr),
            peak=float(np.mean([
                r["peak"] for r in rr
            ])),
            final=float(np.mean([
                r["final"] for r in rr
            ])),
            four_peak=sum(
                r["peak"] == 4
                for r in rr
            ),
            four_final=sum(
                r["final"] == 4
                for r in rr
            ),
            interventions=sum(
                r["interventions"]
                for r in rr
            ),
            planning_seconds=float(np.mean([
                r["planning_s"] for r in rr
            ])),
            imagined_expansions=sum(
                r["tdmpc_rollout_calls"].get(
                    "imagined_expansions", 0
                )
                for r in rr
            ),
            empty_support_fallbacks=sum(
                r["tdmpc_rollout_calls"].get(
                    "empty_support_fallback", 0
                )
                for r in rr
            ),
        )

    return result


def compare(rows, a, b):

    aa = {
        r["seed"]: r
        for r in rows
        if r["evaluation_arm"] == a
    }

    bb = {
        r["seed"]: r
        for r in rows
        if r["evaluation_arm"] == b
    }

    assert set(aa) == set(bb)
    assert len(aa) == N_SCENES

    return dict(
        peak=pl.paired([
            aa[s]["peak"] - bb[s]["peak"]
            for s in sorted(aa)
        ]),
        final=pl.paired([
            aa[s]["final"] - bb[s]["final"]
            for s in sorted(aa)
        ]),
        changed_trajectories=sum(
            aa[s]["action_sha256"]
            != bb[s]["action_sha256"]
            for s in aa
        ),
    )


def main():

    torch.set_num_threads(2)

    assert read(
        v4.RESULT / "results.json"
    )["complete"]

    assert read(
        online.RESULT / "results.json"
    )["complete"]

    gp = read(
        gl.SOURCE / "protocol.json"
    )

    pp = RESULT / "protocol.json"

    if pp.exists():

        protocol = read(pp)

        assert protocol["seed"] == SEED
        assert protocol["arms"] == list(ARMS)
        assert len(protocol["scenes"]) == N_SCENES

        seeds = protocol["scenes"]
        hashes = protocol["source_hashes"]

        print("[RESUME] Locked protocol loaded")

    else:

        seeds, metadata = choose_scenes()

        hashes = dict(
            read(
                online.RESULT / "protocol.json"
            )["source_hashes"]
        )

        hashes.update(metadata)

        for folder in (
            OUT,
            v2.RESULT,
            v4.RESULT,
            online.RESULT,
            lp.RESULT,
        ):

            for path in folder.rglob("*"):

                if path.is_file():

                    hashes[str(path)] = sha(path)

        for path in gl.SOURCE.rglob("*.pt"):

            hashes[str(path)] = sha(path)

        for path in (
            Path(__file__),
            Path(gl.__file__),
            Path(live.__file__),
            Path(wm.__file__),
            Path(pl.__file__),
        ):

            hashes[str(path)] = sha(path)

        verify(hashes)

        protocol = dict(
            seed=SEED,
            scenes=seeds,
            arms=list(ARMS),
            intervention_budget=2,
            tdmpc_checkpoint="V4 paired",
            tdmpc_head="V2 corrected_td",
            tdmpc_utility="peak + .25 * final",
            training=False,
            official_evaluation=False,
            source_hashes=hashes,
        )

        RESULT.mkdir(
            parents=True,
            exist_ok=False,
        )

        dump(pp, protocol)

    verify(hashes)

    dp = read(
        scaling.SOURCE / "protocol.json"
    )

    cp = read(
        collection.RESULT / "protocol.json"
    )

    excluded = (
        set(dp["seeds"])
        | set(dp["protected_seeds"])
        | set(gp["expanded_train"])
        | set(gp["evaluation"])
        | set(cp["scenes"])
    )

    assert not set(seeds) & excluded

    try:

        wm.load_components()

        model = lp.load_paired()
        head = load_head()

        hrwm = gl.load_models(gp)["expanded"]

        for m in hrwm:

            m.eval().requires_grad_(False)

        smoke(model, head, hrwm)

        rows = []

        for seed in seeds:

            for arm in ARMS:

                path = RESULT / (
                    f"{seed}_{arm}.json"
                )

                if path.exists():

                    row = read(path)

                    print("[RESUME]", seed, arm)

                else:

                    print(
                        "[RUN]",
                        len(rows) + 1,
                        "/",
                        N_SCENES * len(ARMS),
                        seed, arm,
                        flush=True,
                    )

                    row = run_one(
                        seed, arm,
                        model, head, hrwm,
                    )

                    dump(path, row)

                assert row["seed"] == seed
                assert row["evaluation_arm"] == arm

                rows.append(row)

                print("[RESULT]", json.dumps({
                    "seed": seed,
                    "arm": arm,
                    "peak": row["peak"],
                    "final": row["final"],
                    "interventions": (
                        row["interventions"]
                    ),
                    "rollouts": (
                        row["tdmpc_rollout_calls"]
                    ),
                }))

        assert len(rows) == (
            N_SCENES * len(ARMS)
        )

        methods = summarize(rows)

        comparisons = {}

        for a, b in (
            ("hrwm_d2", "nominal"),
            ("v4_d0", "nominal"),
            ("v4_d1", "nominal"),
            ("v4_d0", "hrwm_d2"),
            ("v4_d1", "hrwm_d2"),
            ("v4_d1", "v4_d0"),
            ("v4_d1", "v4_masked_d1"),
        ):

            key = f"{a}_vs_{b}"

            comparisons[key] = compare(
                rows, a, b
            )

            print(
                "[PAIRED]",
                key,
                json.dumps(comparisons[key]),
            )

        verify(hashes)

        dump(
            RESULT / "summary.json",
            dict(
                complete=True,
                scenes=len(seeds),
                episodes=len(rows),
                methods=methods,
                comparisons=comparisons,
                protected_overlap=0,
            )
        )

        print("\n========== INDEPENDENT RESULTS ==========")

        print(json.dumps(
            methods, indent=2
        ))

        print("[PASS] Independent evaluation complete")
        print("[PASS] No training")
        print("[PASS] Candidate checkpoints unchanged")

    finally:

        verify(hashes)

        print("[PASS] Previous experiments unchanged")
        print("[PASS] Existing archives unchanged")
        print("[PASS] Existing checkpoints unchanged")


if __name__ == "__main__":
    main()
