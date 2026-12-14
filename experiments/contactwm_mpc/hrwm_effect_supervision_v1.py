"""Controlled counterfactual supervision ablation.

Same architecture, pretrained initialization, replay,
intervention examples and optimization budget.
Only the matched physical effect loss differs.
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import hrwm_deliberate_intervention_v2 as d

cf = d.cf
c = d.c
v = d.v
f = cf.f

PRETRAIN = v.ROOT / "hrwm_fine_repair_v1"
REFERENCE = v.ROOT / "hrwm_deliberate_intervention_v2"

METHODS = ("nominal", "explore_a", "explore_b")
MODES = ("ordinary", "effect")
HORIZONS = (1, 8, 16)
PAIRS = tuple(itertools.combinations(range(3), 2))

INITIAL_FOLD = 0
STEPS = 240
LR = 1e-4
EFFECT_WEIGHT = 1.
ALIGNED_WEIGHT = .2
RETENTION_MARGIN = .10
SEED = 2026121113


def load_interventions():

    summary = v.read(REFERENCE/"summary.json")
    rows = v.read(REFERENCE/"rows.json")

    protocol = v.read(d.DATA/"protocol.json")
    model_protocol = v.read(PRETRAIN/"protocol.json")

    assert summary["training"] is False
    assert summary["new_simulations"] == 0

    forbidden = (
        set(sum(model_protocol["folds"], []))
        | set(protocol["validation"])
        | set(protocol["reserved_seeds"])
        | set(v.read(v.PROTO)["reserved_seeds"])
        | set(v.read(v.CFG)["macro_validation"])
    )

    seeds = sorted({
        int(r["seed"]) for r in rows
    })

    assert len(seeds) == 22
    assert len(rows) == 198
    assert set(seeds) <= set(protocol["train"])
    assert not set(seeds) & forbidden

    saved = {
        (
            r["seed"],
            tuple(r["branches"]),
            r["h"]
        ): r
        for r in rows
    }

    assert len(saved) == len(rows)

    groups = {}

    for seed in seeds:

        directory = d.DATA/"train"/str(seed)
        group = v.read(directory/"group.json")

        assert group["verified"]
        assert group["matched_anchor"]

        t = int(group["anchor_tick"])

        arcs = [
            d.load_episode(directory, method)
            for method in METHODS
        ]

        for a, b in itertools.combinations(arcs, 2):

            ok, reason = d.verify_anchor(a, b, t)

            assert ok, (seed, reason)

        x, g = c.observed(
            arcs[0], arcs[0]["_ot"][t]
        )

        perm, good, strict, _, _ = (
            cf.start_identity(arcs[0], t, x)
        )

        assert good

        trajectories = []

        for a in arcs:

            meta = a["_meta"]

            assert meta["anchor_tick"] == t
            assert meta["seed"] == seed

            key = f"{seed}/{a['_key']}"

            assert (
                summary["archives"][key]
                == meta["npz_sha256"]
            )

            for h in range(17):

                tick = t+5*h

                assert tick in a["_ot"]
                assert tick in a["_pt"]

            xs, gs = [], []
            physical, edges, contacts = [], [], []

            for j in range(17):

                tick = t+5*j

                xx, gg = c.observed(
                    a, a["_ot"][tick]
                )

                p, e, ct = cf.physical_endpoint(
                    a, tick, perm
                )

                xs.append(xx)
                gs.append(gg)

                # Convert millimeters back to the
                # model's normalized position units.
                physical.append(p/100.)
                edges.append(e)
                contacts.append(ct)

            motor = a["executed_actions"][
                t:t+80
            ].reshape(16, 125)

            trajectories.append(dict(
                x=np.stack(xs),
                g=np.stack(gs),
                motor=motor,
                physical=np.stack(physical),
                edge=np.stack(edges),
                contacts=np.stack(contacts)
            ))

        z = {
            k: np.stack([
                a[k] for a in trajectories
            ]).astype(np.float32)
            for k in trajectories[0]
        }

        # Check complete matched starting inputs.
        for j in (1, 2):

            np.testing.assert_array_equal(
                z["x"][0, 0], z["x"][j, 0]
            )

            np.testing.assert_array_equal(
                z["g"][0, 0], z["g"][j, 0]
            )

        # Confirm identical intervention population
        # and physical targets to the previous evaluation.
        for i, j in PAIRS:

            for h in HORIZONS:

                r = saved[
                    seed,
                    (METHODS[i], METHODS[j]),
                    h
                ]

                assert r["t"] == t
                assert r["strict_identity"] == strict

                a = (
                    z["physical"][j, h]
                    - z["physical"][i, h]
                )*100.

                np.testing.assert_allclose(
                    a,
                    r["actual_displacement_mm"],
                    atol=1e-4,
                    rtol=0
                )

        groups[seed] = z

        print(
            "[VERIFIED INTERVENTION]",
            seed,
            meta["scheduled_phase"],
            "anchor", t,
            flush=True
        )

    return seeds, groups, saved


def intervention_loss(model, batch, horizon):

    # B independent scene groups.
    # Each group contains all three matched alternatives.
    B = batch["x"].shape[0]

    def flatten(z):
        return z.reshape(
            B*3, *z.shape[2:]
        )

    x = flatten(batch["x"][:, :, 0])
    g = flatten(batch["g"][:, :, 0])

    ordinary = []

    for j in range(horizon):

        b = dict(
            x=flatten(batch["x"][:, :, j]),
            g=flatten(batch["g"][:, :, j]),
            y=flatten(batch["x"][:, :, j+1]),
            z=flatten(batch["g"][:, :, j+1]),
            motor=flatten(batch["motor"][:, :, j]),
            physical=flatten(
                batch["physical"][:, :, j+1]
            ),
            edge=flatten(batch["edge"][:, :, j+1]),
            contacts=flatten(
                batch["contacts"][:, :, j+1]
            ),
            good=torch.ones(
                B*3, device=x.device
            )
        )

        o = model(x, g, b["motor"])

        x, g = o["y"], o["z"]

        # Same individual trajectory objective in
        # both experimental arms.
        robot = F.smooth_l1_loss(
            (g[:, :25]-b["z"][:, :25])
            / model.dqscale,
            torch.zeros_like(g[:, :25])
        )

        # Both arms receive the same additional
        # start-aligned physical position targets.
        aligned = F.smooth_l1_loss(
            o["physical"]/.05,
            b["physical"]/.05
        )

        ordinary.append(
            f.loss(o, b)
            + .1*robot
            + ALIGNED_WEIGHT*aligned
        )

    # Match physical outcome differences from
    # the same initial belief.
    prediction = o["physical"].reshape(
        B, 3, 4, 3
    )

    target = batch["physical"][:, :, horizon]

    effects = []

    for i, j in PAIRS:

        predicted_effect = (
            prediction[:, j]-prediction[:, i]
        )

        actual_effect = (
            target[:, j]-target[:, i]
        )

        effects.append(
            F.smooth_l1_loss(
                predicted_effect/.05,
                actual_effect/.05
            )
        )

    return (
        torch.stack(ordinary).mean(),
        torch.stack(effects).mean()
    )


def train(
    mode, fold, train_seeds,
    groups, replay, replay_paths, device
):

    # Identical sampling and initialization for
    # ordinary and effect supervision.
    rng = np.random.default_rng(SEED+fold)
    torch.manual_seed(SEED+fold)

    model, _ = cf.load_model(
        INITIAL_FOLD, "action"
    )

    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-3
    )

    logs = []

    for step in range(STEPS):

        h = HORIZONS[
            step % len(HORIZONS)
        ]

        sampled = rng.choice(
            train_seeds,
            size=4,
            replace=True
        )

        batch = {
            k: torch.as_tensor(
                np.stack([
                    groups[int(s)][k]
                    for s in sampled
                ]),
                device=device
            )
            for k in groups[int(sampled[0])]
        }

        # Replay maintains the ordinary forecasting
        # capabilities of the pretrained model.
        h_replay = (1, 4, 8, 16)[step % 4]
        pool = replay_paths[h_replay]

        ids = pool[
            rng.integers(len(pool), size=32)
        ]

        ids = torch.as_tensor(
            ids, device=device
        )

        _, replay_loss = f.roll(
            model, replay, ids, True
        )

        ordinary, effect = intervention_loss(
            model, batch, h
        )

        loss = replay_loss + ordinary

        if mode == "effect":
            loss = loss + EFFECT_WEIGHT*effect

        assert torch.isfinite(loss)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.
        )

        optimizer.step()

        logs.append([
            float(replay_loss.detach()),
            float(ordinary.detach()),
            float(effect.detach()),
            float(loss.detach())
        ])

        if (step+1) % 40 == 0:

            z = np.mean(logs[-40:], axis=0)

            print(
                "[TRAIN]",
                fold, mode, step+1,
                "replay", round(z[0], 5),
                "individual", round(z[1], 5),
                "effect", round(z[2], 5),
                "total", round(z[3], 5),
                flush=True
            )

    return model.eval()


@torch.no_grad()
def intervention_evaluation(
    model, seeds, groups, reference
):

    model = model.cpu().eval()
    rows = []

    for seed in sorted(seeds):

        z = groups[seed]

        x, g = (
            z["x"][0, 0],
            z["g"][0, 0]
        )

        for h in HORIZONS:

            for i, j in PAIRS:

                old = reference[
                    seed,
                    (METHODS[i], METHODS[j]),
                    h
                ]

                truth = np.asarray(
                    old["actual_displacement_mm"],
                    dtype=np.float64
                )

                motor = z["motor"][
                    [i, j], :h
                ].reshape(2, h, 5, 25)

                pred = cf.new_rollout(
                    model, x, g, motor
                )

                metrics = cf.effect_metrics(
                    pred["physical"][1]
                    - pred["physical"][0],
                    truth
                )

                metrics.update(
                    cf.contact_metrics(
                        pred,
                        z["edge"][j, h]
                        - z["edge"][i, h],
                        z["contacts"][j, h]
                        - z["contacts"][i, h]
                    )
                )

                belief = cf.effect_metrics(
                    pred["belief"][1]
                    - pred["belief"][0],
                    truth
                )

                rows.append(dict(
                    seed=seed,
                    h=h,
                    branches=old["branches"],
                    phase=old["phase"],
                    strict_identity=old[
                        "strict_identity"
                    ],
                    metrics=metrics,
                    belief_metrics=belief
                ))

    return rows


def make_report(rows):

    result = {}

    for h in HORIZONS:

        selected = [
            r for r in rows if r["h"] == h
        ]

        by = defaultdict(list)

        for r in selected:

            for mode, metrics in r["metrics"].items():

                for k, value in metrics.items():

                    by[
                        mode, k, r["seed"]
                    ].append(value)

        def get(mode, metric):

            return {
                s: float(np.mean(values))
                for (m, k, s), values in by.items()
                if m == mode and k == metric
            }

        rec = dict(
            scenes=len({
                r["seed"] for r in selected
            }),
            pairs=len(selected),
            informative_pairs=sum(
                r["metrics"]["zero"][
                    "active_objects"
                ] > 0
                for r in selected
            ),
            means={},
            paired={}
        )

        for mode in sorted({
            m for m, _, _ in by
        }):

            rec["means"][mode] = {}

            for metric in (
                "error_mm",
                "active_error_mm",
                "inactive_error_mm",
                "active_cosine",
                "contact_effect_mse",
                "predicted_effect_mm"
            ):

                values = get(mode, metric)

                if values:

                    rec["means"][mode][metric] = (
                        float(np.mean(
                            list(values.values())
                        ))
                    )

        for mode in MODES:

            for baseline in (
                "frozen", "zero", "rigid",
                "original", "ordinary"
            ):

                if baseline == mode:
                    continue

                for metric in (
                    "error_mm",
                    "active_error_mm",
                    "inactive_error_mm",
                    "contact_effect_mse"
                ):

                    a = get(mode, metric)
                    b = get(baseline, metric)

                    if a and b:

                        rec["paired"][
                            f"{mode}_vs_{baseline}_{metric}"
                        ] = cf.paired(a, b)

        result[str(h)] = rec

    return result


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out", type=Path, required=True
    )

    ap.add_argument(
        "--device", default="cuda"
    )

    args = ap.parse_args()
    device = torch.device(args.device)

    torch.set_num_threads(2)

    assert args.out.resolve().is_relative_to(
        v.ROOT.resolve()
    )

    assert args.out.name == (
        "hrwm_effect_supervision_v1"
    )

    seeds, groups, reference = (
        load_interventions()
    )

    # Fixed scene-disjoint intervention folds.
    rng = np.random.default_rng(SEED)

    folds = [
        a.tolist()
        for a in np.array_split(
            rng.permutation(seeds), 4
        )
    ]

    assert sorted(sum(folds, [])) == seeds

    print("[INTERVENTION FOLDS]", folds)

    # Replay only the original initialization's
    # training scenes; its 12 held-out scenes
    # remain entirely excluded from optimization.
    proto = v.read(PRETRAIN/"protocol.json")

    assert proto["script_sha256"] == (
        v.sha(f.__file__)
    )

    assert proto["loader_sha256"] == (
        v.sha(c.__file__)
    )

    held_replay = set(
        proto["folds"][INITIAL_FOLD]
    )

    train_replay = (
        set(sum(proto["folds"], []))
        - held_replay
    )

    assert len(held_replay) == 12
    assert len(train_replay) == 34

    _, _, _, _, source_seeds, fine, chains, bridges = (
        c.load()
    )

    assert len(fine) == 58228
    assert len(bridges) == 10009

    assert set(source_seeds) == (
        held_replay | train_replay
    )

    scene_ids = np.asarray([
        r["seed"] for r in fine
    ])

    all_paths = {
        1: np.arange(len(fine))[:, None],
        4: np.asarray(chains, dtype=np.int64),
        8: np.asarray([
            b["ids"] for b in bridges
            if len(b["ids"]) == 8
        ], dtype=np.int64),
        16: np.asarray([
            b["ids"] for b in bridges
            if len(b["ids"]) == 16
        ], dtype=np.int64)
    }

    replay_paths = {}

    for h, paths in all_paths.items():

        assert paths.shape[1] == h

        assert np.all(
            scene_ids[paths]
            == scene_ids[paths[:, :1]]
        )

        replay_paths[h] = paths[
            np.isin(
                scene_ids[paths[:, 0]],
                list(train_replay)
            )
        ]

        assert len(replay_paths[h])

        assert not set(
            scene_ids[
                replay_paths[h][:, 0]
            ].tolist()
        ) & held_replay

    replay = {
        k: torch.as_tensor(
            np.stack([
                r[k] for r in fine
            ]),
            dtype=torch.float32,
            device=device
        )
        for k in f.KEYS
    }

    initial, initial_sha = cf.load_model(
        INITIAL_FOLD, "action"
    )

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    protocol = dict(
        script_sha256=v.sha(__file__),
        initialization_sha256=initial_sha,
        initialization_fold=INITIAL_FOLD,
        fine_source_sha256=v.sha(f.__file__),
        loader_sha256=v.sha(c.__file__),
        reference_sha256=v.sha(
            REFERENCE/"rows.json"
        ),
        reference_summary_sha256=v.sha(
            REFERENCE/"summary.json"
        ),
        intervention_folds=folds,
        replay_train=sorted(train_replay),
        replay_held=sorted(held_replay),
        steps=STEPS,
        lr=LR,
        effect_weight=EFFECT_WEIGHT,
        aligned_weight=ALIGNED_WEIGHT,
        retention_relative_margin=RETENTION_MARGIN,
        horizons=list(HORIZONS),
        seed=SEED,
        development_only=True
    )

    path = args.out/"protocol.json"

    if path.exists():

        assert v.read(path) == protocol

    else:

        assert not any(args.out.iterdir())

        c.atomic(path, protocol)

    # Reevaluate the single frozen checkpoint
    # rather than reuse the previous ensemble.
    frozen = intervention_evaluation(
        initial, seeds, groups, reference
    )

    key = lambda r: (
        r["seed"],
        tuple(r["branches"]),
        r["h"]
    )

    merged = {}

    for r in frozen:

        k = key(r)
        old = reference[k]

        merged[k] = dict(
            seed=r["seed"],
            h=r["h"],
            phase=r["phase"],
            branches=r["branches"],
            strict_identity=r["strict_identity"],
            metrics={
                m: old["metrics"][m]
                for m in (
                    "zero", "rigid",
                    "original", "masked"
                )
            }
        )

        merged[k]["metrics"]["frozen"] = (
            r["metrics"]
        )

        merged[k]["metrics"]["frozen_ensemble"] = (
            old["metrics"]["action"]
        )

        merged[k]["metrics"]["frozen_belief"] = (
            r["belief_metrics"]
        )

    del initial

    retention = {}

    original_rows = {
        r["seed"]: r["action"]
        for r in v.read(
            PRETRAIN/"fold0_action.json"
        )["rows"]
        if "action" in r
    }

    # Original fold files store metrics in
    # a nested "metrics" dictionary.
    if not original_rows:

        original_rows = {
            r["seed"]: r["metrics"]
            for r in v.read(
                PRETRAIN/"fold0_action.json"
            )["rows"]
        }

    assert set(original_rows) == held_replay

    for fold, held in enumerate(folds):

        train_seeds = sorted(
            set(seeds)-set(held)
        )

        assert not set(train_seeds) & set(held)

        for mode in MODES:

            cp = args.out/f"fold{fold}_{mode}.pt"
            rp = args.out/f"fold{fold}_{mode}.json"

            if rp.exists():

                saved = v.read(rp)

                assert (
                    saved["checkpoint_sha256"]
                    == v.sha(cp)
                )

                assert saved["held"] == held
                assert saved["train"] == train_seeds

            else:

                model = train(
                    mode, fold, train_seeds,
                    groups, replay,
                    replay_paths, device
                )

                # Preserve checkpoint on CPU.
                weights = {
                    k: z.detach().cpu()
                    for k, z in (
                        model.state_dict().items()
                    )
                }

                tmp = cp.with_suffix(".tmp.pt")

                torch.save(weights, tmp)
                tmp.replace(cp)

                # Evaluate retention before moving
                # the model to CPU for interventions.
                rr = {}

                for seed in sorted(held_replay):

                    paths = {
                        h: torch.as_tensor(
                            p[
                                scene_ids[p[:, 0]]
                                == seed
                            ],
                            device=device
                        )
                        for h, p in all_paths.items()
                        if h in HORIZONS
                    }

                    rr[str(seed)] = f.evaluate(
                        model, replay, paths
                    )

                erows = intervention_evaluation(
                    model, held, groups, reference
                )

                saved = dict(
                    checkpoint_sha256=v.sha(cp),
                    train=train_seeds,
                    held=held,
                    rows=erows,
                    retention=rr
                )

                c.atomic(rp, saved)

                del model

            for r in saved["rows"]:

                k = key(r)

                assert r["seed"] in held

                merged[k]["metrics"][mode] = (
                    r["metrics"]
                )

                merged[k]["metrics"][
                    mode+"_belief"
                ] = r["belief_metrics"]

            retention[fold, mode] = (
                saved["retention"]
            )

            print(
                "[PASS FOLD]",
                fold, mode,
                "train", len(train_seeds),
                "held", len(held),
                flush=True
            )

    rows = list(merged.values())

    assert len(rows) == 198

    for r in rows:

        assert all(
            m in r["metrics"] for m in MODES
        )

    retention_report = {}

    for h in HORIZONS:

        for metric in (
            "position_mm",
            "physical_set_mm"
        ):

            k = f"h{h}_{metric}"

            baseline = {
                s: original_rows[s][k]
                for s in sorted(held_replay)
            }

            rec = dict(
                frozen=float(np.mean(
                    list(baseline.values())
                ))
            )

            for mode in MODES:

                # Average the four fitted models'
                # errors per original held-out scene.
                # Do not count these as 48
                # independent observations.
                values = {
                    s: float(np.mean([
                        retention[fold, mode][
                            str(s)
                        ][k]
                        for fold in range(4)
                    ]))
                    for s in sorted(held_replay)
                }

                mean = float(np.mean(
                    list(values.values())
                ))

                rec[mode] = mean

                rec[mode+"_vs_frozen"] = (
                    cf.paired(values, baseline)
                )

                rec[mode+"_within_10pct_margin"] = (
                    mean
                    <= rec["frozen"] * (
                        1+RETENTION_MARGIN
                    )
                )

            retention_report[k] = rec

    results = make_report(rows)

    strict = make_report([
        r for r in rows
        if r["strict_identity"]
    ])

    report = dict(
        intervention_results=results,
        strict_identity_results=strict,
        forecasting_retention=retention_report,
        intervention_scenes=len(seeds),
        intervention_pairs_per_horizon=66,
        replay_training_scenes=len(train_replay),
        replay_retention_scenes=len(held_replay),
        fine_tuning_runs=8,
        architecture_changed=False,
        simulator_runs=0,
        reserved_opened=0,
        old_validation_opened=0,
        primary_comparison=(
            "effect_vs_ordinary_error_mm at 5 ticks"
        ),
        secondary_comparisons=[
            "effect_vs_zero_error_mm at 5 ticks",
            "effect_vs_rigid_error_mm at 5 ticks",
            "effect_vs_frozen_active_error_mm "
            "at 80 ticks",
            "forecasting retention"
        ]
    )

    c.atomic(args.out/"rows.json", rows)
    c.atomic(args.out/"summary.json", report)

    print("\n========== INTERVENTION RESULTS ==========")

    for h, rec in results.items():

        print(
            "\n[HORIZON]", int(h)*5,
            "ticks",
            "scenes", rec["scenes"],
            "informative", rec["informative_pairs"]
        )

        for mode in (
            "zero",
            "rigid",
            "original",
            "frozen_ensemble",
            "frozen",
            "ordinary",
            "effect"
        ):

            m = rec["means"][mode]

            print(
                mode,
                "all", round(m["error_mm"], 5),
                "active", m.get("active_error_mm"),
                "inactive", m.get("inactive_error_mm"),
                "cosine", m.get("active_cosine")
            )

        for k, z in rec["paired"].items():

            if k.startswith("effect_vs_"):

                print(k, json.dumps(z))

    print("\n========== FORECASTING RETENTION ==========")

    print(json.dumps(
        retention_report, indent=2
    ))

    print("\n[PASS] Architecture unchanged")
    print("[PASS] Scene-disjoint intervention evaluation")
    print("[PASS] Original replay held-out scenes untouched by training")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Reserved scenes opened: 0")
    print("[PASS] Old intervention validation opened: 0")
    print("[SAVED]", args.out/"summary.json")


if __name__ == "__main__":
    main()
