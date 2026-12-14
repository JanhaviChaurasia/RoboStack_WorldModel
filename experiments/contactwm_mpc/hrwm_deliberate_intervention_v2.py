"""Frozen counterfactual evaluation on deliberate motor interventions.

Use the existing training partition of the older perturbation
dataset, excluding every scene seen by the repaired fine model.

No training, simulator construction, or trajectory collection.
"""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from . import hrwm_fine_counterfactual_v2 as cf

c = cf.c
v = cf.v

DATA = v.ROOT / "hrwm_full_episode_dataset_v1"
MODELS = v.ROOT / "hrwm_fine_repair_v1"

METHODS = ("nominal", "explore_a", "explore_b")
HORIZONS = (1, 8, 16)

PHYSICAL = (
    "object_pose",
    "object_velocity",
    "object_bounds",
    "object_support",
    "object_table_support",
    "object_hand_contacts",
    "object_ground_contacts",
    "object_hand_normal_force"
)


def load_episode(directory, method):

    path = directory / f"{method}.npz"
    meta = v.read(directory / f"{method}.json")

    assert v.sha(path) == meta["npz_sha256"]

    assert meta["method"] == method
    assert meta["executed_actions_verified"]
    assert meta["official_episode_score_verified"]

    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    tick = raw["tick"].astype(np.int64)
    actions = raw["executed_actions"]

    assert actions.shape == (
        meta["executed_ticks"], 25
    )

    assert len(tick) == meta["recorded_boundaries"]
    assert np.all(tick % 5 == 0)
    assert np.all(np.diff(tick) == 5)

    assert np.isfinite(actions).all()

    # Independently verify that each recorded block
    # contains the commands actually executed.
    ix = tick[:, None] + np.arange(5)[None, :]

    assert ix.max() < len(actions)

    np.testing.assert_array_equal(
        actions[ix],
        raw["action_block"]
    )

    np.testing.assert_allclose(
        raw["command_q_next"][:-1],
        raw["obs_q"][1:],
        atol=1e-6,
        rtol=0
    )

    assert raw["obs_history"].shape == (
        len(tick), 8, 4, 164
    )

    # Exact adapter to the synchronized bridge schema.
    # Physical labels and observation posterior are both
    # recorded before the real simulator executes block t.
    a = {
        "obs_tick": tick,
        "physical_tick": tick,
        "history": raw["obs_history"],
        "visible": raw["obs_visible"],
        "ages": raw["obs_ages"],
        "executed_actions": actions,
        "frame_hash": raw["frame_hash"],
        "action_prefix_hash": raw["action_prefix_hash"],
        "modified_ticks": raw["modified_ticks"],
        "_meta": meta,
        "_key": method
    }

    for key in ("x", "p", "v", "size", "q"):

        a["filter_"+key] = raw["obs_"+key]

    for key in PHYSICAL:

        a["physical_"+key] = raw["label_"+key]

    a["_ot"] = {
        int(t): i for i, t in enumerate(tick)
    }

    a["_pt"] = dict(a["_ot"])

    for key in cf.OBS_FIELDS:

        assert len(a[key]) == len(tick)

        if a[key].dtype.kind in "fc":
            assert np.isfinite(a[key]).all()

    for key in PHYSICAL:

        assert len(a["physical_"+key]) == len(tick)

        if a["physical_"+key].dtype.kind in "fc":
            assert np.isfinite(
                a["physical_"+key]
            ).all()

    assert a["physical_object_pose"].shape == (
        len(tick), 4, 7
    )

    # Prove the adapter uses only the features supplied
    # to the repaired fine model during training.
    x, g = c.observed(a, 0)

    assert x.shape == (4, v.D)
    assert g.shape == (v.G,)

    # The model consumes float32 features, while older
    # archives may store filter values in float64.
    # Verify exact equality at actual inference precision.
    for name, actual, expected in (
        ("position", x[:, :3], a["filter_x"][0]),
        ("robot_q", g[:25], a["filter_q"][0])
    ):
        actual = np.asarray(actual)
        expected = np.asarray(expected)

        assert actual.shape == expected.shape
        assert np.isfinite(actual).all()
        assert np.isfinite(expected).all()

        actual32 = actual.astype(np.float32)
        expected32 = expected.astype(np.float32)

        np.testing.assert_array_equal(
            actual32,
            expected32,
            err_msg="Adapter feature mismatch: " + name
        )

        difference = float(np.max(np.abs(
            actual.astype(np.float64)
            - expected.astype(np.float64)
        )))

        if difference > 0:
            print(
                "[PRECISION AUDIT]", name,
                "input dtype", actual.dtype,
                "archive dtype", expected.dtype,
                "raw max difference", difference,
                "float32 exact match",
                flush=True
            )

    return a


def verify_anchor(a, b, t):

    aa = a["executed_actions"]
    bb = b["executed_actions"]

    np.testing.assert_array_equal(
        aa[:t], bb[:t]
    )

    ok, reason = cf.same_start(a, b, t)

    if not ok:
        return False, reason

    ia, ib = a["_ot"][t], b["_ot"][t]

    for key in (
        "frame_hash", "action_prefix_hash"
    ):

        if not np.array_equal(
            a[key][ia], b[key][ib]
        ):
            return False, "mismatch_"+key

    xa, ga = c.observed(a, ia)
    xb, gb = c.observed(b, ib)

    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(ga, gb)

    return True, None


def ensemble(models, x, g, motors):

    predictions = [
        cf.new_rollout(m, x, g, motors)
        for m in models
    ]

    result = {
        key: np.mean(
            np.stack([
                p[key] for p in predictions
            ]),
            axis=0,
            dtype=np.float64
        )
        for key in predictions[0]
    }

    return result


def evaluate_pair(
    seed, phase, a, b, t,
    action_models, masked_models, wm,
    counters
):

    ok, reason = verify_anchor(a, b, t)

    if not ok:
        counters[reason] += 1
        return []

    aa = a["executed_actions"]
    bb = b["executed_actions"]

    # The intended intervention must change the
    # commands of the first matched block.
    if np.array_equal(
        aa[t:t+5], bb[t:t+5]
    ):
        counters["ineffective_anchor_pair"] += 1
        return []

    x, g = c.observed(a, a["_ot"][t])

    perm, good, strict, error, margin = (
        cf.start_identity(a, t, x)
    )

    counters["matched_pairs"] += 1

    if not good:
        counters["ambiguous_start_identity"] += 1
        return []

    counters["confident_pairs"] += 1

    rows = []

    for h in HORIZONS:

        end = t + 5*h

        if (
            end not in a["_pt"]
            or end not in b["_pt"]
            or end > min(len(aa), len(bb))
        ):
            counters[f"h{h}_missing_endpoint"] += 1
            continue

        motors = np.stack([
            aa[t:end], bb[t:end]
        ]).reshape(
            2, h, 5, 25
        ).astype(np.float32)

        xa, ea, ca = cf.physical_endpoint(
            a, end, perm
        )

        xb, eb, cb = cf.physical_endpoint(
            b, end, perm
        )

        truth = xb-xa

        # Both models receive the same starting
        # observation and actual alternative commands.
        pa = ensemble(
            action_models, x, g, motors
        )

        pm = ensemble(
            masked_models, x, g, motors
        )

        assert all(
            np.array_equal(z[0], z[1])
            for z in pm.values()
        ), "Masked ensemble is not invariant"

        original, rigid = cf.original_rollout(
            wm, a, t, motors
        )

        metrics = {
            "zero": cf.effect_metrics(
                np.zeros_like(truth), truth
            ),

            "action": cf.effect_metrics(
                pa["physical"][1]
                - pa["physical"][0],
                truth
            ),

            "masked": cf.effect_metrics(
                pm["physical"][1]
                - pm["physical"][0],
                truth
            ),

            "action_belief_head": (
                cf.effect_metrics(
                    pa["belief"][1]
                    - pa["belief"][0],
                    truth
                )
            ),

            "original": cf.effect_metrics(
                original[1]-original[0],
                truth
            ),

            "rigid": cf.effect_metrics(
                rigid[1]-rigid[0],
                truth
            )
        }

        metrics["action"].update(
            cf.contact_metrics(
                pa, eb-ea, cb-ca
            )
        )

        metrics["masked"].update(
            cf.contact_metrics(
                pm, eb-ea, cb-ca
            )
        )

        obs_truth = (
            b["filter_x"][b["_ot"][end]]
            - a["filter_x"][a["_ot"][end]]
        )*100

        metrics["observed_action"] = (
            cf.effect_metrics(
                pa["belief"][1]
                - pa["belief"][0],
                obs_truth
            )
        )

        metrics["observed_zero"] = (
            cf.effect_metrics(
                np.zeros_like(obs_truth),
                obs_truth
            )
        )

        # Additional diagnostic: compare actual and
        # predicted effect magnitude for each object.
        # No new filtering or training based on this.
        rows.append(dict(
            seed=seed,
            phase=phase,
            branches=[a["_key"], b["_key"]],
            t=t,
            h=h,
            strict_identity=strict,
            start_max_match_mm=error,
            start_assignment_margin_mm=margin,
            motor_difference_rms=float(
                np.sqrt(
                    np.mean(
                        (motors[1]-motors[0])**2
                    )
                )
            ),
            actual_displacement_mm=truth.tolist(),
            predicted_displacement_mm=(
                pa["physical"][1]
                - pa["physical"][0]
            ).tolist(),
            metrics=metrics
        ))

    return rows


def add_belief_comparisons(rows, result, strict=False):

    for h in HORIZONS:

        if str(h) not in result:
            continue

        selected = [
            r for r in rows
            if r["h"] == h
            and (
                not strict
                or r["strict_identity"]
            )
        ]

        by = defaultdict(list)

        for r in selected:

            for method in (
                "action_belief_head",
                "zero",
                "original",
                "rigid"
            ):

                for metric in (
                    "error_mm",
                    "active_error_mm"
                ):

                    z = r["metrics"][method]

                    if metric in z:
                        by[
                            method, metric, r["seed"]
                        ].append(z[metric])

        def values(method, metric):

            return {
                seed: float(np.mean(z))
                for (m, k, seed), z in by.items()
                if m == method and k == metric
            }

        for reference in (
            "zero", "original", "rigid"
        ):

            for metric in (
                "error_mm",
                "active_error_mm"
            ):

                result[str(h)]["paired"][
                    "belief_vs_"+reference+"_"+metric
                ] = cf.paired(
                    values(
                        "action_belief_head", metric
                    ),
                    values(reference, metric)
                )


def concise(report):

    for subset in (
        "results", "strict_identity_results"
    ):

        print("\n==========", subset, "==========")

        for h, r in report[subset].items():

            print(
                "\n[HORIZON]", int(h)*5,
                "ticks",
                "pairs", r["pairs"],
                "scenes", r["scenes"],
                "informative", r["informative_pairs"],
                "contact_changes",
                r["contact_change_pairs"]
            )

            for method in (
                "zero", "rigid", "original",
                "action_belief_head",
                "action", "masked"
            ):

                m = r["means"][method]

                print(
                    method,
                    "all_error", round(
                        m["error_mm"], 5
                    ),
                    "active_error", m.get(
                        "active_error_mm"
                    ),
                    "active_cosine", m.get(
                        "active_cosine"
                    )
                )

            print(
                "[PRIMARY PAIRED]",
                json.dumps(
                    r["paired"][
                        "action_vs_zero_error_mm"
                    ]
                )
            )

            print(
                "[ACTIVE PAIRED]",
                json.dumps(
                    r["paired"][
                        "action_vs_zero_active_error_mm"
                    ]
                )
            )

            print(
                "[CONTACT PAIRED]",
                json.dumps(
                    r["paired"][
                        "contact_action_vs_zero"
                    ]
                )
            )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--out", type=Path, required=True
    )

    args = ap.parse_args()

    torch.set_num_threads(2)

    assert args.out.resolve().is_relative_to(
        v.ROOT.resolve()
    )

    data_protocol = v.read(DATA/"protocol.json")
    model_protocol = v.read(MODELS/"protocol.json")

    assert model_protocol["script_sha256"] == (
        v.sha(cf.f.__file__)
    )

    assert model_protocol["loader_sha256"] == (
        v.sha(c.__file__)
    )

    assert model_protocol["bridge_index_sha256"] == (
        c.BRIDGE_SHA
    )

    assert data_protocol["stride"] == 5
    assert data_protocol["development_only"]

    folds = model_protocol["folds"]

    model_population = set(
        sum(folds, [])
    )

    assert len(model_population) == 46

    old_train = set(data_protocol["train"])
    old_validation = set(
        data_protocol["validation"]
    )

    assert len(old_train) == 24
    assert len(old_validation) == 8
    assert not old_train & old_validation

    reserved = (
        set(data_protocol["reserved_seeds"])
        | set(v.read(v.PROTO)["reserved_seeds"])
    )

    macro_val = set(
        v.read(v.CFG)["macro_validation"]
    )

    forbidden = (
        model_population
        | old_validation
        | reserved
        | macro_val
    )

    seeds = sorted(
        old_train-forbidden
    )

    assert seeds

    print(
        "[PROTOCOL] eligible scenes", len(seeds),
        "excluded", sorted(old_train-forbidden-set(seeds)
                           | (old_train & forbidden)),
        flush=True
    )

    print("[SCENE IDS]", seeds)

    assert not set(seeds) & forbidden

    action_models = []
    masked_models = []

    checkpoint_hashes = {}

    for fold in range(4):

        for mode in ("action", "masked"):

            m, sha = cf.load_model(fold, mode)

            rp = v.read(
                MODELS/f"fold{fold}_{mode}.json"
            )

            assert {
                r["seed"] for r in rp["rows"]
            } == set(folds[fold])

            checkpoint_hashes[
                f"fold{fold}_{mode}"
            ] = sha

            if mode == "action":
                action_models.append(m)
            else:
                masked_models.append(m)

    # Load only the unchanged original dynamics.
    # Do not construct any simulator environment.
    from assignment.training.planning import (
        structured_agent as wm
    )

    wm.load_components()

    counters = Counter()
    rows = []

    archive_hashes = {}

    for i, seed in enumerate(seeds, 1):

        directory = (
            DATA/"train"/str(seed)
        )

        group = v.read(directory/"group.json")

        assert group["seed"] == seed
        assert group["partition"] == "train"
        assert group["verified"]

        counters["audited_scenes"] += 1

        if not group["matched_anchor"]:

            counters["no_matched_anchor"] += 1
            continue

        t = int(group["anchor_tick"])

        phase = data_protocol[
            "phase_by_seed"
        ][str(seed)]

        arcs = [
            load_episode(directory, method)
            for method in METHODS
        ]

        for a in arcs:

            meta = a["_meta"]

            assert meta["seed"] == seed
            assert meta["anchor_tick"] == t
            assert meta["scheduled_phase"] == phase

            archive_hashes[
                f"{seed}/{a['_key']}"
            ] = meta["npz_sha256"]

        for a in arcs[1:]:

            changed = a["modified_ticks"]

            assert len(changed)

            assert int(changed.min()) >= t

            assert np.any(
                (changed >= t)
                & (changed < t+5)
            )

        before = len(rows)

        # Fixed three comparisons per matched scene.
        # No choosing pairs by their eventual outcomes.
        for a, b in itertools.combinations(
            arcs, 2
        ):

            rows.extend(
                evaluate_pair(
                    seed, phase, a, b, t,
                    action_models,
                    masked_models,
                    wm, counters
                )
            )

        print(
            "[SCENE]", i, "/", len(seeds),
            seed, phase,
            "anchor", t,
            "comparisons", len(rows)-before,
            flush=True
        )

    assert rows, (
        "No eligible counterfactual pairs. "
        "This is a coverage failure, not model failure."
    )

    results = cf.summarize(rows)

    strict_results = cf.summarize(
        rows, strict=True
    )

    add_belief_comparisons(
        rows, results
    )

    add_belief_comparisons(
        rows, strict_results, strict=True
    )

    phase_results = {}

    for phase in sorted({
        r["phase"] for r in rows
    }):

        subset = [
            r for r in rows
            if r["phase"] == phase
        ]

        phase_results[phase] = (
            cf.summarize(subset)
        )

    report = dict(
        evaluation="deliberate_motor_interventions",
        primary="h1 physical effect error vs zero",
        secondary="h8/h16 conditional sequence effects",
        source_partition="old_train_only",
        eligible_seeds=seeds,
        excluded_overlap=sorted(
            old_train & forbidden
        ),
        model_training_population=sorted(
            model_population
        ),
        source_protocol_sha256=v.sha(
            DATA/"protocol.json"
        ),
        model_protocol_sha256=v.sha(
            MODELS/"protocol.json"
        ),
        evaluator_sha256=v.sha(cf.__file__),
        checkpoints=checkpoint_hashes,
        archives=archive_hashes,
        counters=dict(counters),
        results=results,
        strict_identity_results=strict_results,
        phase_results=phase_results,
        training=False,
        new_simulations=0,
        reserved_trajectories_opened=0,
        old_validation_trajectories_opened=0,
        original_macro_validation_opened=0,
        identity_note=(
            "Geometric start matching; fixed physical "
            "object ordering assumed across branches."
        ),
        limitations=[
            "Older development dataset, not a globally "
            "untouched test population.",
            "Four-model ensemble rather than the prior "
            "single cross-fitted checkpoint evaluation.",
            "Longer recorded sequences contain feedback "
            "after the first matched intervention.",
            "The rigid and original baselines use the "
            "same diagnostic rollout as the prior test."
        ]
    )

    args.out.mkdir(
        parents=True, exist_ok=True
    )

    c.atomic(args.out/"rows.json", rows)
    c.atomic(args.out/"summary.json", report)

    print("\n========== COVERAGE ==========")
    print(json.dumps(dict(counters), indent=2))

    concise(report)

    print("\n========== PHASE COVERAGE ==========")

    for phase, r in phase_results.items():

        for h, metrics in r.items():

            print(
                phase, int(h)*5,
                "ticks",
                "scenes", metrics["scenes"],
                "pairs", metrics["pairs"],
                "informative",
                metrics["informative_pairs"]
            )

    print("\n[PASS] Fine model training overlap: 0")
    print("[PASS] Training runs: 0")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Reserved trajectories opened: 0")
    print("[PASS] Old validation trajectories opened: 0")

    print("[SAVED]", args.out/"summary.json")


if __name__ == "__main__":
    main()
