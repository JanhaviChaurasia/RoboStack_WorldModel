"""
Decision-relevant temporal abstraction diagnostic.

Uses existing matched single-intervention episodes.

All future physical information is privileged diagnostic
information, never a deployable observation.

No simulation, dynamics training, or controller changes.
"""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/contactwm_mpc")
RUNS = ROOT / "runs"

DATA = RUNS / "hrwm_single_intervention_v1"
OUT = RUNS / "hrwm_decision_horizon_v1"

OLD_DATA = RUNS / "hrwm_full_episode_dataset_v1"
FINE = RUNS / "hrwm_fine_repair_v1"

METHODS = ("nominal", "explore_a", "explore_b")
HORIZONS = (5, 20, 40, 80, 160, 320)

SEEDS = (
    9393, 13656, 23558, 23694, 28131, 28177,
    34260, 38972, 44807, 46067, 48027, 56672,
    58514, 58968, 59140, 60028, 86038, 86738,
    90881, 91535, 91590, 95593
)

PHASES = (
    "approach", "descend", "close", "lift",
    "transport", "lower", "release", "retreat"
)

RIDGE = 10.0
BOOTSTRAPS = 20000

OFF = ~np.eye(4, dtype=bool)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)

    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    tmp.replace(path)


def flatten(*parts):
    z = np.concatenate([
        np.asarray(p, dtype=np.float64).reshape(-1)
        for p in parts
    ])

    assert np.isfinite(z).all()
    return z


def bootstrap(delta):

    delta = np.asarray(delta, dtype=np.float64)

    assert delta.ndim == 1
    assert len(delta)

    rng = np.random.default_rng(20261211)

    ix = rng.integers(
        0, len(delta),
        size=(BOOTSTRAPS, len(delta))
    )

    means = delta[ix].mean(axis=1)

    return {
        "delta": float(delta.mean()),
        "ci95": np.quantile(
            means, [.025, .975]
        ).tolist(),
        "scenes": len(delta)
    }


def protocol():

    old = read(OLD_DATA / "protocol.json")
    fine = read(FINE / "protocol.json")

    seeds = set(SEEDS)

    forbidden = (
        set(old["validation"])
        | set(old["reserved_seeds"])
        | set(itertools.chain.from_iterable(
            fine["folds"]
        ))
    )

    assert seeds <= set(old["train"])
    assert not seeds & forbidden
    assert len(seeds) == 22

    print("[PASS] Accepted development scenes:", len(seeds))
    print("[PASS] Protected/model-training overlap: 0")

    return old


def locate_scene(seed):

    # Supports a direct seed directory or a nested
    # development/train directory without opening
    # archives belonging to other scenes.

    matches = [
        p.parent
        for p in DATA.rglob("nominal.json")
        if p.parent.name == str(seed)
        and all(
            (p.parent / f"{m}.npz").is_file()
            and (p.parent / f"{m}.json").is_file()
            for m in METHODS
        )
    ]

    assert len(matches) == 1, (
        "Expected exactly one archive group",
        seed, matches
    )

    return matches[0]


def load_episode(directory, method, seed):

    path = directory / f"{method}.npz"
    meta = read(directory / f"{method}.json")

    assert meta["seed"] == seed
    assert meta["method"] == method
    assert meta["official_episode_score_verified"]
    assert meta["executed_actions_verified"]

    assert sha(path) == meta["npz_sha256"]

    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}

    ticks = a["tick"].astype(np.int64)
    actions = a["executed_actions"]

    assert np.all(np.diff(ticks) == 5)
    assert np.all(ticks % 5 == 0)
    assert actions.shape[1:] == (25,)

    placed = a["official_placed_ticks"]
    counts = a["official_count_ticks"]

    assert len(placed) == len(actions)
    assert len(counts) == len(actions)

    assert int(placed.max()) == meta["peak"]
    assert int(counts[-1]) == meta["final"]

    t = int(meta["anchor_tick"])

    modified = np.asarray(
        a["modified_ticks"], dtype=np.int64
    )

    if method == "nominal":
        assert len(modified) == 0
    else:
        assert len(modified)
        assert np.all(modified >= t)
        assert np.all(modified < t + 5)

    a["_meta"] = meta
    a["_index"] = {
        int(tick): i
        for i, tick in enumerate(ticks)
    }

    return a


def verify_group(arcs, seed):

    a = arcs[0]
    t = int(a["_meta"]["anchor_tick"])
    ia = a["_index"][t]

    for b in arcs[1:]:

        assert int(b["_meta"]["anchor_tick"]) == t

        ib = b["_index"][t]

        np.testing.assert_array_equal(
            a["executed_actions"][:t],
            b["executed_actions"][:t]
        )

        for key in (
            "obs_x",
            "obs_p",
            "obs_v",
            "obs_size",
            "obs_q",
            "obs_history",
            "frame_hash",
            "action_prefix_hash",
            "label_object_pose",
            "label_object_support",
            "label_object_hand_contacts"
        ):
            np.testing.assert_array_equal(
                a[key][ia], b[key][ib],
                err_msg=f"{seed}: {key}"
            )

        assert not np.array_equal(
            a["executed_actions"][t:t+5],
            b["executed_actions"][t:t+5]
        )

    return t


def orientation_features(pose):

    # Quaternion outer product avoids the q/-q
    # representation discontinuity.

    q = np.asarray(
        pose[:, 3:7], dtype=np.float64
    )

    norm = np.linalg.norm(
        q, axis=-1, keepdims=True
    )

    assert np.all(norm > 1e-8)

    q = q / norm

    outer = q[:, :, None] * q[:, None, :]

    ii, jj = np.triu_indices(4)

    return outer[:, ii, jj]


def contacts(a, i):

    return flatten(
        a["label_object_support"][i][OFF],
        a["label_object_table_support"][i],
        a["label_object_hand_contacts"][i],
        a["label_object_ground_contacts"][i]
    )


def physical_state(a, i):

    pose = a["label_object_pose"][i]

    return flatten(
        pose[:, :3],
        orientation_features(pose),
        a["label_object_velocity"][i],
        contacts(a, i),
        np.log1p(np.maximum(
            a["label_object_hand_normal_force"][i],
            0
        ))
    )


def direct_features(a, nominal, t, phase):

    i = a["_index"][t]

    action = np.asarray(
        a["executed_actions"][t:t+5],
        dtype=np.float64
    )

    ref = np.asarray(
        nominal["executed_actions"][t:t+5],
        dtype=np.float64
    )

    residual = action - ref

    phase_onehot = np.array([
        phase == p for p in PHASES
    ], dtype=np.float64)

    belief = flatten(
        a["obs_x"][i],
        a["obs_p"][i],
        a["obs_v"][i],
        a["obs_size"][i],
        a["obs_q"][i],
        a["obs_visible"][i],
        a["obs_ages"][i],
        t / 1800.
    )

    # Explicit action-state interactions allow
    # the direct baseline to condition candidate
    # preferences on phase and current held belief.

    mean_residual = residual.mean(axis=0)

    held = a["obs_p"][i][:, 1]

    return flatten(
        belief,
        phase_onehot,
        action,
        residual,
        mean_residual,
        np.outer(phase_onehot, mean_residual),
        np.outer(held, mean_residual[:3])
    )


def successor_features(a, t, h):

    i = a["_index"][t]
    j = a["_index"][t+h]

    start_pose = a["label_object_pose"][i]
    end_pose = a["label_object_pose"][j]

    start_contacts = contacts(a, i)
    end_contacts = contacts(a, j)

    displacement = (
        end_pose[:, :3] - start_pose[:, :3]
    )

    # This block represents an analogue of the
    # previous displacement/contact diagnostic.

    compact = flatten(
        displacement,
        end_contacts - start_contacts
    )

    start = physical_state(a, i)
    end = physical_state(a, j)

    # Rich physical endpoint:
    # pose, orientation, velocity, contact graph,
    # force, and changes from the starting state.

    rich = flatten(
        compact,
        end,
        end - start
    )

    # Privileged temporal event summary.
    # Represents information a temporally abstract
    # model could be trained to predict.

    contact_sequence = np.stack([
        contacts(a, k)
        for k in range(i, j+1)
    ])

    pose_sequence = a["label_object_pose"][
        i:j+1, :, :3
    ]

    velocity_sequence = a["label_object_velocity"][
        i:j+1
    ]

    force_sequence = np.log1p(np.maximum(
        a["label_object_hand_normal_force"][
            i:j+1
        ],
        0
    ))

    events = flatten(
        rich,

        contact_sequence.mean(axis=0),

        np.abs(np.diff(
            contact_sequence, axis=0
        )).sum(axis=0),

        contact_sequence.max(axis=0),

        pose_sequence[:, :, 2].max(axis=0)
        - start_pose[:, 2],

        pose_sequence[:, :, 2].min(axis=0)
        - start_pose[:, 2],

        np.linalg.norm(
            velocity_sequence[:, :, :3],
            axis=-1
        ).max(axis=0),

        force_sequence.mean(axis=0),
        force_sequence.max(axis=0)
    )

    # Stronger privileged upper diagnostic:
    # actual intermediate task progress.
    #
    # No reward after t+h is included.

    counts = a["official_count_ticks"]
    placed = a["official_placed_ticks"]

    count_before = int(counts[t-1]) if t else 0
    peak_before = int(placed[:t].max()) if t else 0

    progress = flatten(
        events,
        counts[t+h-1],
        counts[t+h-1] - count_before,
        counts[t:t+h].mean(),
        placed[t:t+h].max(),
        max(
            0,
            int(placed[t:t+h].max()) - peak_before
        )
    )

    return {
        "compact": compact,
        "rich": rich,
        "events": events,
        "progress": progress
    }


def prepare():

    old = protocol()

    scenes = []
    excluded = []

    source_hashes = {}

    for seed in SEEDS:

        directory = locate_scene(seed)

        arcs = [
            load_episode(directory, m, seed)
            for m in METHODS
        ]

        t = verify_group(arcs, seed)

        phase = old["phase_by_seed"][str(seed)]

        for a in arcs:

            assert (
                a["_meta"]["scheduled_phase"]
                == phase
            )

            method = a["_meta"]["method"]

            for ext in ("npz", "json"):

                path = directory / f"{method}.{ext}"

                source_hashes[str(path)] = sha(path)

        # Fixed common cohort across all horizons.
        # Never choose a separate subset because a
        # particular method performs better there.

        if not all(
            t+h in a["_index"]
            for a in arcs
            for h in HORIZONS
        ):
            excluded.append(seed)
            continue

        scene = {
            "seed": seed,
            "phase": phase,

            "outcomes": np.array([
                [
                    a["_meta"]["peak"],
                    a["_meta"]["final"]
                ]
                for a in arcs
            ], dtype=np.float64),

            "direct": np.stack([
                direct_features(
                    a, arcs[0], t, phase
                )
                for a in arcs
            ]),

            "future": {}
        }

        for h in HORIZONS:

            records = [
                successor_features(a, t, h)
                for a in arcs
            ]

            scene["future"][h] = {
                key: np.stack([
                    r[key] for r in records
                ])
                for key in records[0]
            }

        scenes.append(scene)

        print(
            "[SCENE]", seed, phase,
            "anchor", t,
            "outcomes",
            scene["outcomes"].astype(int).tolist(),
            flush=True
        )

    assert len(scenes) >= 18, (
        "Insufficient common-horizon coverage",
        len(scenes), excluded
    )

    print(
        "[COVERAGE]",
        len(scenes), "common scenes",
        "excluded", excluded
    )

    return scenes, excluded, source_hashes


def candidate_center(z):

    # Removes scene-level constants.
    # The regression predicts differences among
    # candidates rather than absolute scene difficulty.

    return z - z.mean(axis=1, keepdims=True)


def standardize_group(train, test):

    # Statistics are fitted on training scenes only.

    train = candidate_center(train)
    test = test - test.mean(axis=0, keepdims=True)

    flat = train.reshape(-1, train.shape[-1])

    scale = np.sqrt(
        np.mean(flat**2, axis=0)
    )

    keep = scale > 1e-8

    if not keep.any():

        return (
            np.zeros((*train.shape[:2], 0)),
            np.zeros((test.shape[0], 0))
        )

    scale = scale[keep]

    train = train[:, :, keep] / scale
    test = test[:, keep] / scale

    # Equal block-level weighting, preventing a
    # larger feature family from automatically
    # dominating the ridge penalty.

    divisor = np.sqrt(keep.sum())

    return train / divisor, test / divisor


def score_candidates(groups, outcomes):

    n = len(outcomes)

    predictions = np.zeros((n, 3, 2))
    choices = []

    for held in range(n):

        train_ids = np.arange(n) != held

        train_parts = []
        test_parts = []

        for group in groups:

            tr, te = standardize_group(
                group[train_ids], group[held]
            )

            train_parts.append(tr)
            test_parts.append(te)

        tr = np.concatenate(
            train_parts, axis=-1
        )

        te = np.concatenate(
            test_parts, axis=-1
        )

        # Pairwise ranking supervision.
        # All three candidate pairs from training
        # scenes are used with identical weighting.

        dx, dy = [], []

        for a, b in itertools.combinations(
            range(3), 2
        ):

            dx.append(tr[:, b] - tr[:, a])

            dy.append(
                outcomes[train_ids, b]
                - outcomes[train_ids, a]
            )

        X = np.concatenate(dx, axis=0)
        Y = np.concatenate(dy, axis=0)

        # Dual ridge solution for a small number of
        # independent training scenes.

        K = X @ X.T

        beta = X.T @ np.linalg.solve(
            K + RIDGE*np.eye(len(K)),
            Y
        )

        pred = te @ beta

        predictions[held] = pred

        # Final boxes primary; predicted peak as
        # tie-break; nominal preferred on exact ties.

        chosen = max(
            range(3),
            key=lambda k: (
                round(float(pred[k, 1]), 10),
                round(float(pred[k, 0]), 10),
                -k
            )
        )

        choices.append(chosen)

    return np.asarray(choices), predictions


def pair_accuracy(predictions, outcomes, metric):

    scene_accuracy = []

    for p, y in zip(predictions, outcomes):

        hits = []

        for a, b in itertools.combinations(
            range(3), 2
        ):

            actual = y[b, metric] - y[a, metric]

            if actual == 0:
                continue

            estimated = (
                p[b, metric] - p[a, metric]
            )

            if abs(estimated) < 1e-10:
                hits.append(.5)
            else:
                hits.append(float(
                    np.sign(estimated)
                    == np.sign(actual)
                ))

        if hits:
            scene_accuracy.append(np.mean(hits))

    return {
        "accuracy": (
            float(np.mean(scene_accuracy))
            if scene_accuracy else None
        ),
        "informative_scenes": len(scene_accuracy)
    }


def summarize(selected, nominal, oracle):

    delta = selected - nominal

    headroom = (
        oracle[:, 1] - nominal[:, 1]
    ).mean()

    return {
        "mean_peak": float(
            selected[:, 0].mean()
        ),

        "mean_final": float(
            selected[:, 1].mean()
        ),

        "four_final": float(
            np.mean(selected[:, 1] == 4)
        ),

        "final_headroom_captured": (
            float(delta[:, 1].mean()/headroom)
            if headroom > 0 else None
        ),

        "peak_vs_nominal": bootstrap(delta[:, 0]),
        "final_vs_nominal": bootstrap(delta[:, 1]),

        "improved_final": int(
            np.sum(delta[:, 1] > 0)
        ),

        "harmed_final": int(
            np.sum(delta[:, 1] < 0)
        )
    }


def main():

    assert not OUT.exists()

    scenes, excluded, hashes = prepare()

    outcomes = np.stack([
        s["outcomes"] for s in scenes
    ])

    direct = np.stack([
        s["direct"] for s in scenes
    ])

    n = len(scenes)

    nominal = outcomes[:, 0]

    oracle_choices = np.array([
        max(
            range(3),
            key=lambda k: (
                y[k, 1],
                y[k, 0],
                -k
            )
        )
        for y in outcomes
    ])

    oracle = outcomes[
        np.arange(n), oracle_choices
    ]

    controls = {}

    for method, selected in (
        ("nominal", nominal),
        ("fixed_a", outcomes[:, 1]),
        ("fixed_b", outcomes[:, 2]),
        ("random_expected", outcomes.mean(1)),
        ("oracle", oracle)
    ):

        if method == "random_expected":

            controls[method] = {
                "mean_peak": float(
                    selected[:, 0].mean()
                ),
                "mean_final": float(
                    selected[:, 1].mean()
                ),
                "four_final": float(
                    np.mean(outcomes[:, :, 1] == 4)
                )
            }

        else:

            controls[method] = summarize(
                selected, nominal, oracle
            )

    dc, dp = score_candidates(
        [direct], outcomes
    )

    direct_selected = outcomes[
        np.arange(n), dc
    ]

    controls["direct"] = summarize(
        direct_selected, nominal, oracle
    )

    controls["direct"]["final_pair_accuracy"] = (
        pair_accuracy(dp, outcomes, 1)
    )

    print("\n========== CONTROL RESULTS ==========")

    for key, value in controls.items():

        print(
            key,
            "peak", round(value["mean_peak"], 4),
            "final", round(value["mean_final"], 4)
        )

    results = {}
    selections = []

    for h in HORIZONS:

        print(
            "\n========== HORIZON",
            h, "TICKS =========="
        )

        results[str(h)] = {}

        for family in (
            "compact", "rich", "events", "progress"
        ):

            future = np.stack([
                s["future"][h][family]
                for s in scenes
            ])

            # Evaluate successor information alone
            # and its incremental value over the
            # matched direct baseline.

            for mode in (
                "successor_only", "direct_plus"
            ):

                groups = (
                    [future]
                    if mode == "successor_only"
                    else [direct, future]
                )

                choices, predictions = (
                    score_candidates(
                        groups, outcomes
                    )
                )

                selected = outcomes[
                    np.arange(n), choices
                ]

                rec = summarize(
                    selected, nominal, oracle
                )

                rec["final_vs_direct"] = bootstrap(
                    selected[:, 1]
                    - direct_selected[:, 1]
                )

                rec["peak_vs_direct"] = bootstrap(
                    selected[:, 0]
                    - direct_selected[:, 0]
                )

                rec["final_pair_accuracy"] = (
                    pair_accuracy(
                        predictions, outcomes, 1
                    )
                )

                rec["peak_pair_accuracy"] = (
                    pair_accuracy(
                        predictions, outcomes, 0
                    )
                )

                rec["different_from_direct"] = int(
                    np.sum(choices != dc)
                )

                key = mode + "_" + family

                results[str(h)][key] = rec

                print(
                    key,
                    "peak",
                    round(rec["mean_peak"], 4),
                    "final",
                    round(rec["mean_final"], 4),
                    "headroom",
                    round(
                        rec["final_headroom_captured"],
                        4
                    ),
                    "ranking",
                    rec["final_pair_accuracy"],
                    "different",
                    rec["different_from_direct"],
                    flush=True
                )

                print(
                    "[FINAL VS DIRECT]",
                    json.dumps(
                        rec["final_vs_direct"]
                    )
                )

                print(
                    "[FINAL VS NOMINAL]",
                    json.dumps(
                        rec["final_vs_nominal"]
                    )
                )

                for i, scene in enumerate(scenes):

                    selections.append({
                        "seed": scene["seed"],
                        "phase": scene["phase"],
                        "horizon": h,
                        "method": key,
                        "chosen": METHODS[choices[i]],
                        "direct_chosen": METHODS[dc[i]],
                        "oracle_chosen": METHODS[
                            oracle_choices[i]
                        ],
                        "predictions": (
                            predictions[i].tolist()
                        ),
                        "actual_outcomes": (
                            outcomes[i].tolist()
                        )
                    })

    print("\n========== DECISION GATES ==========")

    # This is an exploratory screening rule.
    # It is not a claim of independent validation.

    gates = []

    for h in HORIZONS:

        for family in (
            "compact", "rich", "events", "progress"
        ):

            key = "direct_plus_" + family
            r = results[str(h)][key]

            positive_direct = (
                r["final_vs_direct"]["ci95"][0] > 0
            )

            positive_nominal = (
                r["final_vs_nominal"]["ci95"][0] > 0
            )

            captured = (
                r["final_headroom_captured"] >= .25
            )

            # Descriptive peak preservation.
            peak_preserved = (
                r["mean_peak"]
                >= controls["nominal"]["mean_peak"]
            )

            passed = all((
                positive_direct,
                positive_nominal,
                captured,
                peak_preserved
            ))

            rec = {
                "horizon": h,
                "family": family,
                "positive_vs_direct": positive_direct,
                "positive_vs_nominal": positive_nominal,
                "captures_25_percent": captured,
                "peak_preserved": peak_preserved,
                "screening_pass": passed
            }

            gates.append(rec)

            print("[GATE]", json.dumps(rec))

    for path, expected in hashes.items():
        assert sha(path) == expected, path

    print("[PASS] Source archive hashes unchanged")

    OUT.mkdir(parents=True, exist_ok=False)

    report = {
        "experiment": "decision_horizon_v1",
        "seeds": [s["seed"] for s in scenes],
        "excluded_missing_horizon": excluded,
        "horizons_ticks": list(HORIZONS),
        "ridge": RIDGE,
        "bootstrap_replicates": BOOTSTRAPS,
        "source_hashes": hashes,
        "controls": controls,
        "results": results,
        "gates": gates,

        "limitations": [
            "Privileged future physical information.",
            "Future states follow the nominal continuation policy.",
            "Development scenes have been used adaptively.",
            "Scene bootstrap intervals are pointwise.",
            "Horizon and representation screening is exploratory.",
            "Future progress is a privileged diagnostic, not a deployable input.",
            "Failure may reflect limited sample size or value estimator capacity.",
            "No evidence of deployable model-based planning is established by this diagnostic alone."
        ],

        "simulations": 0,
        "dynamics_training_runs": 0,
        "protected_scenes_opened": 0
    }

    write(OUT / "summary.json", report)
    write(OUT / "selections.json", selections)

    print("\n========== COMPLETE ==========")
    print("[PASS] Dynamics training runs: 0")
    print("[PASS] Simulator runs: 0")
    print("[PASS] Protected scenes opened: 0")
    print("[SAVED]", OUT / "summary.json")


if __name__ == "__main__":
    main()
