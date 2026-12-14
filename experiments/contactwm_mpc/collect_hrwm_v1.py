import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    tower_preserving_mpc_v1 as mpc,
)

wm = mpc.wm
base = mpc.base
collector = mpc.collector

ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT / "hrwm_full_episode_dataset_v1"

N_TRAIN = 24
N_VAL = 8

SAMPLING_SEED = 2026121007

PHASES = [
    "approach",
    "descend",
    "close",
    "lift",
    "transport",
    "lower",
    "release",
    "retreat",
]

METHODS = [
    "nominal",
    "explore_a",
    "explore_b",
]

RESIDUAL_LIMITS = np.array(
    [.12, .12, .10, .08],
    dtype=np.float32,
)

PHYSICAL_FIELDS = [
    "object_pose",
    "object_velocity",
    "object_bounds",
    "object_support",
    "object_table_support",
    "object_hand_contacts",
    "object_ground_contacts",
    "object_hand_normal_force",
]

ESTIMATED_FIELDS = [
    "object_pose",
    "object_bounds",
    "object_support",
    "object_table_support",
    "object_hand_contacts",
    "object_ground_contacts",
]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp, path)


def sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def protocol():

    reserved = set(map(int, read(
        ROOT / "hierarchical_transitions96_v1"
        / "protocol.json"
    )["reserved_seeds"]))

    path = OUT / "protocol.json"

    if path.exists():

        p = read(path)

        assert len(p["train"]) == N_TRAIN
        assert len(p["validation"]) == N_VAL
        assert p["residual_limits"] == (
            RESIDUAL_LIMITS.tolist()
        )

        seeds = p["train"] + p["validation"]

        assert len(set(seeds)) == len(seeds)
        assert not set(seeds) & reserved

        return p

    excluded = set(reserved)

    for path0 in ROOT.glob("*/protocol.json"):

        if path0.parent == OUT:
            continue

        data = read(path0)

        if not isinstance(data, dict):
            continue

        for key in (
            "seeds", "train", "validation",
            "training_seeds", "train_seeds",
            "validation_seeds",
            "development_seeds", "reserved_seeds",
        ):

            values = data.get(key, [])

            if isinstance(values, list):

                excluded.update(
                    int(x) for x in values
                    if isinstance(x, int)
                )

    # Exclude known controlled-contact dataset
    # scenes using directory names only.

    old = Path(
        "experiments/task_aligned_planning/"
        "final_performance_benchmark/structured_wm/"
        "contact_mode_dataset_v2/20261127T030109Z"
    )

    if old.is_dir():

        for partition in old.iterdir():

            if not partition.is_dir():
                continue

            for entry in partition.iterdir():

                if entry.name.isdigit():
                    excluded.add(int(entry.name))

    rng = np.random.default_rng(SAMPLING_SEED)

    pool = np.array([
        s for s in range(1, 100000)
        if s not in excluded
    ])

    seeds = rng.choice(
        pool,
        N_TRAIN + N_VAL,
        replace=False,
    ).tolist()

    assert not set(seeds) & reserved

    p = {
        "train": seeds[:N_TRAIN],
        "validation": seeds[N_TRAIN:],
        "phase_by_seed": {
            str(s): PHASES[i % len(PHASES)]
            for i, s in enumerate(seeds)
        },
        "sampling_seed": SAMPLING_SEED,
        "residual_limits": RESIDUAL_LIMITS.tolist(),
        "excluded_known_seeds": sorted(excluded),
        "reserved_seeds": sorted(reserved),
        "development_only": True,
        "stride": 5,
        "source": "frozen_observation_only_controller",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", p)

    return p


def policy_context(policy):

    membership = np.zeros(4, dtype=bool)

    for i in getattr(policy, "previous_scored", []):

        if 0 <= int(i) < 4:
            membership[int(i)] = True

    order = np.full(4, -1, dtype=np.int64)

    values = list(
        getattr(policy, "order", [])
    )

    assert len(values) <= 4

    order[:len(values)] = values

    target = getattr(policy, "index", None)
    support = getattr(policy, "support", None)

    retries = getattr(policy, "object_retries", {})

    return {
        "controller_phase": str(
            getattr(policy, "phase", "unknown")
        ),
        "controller_target": (
            -1 if target is None else int(target)
        ),
        "controller_support": (
            -1 if support is None else int(support)
        ),
        "controller_age": int(
            getattr(policy, "age", 0)
        ),
        "controller_cursor": int(
            getattr(policy, "cursor", 0)
        ),
        "controller_retries": int(
            getattr(policy, "retries", 0)
        ),
        "controller_order": order,
        "controller_object_retries": np.array([
            retries.get(i, 0) for i in range(4)
        ], dtype=np.int64),
        "controller_previous_scored": membership,
        "controller_done": bool(
            getattr(policy, "done", False)
        ),
    }


def score_info(result):

    # Recover actual evaluator metrics.
    # Do not silently substitute a geometric proxy.

    if isinstance(result, dict):

        if "placed" in result and "count" in result:
            return result

        if "info" in result:
            return score_info(result["info"])

    if isinstance(result, (list, tuple)):

        for item in reversed(result):

            if isinstance(item, dict):

                if "placed" in item and "count" in item:
                    return item

    raise RuntimeError(
        "Simulator step did not expose expected "
        "'placed' and 'count' metrics. "
        f"Return type: {type(result)}"
    )


def initial_correspondence(rows):

    r = rows[0]

    estimated = r["obs_x"] * float(wm.SCALE)
    physical = r["label_object_pose"][:, :3]

    assert estimated.shape == (4, 3)
    assert physical.shape == (4, 3)

    candidates = []

    for perm in itertools.permutations(range(4)):

        error = np.linalg.norm(
            estimated - physical[list(perm)],
            axis=1,
        )

        candidates.append((
            float(error.sum()),
            perm,
            error,
        ))

    candidates.sort(key=lambda x: x[0])

    best, second = candidates[:2]

    margin = second[0] - best[0]

    valid = bool(
        best[2].max() <= .04
        and margin >= .04
    )

    return {
        "estimated_to_physical": list(best[1]),
        "position_errors_mm": (
            best[2] * 1000
        ).tolist(),
        "assignment_margin_mm": margin * 1000,
        "geometrically_confident": valid,
        "semantic_identity_verified": False,
        "subsequent_identity_verified": False,
    }


def run_episode(seed, method, scheduled_phase):

    original_make = base.make_env
    original_step = wm.StructuredOfficialAgent.step
    original_action = wm.DeploymentPolicy.action

    active_env = None

    ticks = 0
    rows = []

    expected_actions = {}
    actual_actions = []

    nominal_commands = {}
    contexts = {}

    placed_trace = []
    count_trace = []

    prefix = hashlib.sha256()

    anchor_tick = None
    changed_ticks = []

    branch_sign = {
        "nominal": 0.,
        "explore_a": 1.,
        "explore_b": -1.,
    }[method]

    def tapped_make(*args, **kwargs):

        nonlocal active_env

        env = original_make(*args, **kwargs)
        active_env = env

        step0 = env.step

        def tapped_env_step(action, *a, **kw):

            nonlocal ticks

            actual = np.asarray(
                action, dtype=np.float32
            ).copy()

            assert actual.shape == (25,)
            assert ticks in expected_actions, (
                "Untracked simulator command", ticks
            )

            np.testing.assert_array_equal(
                actual, expected_actions[ticks]
            )

            result = step0(action, *a, **kw)

            info = score_info(result)

            placed = int(info["placed"])
            count = int(info["count"])

            assert 0 <= placed <= 4
            assert 0 <= count <= 4

            placed_trace.append(placed)
            count_trace.append(count)

            actual_actions.append(actual)
            prefix.update(actual.tobytes())

            ticks += 1

            return result

        env.step = tapped_env_step

        return env

    def tapped_action(policy, env, t):

        nonlocal anchor_tick

        t = int(t)

        assert isinstance(env, wm.ImaginedEnv)

        if t % 5 == 0:

            contexts[t] = policy_context(policy)

        a, label = original_action(
            policy, env, t
        )

        if a is None:
            return a, label

        nominal = np.asarray(
            a, dtype=np.float32
        ).copy()

        nominal_commands[t] = nominal

        phase = str(label).rsplit("/", 1)[-1]

        if (
            anchor_tick is None
            and t % 5 == 0
            and phase == scheduled_phase
        ):

            anchor_tick = t

        # Exploration decisions depend only on
        # controller phase, time and external RNG.
        # No physical simulator labels enter here.

        if (
            branch_sign == 0
            or anchor_tick is None
            or phase not in PHASES
        ):

            return a, label

        block_tick = 5 * (t // 5)

        rng = np.random.default_rng(
            np.random.SeedSequence([
                seed, block_tick, SAMPLING_SEED
            ])
        )

        # Always explore at the matched anchor.
        # Subsequently explore 25% of blocks.

        if (
            block_tick != anchor_tick
            and rng.random() >= .25
        ):
            return a, label

        residual = (
            branch_sign
            * rng.uniform(-1., 1., size=4)
            * RESIDUAL_LIMITS
        ).astype(np.float32)

        result = nominal.copy()

        result[:3] += residual[:3]

        # One coordinated finger-control direction.
        # Positive means toward the closed grasp.

        direction = (
            np.asarray(policy.closed)
            - np.asarray(policy.open)
        )

        assert direction.shape == (22,)

        direction = direction / max(
            float(np.max(np.abs(direction))),
            1e-6,
        )

        result[3:] += (
            residual[3] * direction
        ).astype(np.float32)

        result = np.clip(
            result, -1., 1.
        ).astype(np.float32)

        if not np.array_equal(result, nominal):
            changed_ticks.append(t)

        return result, label

    def tapped_agent_step(agent, frame, *args, **kwargs):

        t = ticks

        assert t % 5 == 0, (
            "Unexpected agent boundary", t
        )

        before_prefix = prefix.hexdigest()

        block = original_step(
            agent, frame, *args, **kwargs
        )

        block = np.asarray(block)

        assert block.shape == (5, 25)
        assert block.dtype == np.float32
        assert np.isfinite(block).all()

        for j in range(5):

            expected_actions[t + j] = (
                block[j].copy()
            )

        core = agent.core

        if not getattr(core, "ready", False):
            return block

        assert int(core.t) == t + 5

        front = core.stream.filter

        snapshot = front.snapshot()

        assert np.asarray(
            snapshot["x"]
        ).shape == (4, 3)

        history = np.stack(
            list(front.history)
        ).astype(np.float32)

        assert history.shape == (8, 4, 164)

        # The filter is the posterior at time t.
        # core.q has already advanced to t+5.

        q = np.asarray(snapshot["q"]).copy()

        q_next = wm.command_update(q, block)

        np.testing.assert_allclose(
            q_next,
            core.q,
            rtol=0,
            atol=1e-6,
        )

        assert active_env is not None

        # Privileged labels are collected only
        # after the agent has produced its actions.
        # They are never given to the controller.

        physical = collector.physical_labels(
            active_env
        )

        estimated = core.physical

        row = {
            "tick": t,
            "frame_hash": array_hash(frame),
            "action_prefix_hash": before_prefix,

            "obs_history": history,
            "obs_visible": np.asarray(
                front.visible
            ).copy(),
            "obs_ages": np.asarray(
                front.ages
            ).copy(),
            "obs_bounds": np.asarray(
                front.bounds
            ).copy(),

            "action_block": block.copy(),
            "command_q_next": q_next.copy(),

            "remaining_ticks": max(
                0, int(base.HORIZON) - t
            ),

            "label_current_count": (
                count_trace[-1]
                if count_trace else 0
            ),

            "label_running_peak": (
                max(placed_trace)
                if placed_trace else 0
            ),
        }

        for key in ("x", "p", "v", "size", "q"):

            row["obs_" + key] = np.asarray(
                snapshot[key]
            ).copy()

        for key in ESTIMATED_FIELDS:

            assert key in estimated, (
                "Missing estimated field", key
            )

            row["obs_" + key] = np.asarray(
                estimated[key]
            ).copy()

        for key in PHYSICAL_FIELDS:

            assert key in physical, (
                "Missing physical label", key
            )

            row["label_" + key] = np.asarray(
                physical[key]
            ).copy()

        context = contexts.get(t)

        if context is None:

            context = policy_context(core.policy)

        row.update(context)

        # This is a diagnostic proxy, deliberately
        # separate from the official score.

        row["label_support_proxy"] = np.asarray(
            mpc.physical_members(physical),
            dtype=bool,
        ).copy()

        assert row["label_support_proxy"].shape == (4,)

        rows.append(row)

        return block

    base.make_env = tapped_make
    wm.StructuredOfficialAgent.step = tapped_agent_step
    wm.DeploymentPolicy.action = tapped_action

    try:

        result = mpc.run_episode(seed, "nominal")

    finally:

        base.make_env = original_make
        wm.StructuredOfficialAgent.step = original_step
        wm.DeploymentPolicy.action = original_action

    assert rows, "No posterior boundaries recorded"

    assert len(actual_actions) == ticks
    assert len(placed_trace) == ticks
    assert len(count_trace) == ticks

    assert max(placed_trace) == int(
        result["max_placed"]
    ), "Recorded peak disagrees with evaluator"

    assert count_trace[-1] == int(
        result["final_count"]
    ), "Recorded final count disagrees with evaluator"

    placed = np.asarray(
        placed_trace, dtype=np.int64
    )

    counts = np.asarray(
        count_trace, dtype=np.int64
    )

    running_peak = np.maximum.accumulate(placed)

    # Keep executed action blocks only.
    # A final incomplete block is excluded.

    rows = [
        r for r in rows
        if r["tick"] + 5 <= ticks
    ]

    for r in rows:

        t = r["tick"]

        actual = np.stack(
            actual_actions[t:t+5]
        )

        np.testing.assert_array_equal(
            actual, r["action_block"]
        )

        r["label_next_count"] = int(
            counts[t+4]
        )

        r["label_next_peak"] = int(
            running_peak[t+4]
        )

        r["label_peak_reward"] = (
            r["label_next_peak"]
            - r["label_running_peak"]
        )

        r["label_count_change"] = (
            r["label_next_count"]
            - r["label_current_count"]
        )

    for a, b in zip(rows, rows[1:]):

        assert b["tick"] - a["tick"] == 5

        np.testing.assert_allclose(
            a["command_q_next"],
            b["obs_q"],
            atol=1e-6,
            rtol=0,
        )

    correspondence = initial_correspondence(rows)

    arrays = {}

    for key in rows[0]:

        values = [
            np.asarray(r[key]) for r in rows
        ]

        arrays[key] = np.stack(values)

        assert arrays[key].dtype.kind != "O", (
            "Unexpected object array", key
        )

        if arrays[key].dtype.kind in "fc":

            assert np.isfinite(
                arrays[key]
            ).all(), ("Nonfinite field", key)

    arrays["executed_actions"] = np.stack(
        actual_actions
    )

    arrays["official_placed_ticks"] = placed
    arrays["official_count_ticks"] = counts

    arrays["modified_ticks"] = np.asarray(
        changed_ticks, dtype=np.int64
    )

    metadata = {
        "seed": int(seed),
        "method": method,
        "scheduled_phase": scheduled_phase,
        "anchor_tick": anchor_tick,
        "recorded_boundaries": len(rows),
        "executed_ticks": ticks,
        "changed_ticks": len(changed_ticks),
        "peak": int(result["max_placed"]),
        "final": int(result["final_count"]),
        "action_hash": array_hash(
            arrays["executed_actions"]
        ),
        "identity": correspondence,
        "official_episode_score_verified": True,
        "executed_actions_verified": True,
    }

    print(
        "[EPISODE]",
        json.dumps(metadata),
        flush=True,
    )

    return arrays, metadata


def save_episode(directory, method, arrays, meta):

    path = directory / f"{method}.npz"

    temporary = path.with_suffix(".npz.tmp")

    with temporary.open("wb") as f:
        np.savez_compressed(f, **arrays)

    os.replace(temporary, path)

    meta["npz_sha256"] = sha(path)

    write(
        directory / f"{method}.json",
        meta,
    )


def load_episode(directory, method):

    path = directory / f"{method}.npz"

    meta = read(
        directory / f"{method}.json"
    )

    assert sha(path) == meta["npz_sha256"]

    with np.load(path, allow_pickle=False) as data:

        arrays = {
            key: data[key]
            for key in data.files
        }

    return arrays, meta


def verify_group(episodes):

    reference, refmeta = episodes["nominal"]

    anchor = refmeta["anchor_tick"]

    for method in METHODS[1:]:

        alternative, meta = episodes[method]

        assert anchor == meta["anchor_tick"], (
            "Unmatched intervention eligibility",
            refmeta["seed"], method,
        )

        if anchor is None:

            assert (
                refmeta["action_hash"]
                == meta["action_hash"]
            )

            assert meta["changed_ticks"] == 0

            assert (
                refmeta["peak"], refmeta["final"]
            ) == (
                meta["peak"], meta["final"]
            )

            continue

        i = np.flatnonzero(
            reference["tick"] == anchor
        )

        j = np.flatnonzero(
            alternative["tick"] == anchor
        )

        assert len(i) == len(j) == 1

        i, j = int(i[0]), int(j[0])

        # Verify identical preintervention beliefs,
        # physical labels, commands and image.

        for key in reference:

            if (
                key.startswith("obs_")
                or key.startswith("controller_")
                or key in (
                    "frame_hash",
                    "action_prefix_hash",
                    "label_object_pose",
                    "label_object_velocity",
                    "label_object_support",
                    "label_object_hand_contacts",
                    "label_current_count",
                    "label_running_peak",
                )
            ):

                np.testing.assert_array_equal(
                    reference[key][i],
                    alternative[key][j],
                    err_msg=key,
                )

        assert not np.array_equal(
            reference["action_block"][i],
            alternative["action_block"][j],
        ), "Matched action intervention was ineffective"

        np.testing.assert_array_equal(
            reference["executed_actions"][:anchor],
            alternative["executed_actions"][:anchor],
        )

    return {
        "seed": refmeta["seed"],
        "anchor_tick": anchor,
        "matched_anchor": anchor is not None,
        "verified": True,
    }


def main():

    p = protocol()

    print("\n========== HRWM PROTOCOL ==========")
    print(json.dumps({
        "train": p["train"],
        "validation": p["validation"],
        "phase_by_seed": p["phase_by_seed"],
    }, indent=2))

    wm.load_components()

    completed = []

    for partition in ("train", "validation"):

        for index, seed in enumerate(p[partition], 1):

            directory = OUT / partition / str(seed)
            directory.mkdir(parents=True, exist_ok=True)

            print(
                "\n========== SCENE ==========",
                partition,
                index,
                "/", len(p[partition]),
                seed,
                p["phase_by_seed"][str(seed)],
                flush=True,
            )

            episodes = {}

            for method in METHODS:

                npz_path = directory / f"{method}.npz"
                json_path = directory / f"{method}.json"

                if npz_path.exists() and json_path.exists():

                    print(
                        "[RESUME]", seed, method,
                        flush=True,
                    )

                    episodes[method] = load_episode(
                        directory, method
                    )

                else:

                    arrays, metadata = run_episode(
                        seed,
                        method,
                        p["phase_by_seed"][str(seed)],
                    )

                    save_episode(
                        directory, method,
                        arrays, metadata,
                    )

                    episodes[method] = (
                        arrays, metadata
                    )

            group = verify_group(episodes)

            group["partition"] = partition

            group["episodes"] = {
                method: episodes[method][1]
                for method in METHODS
            }

            write(
                directory / "group.json",
                group,
            )

            completed.append(group)

            print(
                "[PASS GROUP]",
                seed,
                "matched", group["matched_anchor"],
                flush=True,
            )

            del episodes

            write(
                OUT / "collection_progress.json",
                {
                    "completed_groups": len(completed),
                    "expected_groups": N_TRAIN + N_VAL,
                },
            )

    summary = {}

    for partition in ("train", "validation"):

        groups = [
            g for g in completed
            if g["partition"] == partition
        ]

        summary[partition] = {
            "scenes": len(groups),
            "matched_groups": sum(
                g["matched_anchor"] for g in groups
            ),
            "methods": {},
        }

        for method in METHODS:

            records = [
                g["episodes"][method]
                for g in groups
            ]

            summary[partition]["methods"][method] = {

                "episodes": len(records),

                "boundaries": sum(
                    r["recorded_boundaries"]
                    for r in records
                ),

                "changed_ticks": sum(
                    r["changed_ticks"]
                    for r in records
                ),

                "confident_initial_identity": sum(
                    r["identity"][
                        "geometrically_confident"
                    ]
                    for r in records
                ),

                "mean_peak": float(np.mean([
                    r["peak"] for r in records
                ])),

                "mean_final": float(np.mean([
                    r["final"] for r in records
                ])),
            }

    summary["reserved_trajectories_opened"] = 0
    summary["policy_training_started"] = False
    summary["completed"] = True

    write(
        OUT / "summary.json",
        summary,
    )

    print("\n========== HRWM COLLECTION SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    print("[PASS] Actual executed actions verified")
    print("[PASS] Command-state temporal alignment")
    print("[PASS] Official episode scores reconstructed")
    print("[PASS] Matched counterfactual anchors")
    print("[PASS] Reserved trajectories unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
