import hashlib
import json
import time
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    hrwm_refreshed_horizon_v1 as rh,
    release_counterfactual as rc,
)

v, h, wm = rh.v, rh.h, rh.wm

ROOT = v.ROOT
OUT = ROOT / "hrwm_placement_unloading_v1"

EVENTS = (
    ROOT / "hrwm_physical_event_dataset_v1"
    / "events.json"
)

CASES = [
    (52968, (2, 0), 1580, "collapse"),
    (4447,  (0, 1), 1580, "collapse"),
    (391,   (1, 0), 1580, "support_loss"),
    (52968, (0, 1), 1605, "success_control"),
]

ARMS = ("nominal", "pause", "unload")

OFFSETS = (
    0, 5, 10, 20, 40, 60, 80, 100, 120, 160
)

BLOCK = 5

# Fixed before inspecting alternative outcomes.
RAISE_M = 0.005

MODEL = "temporal_action_blind_2031"

protected = {}


def protect(path):
    path = Path(path)
    assert path.is_file(), path
    protected[path] = v.sha(path)
    return path


def plain(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj))


def show(tag, obj):
    print(tag, json.dumps(
        obj,
        default=plain,
        allow_nan=False
    ), flush=True)


def save(path, obj):
    with Path(path).open("x") as f:
        json.dump(
            obj,
            f,
            default=plain,
            indent=2,
            allow_nan=False
        )


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def physical(env):

    p = env.env.privileged()

    return {
        "xyz": np.asarray(
            p["object_pose"],
            dtype=np.float64
        )[:, :3].copy(),

        "pose": np.asarray(
            p["object_pose"],
            dtype=np.float64
        ).copy(),

        "support": np.asarray(
            p["object_support"],
            dtype=bool
        ).copy(),

        "hand": np.asarray(
            p["object_hand_contacts"]
        ).copy(),

        "table": np.asarray(
            p["object_table_support"],
            dtype=bool
        ).copy(),

        "ground": np.asarray(
            p["object_ground_contacts"]
        ).copy(),
    }


def physical_metrics(now, initial, assembly, target):

    dx = (
        now["xyz"] - initial["xyz"]
    ) * 1000

    lost = (
        initial["support"]
        & ~now["support"]
    )

    return {
        "existing_motion_mm": float(
            np.linalg.norm(
                dx[assembly], axis=-1
            ).max()
        ),

        "existing_motion_vectors_mm": (
            dx[assembly].tolist()
        ),

        "target_displacement_mm": (
            dx[target].tolist()
        ),

        "target_hand_contacts": int(
            now["hand"][target]
        ),

        "existing_hand_contacts": (
            now["hand"][assembly].tolist()
        ),

        "target_table_support": bool(
            now["table"][target]
        ),

        "target_ground_contacts": int(
            now["ground"][target]
        ),

        "original_edges_lost": int(
            lost.sum()
        ),

        "support": now["support"].tolist()
    }


def candidates(q0, nominal):

    q0 = np.asarray(
        q0, dtype=np.float64
    )

    nominal = np.asarray(
        nominal, dtype=np.float32
    )

    assert nominal.shape == (BLOCK, 25)

    pause = np.zeros_like(nominal)

    # Keep commanded finger targets fixed.
    # Keep horizontal wrist targets fixed.
    # Increase only commanded vertical position.
    unload = np.zeros_like(nominal)

    q = q0.copy()

    for j in range(BLOCK):

        z_des = np.clip(
            q0[2] + RAISE_M * (j + 1) / BLOCK,
            wm.low[2],
            wm.high[2]
        )

        unload[j, 2] = np.clip(
            (z_des - q[2]) / wm.scale[2],
            -1,
            1
        )

        q = wm.command_update(
            q, unload[j:j+1]
        )

    results = {
        "nominal": nominal.copy(),
        "pause": pause,
        "unload": unload
    }

    q_next = {
        name: wm.command_update(q0, a)
        for name, a in results.items()
    }

    assert np.array_equal(
        q_next["pause"], q0
    )

    assert np.allclose(
        q_next["unload"][:2],
        q0[:2],
        atol=1e-9,
        rtol=0
    )

    assert np.allclose(
        q_next["unload"][3:],
        q0[3:],
        atol=1e-9,
        rtol=0
    )

    assert q_next["unload"][2] > q0[2]

    return results, q_next


def predict_block(snap, block, q_next):

    state = snap["state"]

    delta = (
        (q_next[:3] - state["q"][:3])
        / wm.SCALE
    ).astype(np.float32)

    nx, pp = wm.transition(
        MODEL,
        state["x"][None],
        state["p"][None],
        state["v"][None],
        state["size"][None],
        state["q"][None],
        block[None],
        delta[None],
        snap["history"][None]
    )

    x = nx[0].copy()
    p = wm.normalize_prob(pp[0])

    assert np.isfinite(x).all()
    assert np.isfinite(p).all()

    return {
        "xyz_mm": x * wm.SCALE * 1000,
        "contact_probability": p,
        "delta_xyz_mm": (
            (x - state["x"])
            * wm.SCALE * 1000
        ),

        "effective_wrist_delta_mm": (
            (q_next[:3] - state["q"][:3])
            * 1000
        )
    }


def locate_archive(name):

    paths = [
        ROOT / directory / name
        for directory in (
            "hrwm_cross_scale_bridge46_v1",
            "hrwm_cross_scale_bridge8_v3",
        )
    ]

    paths = [p for p in paths if p.is_file()]

    assert len(paths) == 1, paths

    return protect(paths[0])


def run(
    seed,
    branch,
    anchor,
    event,
    archive,
    arm,
    reference=None
):

    agent = wm.StructuredOfficialAgent()

    agent.reset(episode_seed=seed)

    core = agent.core

    env = rc.make_env(seed)

    old_select = wm.DeploymentPolicy.select

    old_make = core.make_environment

    selected = []
    tapped = None
    intervention = None

    commands = []
    traces = []

    initial_physical = None
    peak = 0

    target = int(event["identity"]["target_id"])

    visual_target = int(event["target_visual_slot"])

    graph = np.asarray(
        event["physical"]["initial_graph"],
        dtype=bool
    )

    assembly = np.flatnonzero(
        graph.any(axis=0) | graph.any(axis=1)
    )

    assert target not in assembly
    assert len(assembly) == 3

    mapping = np.asarray(
        event["identity"]["mapping"],
        dtype=int
    )

    assembly_slots = np.asarray([
        int(np.flatnonzero(mapping == i)[0])
        for i in assembly
    ])

    assert mapping[visual_target] == target

    archived_actions = archive["executed_actions"]

    def select_hook(policy, detached):

        if len(selected) >= 2:
            return old_select(policy, detached)

        b = h.f.capture_belief(
            agent, policy, detached
        )

        if not selected and not h.root_ok(b):
            return old_select(policy, detached)

        if (
            selected
            and b["step"] <= selected[-1]["tick"]
        ):
            return old_select(policy, detached)

        k = len(selected)

        actions = h.choices(
            b,
            h.ROOT_MIN if k == 0
            else h.CHILD_MIN
        )

        if k == 1 and not 1 <= len(b["stable"]) <= 2:
            actions = []

        priority = int(branch[k])

        if not actions:
            assert priority == 0
            return old_select(policy, detached)

        assert 0 <= priority < len(actions)

        chosen = int(actions[priority])

        if priority:

            order = list(b["order"])
            cursor = int(b["cursor"])

            original = policy.order

            new_order = (
                order[:cursor]
                + [chosen]
                + [
                    i for i in order[cursor:]
                    if i != chosen
                ]
            )

            if isinstance(original, np.ndarray):

                policy.order = np.asarray(
                    new_order,
                    dtype=original.dtype
                )

            elif isinstance(original, tuple):

                policy.order = tuple(new_order)

            else:

                policy.order = new_order

        result = old_select(policy, detached)

        assert not policy.done

        actual = int(
            h.f.goal_descriptor(
                policy, detached
            )["object"]
        )

        assert actual == chosen

        selected.append({
            "tick": int(b["step"]),
            "candidates": list(map(int, actions)),
            "priority": priority,
            "target": actual
        })

        return result

    def capture():

        nonlocal tapped

        detached = old_make()

        if int(core.t) != anchor:
            return detached

        if getattr(core, "initializing", False):
            return detached

        front = core.stream.filter

        tapped = {
            "tick": int(core.t),
            "phase": str(core.policy.phase),

            "target": int(core.policy.index),

            "state": {
                k: np.asarray(a).copy()
                for k, a in front.snapshot().items()
            },

            "history": np.stack(
                list(front.history)
            ).copy(),

            "visible": front.visible.copy(),

            "ages": front.ages.copy(),
        }

        return detached

    wm.DeploymentPolicy.select = select_hook

    core.make_environment = capture

    info = {}

    try:

        for tick in range(1795):

            if tick % BLOCK == 0:

                frame = rc.image(env)

                tapped = None

                block = np.asarray(
                    agent.step(frame),
                    dtype=np.float32
                )

                if tick == anchor:

                    assert tapped is not None
                    assert len(selected) == 2

                    assert (
                        tapped["target"]
                        == visual_target
                    ), tapped["target"]

                    # Do not interfere with an unexpected
                    # phase or a different manipulation.
                    assert tapped["phase"] == "lower", (
                        seed,
                        branch,
                        anchor,
                        tapped["phase"]
                    )

                    labels = [
                        str(x).rsplit("/", 1)[-1]
                        for x in core.records[-1]["labels"]
                    ]

                    assert labels == ["lower"] * BLOCK, (
                        seed, anchor, labels
                    )

                    assert np.array_equal(
                        block,
                        archived_actions[
                            anchor:anchor+BLOCK
                        ]
                    ), "Nominal anchor block mismatch"

                    q0 = tapped["state"]["q"]

                    options, q_next = candidates(
                        q0, block
                    )

                    assert np.allclose(
                        core.q,
                        q_next["nominal"],
                        atol=1e-7,
                        rtol=0
                    )

                    initial_physical = physical(env)

                    assert (
                        initial_physical["hand"][target]
                        > 0
                    ), "Target no longer held"

                    assert not (
                        graph
                        & ~initial_physical["support"]
                    ).any(), (
                        "Support already lost",
                        seed, branch, anchor
                    )

                    # Ensure the anchor really matches
                    # the archived physical trajectory.

                    ids = np.flatnonzero(
                        archive["physical_tick"] == tick
                    )

                    assert len(ids) >= 1

                    archive_pose = archive[
                        "physical_object_pose"
                    ][ids[-1]]

                    assert np.allclose(
                        initial_physical["pose"],
                        archive_pose,
                        atol=1e-8,
                        rtol=0
                    ), "Physical anchor mismatch"

                    predictions = {
                        name: predict_block(
                            tapped,
                            options[name],
                            q_next[name]
                        )
                        for name in ARMS
                    }

                    signature = {
                        "tick": tick,

                        "prefix_sha256": digest(
                            np.asarray(
                                commands,
                                dtype=np.float32
                            )
                        ),

                        "state_sha256": {
                            k: digest(a)
                            for k, a in (
                                tapped["state"].items()
                            )
                        },

                        "history_sha256": digest(
                            tapped["history"]
                        ),

                        "physical_pose_sha256": digest(
                            initial_physical["pose"]
                        ),

                        "frame_sha256": digest(frame),

                        "nominal_block_sha256": digest(
                            block
                        ),

                        "selection": selected
                    }

                    if reference is not None:

                        assert (
                            signature
                            == reference[
                                "intervention"
                            ]["signature"]
                        ), "Unmatched intervention"

                    intervention = {
                        "signature": signature,
                        "phase": tapped["phase"],
                        "labels": labels,

                        "target": target,

                        "assembly": assembly.tolist(),

                        "assembly_slots": (
                            assembly_slots.tolist()
                        ),

                        "target_held_probability": float(
                            tapped["state"]["p"][
                                visual_target, 1
                            ]
                        ),

                        "candidate_commands": options,

                        "predictions": predictions,

                        "initial_physical": (
                            initial_physical
                        ),

                        "belief": tapped
                    }

                    block = options[arm].copy()

                    # Same command-bookkeeping mechanism
                    # used by lowering_counterfactual.
                    if arm != "nominal":

                        core.q = q_next[arm].copy()

                        core.pending = block.copy()

                    assert np.allclose(
                        core.q,
                        q_next[arm],
                        atol=1e-7,
                        rtol=0
                    )

                    show("[ANCHOR]", {
                        "seed": seed,
                        "branch": branch,
                        "arm": arm,
                        "tick": tick,
                        "phase": tapped["phase"],
                        "held_probability": (
                            intervention[
                                "target_held_probability"
                            ]
                        ),

                        "wrist_delta_mm": (
                            predictions[arm][
                                "effective_wrist_delta_mm"
                            ]
                        )
                    })

            action = block[tick % BLOCK].copy()

            # Every preceding motor command must exactly
            # reproduce the archived execution.

            if tick < anchor or arm == "nominal":

                assert tick < len(archived_actions)

                assert np.array_equal(
                    action,
                    archived_actions[tick]
                ), (
                    "ARCHIVE COMMAND DIVERGENCE",
                    seed,
                    branch,
                    arm,
                    tick,
                    float(np.max(np.abs(
                        action-archived_actions[tick]
                    )))
                )

            commands.append(action)

            _, _, terminated, truncated, info = (
                env.step(action)
            )

            elapsed = tick + 1

            peak = max(
                peak,
                int(info["placed"])
            )

            if intervention is not None:

                relative = elapsed - anchor

                if (
                    relative in OFFSETS
                    or terminated
                    or truncated
                ):

                    now = physical(env)

                    row = physical_metrics(
                        now,
                        initial_physical,
                        assembly,
                        target
                    )

                    row.update(
                        tick=elapsed,
                        relative_tick=relative,

                        placed=int(info["placed"]),

                        count=int(
                            info.get("count", 0)
                        ),

                        phase=str(core.policy.phase)
                    )

                    traces.append(row)

                    show("[PHYSICAL]", row)

            if terminated or truncated:
                break

        assert intervention is not None

        commands = np.asarray(
            commands,
            dtype=np.float32
        )

        executed = commands[
            anchor:anchor+BLOCK
        ]

        expected = np.asarray(
            intervention[
                "candidate_commands"
            ][arm],
            dtype=np.float32
        )

        assert np.array_equal(executed, expected)

        if arm == "nominal":

            assert np.array_equal(
                commands,
                archived_actions
            ), "Full nominal regression failed"

            assert int(
                info.get("count", 0)
            ) == int(
                event["macro_truth"]["count"]
            ), "Nominal endpoint mismatch"

            print(
                "[PASS] Full archived nominal "
                "trajectory reproduced exactly"
            )

        assert any(
            r["relative_tick"] == BLOCK
            for r in traces
        )

        first = next(
            r for r in traces
            if r["relative_tick"] == BLOCK
        )

        result = {
            "seed": seed,
            "branch": branch,
            "arm": arm,
            "anchor": anchor,

            "peak": peak,

            "final": int(
                info.get("count", 0)
            ),

            "steps": len(commands),

            "success": bool(
                info.get("success", False)
            ),

            "selected": selected,

            "intervention": intervention,

            "first_block_truth": first,

            "traces": traces,

            "command_sha256": digest(commands),

            "executed_intervention": executed
        }

        return result, commands

    finally:

        wm.DeploymentPolicy.select = old_select

        core.make_environment = old_make

        env.close()


def main():

    protect(Path(__file__))

    protect(EVENTS)
    protect(v.CFG)
    protect(v.PROTO)

    cfg = v.read(v.CFG)
    protocol = v.read(v.PROTO)

    forbidden = (
        set(cfg["macro_validation"])
        | set(protocol["reserved_seeds"])
    )

    assert not {
        c[0] for c in CASES
    } & forbidden

    events = v.read(EVENTS)

    if isinstance(events, dict):
        events = events["events"]

    # Locate all source archives before execution.

    prepared = []

    for seed, branch, anchor, label in CASES:

        ee = sorted([
            e for e in events
            if int(e["seed"]) == seed
            and tuple(e["branch"]) == branch
        ], key=lambda e: e["start_tick"])

        assert ee

        event = ee[-1]

        assert event["identity"]["confident"]

        assert (
            event["start_tick"]
            < anchor
            < event["end_tick"]
        )

        path = locate_archive(
            event["archive"]
        )

        prepared.append((
            seed, branch, anchor,
            label, event, path
        ))

    assert not OUT.exists(), OUT

    OUT.mkdir()

    save(OUT / "protocol.json", {
        "cases": CASES,
        "arms": ARMS,
        "raise_m": RAISE_M,
        "block_ticks": BLOCK,
        "model": MODEL,
        "source_hashes": {
            str(p): d
            for p, d in protected.items()
        },
        "training": False,
        "physical_anchor_selection": True
    })

    summary = []

    for (
        seed,
        branch,
        anchor,
        label,
        event,
        path
    ) in prepared:

        case = (
            f"{seed}_r{branch[0]}_s{branch[1]}"
        )

        print(
            "\n==========",
            case,
            label,
            "==========",
            flush=True
        )

        with np.load(
            path,
            allow_pickle=False
        ) as archive:

            results = {}

            for arm in ARMS:

                start = time.perf_counter()

                result, commands = run(
                    seed,
                    branch,
                    anchor,
                    event,
                    archive,
                    arm,
                    reference=results.get("nominal")
                )

                results[arm] = result

                result["runtime_s"] = (
                    time.perf_counter()-start
                )

                save(
                    OUT / f"{case}_{arm}.json",
                    result
                )

                np.savez_compressed(
                    OUT / f"{case}_{arm}_commands.npz",
                    actions=commands
                )

                show("[OUTCOME]", {
                    "case": case,
                    "arm": arm,
                    "peak": result["peak"],
                    "final": result["final"],
                    "steps": result["steps"]
                })

            # Compare predicted and measured effects at
            # exactly five ticks, not mismatched horizons.

            nominal = results["nominal"]

            prediction = nominal[
                "intervention"
            ]["predictions"]

            slots = np.asarray(
                nominal["intervention"][
                    "assembly_slots"
                ],
                dtype=int
            )

            truth = {
                arm: np.asarray(
                    r["first_block_truth"][
                        "existing_motion_vectors_mm"
                    ]
                )
                for arm, r in results.items()
            }

            comparisons = {}

            for arm in ARMS:

                r = results[arm]

                pred_effect = (
                    np.asarray(
                        prediction[arm]["xyz_mm"]
                    )[slots]
                    - np.asarray(
                        prediction["nominal"]["xyz_mm"]
                    )[slots]
                )

                actual_effect = (
                    truth[arm] - truth["nominal"]
                )

                comparisons[arm] = {
                    "peak": r["peak"],
                    "final": r["final"],

                    "peak_effect": (
                        r["peak"]-nominal["peak"]
                    ),

                    "final_effect": (
                        r["final"]-nominal["final"]
                    ),

                    "predicted_assembly_motion_mm": float(
                        np.linalg.norm(
                            np.asarray(
                                prediction[arm][
                                    "delta_xyz_mm"
                                ]
                            )[slots],
                            axis=-1
                        ).max()
                    ),

                    "actual_assembly_motion_mm": (
                        r["first_block_truth"][
                            "existing_motion_mm"
                        ]
                    ),

                    "predicted_effect_mm": (
                        pred_effect.tolist()
                    ),

                    "actual_effect_mm": (
                        actual_effect.tolist()
                    ),

                    "effect_error_mm": float(
                        np.linalg.norm(
                            pred_effect-actual_effect,
                            axis=-1
                        ).mean()
                    ),

                    "max_sampled_original_edges_lost": max(
                        x["original_edges_lost"]
                        for x in r["traces"]
                    )
                }

            row = {
                "case": case,
                "label": label,
                "arms": comparisons
            }

            summary.append(row)

            show("[PAIRED COMPARISON]", row)

            save(
                OUT / f"{case}_summary.json",
                row
            )

        for path, expected in protected.items():
            assert v.sha(path) == expected, path

        print("[PASS CASE]", case)

    print("\n========== FINAL SUMMARY ==========")

    for row in summary:
        show("[SUMMARY]", row)

    save(OUT / "summary.json", summary)

    for path, expected in protected.items():
        assert v.sha(path) == expected, path

    print("[PASS] Existing artifacts unchanged")
    print("[PASS] No new training")
    print("[PASS] Exact executed intervention blocks")
    print("[PASS] Matched observation and physical prefixes")
    print("[SAVED]", OUT / "summary.json")


if __name__ == "__main__":
    main()
