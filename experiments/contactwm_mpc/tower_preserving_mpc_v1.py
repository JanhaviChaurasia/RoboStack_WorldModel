"""Observation-only tower-preserving MPC pilot.

Candidate generation: detached controller and rigid command prior.
Candidate evaluation: geometry or frozen ContactWM imagination.
Execution: first five actions, then observe and replan.

Physical simulator labels are used exclusively for evaluation.
"""

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.contactwm_mpc import (
    transport_block_exploration_v1 as collector,
    grasp_correction_eval as base,
)

wm = collector.wm

ROOT = Path("experiments/contactwm_mpc/runs")
OUT = ROOT / "tower_preserving_mpc8_v1"

METHODS = (
    "nominal",
    "geometry",
    "contactwm",
    "masked",
)

SEED = 2026121005
SCENES = 8

STRIDE = 5
DEPTH = 4
HORIZON = STRIDE * DEPTH

OFFSET = .010
MARGIN_MM = 2.
SETTLING_M = .002

AUDIT_HORIZON = 100

GOAL = np.array([.16, 0.])
GOAL_HALF_WIDTH = .085

BaseController = next(
    c for c in wm.DeploymentPolicy.__mro__
    if c.__name__ == "FeedbackStackController"
)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):

    path = Path(path)

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(value, indent=2)
    )

    temp.replace(path)


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def fingerprint(value):

    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def stack_snapshot(front):

    return {
        **{
            k: np.asarray(v).copy()
            for k, v in front.snapshot().items()
        },

        "history": np.stack(
            list(front.history)
        ).copy(),

        "visible":
            np.asarray(front.visible).copy(),

        "ages":
            np.asarray(front.ages).copy(),
    }


def clone_controller(policy):

    # Deliberately bypass DeploymentPolicy's
    # globally shared runtime/recovery hooks.
    #
    # Lowering and release do not need select()
    # or recover() during this short horizon.

    clone = object.__new__(BaseController)

    clone.__dict__ = dict(policy.__dict__)

    for key, value in list(
        clone.__dict__.items()
    ):

        if isinstance(value, np.ndarray):

            clone.__dict__[key] = value.copy()

    clone.events = []

    return clone


def corrected_action(
    policy, env, action, label, offset
):

    phase = collector.phase_of(label)

    if (
        phase != "lower"
        or action is None
        or not np.any(offset)
    ):

        return action

    physical = env.privileged()

    position = physical[
        "object_pose"
    ][policy.index, :2]

    support = policy.support

    goal = (
        physical["object_pose"][support, :2]
        if support is not None
        else np.array([
            env.config.goal_x,
            env.config.goal_y,
        ])
    )

    wrist = env.data.qpos[
        env.qids[:2]
    ]

    desired = (
        wrist + .6 * (
            goal + offset - position
        )
    )

    result = np.asarray(action).copy()

    result[:2] = (
        np.clip(
            desired - env.targets[:2],
            -.0015, .0015,
        )
        / env.action_scale[:2]
    )

    result = np.clip(
        result, -1., 1.
    ).astype(np.float32)

    np.testing.assert_array_equal(
        result[2:],
        np.asarray(action)[2:],
    )

    return result


def candidates(policy, env):

    physical = env.privileged()

    support_xy = physical[
        "object_pose"
    ][policy.support, :2]

    base_center = np.array([
        env.config.goal_x,
        env.config.goal_y,
    ])

    recenter = np.clip(
        base_center-support_xy,
        -OFFSET, OFFSET,
    )

    return [
        ("center", np.zeros(2)),
        ("positive_x", np.array([OFFSET, 0.])),
        ("negative_x", np.array([-OFFSET, 0.])),
        ("positive_y", np.array([0., OFFSET])),
        ("negative_y", np.array([0., -OFFSET])),
        ("recenter", recenter),
    ]


def candidate_trajectory(
    policy, detached, offset, tick
):

    clone = clone_controller(policy)

    env = copy.deepcopy(detached)

    assert isinstance(
        env, wm.ImaginedEnv
    )

    trajectory = []
    phases = []

    for j in range(HORIZON):

        if clone.phase not in (
            "lower", "release", "retreat",
        ):

            # Do not imagine unrelated subsequent
            # selection or recovery operations.
            trajectory.append(
                np.zeros(25, dtype=np.float32)
            )
            phases.append("hold")
            continue

        # For future blocks only, use a simple
        # geometric touchdown approximation.
        #
        # The first block follows the actual
        # controller's original contact logic.

        if j >= STRIDE and clone.phase == "lower":

            physical = env.privileged()

            support_z = physical[
                "object_bounds"
            ][clone.support, 1, 2]

            gap = (
                physical["object_bounds"][
                    clone.index, 0, 2
                ]
                - support_z
            )

            if gap <= .002:

                clone.release_wrist = (
                    env.data.qpos[
                        env.qids[:3]
                    ].copy()
                )

                clone.transition(
                    env, "release",
                    reason="imagined_touchdown",
                )

        a, label = BaseController.action(
            clone, env, tick+j
        )

        assert a is not None

        a = corrected_action(
            clone, env, a, label, offset
        )

        a = np.asarray(
            a, dtype=np.float32
        )

        assert a.shape == (25,)
        assert np.isfinite(a).all()
        assert np.abs(a).max() <= 1.00001

        trajectory.append(a.copy())

        phases.append(
            collector.phase_of(label)
        )

        env.advance(a)

    return (
        np.stack(trajectory).reshape(
            DEPTH, STRIDE, 25
        ),
        phases,
    )


def learned_rollout(belief, trajectories, masked):

    n = len(trajectories)

    def repeat(k):

        return np.repeat(
            belief[k][None],
            n, axis=0,
        )

    x = repeat("x")
    p = repeat("p")
    v = repeat("v")
    size = repeat("size")
    q = repeat("q")
    history = repeat("history")
    ages = repeat("ages")

    positions = [x.copy() * wm.SCALE]

    handle = None

    if masked:

        def mask_direct_inputs(module, inputs):

            value = inputs[0].clone()

            assert value.shape[-1] == (
                128 + 25 + 125 + 3
            )

            # Keep state and commanded q.
            # Remove action and delta inputs
            # from the learned transition trunk.
            #
            # The explicit held-motion anchor
            # still receives the actual delta.

            value[..., 153:] = 0.

            return (value,)

        handle = wm.model.trunk.register_forward_pre_hook(
            mask_direct_inputs
        )

    try:

        with torch.inference_mode():

            for h in range(DEPTH):

                block = trajectories[:, h]

                q_next = np.stack([
                    wm.command_update(
                        q[i], block[i]
                    )
                    for i in range(n)
                ])

                delta = (
                    (
                        q_next[:, :3]
                        - q[:, :3]
                    ) / wm.SCALE
                ).astype(np.float32)

                nx, np_ = wm.transition(
                    "temporal_action_blind_2031",
                    x, p, v, size, q,
                    block, delta, history,
                )

                assert nx.shape == (n, 4, 3)
                assert np_.shape == (n, 4, 3)

                assert np.isfinite(nx).all()
                assert np.isfinite(np_).all()

                np.testing.assert_allclose(
                    np_.sum(-1), 1.,
                    atol=1e-5,
                    rtol=0,
                )

                nv = nx-x

                # No future observations are supplied.
                # Imagined observations are explicitly
                # marked unavailable.

                ages = ages + 1

                local = np.concatenate([
                    nx, np_, nv, size,

                    np.zeros(
                        (n, 4, 1),
                        dtype=np.float32,
                    ),

                    np.minimum(
                        ages[..., None], 40
                    ) / 40.,
                ], axis=-1)

                incoming = block.reshape(n, 125)

                if masked:
                    incoming = np.zeros_like(
                        incoming
                    )

                global_features = np.concatenate([
                    q_next,
                    incoming,
                ], axis=-1)

                token = np.concatenate([
                    local,

                    np.repeat(
                        global_features[:, None],
                        4, axis=1,
                    ),
                ], axis=-1).astype(np.float32)

                assert token.shape == (
                    n, 4, 164
                )

                history = np.concatenate([
                    history[:, 1:],
                    token[:, None],
                ], axis=1)

                x, p, v, q = (
                    nx, np_, nv, q_next
                )

                positions.append(
                    x.copy() * wm.SCALE
                )

    finally:

        if handle is not None:
            handle.remove()

    return np.stack(positions, axis=1)


def rigid_rollout(belief, trajectories, target):

    result = []

    for trajectory in trajectories:

        q = belief["q"].copy()

        x = belief["x"].copy() * wm.SCALE

        states = [x.copy()]

        for block in trajectory:

            next_q = wm.command_update(
                q, block
            )

            x = x.copy()

            x[target] += (
                next_q[:3] - q[:3]
            )

            states.append(x.copy())

            q = next_q

        result.append(
            np.stack(states)
        )

    return np.stack(result)


def score_rollouts(
    predicted, belief, physical,
    members, target, masses,
):

    initial = belief["x"] * wm.SCALE

    bounds = np.asarray(
        physical["object_bounds"],
        dtype=float,
    )

    physical_xyz = np.asarray(
        physical["object_pose"]
    )[:, :3]

    lower_offset = (
        bounds[:, 0] - physical_xyz
    )

    upper_offset = (
        bounds[:, 1] - physical_xyz
    )

    chain = sorted(
        members,
        key=lambda i: physical_xyz[i, 2],
    ) + [target]

    support = chain[-2]

    old = np.asarray(
        members, dtype=int
    )

    results = []

    for rollout in predicted:

        endpoint = rollout[-1]

        lo = endpoint + lower_offset
        hi = endpoint + upper_offset

        margins = []

        for k in range(len(chain)-1):

            i, j = chain[k:k+2]

            above = chain[k+1:]

            com = np.average(
                endpoint[above, :2],
                axis=0,
                weights=masses[above],
            )

            region_low = np.maximum(
                lo[i, :2], lo[j, :2]
            )

            region_high = np.minimum(
                hi[i, :2], hi[j, :2]
            )

            # Negative if the projected center of
            # mass lies outside the overlap.
            margin = np.min(
                np.concatenate([
                    com-region_low,
                    region_high-com,
                ])
            )

            margins.append(float(margin))

        minimum_margin = min(margins)

        disturbance = np.linalg.norm(
            rollout[:, old] - initial[old],
            axis=-1,
        ).max(axis=0)

        disturbance = np.maximum(
            disturbance - SETTLING_M,
            0.,
        ).sum()

        alignment = np.linalg.norm(
            endpoint[target, :2]
            - endpoint[support, :2]
        )

        gap = abs(
            lo[target, 2]
            - hi[support, 2]
        )

        # All objective components are in metres
        # before conversion to mm-equivalent score.

        utility = 1000. * (
            minimum_margin
            - disturbance
            - .25 * alignment
            - .15 * gap
        )

        results.append({
            "utility": float(utility),

            "minimum_support_margin_mm":
                1000. * minimum_margin,

            "tower_disturbance_mm":
                1000. * float(disturbance),

            "alignment_error_mm":
                1000. * float(alignment),

            "placement_gap_mm":
                1000. * float(gap),
        })

    assert all(
        np.isfinite(r["utility"])
        for r in results
    )

    return results


def plan(
    policy, detached,
    belief, members, method, tick
):

    target = int(policy.index)

    options = candidates(
        policy, detached
    )

    sequences = []

    for name, offset in options:

        sequence, phases = candidate_trajectory(
            policy, detached, offset, tick
        )

        sequences.append(sequence)

    trajectories = np.stack(sequences)

    masses = np.asarray([
        float(getattr(obj, "mass", 1.))

        for obj in detached.config.objects
    ])

    assert masses.shape == (4,)
    assert np.isfinite(masses).all()
    assert (masses > 0).all()

    physical = detached.privileged()

    if method == "geometry":

        predicted = rigid_rollout(
            belief, trajectories, target
        )

    else:

        predicted = learned_rollout(
            belief,

            trajectories,

            masked=(method == "masked"),
        )

    scores = score_rollouts(
        predicted, belief, physical,
        members, target, masses,
    )

    utilities = np.asarray([
        r["utility"] for r in scores
    ])

    best = int(utilities.argmax())

    predicted_gain = float(
        utilities[best] - utilities[0]
    )

    if predicted_gain <= MARGIN_MM:

        best = 0

    selected_name, selected_offset = (
        options[best]
    )

    report = {
        "step": tick,

        "target": target,

        "members": members,

        "selected": selected_name,

        "offset_mm":
            (1000. * selected_offset).tolist(),

        "selected_gain_over_center":
            float(
                utilities[best]-utilities[0]
            ),

        "unique_first_blocks": len({
            seq[0].tobytes()
            for seq in trajectories
        }),

        "scores": {
            name: result

            for (name, _), result
            in zip(options, scores)
        },
    }

    return (
        selected_offset.copy(),
        trajectories[best, 0].copy(),
        report,
    )


def physical_members(label):

    xyz = np.asarray(
        label["object_pose"]
    )[:, :3]

    support = np.asarray(
        label["object_support"]
    ).astype(bool)

    table = np.asarray(
        label["object_table_support"]
    ).astype(bool)

    inside = (
        np.abs(xyz[:, :2]-GOAL)
        <= GOAL_HALF_WIDTH
    ).all(axis=-1)

    members = table & inside

    for _ in range(3):

        members |= (
            (members[:, None] & support)
            .any(axis=0)
            & inside
        )

    return members


def run_episode(seed, method):

    original_action = wm.DeploymentPolicy.action
    original_step = wm.StructuredOfficialAgent.step
    original_make_env = base.make_env

    active_agent = None
    active_env = None

    ticks = 0

    first_anchor = None
    first_physical = None

    physical_trace = []

    action_hash = hashlib.sha256()

    planning_records = []

    offset = np.zeros(2)
    planned_block = None
    block_start = None

    verified_commands = 0

    def get_physical():

        label = collector.physical_labels(
            active_env
        )

        assert label is not None

        return label

    def record_physical():

        label = get_physical()

        physical_trace.append({
            "tick": ticks,

            "membership":
                physical_members(label).tolist(),

            "xyz":
                np.asarray(
                    label["object_pose"]
                )[:, :3].tolist(),
        })

    def tapped_make_env(*a, **kw):

        nonlocal active_env

        env = original_make_env(*a, **kw)

        active_env = env

        original_env_step = env.step

        def tapped_env_step(action, *args, **kwargs):

            nonlocal ticks
            nonlocal verified_commands

            actual = np.asarray(action)

            assert actual.shape == (25,)

            if (
                planned_block is not None

                and block_start <= ticks

                < block_start + STRIDE
            ):

                np.testing.assert_allclose(
                    actual,

                    planned_block[
                        ticks-block_start
                    ],

                    atol=1e-6,
                    rtol=0,

                    err_msg=(
                        f"Planned/executed mismatch "
                        f"{seed} {method} {ticks}"
                    ),
                )

                verified_commands += 1

            result = original_env_step(
                action, *args, **kwargs
            )

            ticks += 1

            if (
                first_anchor is not None

                and first_anchor["step"] < ticks

                <= first_anchor["step"]
                    + AUDIT_HORIZON

                and ticks % STRIDE == 0
            ):

                record_physical()

            return result

        env.step = tapped_env_step

        return env

    def tapped_step(agent, *a, **kw):

        nonlocal active_agent

        active_agent = agent

        block = original_step(
            agent, *a, **kw
        )

        action_hash.update(
            np.asarray(block).tobytes()
        )

        return block

    def tapped_action(policy, detached, t):

        nonlocal first_anchor
        nonlocal first_physical

        nonlocal offset
        nonlocal planned_block
        nonlocal block_start

        t = int(t)

        if t % STRIDE == 0:

            offset = np.zeros(2)
            planned_block = None
            block_start = None

            eligible = (
                not policy.done

                and policy.phase == "lower"

                and policy.support is not None

                and t + AUDIT_HORIZON
                    < base.HORIZON
            )

            if eligible:

                assert isinstance(
                    detached, wm.ImaginedEnv
                )

                assert t == ticks
                assert active_agent.core.t == t

                belief = stack_snapshot(
                    active_agent.core.stream.filter
                )

                target = int(policy.index)

                members = sorted(
                    map(
                        int,
                        detached.score(
                            window=21
                        )["object_indices"],
                    )
                )

                eligible = (
                    len(members) >= 1

                    and target not in members

                    and policy.support in members

                    and belief["p"][target, 1] >= .5
                )

                if eligible:

                    if first_anchor is None:

                        first_physical = (
                            get_physical()
                        )

                        first_anchor = {
                            "step": t,
                            "target": target,
                            "members": members,

                            "belief_hash": fingerprint({
                                k: v.tolist()
                                for k, v in belief.items()
                            }),

                            "physical_hash":
                                fingerprint(
                                    first_physical
                                ),

                            "controller_hash":
                                fingerprint({
                                    "goal":
                                        policy.goal.tolist(),

                                    "source":
                                        policy.source.tolist(),

                                    "clearance":
                                        float(policy.clearance),

                                    "cursor":
                                        int(policy.cursor),

                                    "age":
                                        int(policy.age),

                                    "order":
                                        list(map(int, policy.order)),

                                    "targets":
                                        detached.targets.tolist(),
                                }),
                        }

                        record_physical()

                    if method != "nominal":

                        offset, planned_block, report = plan(
                            policy, detached,

                            belief, members,

                            method, t,
                        )

                        block_start = t

                        planning_records.append(
                            report
                        )

        a, label = original_action(
            policy, detached, t
        )

        if a is None:

            return a, label

        a = corrected_action(
            policy, detached,
            a, label, offset,
        )

        if (
            planned_block is not None

            and block_start <= t

            < block_start + STRIDE
        ):

            np.testing.assert_allclose(
                a,

                planned_block[
                    t-block_start
                ],

                atol=1e-6,
                rtol=0,

                err_msg=(
                    "Detached candidate and live "
                    "controller action disagree"
                ),
            )

        return a, label

    wm.DeploymentPolicy.action = tapped_action
    wm.StructuredOfficialAgent.step = tapped_step
    base.make_env = tapped_make_env

    try:

        result = base.run_episode(
            seed, "nominal"
        )

    finally:

        wm.DeploymentPolicy.action = (
            original_action
        )

        wm.StructuredOfficialAgent.step = (
            original_step
        )

        base.make_env = original_make_env

    assert verified_commands == (
        STRIDE * len(planning_records)
    )

    audit = None

    if first_anchor is not None:

        target = first_anchor["target"]

        initial = physical_members(
            first_physical
        )

        initial[target] = False

        members = np.flatnonzero(
            initial
        )

        membership = np.asarray([
            r["membership"]
            for r in physical_trace
        ]).astype(bool)

        xyz = np.asarray([
            r["xyz"]
            for r in physical_trace
        ])

        complete = (
            physical_trace[-1]["tick"]

            == first_anchor["step"]
                + AUDIT_HORIZON
        )

        old_motion = (
            float(
                np.linalg.norm(
                    xyz[:, members]
                    - xyz[0, members],
                    axis=-1,
                ).max()
            )

            if len(members)
            else None
        )

        audit = {
            "initial_physical_members":
                members.tolist(),

            "initial_physical_count":
                len(members),

            "complete_window":
                complete,

            "minimum_preserved":
                int(
                    membership[:, members]
                    .sum(axis=1).min()
                ),

            "preserved_at_endpoint":
                int(
                    membership[-1, members]
                    .sum()
                ),

            "target_supported_at_endpoint":
                bool(membership[-1, target]),

            "endpoint_support_count":
                int(membership[-1].sum()),

            "peak_old_tower_motion_mm":
                None if old_motion is None

                else 1000. * old_motion,
        }

    output = {
        "seed": seed,
        "method": method,

        "episode_metrics": {
            k: result[k]
            for k in base.REGRESSION_KEYS
        },

        "max_placed": int(
            result["max_placed"]
        ),

        "final_count": int(
            result["final_count"]
        ),

        "action_hash":
            action_hash.hexdigest(),

        "first_anchor":
            first_anchor,

        "plans":
            len(planning_records),

        "changed_plans":
            sum(
                any(
                    abs(v) > 1e-8
                    for v in r["offset_mm"]
                )

                for r in planning_records
            ),

        "verified_commands":
            verified_commands,

        "candidate_choices": dict(Counter(
            r["selected"]
            for r in planning_records
        )),

        "planning_records":
            planning_records,

        "physical_audit":
            audit,

        "physical_trace":
            physical_trace,
    }

    return output


def baseline_trace(seed):

    original = wm.StructuredOfficialAgent.step

    h = hashlib.sha256()

    def tapped(agent, *a, **kw):

        block = original(
            agent, *a, **kw
        )

        h.update(
            np.asarray(block).tobytes()
        )

        return block

    wm.StructuredOfficialAgent.step = tapped

    try:

        result = base.run_episode(
            seed, "nominal"
        )

    finally:

        wm.StructuredOfficialAgent.step = original

    return (
        {
            k: result[k]
            for k in base.REGRESSION_KEYS
        },

        h.hexdigest(),
    )


def summarize(groups):

    report = {}

    nominal = np.asarray([
        g["nominal"]["max_placed"]
        for g in groups
    ])

    nominal_final = np.asarray([
        g["nominal"]["final_count"]
        for g in groups
    ])

    # Use the same physical evaluation subset
    # for all methods.

    subset = [
        i for i, group in enumerate(groups)

        if all(
            group[m]["physical_audit"] is not None

            and group[m]["physical_audit"][
                "complete_window"
            ]

            and group[m]["physical_audit"][
                "initial_physical_count"
            ] > 0

            for m in METHODS
        )
    ]

    for method in METHODS:

        rows = [
            g[method] for g in groups
        ]

        peak = np.asarray([
            r["max_placed"] for r in rows
        ])

        final = np.asarray([
            r["final_count"] for r in rows
        ])

        gain = peak-nominal

        audits = [
            rows[i]["physical_audit"]
            for i in subset
        ]

        choices = Counter()

        for row in rows:

            choices.update(
                row["candidate_choices"]
            )

        total_old = sum(
            r["initial_physical_count"]
            for r in audits
        )

        report[method] = {
            "mean_peak":
                float(peak.mean()),

            "mean_final":
                float(final.mean()),

            "peak_gain":
                float(gain.mean()),

            "final_gain":
                float(
                    (final-nominal_final).mean()
                ),

            "wins":
                int((gain > 0).sum()),

            "losses":
                int((gain < 0).sum()),

            "ties":
                int((gain == 0).sum()),

            "eligible_scenes":
                sum(
                    r["first_anchor"] is not None
                    for r in rows
                ),

            "plans":
                sum(r["plans"] for r in rows),

            "changed_plans":
                sum(
                    r["changed_plans"]
                    for r in rows
                ),

            "verified_commands":
                sum(
                    r["verified_commands"]
                    for r in rows
                ),

            "candidate_choices":
                dict(choices),

            "informative_candidate_blocks":
                sum(
                    r["unique_first_blocks"] > 1

                    for row in rows

                    for r in row["planning_records"]
                ),

            "matched_physical_audit_scenes":
                len(audits),

            "old_member_endpoint_preservation":
                sum(
                    r["preserved_at_endpoint"]
                    for r in audits
                ) / total_old

                if total_old else None,

            "target_support_rate":
                float(np.mean([
                    r["target_supported_at_endpoint"]
                    for r in audits
                ]))

                if audits else None,

            "mean_peak_tower_motion_mm":
                float(np.mean([
                    r["peak_old_tower_motion_mm"]
                    for r in audits
                ]))

                if audits else None,
        }

    return report


def main():

    wm.load_components()

    excluded = set()

    for relative in (
        "hierarchical_transitions96_v1/protocol.json",

        "transport_residual_pilot16_v2/protocol.json",

        "transport_block_exploration32_v1/protocol.json",
    ):

        protocol = read(ROOT / relative)

        for key in (
            "seeds",
            "train_seeds",
            "training_seeds",
            "validation_seeds",
            "reserved_seeds",
        ):

            excluded.update(
                map(int, protocol.get(key, []))
            )

    reserved = set(read(
        ROOT / "hierarchical_transitions96_v1"
        / "protocol.json"
    )["reserved_seeds"])

    assert len(reserved) == 24

    old_data = Path(
        "experiments/task_aligned_planning/"
        "final_performance_benchmark/structured_wm/"
        "contact_mode_dataset_v2/20261127T030109Z"
    )

    for partition in ("train", "val", "test"):

        root = old_data / partition

        if root.is_dir():

            excluded.update(
                int(p.name)

                for p in root.iterdir()

                if p.is_dir()
                and p.name.isdigit()
            )

    rng = np.random.default_rng(SEED)

    seeds = [
        int(s)

        for s in rng.permutation(
            np.arange(1, 100000)
        )

        if int(s) not in excluded
    ][:SCENES]

    assert len(seeds) == SCENES

    assert not set(seeds) & reserved

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol = {
        "seeds": seeds,
        "methods": list(METHODS),

        "horizon_ticks": HORIZON,

        "execute_ticks": STRIDE,

        "offset_m": OFFSET,

        "margin_mm": MARGIN_MM,

        "script_sha256": digest(__file__),

        "frozen_controller_sha256":
            digest(wm.__file__),

        "reserved_episode_files_opened": 0,
    }

    path = OUT / "protocol.json"

    if path.exists():

        assert read(path) == protocol

    else:

        write(path, protocol)

    smoke = OUT / "smoke_pass.json"

    if not smoke.exists():

        seed = seeds[0]

        a, a_hash = baseline_trace(seed)

        row = run_episode(
            seed, "nominal"
        )

        assert a == row["episode_metrics"]

        assert a_hash == row["action_hash"]

        write(smoke, {
            "seed": seed,
            "passed": True,
            "action_hash": a_hash,
        })

        write(
            OUT / f"{seed}_nominal.json",
            row,
        )

        print(
            "[PASS LOCAL NOMINAL ACTION REGRESSION]",
            seed,
        )

    groups = []

    for k, seed in enumerate(seeds):

        print(
            "\n[SCENE]",
            k+1, "/", SCENES,
            seed,
            flush=True,
        )

        group = {}

        for method in METHODS:

            path = OUT / (
                f"{seed}_{method}.json"
            )

            if path.exists():

                row = read(path)

                assert row["seed"] == seed
                assert row["method"] == method

            else:

                row = run_episode(
                    seed, method
                )

            if method != "nominal":

                assert row["first_anchor"] == (
                    group["nominal"]["first_anchor"]
                ), (
                    "Unmatched first planning anchor",
                    seed, method,
                )

            write(path, row)

            group[method] = row

            print(
                "[RESULT]",
                seed, method,

                "peak", row["max_placed"],

                "final", row["final_count"],

                "plans", row["plans"],

                "changed", row["changed_plans"],

                "verified", row["verified_commands"],

                flush=True,
            )

        groups.append(group)

        write(
            OUT / "partial_summary.json",
            summarize(groups),
        )

    report = summarize(groups)

    write(OUT / "summary.json", {
        "scenes": len(groups),
        "methods": report,
        "reserved_episode_files_opened": 0,
    })

    print(
        "\n========== TOWER-PRESERVING MPC RESULTS =========="
    )

    print(
        f'{"Method":>12}'
        f'{"Peak":>8}'
        f'{"Final":>8}'
        f'{"Plans":>9}'
        f'{"Changed":>9}'
        f'{"Preserve":>11}'
        f'{"Add":>9}'
    )

    for method, r in report.items():

        preserve = r[
            "old_member_endpoint_preservation"
        ]

        added = r["target_support_rate"]

        preserve = (
            "-"
            if preserve is None
            else f"{100*preserve:.1f}%"
        )

        added = (
            "-"
            if added is None
            else f"{100*added:.1f}%"
        )

        print(
            f'{method:>12}'
            f'{r["mean_peak"]:8.3f}'
            f'{r["mean_final"]:8.3f}'
            f'{r["plans"]:9}'
            f'{r["changed_plans"]:9}'
            f'{preserve:>11}'
            f'{added:>9}'
        )

    print("\n========== FULL MPC SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("[PASS] Matched first planning anchors")
    print("[PASS] Planned and executed actions agree")
    print("[PASS] Reserved trajectory files unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":

    main()
