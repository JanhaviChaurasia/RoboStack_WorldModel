"""Matched transport interventions for ContactWM policy learning.

Frozen controller and learned dynamics remain unchanged.

Interventions:
    first eligible transport phase only
    continuous horizontal wrist-action correction
    bounded normalized action residual

Physical simulator information is used only for
matching and recording evaluation labels.
"""

import contextlib
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import (
    grasp_correction_eval as base,
    recovery_grasp_audited as audit,
)

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "transport_block_exploration32_v1"
)

OPTIONS = (
    "nominal",
    "explore_a",
    "explore_b",
)

GAINS = {
    "nominal": 1.0,
    "slow": .70,
    "fast": 1.30,
    "faster": 1.60,
}

SCENES = 32
SEED = 2026121001

MIN_REMAINING = 600

MAX_RESIDUAL = .35

# Do not use the reserved hierarchical evaluation scenes.
RESERVED = {
    79775, 9329, 58004, 65457,
    12882, 63166, 3265, 97962,
    23941, 86950, 23025, 75135,
    51398, 38584, 44715, 50391,
    9149, 26001, 6009, 88109,
    91286, 13723, 36733, 6394,
}


def digest_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def phase_of(label):

    return str(label).rsplit("/", 1)[-1]


def residual_action(action, gain):

    nominal = np.asarray(action)

    assert nominal.shape == (25,)
    assert np.isfinite(nominal).all()

    modified = nominal.copy()

    delta = np.clip(
        (gain - 1.) * nominal[:2],
        -MAX_RESIDUAL,
        MAX_RESIDUAL,
    )

    modified[:2] = np.clip(
        nominal[:2] + delta,
        -1., 1.,
    )

    # No modifications to vertical wrist or fingers.
    np.testing.assert_array_equal(
        modified[2:], nominal[2:]
    )

    assert (
        np.abs(
            modified[:2] - nominal[:2]
        ).max()
        <= MAX_RESIDUAL + 1e-6
    )

    return modified


def gain_for(option, held_probability):

    if option != "adaptive":
        return GAINS[option]

    # Fixed analytical baseline.
    # Uses only the observation-derived contact belief.
    confidence = np.clip(
        (held_probability - .50) / .40,
        0., 1.,
    )

    return float(.70 + .70 * confidence)


def physical_labels(env):

    """Optional diagnostic labels, never policy inputs."""

    if env is None:
        return None

    for obj in (
        getattr(env, "env", None),
        env,
    ):

        getter = getattr(
            obj, "privileged", None
        )

        if not callable(getter):
            continue

        row = getter()

        if not isinstance(row, dict):
            continue

        if "object_pose" not in row:
            continue

        keys = (
            "object_pose",
            "object_velocity",
            "object_bounds",
            "object_support",
            "object_table_support",
            "object_hand_contacts",
            "object_hand_normal_force",
            "object_ground_contacts",
        )

        return {
            k: np.asarray(row[k]).tolist()
            for k in keys
            if k in row
        }

    return None


def run_episode(seed, option):

    original_action = wm.DeploymentPolicy.action
    original_step = wm.StructuredOfficialAgent.step
    original_image = base.image
    original_make_env = base.make_env

    executed = []
    gain_cache = {}

    exploration_rng = np.random.default_rng(
        np.random.SeedSequence([
            int(seed),
            1 if option == "explore_a" else 2,
            20261210,
        ])
    )

    def tapped_make_env(*args, **kwargs):

        env = original_make_env(*args, **kwargs)

        original_env_step = env.step

        def tapped_env_step(action, *a, **kw):

            actual = np.asarray(action).copy()

            assert actual.shape == (25,)
            assert np.isfinite(actual).all()

            executed.append(actual)

            return original_env_step(
                action, *a, **kw
            )

        env.step = tapped_env_step

        return env


    active_agent = None
    active_env = None

    anchor = None
    active = False
    ended = False

    exit_step = None
    exit_phase = None

    actions = []
    physics = []
    frames = []

    intervention = []
    boundaries = []

    def snapshot():

        core = active_agent.core
        front = core.stream.filter

        belief = front.snapshot()

        return {
            **{
                k: np.asarray(belief[k]).copy()
                for k in ("x", "p", "v", "size", "q")
            },

            "history": np.stack(
                list(front.history)
            ).copy(),

            "ages": np.asarray(
                front.ages
            ).copy(),

            "visible": np.asarray(
                front.visible
            ).copy(),
        }

    def tapped_image(env, *args, **kwargs):

        nonlocal active_env

        active_env = env

        frame = original_image(
            env, *args, **kwargs
        )

        if anchor is None:

            frames.append(
                audit.digest(frame)
            )

            physics.append(
                audit.physical_digest(env)
            )

        return frame

    def record_boundary(t, belief):

        assert int(t) == len(executed), (
            "Simulator/controller tick mismatch",
            t, len(executed)
        )

        assert int(active_agent.core.t) == int(t), (
            "Belief/controller tick mismatch",
            active_agent.core.t, t
        )

        assert not boundaries or (
            boundaries[-1]["step"] < int(t)
        )

        physical = physical_labels(active_env)

        assert physical is not None

        boundaries.append({
            "step": int(t),

            "belief": {
                k: v.tolist()
                for k, v in belief.items()
            },

            "physical_label": physical,

            "alignment":
                "posterior_after_observation_update",

            "executed_ticks":
                len(executed),
        })

    def tapped_step(agent, frame, *args, **kwargs):

        nonlocal active_agent

        active_agent = agent

        return original_step(
            agent, frame, *args, **kwargs
        )

    def tapped_action(policy, detached, t):

        nonlocal anchor
        nonlocal active, ended
        nonlocal exit_step, exit_phase

        a, label = original_action(
            policy, detached, t
        )

        t = int(t)

        phase = phase_of(label)

        if anchor is not None and t % 5 == 0:

            terminal_boundary = (
                ended
                and exit_step is not None
                and t == ((exit_step + 4) // 5) * 5
            )

            if active or terminal_boundary:

                if (
                    not boundaries
                    or boundaries[-1]["step"] != t
                ):

                    record_boundary(
                        t, snapshot()
                    )

        if anchor is None:

            eligible = (
                phase == "transport"
                and a is not None
                and not policy.done
                and t % 5 == 0
                and base.HORIZON - t
                    >= MIN_REMAINING
            )

            if eligible:

                assert isinstance(
                    detached, wm.ImaginedEnv
                )

                assert active_env is not None
                assert active_agent is not None

                belief = snapshot()

                anchor = {
                    "step": t,
                    "object": int(policy.index),

                    "physics_prefix":
                        physics.copy(),

                    "physical_anchor":
                        audit.physical_digest(
                            active_env
                        ),

                    "action_prefix":
                        actions.copy(),

                    "frame_prefix":
                        frames.copy(),

                    "belief_hashes": {
                        k: audit.digest(v)
                        for k, v in belief.items()
                    },

                    "controller_hash":
                        audit.digest(
                            detached.targets,
                            policy.source,
                            policy.center,
                            policy.goal,
                            policy.open,
                            policy.closed,
                        ),

                    "first_nominal_action":
                        audit.digest(a),

                    "controller_state": {
                        "cursor":
                            int(policy.cursor),

                        "retries":
                            int(policy.retries),

                        "order":
                            list(map(
                                int,
                                policy.order,
                            )),
                    },
                }

                active = True

                record_boundary(t, belief)

                print(
                    "[ANCHOR]",
                    seed, option,
                    "step", t,
                    "object", policy.index,
                    flush=True,
                )

            else:

                actions.append([
                    str(label),

                    audit.digest(a)
                    if a is not None
                    else None,
                ])

                return a, label

        # Once the first transport finishes,
        # never intervene again in this episode.

        if active and (
            phase != "transport"

            or int(policy.index)
                != anchor["object"]

            or a is None
        ):

            exit_step = t
            exit_phase = phase

            active = False
            ended = True

            return a, label

        if not active or ended:

            return a, label

        # Only learned beliefs enter the correction.

        belief = snapshot()

        p = belief["p"]

        assert p.shape == (4, 3)

        held = float(
            p[policy.index, 1]
        )

        if option == "nominal":

            gain = 1.

        else:

            block = t // 5

            if block not in gain_cache:

                if block == anchor["step"] // 5:

                    gain_cache[block] = (
                        .70 if option == "explore_a"
                        else 1.60
                    )

                else:

                    gain_cache[block] = float(
                        exploration_rng.uniform(
                            .70, 1.60
                        )
                    )

            gain = gain_cache[block]


        modified = (
            a if option == "nominal"
            else residual_action(a, gain)
        )

        intervention.append({
            "step": t,

            "target": int(policy.index),

            "held_probability": held,

            "gain": gain,

            "nominal_action":
                np.asarray(a).tolist(),

            "executed_candidate":
                modified.tolist(),

            "detached_targets":
                np.asarray(
                    detached.targets
                ).tolist(),

            "goal":
                np.asarray(
                    policy.goal
                ).tolist(),
        })

        return modified, label

    wm.DeploymentPolicy.action = tapped_action

    wm.StructuredOfficialAgent.step = tapped_step

    base.image = tapped_image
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

        base.image = original_image
        base.make_env = original_make_env

    # Ensure that the controller residual is actually
    # the action submitted to the simulator.
    for row in intervention:

        tick = int(row["step"])

        assert 0 <= tick < len(executed)

        np.testing.assert_array_equal(
            executed[tick],

            np.asarray(
                row["executed_candidate"]
            ),

            err_msg=(
                f"Actual action mismatch "
                f"{seed} {option} tick {tick}"
            ),
        )

    result["executed_action_verification"] = {
        "passed": True,
        "verified_transport_actions":
            len(intervention),
        "total_recorded_actions":
            len(executed),
    }

    n = len(intervention)

    if n:

        original = np.asarray([
            r["nominal_action"]
            for r in intervention
        ])

        actual = np.asarray([
            r["executed_candidate"]
            for r in intervention
        ])

        delta = actual - original

        np.testing.assert_array_equal(
            delta[:, 2:], 0.
        )

        change = np.linalg.norm(
            delta[:, :2],
            axis=1,
        )

    else:

        change = np.zeros(0)

    result.update({
        "variant": option,

        "anchor": anchor,

        "transport": {
            "duration_ticks": n,

            "exit_step": exit_step,

            "exit_phase": exit_phase,

            # Controller phase transition,
            # not privileged grasp-success truth.
            "reached_lower":
                exit_phase == "lower",

            "modified_ticks":
                int((change > 1e-7).sum()),

            "mean_residual_norm":
                float(change.mean())
                if n else 0.,

            "max_residual_norm":
                float(change.max())
                if n else 0.,

            "recorded_boundaries":
                len(boundaries),

            "physical_label_boundaries":
                sum(
                    r["physical_label"] is not None
                    for r in boundaries
                ),
        },

        "intervention": intervention,
        "boundaries": boundaries,
    })

    if option == "nominal":

        assert result[
            "transport"
        ]["modified_ticks"] == 0

    print(
        "[COMPLETE]",
        seed, option,
        "eligible", anchor is not None,
        "transport_ticks", n,
        "exit", exit_phase,
        "modified",
        result["transport"]["modified_ticks"],
        "peak", result["max_placed"],
        "final", result["final_count"],
        flush=True,
    )

    return result


def compare(nominal, alternative):

    a = nominal["anchor"]
    b = alternative["anchor"]

    assert a is not None
    assert b is not None

    # RGB nondeterminism is recorded separately.
    # All physical, action and belief fields
    # must match exactly.

    keys = tuple(
        k for k in a
        if k != "frame_prefix"
    )

    for k in keys:

        assert a[k] == b[k], (
            "Unmatched intervention",
            nominal["seed"],
            alternative["variant"],
            k,
        )

        print("[MATCH]", k)

    assert len(a["frame_prefix"]) == len(
        b["frame_prefix"]
    )

    return {
        "strict_match": True,

        "different_rgb_frames": sum(
            x != y
            for x, y in zip(
                a["frame_prefix"],
                b["frame_prefix"],
            )
        ),
    }


def paired_ci(difference):

    d = np.asarray(difference)

    rng = np.random.default_rng(SEED)

    boot = rng.integers(
        0, len(d),
        size=(10000, len(d)),
    )

    return np.percentile(
        d[boot].mean(axis=1),
        [2.5, 97.5],
    ).tolist()


def summarize(records):

    output = {}

    for name, rows in (
        ("all_scenes", records),

        ("eligible_only", [
            r for r in records
            if r["nominal"]["anchor"] is not None
        ]),
    ):

        if not rows:
            continue

        nominal_peak = np.asarray([
            r["nominal"]["max_placed"]
            for r in rows
        ])

        nominal_final = np.asarray([
            r["nominal"]["final_count"]
            for r in rows
        ])

        metrics = {}

        for option in (*OPTIONS, "oracle"):

            chosen = [

                max(
                    OPTIONS,

                    key=lambda o: (
                        r[o]["max_placed"],
                        r[o]["final_count"],
                        o == "nominal",
                    ),
                )

                if option == "oracle"
                else option

                for r in rows
            ]

            results = [
                r[o]
                for r, o in zip(rows, chosen)
            ]

            peak = np.asarray([
                r["max_placed"]
                for r in results
            ])

            final = np.asarray([
                r["final_count"]
                for r in results
            ])

            diff = peak - nominal_peak

            eligible = [
                r for r in results
                if r["anchor"] is not None
            ]

            duration = np.asarray([
                r["transport"]["duration_ticks"]
                for r in eligible
            ])

            completed = [
                r for r in eligible
                if r["transport"]["reached_lower"]
            ]

            completed_duration = [
                r["transport"]["duration_ticks"]
                for r in completed
            ]

            metrics[option] = {
                "mean_peak":
                    float(peak.mean()),

                "mean_final":
                    float(final.mean()),

                "peak_gain":
                    float(diff.mean()),

                "peak_gain_ci95":
                    paired_ci(diff),

                "final_gain":
                    float(
                        (final - nominal_final).mean()
                    ),

                "wins":
                    int((diff > 0).sum()),

                "losses":
                    int((diff < 0).sum()),

                "ties":
                    int((diff == 0).sum()),

                "choices":
                    dict(Counter(chosen)),

                "eligible":
                    len(eligible),

                "mean_transport_ticks":
                    float(duration.mean())
                    if len(duration)
                    else None,

                "lower_phase_rate":
                    len(completed) / len(eligible)
                    if eligible else None,

                "mean_completed_transport_ticks":
                    float(
                        np.mean(completed_duration)
                    )
                    if completed_duration
                    else None,

                "modified_ticks":
                    sum(
                        r["transport"]["modified_ticks"]
                        for r in eligible
                    ),

                "mean_residual_norm":
                    float(np.mean([
                        r["transport"][
                            "mean_residual_norm"
                        ]
                        for r in eligible
                    ]))
                    if eligible else None,

                "physical_label_boundaries":
                    sum(
                        r["transport"][
                            "physical_label_boundaries"
                        ]
                        for r in eligible
                    ),
            }

        output[name] = {
            "scenes": len(rows),
            "metrics": metrics,

            "oracle_headroom":
                metrics["oracle"]["mean_peak"]
                - metrics["nominal"]["mean_peak"],
        }

    return output


def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(SEED)

    candidates = rng.permutation(
        np.arange(1, 100000)
    )

    pilot = base.read(Path(
        "experiments/contactwm_mpc/runs/"
        "transport_residual_pilot16_v2/"
        "protocol.json"
    ))

    pilot_seeds = set(pilot["seeds"])

    assert len(pilot_seeds) == 16

    excluded = RESERVED | pilot_seeds

    seeds = [
        int(s) for s in candidates
        if int(s) not in excluded
    ][:SCENES]

    assert len(seeds) == 32
    assert not set(seeds) & excluded


    assert not set(seeds) & RESERVED

    protocol = {
        "seeds": seeds,

        "training_seeds": seeds[:24],

        "validation_seeds": seeds[24:],

        "excluded_pilot_seeds":
            sorted(pilot_seeds),

        "options": list(OPTIONS),

        "exploration_gain_range":
            [.70, 1.60],

        "exploration_block_ticks": 5,

        "first_block_gains": {
            "nominal": 1.,
            "explore_a": .70,
            "explore_b": 1.60,
        },

        "belief_alignment":
            "posterior_after_observation_update",

        "actual_action_verification": True,


        "gains": GAINS,

        "max_residual": MAX_RESIDUAL,

        "minimum_remaining":
            MIN_REMAINING,

        "intervention":
            "first_eligible_transport",

        "script_sha256":
            digest_file(__file__),

        "base_sha256":
            digest_file(base.__file__),

        "audit_sha256":
            digest_file(audit.__file__),

        "reserved_files_opened": 0,
    }

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():

        assert base.read(
            protocol_path
        ) == protocol

    else:

        base.write(
            protocol_path,
            protocol,
        )

    wm.load_components()


    # Establish local reproducibility and verify
    # that instrumentation is behaviorally inert.

    def fingerprint(value):

        if isinstance(value, np.ndarray):

            return (
                "array",
                str(value.dtype),
                tuple(value.shape),
                hashlib.sha256(
                    value.tobytes()
                ).hexdigest(),
            )

        if isinstance(value, np.generic):

            return fingerprint(value.item())

        if isinstance(value, (list, tuple)):

            return (
                type(value).__name__,
                tuple(
                    fingerprint(v)
                    for v in value
                ),
            )

        if isinstance(value, dict):

            return (
                "dict",
                tuple(
                    (str(k), fingerprint(value[k]))
                    for k in sorted(value, key=str)
                ),
            )

        if isinstance(
            value,
            (str, int, float, bool, type(None)),
        ):

            return value

        if hasattr(value, "detach"):

            return fingerprint(
                value.detach().cpu().numpy()
            )

        raise TypeError(
            "Unsupported step output",
            type(value),
        )

    def trace_run(seed, instrumented):

        original_step = wm.StructuredOfficialAgent.step
        original_image = base.image

        action_trace = []
        physical_trace = []

        def traced_step(self, *args, **kwargs):

            result = original_step(
                self, *args, **kwargs
            )

            action_trace.append(
                fingerprint(result)
            )

            return result

        def traced_image(env, *args, **kwargs):

            physical_trace.append(
                audit.physical_digest(env)
            )

            return original_image(
                env, *args, **kwargs
            )

        wm.StructuredOfficialAgent.step = traced_step
        base.image = traced_image

        try:

            if instrumented:

                row = run_episode(
                    seed, "nominal"
                )

                assert row["transport"][
                    "modified_ticks"
                ] == 0

            else:

                row = base.run_episode(
                    seed, "nominal"
                )

        finally:

            wm.StructuredOfficialAgent.step = (
                original_step
            )

            base.image = original_image

        assert action_trace
        assert physical_trace

        return {
            "result": {
                k: row[k]
                for k in base.REGRESSION_KEYS
            },

            "action_trace": action_trace,

            "physical_trace": physical_trace,
        }

    def compare_trace(a, b):

        shared = min(len(a), len(b))

        first = next(
            (
                i for i in range(shared)
                if a[i] != b[i]
            ),
            None,
        )

        if first is None and len(a) != len(b):

            first = shared

        return {
            "identical": first is None,

            "first_difference_index": first,

            "length_a": len(a),
            "length_b": len(b),
        }

    def compare_run(a, b):

        return {
            "results_identical":
                a["result"] == b["result"],

            "actions": compare_trace(
                a["action_trace"],
                b["action_trace"],
            ),

            "physics": compare_trace(
                a["physical_trace"],
                b["physical_trace"],
            ),
        }

    def passed(report):

        return (
            report["results_identical"]
            and report["actions"]["identical"]
            and report["physics"]["identical"]
        )

    smoke = OUT / "smoke_pass.json"

    if not smoke.exists():

        archive = base.read(base.ARCHIVE)

        reports = []

        for expected in archive["episodes"][:2]:

            seed = int(expected["scene_seed"])

            print(
                "\n========== LOCAL REGRESSION",
                seed, "==========",
                flush=True,
            )

            print("[RUN A] Uninstrumented nominal")

            a = trace_run(
                seed, instrumented=False
            )

            print("[RUN B] Instrumented nominal")

            b = trace_run(
                seed, instrumented=True
            )

            print("[RUN A2] Uninstrumented repeat")

            a2 = trace_run(
                seed, instrumented=False
            )

            ab = compare_run(a, b)
            aa = compare_run(a, a2)

            historical = {
                k: expected[k]
                for k in base.REGRESSION_KEYS
            }

            historical_match = (
                a["result"] == historical
            )

            report = {
                "seed": seed,

                "historical_result": historical,

                "uninstrumented": a["result"],

                "instrumented": b["result"],

                "uninstrumented_repeat":
                    a2["result"],

                "historical_match":
                    historical_match,

                "A_vs_B": ab,

                "A_vs_A2": aa,

                "local_regression_pass":
                    passed(ab) and passed(aa),
            }

            reports.append(report)

            print(json.dumps(
                report, indent=2
            ))

            base.write(
                OUT / "regression_audit.json",
                reports,
            )

            if not passed(aa):

                raise RuntimeError(
                    "Uninstrumented nominal is "
                    "not locally reproducible. "
                    "Pilot halted."
                )

            if not passed(ab):

                raise RuntimeError(
                    "Instrumentation changes "
                    "nominal behavior. "
                    "Pilot halted."
                )

            print(
                "[PASS LOCAL ZERO-RESIDUAL REGRESSION]",
                seed,
            )

            if not historical_match:

                print(
                    "[WARNING] Historical archive differs "
                    "from reproducible local execution."
                )

        base.write(smoke, {
            "passed": True,

            "criterion":
                "strict_live_action_and_physics_equivalence",

            "historical_archive_reproduced":
                all(
                    r["historical_match"]
                    for r in reports
                ),

            "reports": reports,
        })

        print(
            "[PASS] Instrumentation equivalence "
            "and local reproducibility"
        )

    records = []
    rejected = []

    for i, seed in enumerate(seeds):

        path = OUT / f"{seed}_group.json"

        print(
            "\n[TRANSPORT SCENE]",
            i + 1, "/", SCENES, seed,
            flush=True,
        )

        if path.exists():

            row = base.read(path)

            assert row["nominal"]["seed"] == seed

            records.append(row)

            print("[RESUME]", seed)

            continue

        # Retry a complete group once if initial
        # belief/physics matching fails.
        # Never retain only favorable branches.

        accepted = False

        for attempt in range(2):

            row = {}

            try:

                for option in OPTIONS:

                    if (
                        option != "nominal"

                        and row["nominal"][
                            "anchor"
                        ] is None
                    ):

                        row[option] = {
                            **row["nominal"],
                            "variant": option,
                            "fallback": True,
                        }

                        continue

                    log_path = OUT / (
                        f"{seed}_{option}"
                        f"_attempt{attempt}.log"
                    )

                    with log_path.open("w") as log:

                        with contextlib.redirect_stdout(
                            log
                        ):

                            result = run_episode(
                                seed, option
                            )

                    if option != "nominal":

                        result["matching"] = compare(
                            row["nominal"],
                            result,
                        )

                    row[option] = result

                    print(
                        "[RESULT]",
                        seed, option,

                        "peak",
                        result["max_placed"],

                        "final",
                        result["final_count"],

                        "transport",
                        result["transport"][
                            "duration_ticks"
                        ],

                        "exit",
                        result["transport"][
                            "exit_phase"
                        ],

                        "modified",
                        result["transport"][
                            "modified_ticks"
                        ],

                        flush=True,
                    )

                accepted = True

                break

            except AssertionError as exc:

                # Only matching errors may cause
                # a group-level retry.
                if (
                    "Unmatched intervention"
                    not in str(exc)
                ):
                    raise

                print(
                    "[RETRY MATCHING]",
                    seed, repr(exc),
                    flush=True,
                )

        if not accepted:

            rejected.append(seed)

            print(
                "[REJECTED UNMATCHED GROUP]",
                seed,
            )

            continue

        base.write(path, row)

        records.append(row)

        base.write(
            OUT / "partial_summary.json",
            summarize(records),
        )

    assert records

    report = summarize(records)

    base.write(
        OUT / "summary.json",
        {
            "planned_scenes": SCENES,

            "accepted_scenes":
                len(records),

            "rejected_scenes": rejected,

            "results": report,
        },
    )

    print(
        "\n========== TRANSPORT RESIDUAL RESULTS =========="
    )

    for group, result in report.items():

        print("\n", group)

        print(
            f'{"Method":>12}'
            f'{"Peak":>8}'
            f'{"Final":>8}'
            f'{"Ticks":>9}'
            f'{"Lower":>9}'
            f'{"Changed":>10}'
        )

        for option, m in result["metrics"].items():

            ticks = m["mean_transport_ticks"]

            lower = m["lower_phase_rate"]

            ticks = (
                "-"
                if ticks is None
                else f"{ticks:.1f}"
            )

            lower = (
                "-"
                if lower is None
                else f"{100*lower:.1f}%"
            )

            print(
                f'{option:>12}'
                f'{m["mean_peak"]:>8.3f}'
                f'{m["mean_final"]:>8.3f}'
                f'{ticks:>9}'
                f'{lower:>9}'
                f'{m["modified_ticks"]:>10}'
            )

    print(
        "\n========== FULL SUMMARY =========="
    )

    print(json.dumps(
        {
            "accepted": len(records),
            "rejected": rejected,
            **report,
        },
        indent=2,
    ))

    print("[SAVED]", OUT)


if __name__ == "__main__":

    main()
