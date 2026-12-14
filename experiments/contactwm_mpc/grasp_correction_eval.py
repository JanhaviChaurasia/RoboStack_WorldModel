"""Closed-loop evaluation of fixed pre-grasp corrections.

All changes are made through the observation-only
controller's calibrated grasp-center representation.

No simulator state is exposed to candidate selection.
No changes to the frozen controller source or weights.
"""

import argparse
import contextlib
import hashlib
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc.release_counterfactual import (
    ARCHIVE,
    HORIZON,
    make_env,
    image,
)

VARIANTS = {
    "nominal": (0., 0., 0.),
    "y_minus_20": (0., -0.020, 0.),
    "x_minus_20": (-0.020, 0., 0.),
}

REGRESSION_KEYS = (
    "max_placed",
    "final_count",
    "steps",
    "stage_steps",
    "success",
)


def write(path, data):
    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        )
    )

    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def run_episode(seed, variant):

    delta = np.asarray(
        VARIANTS[variant], dtype=np.float64
    )

    original_select = wm.DeploymentPolicy.select

    corrections = []
    phases = Counter()

    env = None
    agent_s = 0.

    def corrected_select(policy, detached):

        original_select(policy, detached)

        if policy.done:
            return

        # This must never operate on real privileged
        # simulator state.
        assert isinstance(
            detached, wm.ImaginedEnv
        ), type(detached)

        rotation = np.asarray(
            detached.rotation,
            dtype=np.float64,
        )

        assert rotation.shape == (3, 3)
        assert np.isfinite(rotation).all()

        assert np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-5,
            rtol=0,
        )

        original_center = np.asarray(
            policy.center
        ).copy()

        original_source = policy.source.copy()

        original_wrist_goal = (
            original_source
            - rotation @ original_center
        )

        # Grasp-center correction in the hand frame.
        local_correction = np.linalg.solve(
            rotation, delta
        )

        policy.center = (
            original_center - local_correction
        )

        new_wrist_goal = (
            policy.source
            - rotation @ policy.center
        )

        effective_delta = (
            new_wrist_goal - original_wrist_goal
        )

        np.testing.assert_allclose(
            effective_delta,
            delta,
            atol=1e-7,
            rtol=0,
        )

        np.testing.assert_array_equal(
            original_source,
            policy.source,
        )

        corrections.append({
            "step": int(detached.elapsed_steps),
            "object": int(policy.index),
            "retry": int(
                policy.object_retries[policy.index]
            ),
            "original_center": original_center.tolist(),
            "corrected_center": policy.center.tolist(),
            "original_wrist_goal":
                original_wrist_goal.tolist(),
            "corrected_wrist_goal":
                new_wrist_goal.tolist(),
            "effective_offset_mm": (
                1000 * effective_delta
            ).tolist(),
        })

    # Nominal uses the actual unmodified method.
    if variant != "nominal":
        wm.DeploymentPolicy.select = corrected_select

    try:

        agent = wm.StructuredOfficialAgent()

        agent.reset(episode_seed=seed)

        core = agent.core

        env = make_env(seed)

        peak = 0
        stage_steps = []
        success = False
        info = {}

        for step in range(HORIZON):

            if step % 5 == 0:

                frame = image(env)

                start = time.perf_counter()

                block = agent.step(frame)

                agent_s += (
                    time.perf_counter() - start
                )

                assert block.shape == (5, 25)

                if (
                    getattr(core, "ready", False)
                    and core.records
                ):

                    labels = core.records[-1]["labels"]

                    assert len(labels) == 5

                else:
                    labels = ["home"] * 5

            action = block[step % 5]

            phase = str(
                labels[step % 5]
            ).rsplit("/", 1)[-1]

            phases[phase] += 1

            _, _, terminated, truncated, info = (
                env.step(action)
            )

            placed = int(info["placed"])

            peak = max(peak, placed)

            while len(stage_steps) < placed:
                stage_steps.append(step + 1)

            if terminated or truncated:

                success = bool(info["success"])
                break

        policy = getattr(core, "policy", None)

        events = (
            policy.events
            if policy is not None
            else []
        )

        event_counts = Counter(
            str(e.get("phase", "unknown"))
            for e in events
        )

        recovery_steps = [
            int(e["step"])
            for e in events
            if e.get("phase") == "recovery"
        ]

        failed_grasp_events = [
            {
                "step": int(e["step"]),
                "object": (
                    int(e["object_index"])
                    if e.get("object_index") is not None
                    else None
                ),
                "reason": str(
                    e.get("reason", "unspecified")
                ),
            }
            for e in events
            if e.get("phase") == "failed_grasp"
        ]

        # Any experimental correction must have been
        # exercised at least once in a manipulation episode.
        if variant != "nominal" and policy is not None:
            assert corrections

        return {
            "seed": int(seed),
            "variant": variant,
            "max_placed": int(peak),
            "final_count": int(
                info.get("count", 0)
            ),
            "steps": int(step + 1),
            "stage_steps": stage_steps,
            "success": success,
            "agent_s": float(agent_s),

            "controller_failed_grasps":
                len(failed_grasp_events),

            "failed_grasp_events":
                failed_grasp_events,

            "recoveries":
                len(recovery_steps),

            "recovery_steps":
                recovery_steps,

            "failed_grasp_phase_ticks":
                int(phases["failed_grasp"]),

            "phase_ticks":
                dict(phases),

            "event_counts":
                dict(event_counts),

            "corrections":
                corrections,
        }

    finally:

        wm.DeploymentPolicy.select = original_select

        if env is not None:
            env.close()


def logged_run(seed, variant, out):

    path = out / f"{seed}_{variant}.json"

    if path.exists():

        result = read(path)

        assert result["seed"] == seed
        assert result["variant"] == variant

        print(
            "[RESUME]", seed, variant,
            "peak", result["max_placed"],
            "final", result["final_count"],
            flush=True,
        )

        return result

    print("[RUN]", seed, variant, flush=True)

    with (
        out / f"{seed}_{variant}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            result = run_episode(seed, variant)

    write(path, result)

    print(
        "[COMPLETE]",
        seed,
        variant,
        "peak", result["max_placed"],
        "final", result["final_count"],
        "failed_grasps",
        result["controller_failed_grasps"],
        "recoveries", result["recoveries"],
        "corrections", len(result["corrections"]),
        "agent_s", round(result["agent_s"], 3),
        flush=True,
    )

    return result


def summarize(records):

    print(
        "\n========== CLOSED-LOOP SUMMARY =========="
    )

    if not records:
        return {"scenes": 0}

    nominal_peak = np.asarray([
        r["nominal"]["max_placed"]
        for r in records
    ])

    nominal_final = np.asarray([
        r["nominal"]["final_count"]
        for r in records
    ])

    nominal_compute = float(np.mean([
        r["nominal"]["agent_s"]
        for r in records
    ]))

    result = {
        "scenes": len(records),
        "variants": {},
    }

    # Paired bootstrap over distinct scenes.
    # Do not treat actions or grasps as independent.
    rng = np.random.default_rng(20261208)

    resampled = rng.integers(
        0,
        len(records),
        size=(10000, len(records)),
    )

    for variant in VARIANTS:

        rows = [r[variant] for r in records]

        peak = np.asarray([
            r["max_placed"] for r in rows
        ])

        final = np.asarray([
            r["final_count"] for r in rows
        ])

        diff = peak - nominal_peak
        final_diff = final - nominal_final

        peak_bootstrap = diff[
            resampled
        ].mean(axis=1)

        final_bootstrap = final_diff[
            resampled
        ].mean(axis=1)

        agent_s = float(np.mean([
            r["agent_s"] for r in rows
        ]))

        stats = {
            "mean_peak":
                float(peak.mean()),

            "mean_final":
                float(final.mean()),

            "peak_gain":
                float(diff.mean()),

            "peak_gain_ci95":
                np.percentile(
                    peak_bootstrap, [2.5, 97.5]
                ).tolist(),

            "final_gain":
                float(final_diff.mean()),

            "final_gain_ci95":
                np.percentile(
                    final_bootstrap, [2.5, 97.5]
                ).tolist(),

            "peak_wins":
                int((diff > 0).sum()),

            "peak_losses":
                int((diff < 0).sum()),

            "peak_ties":
                int((diff == 0).sum()),

            "final_wins":
                int((final_diff > 0).sum()),

            "final_losses":
                int((final_diff < 0).sum()),

            "reached": {
                str(k): float((peak >= k).mean())
                for k in range(1, 5)
            },

            "success_rate":
                float(np.mean([
                    r["success"] for r in rows
                ])),

            "mean_controller_failed_grasps":
                float(np.mean([
                    r["controller_failed_grasps"]
                    for r in rows
                ])),

            "mean_recoveries":
                float(np.mean([
                    r["recoveries"] for r in rows
                ])),

            "mean_failed_grasp_phase_ticks":
                float(np.mean([
                    r["failed_grasp_phase_ticks"]
                    for r in rows
                ])),

            "mean_steps":
                float(np.mean([
                    r["steps"] for r in rows
                ])),

            "mean_agent_s":
                agent_s,

            "agent_compute_ratio_to_nominal":
                (
                    agent_s / nominal_compute
                    if nominal_compute > 0
                    else None
                ),

            "peak_histogram": {
                str(k): int((peak == k).sum())
                for k in range(5)
            },
        }

        result["variants"][variant] = stats

        print(
            variant,
            json.dumps(stats, indent=2),
            flush=True,
        )

    print("\n========== PAIRED SCENE RESULTS ==========")

    print(
        f"{'Scene':>8s}"
        f"{'Nominal':>12s}"
        f"{'Y -20mm':>12s}"
        f"{'X -20mm':>12s}"
    )

    for record in records:

        print(
            f"{record['nominal']['seed']:8d}"
            + "".join(
                f'{str(record[v]["max_placed"]) + "/" + str(record[v]["final_count"]):>12s}'
                for v in VARIANTS
            )
        )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes", type=int, default=48
    )

    parser.add_argument(
        "--offset", type=int, default=48
    )

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out

    out.mkdir(
        parents=True, exist_ok=True
    )

    wm.load_components()

    assert HORIZON == 1795

    archive = read(ARCHIVE)

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        args.offset:args.offset + args.scenes
    ]

    assert len(episodes) == args.scenes

    protocol = {
        "archive": str(ARCHIVE),

        "archive_sha256": hashlib.sha256(
            ARCHIVE.read_bytes()
        ).hexdigest(),

        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),

        "horizon": HORIZON,

        "offset": args.offset,

        "scenes": [
            int(e["scene_seed"])
            for e in episodes
        ],

        "variants": {
            k: list(v)
            for k, v in VARIANTS.items()
        },
    }

    protocol_path = out / "protocol.json"

    if protocol_path.exists():
        assert read(protocol_path) == protocol
    else:
        write(protocol_path, protocol)

    records = []

    for index, expected in enumerate(episodes):

        seed = int(expected["scene_seed"])

        assert scene_split(seed) == "val"

        print(
            "\n[SCENE]",
            index + 1,
            "/",
            len(episodes),
            seed,
            flush=True,
        )

        nominal = logged_run(
            seed, "nominal", out
        )

        for key in REGRESSION_KEYS:

            assert nominal[key] == expected[key], (
                "Nominal regression mismatch",
                seed,
                key,
                nominal[key],
                expected[key],
            )

        print(
            "[PASS NOMINAL REGRESSION]",
            seed,
            flush=True,
        )

        row = {"nominal": nominal}

        # Alternate corrected variant order to reduce
        # systematic warm-up bias between them.
        order = [
            "y_minus_20",
            "x_minus_20",
        ]

        if index % 2:
            order.reverse()

        for variant in order:

            row[variant] = logged_run(
                seed, variant, out
            )

        records.append(row)

        write(
            out / "records.json",
            records,
        )

        if len(records) == 2:

            print(
                "[PASS] Initial closed-loop smoke test"
            )

        if len(records) % 12 == 0:

            partial = summarize(records)

            write(
                out / "partial_summary.json",
                partial,
            )

    report = summarize(records)

    write(
        out / "summary.json",
        report,
    )

    print("[SAVED]", out)


if __name__ == "__main__":
    main()
