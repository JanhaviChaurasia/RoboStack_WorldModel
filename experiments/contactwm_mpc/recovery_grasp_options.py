"""Single-intervention grasp-option oracle.

Only the first eligible post-recovery grasp configuration
is changed. Object selection and subsequent controller
behavior remain untouched.

All interventions use observation-derived controller state.
"""

import argparse
import hashlib
import json
import contextlib
from pathlib import Path
from collections import Counter

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import grasp_correction_eval as base

OPTIONS = base.VARIANTS

MIN_REMAINING = 450


def fingerprint(*arrays):

    h = hashlib.sha256()

    for value in arrays:

        x = np.ascontiguousarray(value)

        h.update(str(x.dtype).encode())
        h.update(str(x.shape).encode())
        h.update(x.tobytes())

    return h.hexdigest()


def run(seed, option):

    original_select = wm.DeploymentPolicy.select
    original_action = wm.DeploymentPolicy.action
    original_step = wm.StructuredOfficialAgent.step

    anchor = None

    prefix = hashlib.sha256()

    delta = np.asarray(
        OPTIONS[option],
        dtype=np.float64,
    )

    def tapped_step(agent, frame, *args, **kwargs):

        if anchor is None:

            prefix.update(
                np.ascontiguousarray(frame).tobytes()
            )

        return original_step(
            agent, frame, *args, **kwargs
        )

    def tapped_action(policy, detached, t):

        a, label = original_action(
            policy, detached, t
        )

        if anchor is None:

            prefix.update(
                str(label).encode()
            )

            if a is not None:

                prefix.update(
                    np.ascontiguousarray(a).tobytes()
                )

        return a, label

    def tapped_select(policy, detached):

        nonlocal anchor

        original_select(policy, detached)

        if policy.done or anchor is not None:
            return

        assert isinstance(
            detached, wm.ImaginedEnv
        )

        step = int(detached.elapsed_steps)

        # Causal trigger: a recovery has already occurred.
        if policy.retries <= 0:
            return

        if base.HORIZON - step < MIN_REMAINING:
            return

        physical = detached.privileged()

        xyz = np.asarray(
            physical["object_pose"]
        )[:, :3].copy()

        bounds = np.asarray(
            physical["object_bounds"]
        ).copy()

        center = np.asarray(
            policy.center
        ).copy()

        source = np.asarray(
            policy.source
        ).copy()

        rotation = np.asarray(
            detached.rotation
        ).copy()

        stable = list(map(
            int,
            detached.score(
                window=21
            )["object_indices"]
        ))

        anchor = {
            "step": step,
            "object": int(policy.index),
            "retries": int(policy.retries),
            "object_retries": int(
                policy.object_retries[policy.index]
            ),
            "cursor": int(policy.cursor),
            "order": list(map(int, policy.order)),
            "stable": stable,
            "remaining": base.HORIZON - step,
            "prefix_sha256": prefix.hexdigest(),

            "state_sha256": fingerprint(
                xyz,
                bounds,
                detached.targets,
                center,
                source,
                rotation,
                policy.open,
                policy.closed,
            ),

            # All these features originate from
            # the observation-only controller.
            "xyz": xyz.tolist(),
            "bounds": bounds.tolist(),
            "q": np.asarray(
                detached.targets
            ).tolist(),
            "center": center.tolist(),
            "source": source.tolist(),
            "rotation": rotation.tolist(),
            "open": policy.open.tolist(),
            "closed": policy.closed.tolist(),
            "goal": policy.goal.tolist(),
            "clearance": float(policy.clearance),
        }

        if option != "nominal":

            policy.center = (
                center
                - np.linalg.solve(
                    rotation, delta
                )
            )

            effective = (
                source
                - rotation @ policy.center
                - (source - rotation @ center)
            )

            np.testing.assert_allclose(
                effective,
                delta,
                atol=1e-7,
                rtol=0,
            )

        print(
            "[RECOVERY GRASP OPTION]",
            json.dumps({
                "option": option,
                "step": step,
                "object": anchor["object"],
                "stable": stable,
                "remaining": anchor["remaining"],
            }),
            flush=True,
        )

    wm.DeploymentPolicy.select = tapped_select
    wm.DeploymentPolicy.action = tapped_action
    wm.StructuredOfficialAgent.step = tapped_step

    try:

        # Run the existing nominal harness.
        # The external hook changes only one selection.
        result = base.run_episode(seed, "nominal")

        result["variant"] = option
        result["anchor"] = anchor

        return result

    finally:

        wm.DeploymentPolicy.select = original_select
        wm.DeploymentPolicy.action = original_action
        wm.StructuredOfficialAgent.step = original_step


def logged_run(seed, option, out):

    path = out / f"{seed}_{option}.json"

    if path.exists():

        row = base.read(path)

        assert row["seed"] == seed
        assert row["variant"] == option

        print("[RESUME]", seed, option)

        return row

    with (
        out / f"{seed}_{option}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            row = run(seed, option)

    base.write(path, row)

    print(
        "[COMPLETE]",
        seed, option,
        "eligible", row["anchor"] is not None,
        "peak", row["max_placed"],
        "final", row["final_count"],
        flush=True,
    )

    return row


def summarize(records):

    report = {}

    groups = {
        "all_scenes": records,
        "eligible_only": [
            r for r in records
            if r["nominal"]["anchor"] is not None
        ],
    }

    for group, rows in groups.items():

        if not rows:
            continue

        nominal = np.asarray([
            r["nominal"]["max_placed"]
            for r in rows
        ])

        def choose(row):

            return max(
                OPTIONS,
                key=lambda option: (
                    row[option]["max_placed"],
                    row[option]["final_count"],
                    option == "nominal",
                ),
            )

        metrics = {}

        rng = np.random.default_rng(20261208)

        boot = rng.integers(
            0, len(rows),
            size=(10000, len(rows)),
        )

        for method in (*OPTIONS, "oracle"):

            selected = [
                choose(r)
                if method == "oracle"
                else method
                for r in rows
            ]

            outcomes = [
                r[o]
                for r, o in zip(rows, selected)
            ]

            peak = np.asarray([
                r["max_placed"] for r in outcomes
            ])

            final = np.asarray([
                r["final_count"] for r in outcomes
            ])

            diff = peak - nominal

            metrics[method] = {
                "mean_peak": float(peak.mean()),
                "mean_final": float(final.mean()),
                "peak_gain": float(diff.mean()),
                "gain_ci95": np.percentile(
                    diff[boot].mean(axis=1),
                    [2.5, 97.5],
                ).tolist(),
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "choices": dict(Counter(selected)),
            }

        best_fixed = max(
            OPTIONS,
            key=lambda o: metrics[o]["mean_peak"],
        )

        report[group] = {
            "scenes": len(rows),
            "metrics": metrics,
            "best_fixed": best_fixed,
            "oracle_advantage_over_fixed": (
                metrics["oracle"]["mean_peak"]
                - metrics[best_fixed]["mean_peak"]
            ),
        }

    return report


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--offset", type=int, default=96
    )

    parser.add_argument(
        "--scenes", type=int, default=24
    )

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    wm.load_components()

    archive = base.read(base.ARCHIVE)

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        args.offset:args.offset + args.scenes
    ]

    assert len(episodes) == args.scenes

    protocol = {
        "seeds": [
            int(e["scene_seed"])
            for e in episodes
        ],
        "options": {
            k: list(v)
            for k, v in OPTIONS.items()
        },
        "min_remaining": MIN_REMAINING,
        "horizon": base.HORIZON,
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    }

    if (out / "protocol.json").exists():

        assert base.read(
            out / "protocol.json"
        ) == protocol

    else:

        base.write(
            out / "protocol.json", protocol
        )

    records = []

    for expected in episodes:

        seed = int(expected["scene_seed"])

        nominal = logged_run(
            seed, "nominal", out
        )

        for key in base.REGRESSION_KEYS:

            assert nominal[key] == expected[key], (
                seed, key,
                nominal[key], expected[key],
            )

        print(
            "[PASS NOMINAL REGRESSION]", seed
        )

        row = {"nominal": nominal}

        for option in OPTIONS:

            if option == "nominal":
                continue

            if nominal["anchor"] is None:

                # No intervention opportunity.
                row[option] = {
                    **nominal,
                    "variant": option,
                    "fallback": True,
                }

                continue

            alternative = logged_run(
                seed, option, out
            )

            # All decisions occur at an identical
            # observation-derived initial state.
            assert (
                alternative["anchor"]
                == nominal["anchor"]
            ), (
                "Unmatched intervention", seed, option
            )

            print(
                "[PASS MATCHED OPTION]",
                seed, option,
                flush=True,
            )

            row[option] = alternative

        records.append(row)

        base.write(
            out / "records.json",
            records,
        )

        base.write(
            out / "partial_summary.json",
            summarize(records),
        )

    report = summarize(records)

    base.write(
        out / "summary.json", report
    )

    print(
        "\n========== RECOVERY GRASP ORACLE =========="
    )

    print(json.dumps(report, indent=2))
    print("[SAVED]", out)


if __name__ == "__main__":
    main()
