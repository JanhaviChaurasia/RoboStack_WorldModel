"""Matched recovery-option oracle for frozen ContactWM.

Only the priority of eligible recovery objects changes.
The simulator is exclusively an offline evaluation tool.
No learned planner is deployed by this experiment.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc.lowering_counterfactual import (
    ARCHIVE, digest,
)
from experiments.contactwm_mpc.release_counterfactual import (
    make_env, image, HORIZON,
)


def available_candidates(policy, detached):
    """Reproduce protected_recover's eligibility rules."""
    if policy.retries >= policy.max_retries:
        return []

    physical = detached.privileged()

    stable = list(map(
        int, detached.score()["object_indices"]
    ))

    protected = wm.get_state(policy)["protected"]
    failed = int(policy.index)

    available = []

    for i in sorted(policy.rank, key=policy.rank.get):

        i = int(i)

        # protected_recover increments the failed object's
        # retry count before constructing its candidates.
        attempts = (
            int(policy.object_retries[i])
            + int(i == failed)
        )

        if i in stable:
            continue

        if physical["object_ground_contacts"][i] != 0:
            continue

        if attempts > policy.max_object_retries:
            continue

        if protected[i]:
            continue

        available.append(i)

    return available


def run_episode(seed, choice_index, reference=None):

    agent = wm.StructuredOfficialAgent()
    agent.reset(episode_seed=seed)
    core = agent.core

    env = make_env(seed)

    original_recover = wm.DeploymentPolicy.recover

    anchor = None
    prefix = hashlib.sha256()

    peak = 0
    stage_steps = []
    success = False
    info = {}

    frame = None

    def recovery_hook(policy, detached):

        nonlocal anchor

        assert isinstance(detached, wm.ImaginedEnv)

        if anchor is not None:
            return original_recover(policy, detached)

        remaining = HORIZON - detached.elapsed_steps

        if remaining < 350:
            return original_recover(policy, detached)

        candidates = available_candidates(
            policy, detached
        )

        # Only investigate decisions with genuine choice.
        if len(candidates) < 2:
            return original_recover(policy, detached)

        front = core.stream.filter

        stable = list(map(
            int, detached.score()["object_indices"]
        ))

        snapshot = front.snapshot()
        history = np.stack(list(front.history))

        # Diagnostic fingerprint only.
        # It is never used to choose an object.
        fingerprint = digest(
            frame,
            np.asarray(env.env.data.qpos),
            np.asarray(env.env.data.qvel),
            np.asarray(detached.targets),
            snapshot["x"],
            snapshot["p"],
            snapshot["q"],
            history,
        )

        anchor = {
            "step": int(detached.elapsed_steps),
            "block_step": int(core.t),
            "remaining": int(remaining),
            "failed_object": int(policy.index),
            "stable": stable,
            "candidates": candidates,
            "retry_counts": [
                int(policy.object_retries[i])
                for i in range(4)
            ],
            "fingerprint": fingerprint,
            "prefix": prefix.hexdigest(),
            "belief": {
                k: v.tolist()
                for k, v in snapshot.items()
            },
            "history": history.tolist(),
            "protected": wm.get_state(policy)[
                "protected"
            ].tolist(),
        }

        if reference is not None:

            for key in (
                "step", "block_step",
                "failed_object", "stable",
                "candidates", "retry_counts",
                "fingerprint", "prefix",
            ):
                if anchor[key] != reference[key]:
                    raise RuntimeError(
                        f"Unmatched recovery anchor: {key}"
                    )

        if choice_index >= len(candidates):
            raise RuntimeError(
                "Requested option unavailable"
            )

        chosen = candidates[choice_index]
        anchor["chosen"] = chosen
        anchor["choice_index"] = choice_index

        original_rank = dict(policy.rank)

        if choice_index != 0:

            # Reorder only eligible candidates, preserving
            # the relative order of every other candidate.
            reordered = [
                chosen,
                *[i for i in candidates if i != chosen],
            ]

            priorities = sorted(
                original_rank[i] for i in candidates
            )

            assert len(set(priorities)) == len(priorities)

            for i, priority in zip(
                reordered, priorities
            ):
                policy.rank[i] = priority

        try:
            result = original_recover(policy, detached)

        finally:
            # Restore the original global priority rules.
            policy.rank.clear()
            policy.rank.update(original_rank)

        assert result, "Eligible recovery failed to activate"

        assert policy.order[len(stable)] == chosen, (
            policy.order, stable, chosen
        )

        anchor["resulting_order"] = list(
            map(int, policy.order)
        )

        return result

    # In-memory experimental hook only.
    wm.DeploymentPolicy.recover = recovery_hook

    try:

        for step in range(HORIZON):

            if step % 5 == 0:

                frame = image(env)
                block = agent.step(frame)

                prefix.update(block.tobytes())

            _, _, terminated, truncated, info = env.step(
                block[step % 5]
            )

            while len(stage_steps) < info["placed"]:
                stage_steps.append(step + 1)

            peak = max(peak, int(info["placed"]))

            if terminated or truncated:
                success = bool(info["success"])
                break

        if reference is not None and anchor is None:
            raise RuntimeError(
                "Alternative failed to reach recovery anchor"
            )

        return {
            "seed": seed,
            "choice_index": choice_index,
            "anchor": anchor,
            "max_placed": peak,
            "final_count": int(info.get("count", 0)),
            "steps": step + 1,
            "stage_steps": stage_steps,
            "success": success,
        }

    finally:
        wm.DeploymentPolicy.recover = original_recover
        env.close()


def logged_run(seed, choice, out, reference=None):

    print("[RUN]", seed, "priority", choice, flush=True)

    with (out / f"{seed}_option{choice}.log").open("w") as log:
        with contextlib.redirect_stdout(log):
            result = run_episode(
                seed, choice, reference
            )

    (out / f"{seed}_option{choice}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    print(
        "[COMPLETE]", seed,
        "priority", choice,
        "eligible", result["anchor"] is not None,
        "peak", result["max_placed"],
        "final", result["final_count"],
        flush=True,
    )

    return result


def summarize(records):

    eligible = [
        r for r in records
        if r["nominal"]["anchor"] is not None
    ]

    print("\n========== RECOVERY ORACLE SUMMARY ==========")
    print("Total scenes:", len(records))
    print("Eligible scenes:", len(eligible))

    metrics = {}

    def evaluate(group, selection):

        nominal = [
            r["nominal"]["max_placed"]
            for r in group
        ]

        selected = [
            selection(r) for r in group
        ]

        peak = np.asarray([
            r["max_placed"] for r in selected
        ])

        final = np.asarray([
            r["final_count"] for r in selected
        ])

        difference = peak - np.asarray(nominal)

        return {
            "mean_peak": float(peak.mean()),
            "mean_final": float(final.mean()),
            "peak_gain": float(difference.mean()),
            "wins": int((difference > 0).sum()),
            "losses": int((difference < 0).sum()),
        }

    selectors = {
        "nominal": lambda r: r["nominal"],

        "second_priority": lambda r: (
            r["options"].get("1", r["nominal"])
        ),

        "third_priority": lambda r: (
            r["options"].get("2", r["nominal"])
        ),

        "fourth_priority": lambda r: (
            r["options"].get("3", r["nominal"])
        ),

        "oracle": lambda r: max(
            r["options"].values(),
            key=lambda a: (
                a["max_placed"],
                a["final_count"],
            )
        ),
    }

    for label, group in (
        ("all_scenes", records),
        ("eligible_only", eligible),
    ):

        if not group:
            continue

        print("\n", label)

        metrics[label] = {}

        for name, selector in selectors.items():

            result = evaluate(group, selector)

            metrics[label][name] = result

            print(name, json.dumps(result))

        results = metrics[label]

        best_fixed = max(
            (n for n in selectors if n != "oracle"),
            key=lambda n: results[n]["mean_peak"],
        )

        print("Best fixed:", best_fixed)

        print(
            "Oracle advantage over best fixed:",
            results["oracle"]["mean_peak"]
            - results[best_fixed]["mean_peak"],
        )

    return {
        "total": len(records),
        "eligible": len(eligible),
        "metrics": metrics,
    }


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--scenes", type=int, default=24)
    p.add_argument("--offset", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    archive = json.loads(ARCHIVE.read_text())

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        args.offset:args.offset + args.scenes
    ]

    records = []

    for expected in episodes:

        seed = int(expected["scene_seed"])
        assert scene_split(seed) == "val"

        nominal = logged_run(seed, 0, args.out)

        for key in (
            "max_placed", "final_count",
            "steps", "stage_steps", "success",
        ):
            assert nominal[key] == expected[key], (
                "Nominal regression failed",
                seed, key,
                nominal[key], expected[key],
            )

        print("[PASS NOMINAL REGRESSION]", seed)

        options = {"0": nominal}

        anchor = nominal["anchor"]

        if anchor is not None:

            print(
                "[RECOVERY ANCHOR]", seed,
                "step", anchor["step"],
                "failed", anchor["failed_object"],
                "stable", anchor["stable"],
                "candidates", anchor["candidates"],
                flush=True,
            )

            for i in range(1, len(anchor["candidates"])):

                options[str(i)] = logged_run(
                    seed, i, args.out, anchor
                )

                print("[PASS MATCHED BRANCH]", seed, i)

        records.append({
            "nominal": nominal,
            "options": options,
        })

        (args.out / "records.json").write_text(
            json.dumps(
                records, indent=2, allow_nan=False
            )
        )

    report = summarize(records)

    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print("[SAVED]", args.out)


if __name__ == "__main__":
    main()
