"""Task-aligned placement counterfactual audit.

Offline simulator measurement only.
All candidate rankings are computed from sensor-derived
belief before executing the counterfactual branches.
"""

import argparse
import contextlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from assignment.training.planning import structured_agent as wm
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc.release_counterfactual import (
    ARCHIVE, HORIZON, make_env, image, signature,
    truth, imagine, save_anchor,
)

def capture_anchor(seed):
    """Find first eligible release decision.

    Capture before the nominal controller generates its
    next action block, with no simulator input to the agent.
    """
    agent = wm.StructuredOfficialAgent()
    agent.reset(episode_seed=seed)
    core = agent.core
    env = make_env(seed)

    mapping = None
    mapping_error = None
    prefix = []
    tapped = None
    counts = Counter()

    original_make = core.make_environment

    def capture():
        nonlocal tapped

        detached = original_make()

        if getattr(core, "initializing", False):
            return detached

        if not hasattr(core, "policy"):
            return detached

        policy = core.policy
        front = core.stream.filter

        phase = str(policy.phase)
        counts["phase_" + phase] += 1

        target = getattr(policy, "index", None)
        if target is None:
            return detached

        target = int(target)

        if not 0 <= target < 4:
            return detached

        chain = list(map(
            int,
            wm.base_score(core, 31)["object_indices"]
        ))

        if not chain or target in chain:
            return detached

        tapped = {
            "step": int(core.t),
            "phase": phase,
            "state": front.snapshot(),
            "visible": front.visible.copy(),
            "ages": front.ages.copy(),
            "history": np.stack(list(front.history)).copy(),
            "bounds": core.physical["object_bounds"].copy(),
            "target": target,
            "support": chain[-1],
            "chain": chain,
        }

        return detached

    core.make_environment = capture

    try:
        for step in range(HORIZON):

            if step % 5 == 0:
                frame = image(env)
                tapped = None
                block = agent.step(frame)

                if mapping is None and core.ready:
                    estimated = core.physical[
                        "object_pose"
                    ][:, :3]

                    actual = np.asarray(
                        env.env.privileged()["object_pose"]
                    )[:, :3]

                    distance = np.linalg.norm(
                        estimated[:, None] - actual[None],
                        axis=-1,
                    )

                    rows, cols = linear_sum_assignment(distance)
                    assert np.array_equal(rows, np.arange(4))

                    mapping = cols
                    mapping_error = distance[rows, cols]

                labels = (
                    core.records[-1]["labels"]
                    if core.ready and core.records
                    else []
                )

                release_block = (
                    tapped is not None
                    and len(labels) == 5
                    and all(
                        str(x).rsplit("/", 1)[-1] == "release"
                        for x in labels
                    )
                    and int(core.policy.index) == tapped["target"]
                )

                if release_block:
                    counts["release_candidates"] += 1

                    q = tapped["state"]["q"]
                    q_next = wm.command_update(q, block)

                    # Verified calibration: three wrist
                    # translations and 22 finger joints.
                    finger_motion = np.max(
                        np.abs(q_next[3:] - q[3:])
                    )

                    if finger_motion < 1e-5:
                        counts["release_without_motion"] += 1

                    elif (
                        mapping is not None
                        and tapped["step"] == step
                        and step <= HORIZON - 60
                    ):
                        tapped.update(
                            nominal=block.copy(),
                            mapping=mapping.copy(),
                            mapping_error=mapping_error.copy(),
                            prefix=np.asarray(
                                prefix, dtype=np.float32
                            ).reshape(-1, 25),
                            signature=signature(env, frame),
                            labels=list(labels),
                        )

                        # Evaluation-only metadata.
                        tapped["initial_truth"] = truth(
                            env, mapping,
                            tapped["target"],
                            tapped["support"],
                        )

                        assert len(tapped["prefix"]) == step

                        return tapped, dict(counts)

            action = block[step % 5].copy()
            prefix.append(action)

            _, _, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                break

        return None, dict(counts)

    finally:
        env.close()


NAMES = (
    "nominal",
    "delay",
    "lower_5mm",
    "lower_10mm",
    "raise_5mm",
    "half",
    "fast",
)

SETTLE_STEPS = 31
FALLBACK_MARGIN = 0.05


def prep_block(anchor, dz):
    """One block maintaining grasp, with a Z adjustment."""
    original = anchor["nominal"]
    q_ref = anchor["state"]["q"].copy()
    q = q_ref.copy()
    result = []

    for j, action in enumerate(original):
        q_ref = wm.command_update(q_ref, action[None])

        a = action.copy()

        # Maintain all finger targets, including thumb.
        a[3:] = 0.

        desired_z = np.clip(
            q_ref[2] + dz * (j + 1) / 5.,
            wm.low[2], wm.high[2]
        )

        a[2] = np.clip(
            (desired_z - q[2]) / wm.scale[2],
            -1., 1.
        )

        q = wm.command_update(q, a[None])
        result.append(a)

    return np.asarray(result, dtype=np.float32)


def generate(anchor):
    """Four-block candidate trajectories.

    Later release blocks repeat the original release
    template with stationary wrist commands.
    """
    original = anchor["nominal"].copy()

    release = original.copy()
    release[:, :3] = 0.

    result = {}

    for name in NAMES:

        if name in (
            "delay", "lower_5mm",
            "lower_10mm", "raise_5mm"
        ):
            dz = {
                "delay": 0.,
                "lower_5mm": -0.005,
                "lower_10mm": -0.010,
                "raise_5mm": 0.005,
            }[name]

            sequence = [
                prep_block(anchor, dz),
                release.copy(),
                release.copy(),
                release.copy(),
            ]

        else:
            factor = {
                "nominal": 1.,
                "half": 0.5,
                "fast": 1.5,
            }[name]

            sequence = [
                original.copy(),
                release.copy(),
                release.copy(),
                release.copy(),
            ]

            for block in sequence:
                block[:, 3:] *= factor

        result[name] = np.clip(
            np.stack(sequence), -1., 1.
        ).astype(np.float32)

    return result


def geometry(anchor, xyz):
    """Reconstruct bounds by translating estimated AABBs."""
    start = anchor["state"]["x"] * wm.SCALE

    bounds = (
        anchor["bounds"]
        + (xyz - start)[:, None, :]
    )

    i, j = anchor["target"], anchor["support"]

    lower, upper = bounds[:, 0], bounds[:, 1]

    overlap = np.maximum(
        0.,
        np.minimum(upper[i, :2], upper[j, :2])
        - np.maximum(lower[i, :2], lower[j, :2])
    )

    area = np.prod(
        np.maximum(upper[i, :2] - lower[i, :2], 1e-5)
    )

    fraction = float(
        np.clip(overlap.prod() / area, 0., 1.)
    )

    gap = float(lower[i, 2] - upper[j, 2])

    # Soft contact compatibility, not a physical
    # guarantee of stable support.
    compatibility = (
        fraction * np.exp(-abs(gap) / 0.010)
    )

    chain = anchor["chain"]

    disturbance = float(
        np.linalg.norm(
            xyz[chain] - start[chain],
            axis=-1
        ).mean() / 0.05
    )

    return {
        "compatibility": float(compatibility),
        "overlap": fraction,
        "gap_m": gap,
        "disturbance": disturbance,
    }


def learned_score(anchor, prediction):
    xyz = np.asarray(prediction["xyz"])
    p = np.asarray(prediction["p"])[anchor["target"]]

    g = geometry(anchor, xyz)

    score = (
        p[0] * g["compatibility"]
        - 2. * p[2]
        - 2. * g["disturbance"]
    )

    return float(score), g


def geometric_score(anchor, sequence):
    """Non-learned release-configuration comparator."""
    q = anchor["state"]["q"].copy()

    q_next = wm.command_update(q, sequence[0])

    xyz = (
        anchor["state"]["x"] * wm.SCALE
    ).copy()

    xyz[anchor["target"]] += (
        q_next[:3] - q[:3]
    )

    g = geometry(anchor, xyz)

    return g["compatibility"], g


def select(scores):
    best = max(scores, key=scores.get)

    if scores[best] - scores["nominal"] <= FALLBACK_MARGIN:
        return "nominal"

    return best


def physical_branch(seed, anchor, sequence):
    """Matched-prefix simulator rollout.

    Physical measurements never enter learned prediction
    or candidate selection.
    """
    env = make_env(seed)

    try:
        for action in anchor["prefix"]:
            _, _, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                raise RuntimeError(
                    "Prefix terminated prematurely"
                )

        assert (
            signature(env, image(env))
            == anchor["signature"]
        ), "Unmatched branch"

        def measure():
            return truth(
                env,
                anchor["mapping"],
                anchor["target"],
                anchor["support"],
            )

        assert measure() == anchor["initial_truth"]

        actions = np.concatenate([
            sequence.reshape(-1, 25),
            np.zeros(
                (SETTLE_STEPS, 25),
                dtype=np.float32
            ),
        ])

        contacts = []
        placements = []
        at_20 = None
        early_success = False

        for tick, action in enumerate(actions, 1):

            _, _, terminated, truncated, info = env.step(
                action
            )

            physical = measure()

            contacts.append(
                physical["intended_support"]
                and not physical["hand_contact"]
                and not physical["ground_contact"]
            )

            placements.append(int(info["placed"]))

            if tick == 20:
                at_20 = {
                    "truth": physical,
                    "placed": int(info["placed"]),
                }

            if terminated or truncated:
                early_success = bool(info["success"])

                if not early_success:
                    raise RuntimeError(
                        "Unexpected branch termination"
                    )

                break

        final = measure()

        # Keep a separate stable intended-support diagnostic.
        # Early termination can censor the settling window.
        settled_support = (
            bool(all(contacts[-SETTLE_STEPS:]))
            if len(contacts) >= 20 + SETTLE_STEPS
            else None
        )

        released_on_support = bool(
            final["intended_support"]
            and not final["hand_contact"]
            and not final["ground_contact"]
        )

        return {
            "at_20": at_20,
            "final_truth": final,
            "released_on_support": released_on_support,
            "settled_support": settled_support,
            "placed": int(info["placed"]),
            "count": int(info.get("count", 0)),
            "peak": max(placements),
            "early_success": early_success,
            "executed_steps": tick,
        }

    finally:
        env.close()


def evaluate_scene(seed, anchor, out):

    sequences = generate(anchor)

    # Detect exact duplicate raw sequences.
    names = list(sequences)
    duplicates = []

    for i, a in enumerate(names):
        for b in names[:i]:
            if np.array_equal(
                sequences[a], sequences[b]
            ):
                duplicates.append([a, b])

    predictions = {}
    scores = {
        "contactwm": {},
        "backbone": {},
        "geometry": {},
    }

    score_details = {}

    # Finish all predictions BEFORE executing branches.
    for name, sequence in sequences.items():

        full = imagine(
            anchor,
            sequence,
            "temporal_action_blind_2031"
        )

        base = imagine(
            anchor,
            sequence,
            "frozen_v1"
        )

        predictions[name] = {
            "contactwm": full,
            "backbone": base,
        }

        full_score, full_geom = learned_score(
            anchor, full["4"]
        )

        base_score, base_geom = learned_score(
            anchor, base["4"]
        )

        geom_score, geom = geometric_score(
            anchor, sequence
        )

        scores["contactwm"][name] = full_score
        scores["backbone"][name] = base_score
        scores["geometry"][name] = geom_score

        score_details[name] = {
            "contactwm": full_geom,
            "backbone": base_geom,
            "geometry": geom,
        }

    choices = {
        model: select(values)
        for model, values in scores.items()
    }

    choices["nominal"] = "nominal"

    branches = {}

    for name, sequence in sequences.items():

        print("[BRANCH]", seed, name, flush=True)

        branches[name] = physical_branch(
            seed, anchor, sequence
        )

        r = branches[name]

        print(
            "[RESULT]",
            "placed", r["placed"],
            "intended_support", r["released_on_support"],
            "settled", r["settled_support"],
            flush=True,
        )

    # Oracle defined retrospectively:
    # primary objective is actual stable box count.
    # Intended support breaks ties.
    choices["oracle"] = max(
        names,
        key=lambda name: (
            branches[name]["placed"],
            branches[name]["released_on_support"],
        )
    )

    print(
        "[CHOICES]", seed,
        choices,
        flush=True
    )

    print(
        "[SCORES]",
        {
            model: {
                n: round(v, 4)
                for n, v in values.items()
            }
            for model, values in scores.items()
        },
        flush=True,
    )

    return {
        "seed": seed,
        "step": anchor["step"],
        "target": anchor["target"],
        "support": anchor["support"],
        "chain": anchor["chain"],
        "initial_truth": anchor["initial_truth"],
        "mapping_error_m": anchor["mapping_error"].tolist(),
        "duplicates": duplicates,
        "actions": {
            n: a.tolist()
            for n, a in sequences.items()
        },
        "predictions": predictions,
        "scores": scores,
        "score_details": score_details,
        "choices": choices,
        "branches": branches,
    }


def summarize(records, attempted):

    print("\n========== PLACEMENT PLANNING SUMMARY ==========")
    print("Attempted scenes:", attempted)
    print("Eligible scenes:", len(records))

    if not records:
        return {
            "attempted": attempted,
            "eligible": 0
        }

    methods = (
        "nominal", "contactwm",
        "backbone", "geometry", "oracle"
    )

    baseline = np.array([
        r["branches"]["nominal"]["placed"]
        for r in records
    ])

    metrics = {}

    def evaluate(method, selection):
        selected = [
            r["branches"][selection(r)]
            for r in records
        ]

        placed = np.asarray([
            x["placed"] for x in selected
        ])

        support = [
            x["released_on_support"]
            for x in selected
        ]

        valid_settled = [
            x["settled_support"]
            for x in selected
            if x["settled_support"] is not None
        ]

        result = {
            "mean_placed": float(placed.mean()),
            "gain_over_nominal": float(
                (placed-baseline).mean()
            ),
            "wins": int((placed > baseline).sum()),
            "losses": int((placed < baseline).sum()),
            "intended_support_rate": float(
                np.mean(support)
            ),
            "settled_support_rate": (
                float(np.mean(valid_settled))
                if valid_settled else None
            ),
            "settled_observations": len(valid_settled),
            "choices": dict(Counter(
                selection(r) for r in records
            )),
        }

        print(method, json.dumps(result))
        return result

    for method in methods:
        metrics[method] = evaluate(
            method,
            lambda r, m=method: r["choices"][m]
        )

    fixed = {}

    for name in NAMES:
        fixed[name] = evaluate(
            "fixed_" + name,
            lambda r, n=name: n
        )

    random = {
        "mean_placed": float(np.mean([
            np.mean([
                b["placed"]
                for b in r["branches"].values()
            ])
            for r in records
        ])),
        "intended_support_rate": float(np.mean([
            np.mean([
                b["released_on_support"]
                for b in r["branches"].values()
            ])
            for r in records
        ])),
    }

    print("random", random)

    oracle = metrics["oracle"]
    best_fixed = max(
        fixed,
        key=lambda n: fixed[n]["mean_placed"]
    )

    print("Oracle wins:", oracle["wins"])
    print("Best fixed candidate:", best_fixed)

    print(
        "Oracle gain over best fixed:",
        oracle["mean_placed"]
        - fixed[best_fixed]["mean_placed"]
    )

    return {
        "attempted": attempted,
        "eligible": len(records),
        "metrics": metrics,
        "fixed": fixed,
        "random": random,
        "best_fixed": best_fixed,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes", type=int, default=12
    )

    parser.add_argument(
        "--out", type=Path, required=True
    )

    args = parser.parse_args()

    args.out.mkdir(
        parents=True, exist_ok=False
    )

    wm.load_components()

    joints = list(wm.CAL["joint_names"])

    assert joints[:3] == [
        "wrist_x", "wrist_y", "wrist_z"
    ]

    assert all(
        not name.startswith("wrist_")
        for name in joints[3:]
    )

    print("[PASS] Correct action partition")

    archive = json.loads(ARCHIVE.read_text())

    seeds = [
        int(row["scene_seed"])
        for row in archive["episodes"][:args.scenes]
    ]

    records = []
    attempted = []

    for seed in seeds:

        assert scene_split(seed) == "val"

        print("[CAPTURE]", seed, flush=True)

        with (
            args.out / f"{seed}_capture.log"
        ).open("w") as log:

            with contextlib.redirect_stdout(log):
                anchor, counts = capture_anchor(seed)

        attempted.append({
            "seed": seed,
            "eligible": anchor is not None,
            "counts": counts,
        })

        if anchor is None:
            print("[SKIP]", seed, counts)
        else:
            print(
                "[ANCHOR]", seed,
                "step", anchor["step"],
                "phase", anchor["phase"],
                "target", anchor["target"],
                "support", anchor["support"],
                flush=True,
            )

            save_anchor(
                args.out / f"{seed}_anchor.npz",
                anchor
            )

            records.append(
                evaluate_scene(
                    seed, anchor, args.out
                )
            )

        (args.out / "records.json").write_text(
            json.dumps(
                records, indent=2, allow_nan=False
            )
        )

        (args.out / "attempted.json").write_text(
            json.dumps(attempted, indent=2)
        )

    summary = summarize(
        records, len(attempted)
    )

    (args.out / "summary.json").write_text(
        json.dumps(
            summary, indent=2, allow_nan=False
        )
    )

    print("[SAVED]", args.out)


if __name__ == "__main__":
    main()
