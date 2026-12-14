"""Offline contact-transition planning diagnostic.

All candidate predictions use only the frozen agent's
observation-derived belief.

Simulator truth is used exclusively for offline evaluation.
"""

import argparse
import contextlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from assignment.training.planning import structured_agent as wm
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.signals import scene_split

from experiments.contactwm_mpc.lowering_counterfactual import (
    ARCHIVE, digest,
)

HORIZONS = (1, 2, 4)
BLOCKS = max(HORIZONS)
HORIZON = 1795

NAMES = ("nominal", "hold", "half", "fast", "delay")


def make_env(seed):
    task = TaskConfig(
        target_count=4,
        horizon=HORIZON,
        terminate_on_ground=False,
    )
    env = StackTaskEnv(task, seed)
    env.reset(("init", seed))
    env.env.resolution = 128
    return env


def image(env):
    return np.concatenate(list(env.env.render()), axis=1)


def truth(env, mapping, target, support):
    """Contact labels for offline evaluation only.

    Mode convention:
        0 = physically supported
        1 = hand contact without external support
        2 = neither hand contact nor support

    Also retain actual intended-support information.
    """
    physical = env.env.privileged()

    i = int(mapping[target])
    j = int(mapping[support])

    graph = np.asarray(
        physical["object_support"], dtype=bool
    )
    table = np.asarray(
        physical["object_table_support"], dtype=bool
    )
    ground = np.asarray(
        physical["object_ground_contacts"]
    ) > 0
    hand = np.asarray(
        physical["object_hand_contacts"]
    ) > 0

    assert graph.shape == (4, 4)

    supported = bool(
        graph[:, i].any() or table[i] or ground[i]
    )

    held = bool(hand[i] and not supported)
    mode = 0 if supported else 1 if held else 2

    return {
        "mode": mode,
        "hand_contact": bool(hand[i]),
        "ground_contact": bool(ground[i]),
        "table_support": bool(table[i]),
        "intended_support": bool(
            graph[j, i] and not ground[i]
        ),
        "any_object_support": bool(graph[:, i].any()),
        "xyz": np.asarray(
            physical["object_pose"]
        )[mapping, :3].tolist(),
    }


def signature(env, frame):
    return digest(
        frame,
        np.asarray(env.env.data.qpos),
        np.asarray(env.env.data.qvel),
        np.asarray(env.env.targets),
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

        if front.p[target, 1] < 0.5:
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
                    and (
                        tapped["phase"] == "release"
                        or (
                            len(labels) == 5
                            and all(
                                str(x) == "release"
                                for x in labels
                            )
                        )
                    )
                )

                if release_block:
                    counts["release_candidates"] += 1

                    q = tapped["state"]["q"]
                    q_next = wm.command_update(q, block)

                    # First six dimensions are treated as
                    # wrist DOFs; remaining 19 as fingers.
                    finger_motion = np.max(
                        np.abs(q_next[6:] - q[6:])
                    )

                    if finger_motion < 1e-5:
                        counts["release_without_motion"] += 1

                    elif (
                        mapping is not None
                        and tapped["step"] == step
                        and step <= HORIZON - 20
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


def generate(anchor):
    """Open-loop candidate sequences.

    First block retains the controller's wrist commands.
    Later blocks hold the wrist stationary and extend
    the release template.

    No future controller observations or simulator states
    are used to generate these sequences.
    """
    original = anchor["nominal"]
    result = {}

    for name in NAMES:
        sequence = []

        for t in range(BLOCKS):
            block = original.copy()

            if t > 0:
                block[:, :6] = 0.

            factor = {
                "nominal": 1.,
                "hold": 0.,
                "half": 0.5,
                "fast": 1.5,
                "delay": 0. if t == 0 else 1.,
            }[name]

            block[:, 6:] *= factor

            sequence.append(
                np.clip(block, -1., 1.)
            )

        result[name] = np.asarray(
            sequence, dtype=np.float32
        )

    return result


def imagine(anchor, sequence, model_name):
    """Recursive ContactWM rollout with no future RGB."""
    state = {
        k: v.copy()
        for k, v in anchor["state"].items()
    }

    history = anchor["history"].copy()
    ages = anchor["ages"].copy()
    predictions = {}

    for t, block in enumerate(sequence, 1):
        q_next = wm.command_update(state["q"], block)

        delta = (
            (q_next[:3] - state["q"][:3]) / wm.SCALE
        ).astype(np.float32)

        nx, np_ = wm.transition(
            model_name,
            state["x"][None],
            state["p"][None],
            state["v"][None],
            state["size"][None],
            state["q"][None],
            block[None],
            delta[None],
            history[None],
        )

        x = nx[0].copy()
        p = wm.normalize_prob(np_[0])

        state["v"] = x - state["x"]
        state["x"] = x
        state["p"] = p
        state["q"] = q_next

        # Imagined states contain no new RGB associations.
        ages += 1

        local = np.concatenate([
            state["x"],
            state["p"],
            state["v"],
            state["size"],
            np.zeros((4, 1)),
            np.minimum(ages[:, None], 40) / 40.,
        ], axis=-1)

        global_features = np.concatenate([
            state["q"],
            block.reshape(125),
        ])

        token = np.concatenate([
            local,
            np.repeat(global_features[None], 4, axis=0),
        ], axis=-1).astype(np.float32)

        assert token.shape == (4, 164)

        history = np.concatenate([
            history[1:], token[None]
        ], axis=0)

        assert np.isfinite(x).all()
        assert np.isfinite(p).all()
        assert np.allclose(p.sum(-1), 1., atol=1e-5)

        if t in HORIZONS:
            predictions[str(t)] = {
                "xyz": (wm.SCALE * x).tolist(),
                "p": p.tolist(),
                "q": q_next.tolist(),
            }

    return predictions


def run_branch(seed, anchor, sequence):
    """Replay common prefix and execute fixed candidate.

    No agent calls after the counterfactual fork.
    """
    env = make_env(seed)

    try:
        for action in anchor["prefix"]:
            _, _, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                raise RuntimeError(
                    "Premature termination during prefix"
                )

        # Require exactly matched starting conditions.
        actual_signature = signature(env, image(env))

        if actual_signature != anchor["signature"]:
            raise RuntimeError(
                "Counterfactual prefix restoration mismatch"
            )

        initial = truth(
            env, anchor["mapping"],
            anchor["target"], anchor["support"],
        )

        assert initial == anchor["initial_truth"]

        outcomes = {}
        ended = False

        for t, block in enumerate(sequence, 1):
            for action in block:
                _, _, terminated, truncated, info = env.step(
                    action
                )

                if terminated or truncated:
                    ended = True
                    break

            if ended:
                break

            if t in HORIZONS:
                outcomes[str(t)] = truth(
                    env, anchor["mapping"],
                    anchor["target"], anchor["support"],
                )

        return outcomes

    finally:
        env.close()


def save_anchor(path, anchor):
    np.savez_compressed(
        path,
        **anchor["state"],
        history=anchor["history"],
        ages=anchor["ages"],
        visible=anchor["visible"],
        nominal=anchor["nominal"],
        prefix=anchor["prefix"],
        mapping=anchor["mapping"],
        bounds=anchor["bounds"],
    )


def evaluate(records):
    """Compare aggregate contact prediction and selection.

    Mode utility:
        supported = +1
        held = 0
        unsupported = -2

    Intended stack support and ground support are
    separately reported.
    """
    utility = np.array([1., 0., -2.])
    report = {}

    for h in map(str, HORIZONS):
        complete = [
            r for r in records
            if all(h in r["branches"][n] for n in NAMES)
        ]

        if not complete:
            print("[NO COMPLETE HORIZON]", h)
            continue

        print(
            f"\n========== HORIZON {int(h)*5} ACTIONS =========="
        )

        metrics = {}
        headroom = []
        informative = 0

        fixed = {
            n: [] for n in NAMES
        }

        stats = {
            n: {
                "brier": [],
                "accuracy": [],
                "tv": [],
                "selected_utility": [],
                "selected_support": [],
                "selected_ground": [],
                "choices": Counter(),
                "pair_correct": 0.,
                "pairs": 0,
            }
            for n in ("contactwm", "backbone", "persistence")
        }

        for r in complete:
            target = r["target"]

            labels = np.array([
                r["branches"][n][h]["mode"]
                for n in NAMES
            ], dtype=int)

            actual_u = utility[labels]

            for i, name in enumerate(NAMES):
                fixed[name].append(float(actual_u[i]))

            informative += int(np.ptp(actual_u) > 0)

            headroom.append(
                float(actual_u.max() - actual_u[0])
            )

            true_p = np.eye(3)[labels]

            model_predictions = {
                model: np.asarray([
                    r["predictions"][model][n][h]["p"][target]
                    for n in NAMES
                ])
                for model in ("contactwm", "backbone")
            }

            model_predictions["persistence"] = np.repeat(
                np.asarray(r["initial_p"])[target][None],
                len(NAMES),
                axis=0,
            )

            print(
                f"\n[SCENE {r['seed']}]",
                "true_modes", labels.tolist(),
            )

            for model, p in model_predictions.items():
                d = stats[model]
                score = p @ utility

                # Nominal is first: exact ties prefer nominal.
                choice = int(np.argmax(score))

                d["brier"].extend(
                    ((p - true_p)**2).sum(-1).tolist()
                )

                d["accuracy"].extend(
                    (p.argmax(-1) == labels).tolist()
                )

                d["tv"].extend(
                    (0.5*np.abs(p[1:] - p[0]).sum(-1)).tolist()
                )

                d["selected_utility"].append(
                    float(actual_u[choice])
                )

                outcome = r["branches"][NAMES[choice]][h]

                d["selected_support"].append(
                    outcome["intended_support"]
                )
                d["selected_ground"].append(
                    outcome["ground_contact"]
                )
                d["choices"][NAMES[choice]] += 1

                for a, b in itertools.combinations(
                    range(len(NAMES)), 2
                ):
                    td = actual_u[a] - actual_u[b]
                    pd = score[a] - score[b]

                    if td == 0:
                        continue

                    d["pairs"] += 1

                    d["pair_correct"] += (
                        0.5 if abs(pd) <= 1e-5
                        else float(np.sign(pd) == np.sign(td))
                    )

                print(
                    model,
                    "P(supported)", p[:, 0].round(3),
                    "P(held)", p[:, 1].round(3),
                    "P(free)", p[:, 2].round(3),
                    "choice", NAMES[choice],
                )

        fixed_mean = {
            n: float(np.mean(v))
            for n, v in fixed.items()
        }

        for model, d in stats.items():
            metrics[model] = {
                "brier": float(np.mean(d["brier"])),
                "mode_accuracy": float(np.mean(d["accuracy"])),
                "mean_action_tv": float(np.mean(d["tv"])),
                "pairwise_accuracy": (
                    d["pair_correct"] / d["pairs"]
                    if d["pairs"] else None
                ),
                "informative_pairs": d["pairs"],
                "selected_utility": float(np.mean(
                    d["selected_utility"]
                )),
                "intended_support_rate": float(np.mean(
                    d["selected_support"]
                )),
                "ground_contact_rate": float(np.mean(
                    d["selected_ground"]
                )),
                "choices": dict(d["choices"]),
            }

        result = {
            "scenes": len(complete),
            "informative_scenes": informative,
            "oracle_gain_over_nominal": float(
                np.mean(headroom)
            ),
            "fixed_action_utility": fixed_mean,
            "models": metrics,
        }

        report[h] = result

        print("\n[HORIZON SUMMARY]")
        print(json.dumps(result, indent=2))

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    wm.load_components()

    print(
        "[CALIBRATED JOINT ORDER]",
        list(enumerate(wm.CAL["joint_names"])),
        flush=True,
    )

    archive = json.loads(ARCHIVE.read_text())
    assert archive["split"] == "val"

    seeds = [
        int(row["scene_seed"])
        for row in archive["episodes"][:args.scenes]
    ]

    records = []

    for seed in seeds:
        assert scene_split(seed) == "val"

        print("[CAPTURE]", seed, flush=True)

        with (out / f"{seed}_capture.log").open("w") as log:
            with contextlib.redirect_stdout(log):
                anchor, counts = capture_anchor(seed)

        if anchor is None:
            print("[NO ELIGIBLE RELEASE]", seed, counts)
            continue

        target = anchor["target"]

        print(
            "[ANCHOR]", seed,
            "step", anchor["step"],
            "phase", anchor["phase"],
            "labels", anchor["labels"],
            "target", target,
            "support", anchor["support"],
            "initial_true_mode", anchor["initial_truth"]["mode"],
            "estimated_mode", anchor["state"]["p"][target],
            flush=True,
        )

        save_anchor(
            out / f"{seed}_anchor.npz", anchor
        )

        candidates = generate(anchor)

        # Predict ALL candidates before measuring branches.
        predictions = {
            "contactwm": {
                name: imagine(
                    anchor, sequence,
                    "temporal_action_blind_2031"
                )
                for name, sequence in candidates.items()
            },
            "backbone": {
                name: imagine(
                    anchor, sequence, "frozen_v1"
                )
                for name, sequence in candidates.items()
            },
        }

        branches = {}

        for name, sequence in candidates.items():
            print("[BRANCH]", seed, name, flush=True)

            branches[name] = run_branch(
                seed, anchor, sequence
            )

            print(
                "[MATCHED]",
                {
                    h: {
                        "mode": v["mode"],
                        "intended_support": v["intended_support"],
                        "ground": v["ground_contact"],
                    }
                    for h, v in branches[name].items()
                },
                flush=True,
            )

        record = {
            "seed": seed,
            "step": anchor["step"],
            "target": target,
            "support": anchor["support"],
            "initial_p": anchor["state"]["p"].tolist(),
            "initial_truth": anchor["initial_truth"],
            "mapping_error_m": anchor["mapping_error"].tolist(),
            "candidate_actions": {
                n: a.tolist() for n, a in candidates.items()
            },
            "predictions": predictions,
            "branches": branches,
        }

        records.append(record)

        (out / "records.json").write_text(
            json.dumps(records, indent=2, allow_nan=False)
        )

    report = evaluate(records)

    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print("[SAVED]", out)


if __name__ == "__main__":
    main()
