"""Offline paired-action diagnostic for the frozen ContactWM.

The simulator is used exclusively for experimental outcome measurement.
Candidate generation and learned ranking use only the observation-derived
belief and the nominal controller's commands.

One intervention per episode, during a complete lowering action block.
"""

import argparse
import contextlib
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from assignment.training.planning import structured_agent as wm
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.data.signals import scene_split

ROOT = Path("experiments/contactwm_mpc")

ARCHIVE = Path(
    "experiments/official_structured_frozen/"
    "20261129T030408Z/official_method/"
    "df-smwm-c1-sigma04.policy.df.plannerstructured_frozen."
    "val-t4.wm-smwm-c3-model.seed100000-n300-h1795.json"
)

HORIZON = 1795
SHIFT_M = 0.010
TIE_M = 0.001

OFFSETS = {
    "nominal": (0., 0.),
    "x_plus": (SHIFT_M, 0.),
    "x_minus": (-SHIFT_M, 0.),
    "y_plus": (0., SHIFT_M),
    "y_minus": (0., -SHIFT_M),
}


def digest(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def make_candidate(q, nominal, offset):
    """Ramp a small XY offset over five raw commands.

    Respect calibrated command scales and clipping.
    Leave all other wrist/finger commands unchanged.
    """
    q_nom = q.copy()
    q_alt = q.copy()
    result = []

    for j, action in enumerate(nominal):
        q_nom = wm.command_update(q_nom, action[None])

        desired = q_nom[:2] + np.asarray(offset) * (
            (j + 1) / len(nominal)
        )

        desired = np.clip(
            desired, wm.low[:2], wm.high[:2]
        )

        a = action.copy()
        a[:2] = np.clip(
            (desired - q_alt[:2]) / wm.scale[:2],
            -1., 1.
        )
        q_alt = wm.command_update(q_alt, a[None])
        result.append(a)

    return np.asarray(result, dtype=np.float32)


def candidates(q, nominal):
    result = {"nominal": nominal.copy()}

    for name, offset in OFFSETS.items():
        if name == "nominal":
            continue

        block = make_candidate(q, nominal, offset)

        if any(
            np.allclose(block, old, atol=1e-7, rtol=0)
            for old in result.values()
        ):
            continue

        result[name] = block

    return result


def predict(snapshot, blocks):
    """Actual frozen ContactWM, batched across candidates."""
    b = snapshot["state"]
    n = len(blocks)

    def repeat(a):
        a = np.asarray(a)
        return np.repeat(a[None], n, axis=0)

    q_next = np.stack([
        wm.command_update(b["q"], block)
        for block in blocks
    ])

    delta = (
        (q_next[:, :3] - b["q"][None, :3])
        / wm.SCALE
    ).astype(np.float32)

    x, p = wm.transition(
        "temporal_action_blind_2031",
        repeat(b["x"]),
        repeat(b["p"]),
        repeat(b["v"]),
        repeat(b["size"]),
        repeat(b["q"]),
        blocks,
        delta,
        repeat(snapshot["history"]),
    )

    assert x.shape == (n, 4, 3)
    assert p.shape == (n, 4, 3)
    assert np.isfinite(x).all()
    assert np.isfinite(p).all()
    assert np.allclose(p.sum(-1), 1., atol=1e-5)

    # Position is normalized by SCALE in ContactWM.
    # Convert back to meters for physical scoring.
    return x * wm.SCALE, p, q_next


def kinematic_predict(snapshot, q_next):
    """Non-learned rigid hand-following comparator."""
    b = snapshot["state"]

    x = np.repeat(
        snapshot["xyz"][None], len(q_next), axis=0
    )

    held = b["p"][:, 1] >= 0.5
    delta = q_next[:, :3] - b["q"][None, :3]

    x[:, held, :] += delta[:, None, :]

    return x


def physical_cost(x, start, target, support, chain):
    """Lower is better. All terms are in meters.

    Primary objective: horizontal center alignment.
    Secondary objective: protect the existing stack.

    Deliberately simple, fixed before observing outcomes.
    """
    alignment = np.linalg.norm(
        x[target, :2] - x[support, :2]
    )

    disturbance = np.linalg.norm(
        x[chain] - start[chain], axis=-1
    ).mean()

    return float(alignment + 2.0 * disturbance)


def choose(costs):
    best = min(costs, key=costs.get)

    # Conservative fallback for very small predicted gains.
    if costs["nominal"] - costs[best] <= TIE_M:
        return "nominal"

    return best


def true_positions(env):
    """Offline measurement only; never supplied to predictor."""
    physical = env.env.privileged()
    return np.asarray(
        physical["object_pose"], dtype=float
    )[:, :3].copy()


def run_episode(seed, variant, out, reference=None):
    agent = wm.StructuredOfficialAgent()
    agent.reset(episode_seed=seed)
    core = agent.core

    task = TaskConfig(
        target_count=4,
        horizon=HORIZON,
        terminate_on_ground=False,
    )

    env = StackTaskEnv(task, seed)
    env.reset(("init", seed))
    env.env.resolution = 128

    mapping = None
    mapping_error = None
    anchor = None
    decision = None
    tapped_snapshot = None
    physical_end = None

    prefix = hashlib.sha256()
    peak = 0
    stage_steps = []
    success = False
    info = {}

    original_make = core.make_environment

    def tapped_make():
        """Capture belief before controller action generation."""
        nonlocal tapped_snapshot

        detached = original_make()

        if anchor is not None:
            return detached

        if getattr(core, "initializing", False):
            return detached

        if not hasattr(core, "policy"):
            return detached

        if str(core.policy.phase) != "lower":
            return detached

        front = core.stream.filter
        target = getattr(core.policy, "index", None)

        if target is None:
            return detached

        target = int(target)

        if not 0 <= target < 4:
            return detached

        chain = list(
            map(int, wm.base_score(core, 31)["object_indices"])
        )

        if not chain or target in chain:
            return detached

        if front.p[target, 1] < 0.5:
            return detached

        tapped_snapshot = {
            "step": int(core.t),
            "state": front.snapshot(),
            "history": np.stack(list(front.history)).copy(),
            "xyz": core.physical["object_pose"][:, :3].copy(),
            "target": target,
            "support": chain[-1],
            "chain": chain,
        }

        return detached

    # Instance-local instrumentation; no frozen source modification.
    core.make_environment = tapped_make

    try:
        for step in range(HORIZON):

            if step % 5 == 0:
                frame = np.concatenate(
                    list(env.env.render()), axis=1
                )

                tapped_snapshot = None
                block = agent.step(frame)

                # Establish evaluation-only object correspondence
                # at initialization, before any manipulation.
                if mapping is None and core.ready:
                    estimated = core.physical[
                        "object_pose"
                    ][:, :3]

                    truth = true_positions(env)

                    distances = np.linalg.norm(
                        estimated[:, None, :] - truth[None],
                        axis=-1,
                    )

                    rows, cols = linear_sum_assignment(
                        distances
                    )
                    assert np.array_equal(rows, np.arange(4))
                    mapping = cols
                    mapping_error = distances[
                        rows, cols
                    ].tolist()

                snap = tapped_snapshot

                eligible = (
                    anchor is None
                    and snap is not None
                    and mapping is not None
                    and str(core.policy.phase) == "lower"
                    and int(core.policy.index) == snap["target"]
                    and snap["step"] == step
                    and step <= HORIZON - 125
                )

                if eligible:
                    proposed = candidates(
                        snap["state"]["q"], block
                    )

                    if len(proposed) < 3:
                        eligible = False

                if eligible:
                    names = list(proposed)
                    blocks = np.stack(
                        [proposed[name] for name in names]
                    )

                    # Every prediction starts from exactly
                    # the same observation-derived belief.
                    pred_x, pred_p, q_next = predict(
                        snap, blocks
                    )

                    rigid_x = kinematic_predict(snap, q_next)

                    target = snap["target"]
                    support = snap["support"]
                    chain = snap["chain"]

                    def score_predictions(positions):
                        return {
                            name: physical_cost(
                                positions[i],
                                snap["xyz"],
                                target, support, chain,
                            )
                            for i, name in enumerate(names)
                        }

                    learned_cost = score_predictions(pred_x)
                    rigid_cost = score_predictions(rigid_x)

                    # Selectors above have no simulator truth.
                    # Everything below measures offline outcomes.
                    truth_start = true_positions(env)[mapping]

                    signature = digest(
                        frame,
                        env.env.data.qpos,
                        env.env.data.qvel,
                        truth_start,
                        snap["history"],
                        snap["state"]["x"],
                        snap["state"]["p"],
                        snap["state"]["q"],
                        blocks,
                    )

                    anchor = {
                        "step": step,
                        "target": target,
                        "support": support,
                        "chain": chain,
                        "names": names,
                        "signature": signature,
                        "prefix_sha256": prefix.hexdigest(),
                        "mapping_error_m": mapping_error,
                        "anchor_error_m": np.linalg.norm(
                            snap["xyz"] - truth_start,
                            axis=-1
                        ).tolist(),
                        "wm_cost": learned_cost,
                        "rigid_cost": rigid_cost,
                        "wm_choice": choose(learned_cost),
                        "rigid_choice": choose(rigid_cost),
                        "predicted_positions_m": pred_x.tolist(),
                        "predicted_contact": pred_p.tolist(),
                        "effective_wrist_delta_m": (
                            q_next[:, :3]
                            - snap["state"]["q"][None, :3]
                        ).tolist(),
                    }

                    if reference is not None:
                        for key in (
                            "step", "target", "support",
                            "chain", "names", "signature",
                            "prefix_sha256",
                        ):
                            if anchor[key] != reference[key]:
                                raise RuntimeError(
                                    f"Unmatched anchor: {key}"
                                )

                    if variant not in proposed:
                        raise RuntimeError(
                            f"Unavailable variant: {variant}"
                        )

                    if variant == "nominal":
                        np.savez_compressed(
                            out / f"scene_{seed}_anchor.npz",
                            **snap["state"],
                            history=snap["history"],
                            xyz=snap["xyz"],
                            actions=blocks,
                            names=np.asarray(names),
                            predicted_x=pred_x,
                            predicted_p=pred_p,
                        )

                    index = names.index(variant)

                    if variant != "nominal":
                        block = proposed[variant].copy()

                        # Critical: correct the agent's command
                        # bookkeeping to match actual execution.
                        core.q = q_next[index].copy()
                        core.pending = block.copy()

                    assert np.allclose(
                        core.q, q_next[index],
                        atol=1e-7, rtol=0
                    )

                    decision = {
                        "truth_start": truth_start,
                        "target": target,
                        "support": support,
                        "chain": chain,
                    }

                prefix.update(block.tobytes())

            _, _, terminated, truncated, info = env.step(
                block[step % 5]
            )

            while len(stage_steps) < info["placed"]:
                stage_steps.append(step + 1)

            peak = max(peak, int(info["placed"]))

            if anchor is not None:
                relative = step + 1 - anchor["step"]

                if relative == 5:
                    actual = true_positions(env)[mapping]

                    physical_end = {
                        "cost": physical_cost(
                            actual,
                            decision["truth_start"],
                            decision["target"],
                            decision["support"],
                            decision["chain"],
                        ),
                        "xyz_m": actual.tolist(),
                    }

                if relative == 120:
                    physical_end["placed_after_120"] = int(
                        info["placed"]
                    )
                    physical_end["count_after_120"] = int(
                        info.get("count", 0)
                    )

            if terminated or truncated:
                success = bool(info["success"])
                break

        if anchor is not None and physical_end is None:
            raise RuntimeError("Incomplete counterfactual block")

        if reference is not None and anchor is None:
            raise RuntimeError("Branch failed to reach anchor")

        return {
            "seed": seed,
            "variant": variant,
            "anchor": anchor,
            "physical_end": physical_end,
            "max_placed": peak,
            "final_count": int(info.get("count", 0)),
            "success": success,
            "steps": step + 1,
            "stage_steps": stage_steps,
        }

    finally:
        env.close()


def logged_run(seed, variant, out, reference=None):
    print(f"[RUN] {seed} {variant}", flush=True)

    with (out / f"{seed}_{variant}.log").open("w") as log:
        with contextlib.redirect_stdout(log):
            result = run_episode(
                seed, variant, out, reference
            )

    path = out / f"{seed}_{variant}.json"
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    print(
        f"[COMPLETE] {seed} {variant}"
        f" anchor={result['anchor'] is not None}"
        f" peak={result['max_placed']}"
        f" final={result['final_count']}",
        flush=True,
    )

    return result


def pairwise(predicted, actual):
    correct = 0.
    total = 0

    for a, b in itertools.combinations(actual, 2):
        true_delta = actual[a] - actual[b]

        if abs(true_delta) <= TIE_M:
            continue

        pred_delta = predicted[a] - predicted[b]

        if abs(pred_delta) <= TIE_M:
            correct += 0.5
        else:
            correct += float(
                np.sign(pred_delta) == np.sign(true_delta)
            )

        total += 1

    return correct, total


def summarize(records):
    rows = []

    for row in records:
        nominal = row["nominal"]
        anchor = nominal["anchor"]
        outcomes = row["outcomes"]

        if anchor is None:
            continue

        actual = {
            name: value["physical_end"]["cost"]
            for name, value in outcomes.items()
        }

        oracle = min(actual, key=actual.get)

        wm_choice = anchor["wm_choice"]
        rigid_choice = anchor["rigid_choice"]

        wm_correct, pairs = pairwise(
            anchor["wm_cost"], actual
        )
        rigid_correct, _ = pairwise(
            anchor["rigid_cost"], actual
        )

        choices = {
            "nominal": "nominal",
            "contactwm": wm_choice,
            "kinematic": rigid_choice,
            "short_horizon_oracle": oracle,
            "episode_oracle": max(
                outcomes,
                key=lambda n: (
                    outcomes[n]["max_placed"],
                    outcomes[n]["final_count"],
                ),
            ),
        }

        immediate = {
            method: 1000 * actual[name]
            for method, name in choices.items()
        }
        immediate["random"] = 1000 * float(
            np.mean(list(actual.values()))
        )

        peak = {
            method: outcomes[name]["max_placed"]
            for method, name in choices.items()
        }
        peak["random"] = float(np.mean([
            r["max_placed"] for r in outcomes.values()
        ]))

        final = {
            method: outcomes[name]["final_count"]
            for method, name in choices.items()
        }
        final["random"] = float(np.mean([
            r["final_count"] for r in outcomes.values()
        ]))

        rows.append({
            "seed": nominal["seed"],
            "choices": choices,
            "cost_mm": immediate,
            "peak": peak,
            "final": final,
            "pairs": pairs,
            "wm_correct": wm_correct,
            "rigid_correct": rigid_correct,
        })

    print("\n========== COUNTERFACTUAL SUMMARY ==========")
    print("Total scenes:", len(records))
    print("Eligible scenes:", len(rows))

    if not rows:
        return {"eligible": 0, "rows": []}

    pairs = sum(r["pairs"] for r in rows)

    ranking = {
        "informative_pairs": pairs,
        "contactwm_accuracy": (
            sum(r["wm_correct"] for r in rows) / pairs
            if pairs else None
        ),
        "kinematic_accuracy": (
            sum(r["rigid_correct"] for r in rows) / pairs
            if pairs else None
        ),
    }

    print("Ranking:", ranking)

    methods = list(rows[0]["cost_mm"])
    metrics = {}

    for method in methods:
        metrics[method] = {
            "mean_cost_mm": float(np.mean([
                r["cost_mm"][method] for r in rows
            ])),
            "mean_peak": float(np.mean([
                r["peak"][method] for r in rows
            ])),
            "mean_final": float(np.mean([
                r["final"][method] for r in rows
            ])),
        }

        print(
            f"{method:23s}"
            f" cost={metrics[method]['mean_cost_mm']:.3f}mm"
            f" peak={metrics[method]['mean_peak']:.3f}"
            f" final={metrics[method]['mean_final']:.3f}"
        )

    for r in rows:
        print(
            "[SELECTION]",
            r["seed"],
            r["choices"],
            "actual_cost_mm",
            {
                k: round(v, 2)
                for k, v in r["cost_mm"].items()
            },
        )

    # Include scenes without an eligible decision when
    # calculating development-episode performance.
    all_scene = {}

    for method in methods:
        values = {
            r["seed"]: (r["peak"][method], r["final"][method])
            for r in rows
        }

        scores = [
            values.get(
                r["nominal"]["seed"],
                (
                    r["nominal"]["max_placed"],
                    r["nominal"]["final_count"],
                )
            )
            for r in records
        ]

        all_scene[method] = {
            "mean_peak": float(np.mean([s[0] for s in scores])),
            "mean_final": float(np.mean([s[1] for s in scores])),
        }

    print("\nAll-scene performance:", all_scene)

    return {
        "eligible": len(rows),
        "ranking": ranking,
        "eligible_metrics": metrics,
        "all_scene_metrics": all_scene,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    archived = json.loads(ARCHIVE.read_text())
    assert archived["sample_seed"] == 0
    assert archived["split"] == "val"

    episodes = archived["episodes"][:args.scenes]
    records = []

    for expected in episodes:
        seed = int(expected["scene_seed"])
        assert scene_split(seed) == "val"

        nominal = logged_run(seed, "nominal", out)

        # Preserve and reproduce the established baseline.
        for key in (
            "max_placed", "final_count", "steps",
            "success", "stage_steps",
        ):
            if nominal[key] != expected[key]:
                raise RuntimeError(
                    f"Nominal regression failed: {seed} {key}: "
                    f"{nominal[key]} != {expected[key]}"
                )

        print(f"[PASS NOMINAL REGRESSION] {seed}")

        outcomes = {"nominal": nominal}
        anchor = nominal["anchor"]

        if anchor is not None:
            print(
                "[ANCHOR]",
                seed,
                "step", anchor["step"],
                "target", anchor["target"],
                "support", anchor["support"],
                "candidates", anchor["names"],
                "ContactWM", anchor["wm_choice"],
                "kinematic", anchor["rigid_choice"],
            )

            for name in anchor["names"]:
                if name == "nominal":
                    continue

                outcomes[name] = logged_run(
                    seed, name, out, anchor
                )
                print(f"[PASS MATCHED BRANCH] {seed} {name}")

        records.append({
            "nominal": nominal,
            "outcomes": outcomes,
        })

        # Preserve completed experimental records.
        (out / "records.json").write_text(
            json.dumps(records, indent=2, allow_nan=False)
        )

    report = summarize(records)

    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )

    print("[SAVED]", out)


if __name__ == "__main__":
    main()
