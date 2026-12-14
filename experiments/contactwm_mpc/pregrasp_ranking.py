"""Frozen ContactWM pre-grasp counterfactual ranking.

Reuse physical outcomes from the completed oracle experiment.
Replay original prefixes only to reconstruct visual belief.

Recorded closing/lifting commands are diagnostic templates,
not a deployable candidate generator.
"""

import contextlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc.pregrasp_oracle import (
    SOURCE,
    OFFSETS,
    locate_pregrasp,
    shift_actions,
)

PHYSICAL = Path(
    "experiments/contactwm_mpc/runs/"
    "pregrasp_20261208T184404Z"
)

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "pregrasp_ranking_" + datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")
)

MARGIN = 0.05


def capture_belief(record, data, expected_step):
    """Capture posterior before the controller selects actions."""

    captured = {}

    original_make = wm.FrozenAgent.make_environment

    def tapped(agent):

        detached = original_make(agent)

        if getattr(agent, "initializing", False):
            return detached

        if int(agent.t) != expected_step:
            return detached

        front = agent.stream.filter

        captured.update({
            **front.snapshot(),
            "history": np.stack(
                list(front.history)
            ).copy(),
            "ages": front.ages.copy(),
            "visible": front.visible.copy(),
        })

        return detached

    wm.FrozenAgent.make_environment = tapped

    try:
        anchor = locate_pregrasp(record, data)
    finally:
        wm.FrozenAgent.make_environment = original_make

    assert anchor["step"] == expected_step
    assert captured, "Pre-grasp belief capture failed"

    np.testing.assert_allclose(
        captured["q"],
        anchor["q"],
        atol=1e-6,
        rtol=0,
    )

    assert captured["history"].shape == (8, 4, 164)

    return captured, anchor


def candidate_sequences(data, anchor):

    q = anchor["q"].copy()

    close = data["prefix"][
        anchor["step"]:
    ].copy()

    names = data["candidate_names"].tolist()

    lift = data["candidate_actions"][
        names.index("nominal")
    ].reshape(-1, 25)

    assert len(close) % 5 == 0
    assert len(lift) == 20

    result = {}

    result["original"] = {
        "actions": np.concatenate(
            [close, lift], axis=0
        ),
        "prelift_blocks": len(close) // 5,
    }

    for name, offset in OFFSETS.items():

        shift, q_next = shift_actions(q, offset)

        result[name] = {
            "actions": np.concatenate(
                [shift, close, lift], axis=0
            ),
            "prelift_blocks": (
                len(shift) + len(close)
            ) // 5,
        }

    return result


def imagine(belief, candidate, method):
    """Pure learned rollout: no images or simulator state."""

    x = belief["x"].copy()
    p = belief["p"].copy()
    v = belief["v"].copy()
    size = belief["size"].copy()
    q = belief["q"].copy()

    history = belief["history"].copy()
    ages = belief["ages"].copy()

    actions = candidate["actions"].reshape(
        -1, 5, 25
    )

    trajectory = [{
        "xyz": x.copy() * wm.SCALE,
        "p": p.copy(),
        "q": q.copy(),
    }]

    for block in actions:

        q_next = wm.command_update(q, block)

        delta = (
            (q_next[:3] - q[:3]) / wm.SCALE
        ).astype(np.float32)

        if method == "rigid":

            next_p = p.copy()

            next_x = (
                x + p[:, 1, None] * delta[None]
            ).astype(np.float32)

        else:

            nx, np_ = wm.transition(
                method,
                x[None],
                p[None],
                v[None],
                size[None],
                q[None],
                block[None],
                delta[None],
                history[None],
            )

            next_x = nx[0].copy()

            next_p = wm.normalize_prob(
                np_[0].copy()
            )

        v = next_x - x
        x = next_x
        p = next_p
        q = q_next

        # No hypothetical future camera measurements.
        ages += 1

        local = np.concatenate(
            [
                x, p, v, size,
                np.zeros((4, 1)),
                np.minimum(
                    ages[:, None], 40
                ) / 40.,
            ],
            axis=-1,
        )

        global_features = np.concatenate(
            [q, block.reshape(125)]
        )

        token = np.concatenate(
            [
                local,
                np.repeat(
                    global_features[None],
                    4,
                    axis=0,
                ),
            ],
            axis=-1,
        ).astype(np.float32)

        assert token.shape == (4, 164)

        history = np.concatenate(
            [history[1:], token[None]],
            axis=0,
        )

        trajectory.append({
            "xyz": x.copy() * wm.SCALE,
            "p": p.copy(),
            "q": q.copy(),
        })

    assert np.isfinite(x).all()
    assert np.isfinite(p).all()

    return trajectory


def score(trajectory, candidate, target):

    before = trajectory[
        candidate["prelift_blocks"]
    ]

    after = trajectory[-1]

    rise = float(
        after["xyz"][target, 2]
        - before["xyz"][target, 2]
    )

    others = [
        i for i in range(4)
        if i != target
    ]

    disturbance = float(
        np.linalg.norm(
            after["xyz"][others]
            - before["xyz"][others],
            axis=-1,
        ).mean()
    )

    p_held = float(after["p"][target, 1])

    utility = (
        p_held
        * np.clip(rise / 0.020, 0., 1.)
        - 0.25 * disturbance / 0.020
    )

    return {
        "score": float(utility),
        "prelift_held": float(
            before["p"][target, 1]
        ),
        "final_held": p_held,
        "rise_mm": 1000. * rise,
        "disturbance_mm": 1000. * disturbance,
        "final_xyz": after["xyz"].tolist(),
    }


def ranking_accuracy(scores, truth, names):

    correct = 0.
    pairs = 0

    for i, a in enumerate(names):
        for b in names[:i]:

            td = int(truth[a]) - int(truth[b])

            if td == 0:
                continue

            pd = (
                scores[a]["score"]
                - scores[b]["score"]
            )

            correct += (
                0.5 if abs(pd) <= 1e-5
                else float(
                    np.sign(pd) == np.sign(td)
                )
            )

            pairs += 1

    return correct, pairs


def evaluate(record, physical):

    seed = int(record["seed"])
    step = int(record["step"])
    target = int(record["target"])

    path = SOURCE / f"{seed}_{step}_anchor.npz"

    with np.load(path, allow_pickle=False) as saved:
        data = {
            k: saved[k]
            for k in saved.files
        }

    with (
        OUT / f"{seed}_{step}_capture.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            belief, anchor = capture_belief(
                record,
                data,
                physical["pregrasp_step"],
            )

    candidates = candidate_sequences(data, anchor)

    assert set(candidates) == set(
        physical["branches"]
    )

    # Verify that the generated candidate commands
    # agree with the physical experiment.
    for name, candidate in candidates.items():

        if name == "original":
            continue

        q = wm.command_update(
            anchor["q"],
            candidate["actions"][:5],
        )

        np.testing.assert_allclose(
            1000. * (q[:3] - anchor["q"][:3]),
            physical["branches"][name][
                "applied_offset_mm"
            ],
            atol=1e-5,
            rtol=0,
        )

    methods = {
        "contactwm": "temporal_action_blind_2031",
        "backbone": "frozen_v1",
        "rigid": "rigid",
    }

    scores = {}

    for model, method in methods.items():

        scores[model] = {}

        for name, candidate in candidates.items():

            trajectory = imagine(
                belief, candidate, method
            )

            scores[model][name] = score(
                trajectory, candidate, target
            )

    # Decisions are made without accessing outcomes.
    choices = {}

    equal_duration = [
        n for n in candidates
        if n != "original"
    ]

    for model, values in scores.items():

        best = max(
            values,
            key=lambda n: values[n]["score"],
        )

        matched_best = max(
            equal_duration,
            key=lambda n: values[n]["score"],
        )

        choices[model] = {
            "raw": best,
            "guarded": (
                best
                if (
                    values[best]["score"]
                    - values["original"]["score"]
                ) > MARGIN
                else "original"
            ),
            "equal_duration": matched_best,
        }

    # Physical outcomes are used exclusively below.
    truth = {
        name: row["result"]["lift_success"]
        for name, row in physical["branches"].items()
    }

    rankings = {}

    print(
        "\n========== PREGRASP",
        seed, step, "=========="
    )

    print(
        "Initial estimated mode:",
        belief["p"][target].round(4)
    )

    print(
        f"{'Candidate':18s}"
        f"{'ContactWM':>12s}"
        f"{'Backbone':>12s}"
        f"{'Rigid':>12s}"
        f"{'True':>8s}"
    )

    for name in candidates:

        print(
            f"{name:18s}"
            f"{scores['contactwm'][name]['score']:12.4f}"
            f"{scores['backbone'][name]['score']:12.4f}"
            f"{scores['rigid'][name]['score']:12.4f}"
            f"{str(truth[name]):>8s}"
        )

    for model, values in scores.items():

        c, n = ranking_accuracy(
            values, truth, equal_duration
        )

        rankings[model] = {
            "correct": c,
            "pairs": n,
        }

        print(
            "[CHOICE]", model,
            {
                k: {
                    "action": name,
                    "success": truth[name],
                }
                for k, name in choices[model].items()
            }
        )

    np.savez_compressed(
        OUT / f"{seed}_{step}_belief.npz",
        **belief,
        target=np.asarray(target),
        candidate_names=np.asarray(
            list(candidates)
        ),
    )

    for name, candidate in candidates.items():

        np.save(
            OUT / f"{seed}_{step}_{name}_actions.npy",
            candidate["actions"],
        )

    return {
        "seed": seed,
        "step": step,
        "target": target,
        "scores": scores,
        "truth": truth,
        "choices": choices,
        "ranking": rankings,
    }


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    wm.load_components()

    records = json.loads(
        (SOURCE / "records.json").read_text()
    )

    physical = json.loads(
        (PHYSICAL / "records.json").read_text()
    )

    lookup = {
        (r["seed"], r["step"]): r
        for r in records
    }

    results = []

    for row in physical:

        key = (row["seed"], row["lift_step"])

        results.append(
            evaluate(lookup[key], row)
        )

    summary = {}

    print("\n========== RANKING SUMMARY ==========")

    for method in (
        "contactwm", "backbone", "rigid"
    ):

        correct = sum(
            r["ranking"][method]["correct"]
            for r in results
        )

        pairs = sum(
            r["ranking"][method]["pairs"]
            for r in results
        )

        summary[method] = {
            "pairwise_accuracy": (
                correct / pairs if pairs else None
            ),
            "informative_pairs": pairs,

            **{
                mode + "_rescues": sum(
                    bool(
                        r["truth"][
                            r["choices"][method][mode]
                        ]
                    )
                    for r in results
                )
                for mode in (
                    "raw", "guarded",
                    "equal_duration",
                )
            },
        }

        print(method, summary[method])

    fixed = {
        name: sum(
            bool(r["truth"][name])
            for r in results
        )
        for name in results[0]["truth"]
    }

    oracle = sum(
        any(r["truth"].values())
        for r in results
    )

    summary["fixed_rescues"] = fixed
    summary["oracle_rescues"] = oracle

    print("Fixed rescues:", fixed)
    print("Oracle rescues:", oracle)

    (OUT / "records.json").write_text(
        json.dumps(
            results, indent=2, allow_nan=False
        )
    )

    (OUT / "summary.json").write_text(
        json.dumps(
            summary, indent=2, allow_nan=False
        )
    )

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
