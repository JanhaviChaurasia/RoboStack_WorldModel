"""Targeted pre-grasp counterfactual diagnostic.

Reuse failed grasp anchors from the previous experiment.
No model training or modification of the frozen controller.
Privileged measurements are exclusively offline diagnostics.
"""

import contextlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc.grasp_counterfactual import (
    make_env,
    image,
    signature,
    measure,
    outcome,
    phase_name,
)

SOURCE = Path(
    "experiments/contactwm_mpc/runs/"
    "grasp_20261208T170104Z"
)

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "pregrasp_" + datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")
)

OFFSETS = {
    "pause_control": (0, 0, 0),
    "x_plus_10": (10, 0, 0),
    "x_minus_10": (-10, 0, 0),
    "x_plus_20": (20, 0, 0),
    "x_minus_20": (-20, 0, 0),
    "y_plus_10": (0, 10, 0),
    "y_minus_10": (0, -10, 0),
    "y_plus_20": (0, 20, 0),
    "y_minus_20": (0, -20, 0),
    "z_plus_5": (0, 0, 5),
    "z_minus_5": (0, 0, -5),
}


def execute(env, actions):

    for action in actions.reshape(-1, 25):

        _, _, terminated, truncated, _ = env.step(
            action
        )

        if terminated or truncated:
            raise RuntimeError(
                "Unexpected termination"
            )


def locate_pregrasp(record, data):
    """Replay nominal agent and locate latest close onset."""

    seed = int(record["seed"])
    lift_step = int(record["step"])
    target = int(record["target"])

    prefix = data["prefix"]
    mapping = data["mapping"]

    assert len(prefix) == lift_step
    assert lift_step % 5 == 0

    agent = wm.StructuredOfficialAgent()
    agent.reset(episode_seed=seed)

    env = make_env(seed)
    core = agent.core

    latest = None
    prev_phase = None

    trace = []

    try:
        for step in range(0, lift_step, 5):

            frame = image(env)

            q_before = (
                core.q.copy()
                if getattr(core, "ready", False) else None
            )

            block = agent.step(frame)

            # Require exact original action replay.
            np.testing.assert_array_equal(
                block, prefix[step:step+5]
            )

            if core.ready and core.records:

                labels = core.records[-1]["labels"]

                phases = [
                    phase_name(label)
                    for label in labels
                ]

                for j, phase in enumerate(phases):

                    if (
                        phase == "close"
                        and prev_phase != "close"
                    ):

                        assert q_before is not None

                        latest = {
                            "step": step,
                            "close_step": step + j,
                            "q": q_before.copy(),
                            "label": str(labels[j]),
                            "signature": signature(
                                env, frame
                            ),
                            "initial": measure(
                                env, mapping, target
                            ),
                        }

                    prev_phase = phase

                trace.append({
                    "step": step,
                    "labels": list(labels),
                })

            execute(env, block)

        assert latest is not None

        assert (
            latest["close_step"] < lift_step
        )

        # Confirm that the closing phase corresponds
        # to the selected object whenever the label
        # exposes its object index.
        label = latest["label"]

        if label.startswith("object_"):
            label_target = int(
                label.split("/")[0]
                .removeprefix("object_")
            )

            assert label_target == target, (
                label, target
            )

        actual = measure(env, mapping, target)

        assert actual == record["initial_truth"], (
            "Lift state did not match previous run"
        )

        latest["original_lift_state"] = actual
        latest["trace"] = trace

        return latest

    finally:
        env.close()


def shift_actions(q0, offset_mm):
    """Five calibrated wrist actions; fingers unchanged."""

    q = q0.copy()
    desired = q.copy()

    desired[:3] += (
        np.asarray(offset_mm, dtype=float)
        / 1000.
    )

    desired = np.clip(
        desired, wm.low, wm.high
    )

    actions = []

    for _ in range(5):

        a = np.zeros(25, dtype=np.float32)

        a[:3] = np.clip(
            (desired[:3] - q[:3])
            / wm.scale[:3],
            -1., 1.,
        )

        actions.append(a)

        q = wm.command_update(
            q, a[None]
        )

    return np.stack(actions), q


def branch(record, data, anchor, name, offset):

    seed = int(record["seed"])
    target = int(record["target"])

    mapping = data["mapping"]
    prefix = data["prefix"]

    names = data["candidate_names"].tolist()

    lift = data["candidate_actions"][
        names.index("nominal")
    ].reshape(-1, 25)

    env = make_env(seed)

    try:
        # Restore identical physical prefix.
        execute(
            env,
            prefix[:anchor["step"]]
        )

        assert signature(
            env, image(env)
        ) == anchor["signature"]

        q = anchor["q"].copy()

        actual_offset = np.zeros(3)

        # Original is an exact replay.
        # All other branches receive equal
        # additional time before closure.
        if name != "original":

            shift, q_next = shift_actions(
                q, offset
            )

            execute(env, shift)

            actual_offset = (
                1000. * (q_next[:3] - q[:3])
            )

            q = q_next

        suffix = prefix[anchor["step"]:]

        # Reuse exact recorded closing commands.
        execute(env, suffix)

        q_lift = wm.command_update(
            q, suffix
        )

        initial = measure(
            env, mapping, target
        )

        if name == "original":
            assert initial == record["initial_truth"]

        execute(env, lift)

        end = measure(
            env, mapping, target
        )

        result = outcome(
            initial, end, target
        )

        if name == "original":

            reference = record[
                "branches"
            ]["nominal"]["20"]

            assert (
                result["lift_success"]
                == reference["lift_success"]
            )

            assert np.isclose(
                result["rise_m"],
                reference["rise_m"],
                atol=1e-7, rtol=0,
            )

        return {
            "requested_offset_mm": list(offset),
            "applied_offset_mm": actual_offset.tolist(),
            "lift_command_offset_mm": (
                1000. * (
                    q_lift[:3] - data["q"][:3]
                )
            ).tolist(),
            "prelift": initial,
            "result": result,
        }

    finally:
        env.close()


def main():

    OUT.mkdir(parents=True, exist_ok=False)

    wm.load_components()

    records = json.loads(
        (SOURCE / "records.json").read_text()
    )

    failures = [
        r for r in records
        if not r["controller_trace"]["20"][
            "lift_success"
        ]
    ]

    print(
        "[FAILED ANCHORS]",
        [(r["seed"], r["step"]) for r in failures],
        flush=True,
    )

    assert len(failures) == 3

    results = []

    for record in failures:

        seed = int(record["seed"])
        step = int(record["step"])

        print(
            "\n[CAPTURE PREGRASP]",
            seed, step,
            flush=True,
        )

        path = SOURCE / f"{seed}_{step}_anchor.npz"

        with np.load(path, allow_pickle=False) as saved:
            data = {
                k: saved[k]
                for k in saved.files
            }

        with (
            OUT / f"{seed}_{step}_replay.log"
        ).open("w") as log:

            with contextlib.redirect_stdout(log):

                anchor = locate_pregrasp(
                    record, data
                )

        print(
            "[PREGRASP]",
            "block", anchor["step"],
            "close", anchor["close_step"],
            "lift", step,
            "target", record["target"],
            "wrist_xyz_mm",
            (1000*anchor["q"][:3]).round(2),
            "actual_target_xyz_mm",
            (
                1000*np.asarray(
                    anchor["initial"]["xyz"]
                )[record["target"]]
            ).round(2),
            flush=True,
        )

        branches = {}

        candidates = {
            "original": (0, 0, 0),
            **OFFSETS,
        }

        for name, offset in candidates.items():

            result = branch(
                record, data, anchor,
                name, offset
            )

            branches[name] = result

            print(
                "[RESULT]", seed, step, name,
                "shift_mm",
                np.round(
                    result["applied_offset_mm"], 2
                ),
                "prelift_contacts",
                result["prelift"]["hand_parts"],
                "lift_contacts",
                result["result"]["hand_parts"],
                "rise_mm",
                round(
                    1000*result["result"]["rise_m"], 2
                ),
                "success",
                result["result"]["lift_success"],
                flush=True,
            )

        rescued_by = [
            name for name, row in branches.items()
            if row["result"]["lift_success"]
        ]

        print("[RESCUED BY]", rescued_by)

        results.append({
            "seed": seed,
            "lift_step": step,
            "pregrasp_step": anchor["step"],
            "target": record["target"],
            "rescued_by": rescued_by,
            "branches": branches,
        })

        (OUT / "records.json").write_text(
            json.dumps(
                results, indent=2, allow_nan=False
            )
        )

    summary = {
        "failed_anchors": len(results),

        "rescued_anchors": sum(
            bool(r["rescued_by"])
            for r in results
        ),

        "pause_control_rescues": sum(
            "pause_control" in r["rescued_by"]
            for r in results
        ),

        "offset_rescues": sum(
            any(
                name not in (
                    "original", "pause_control"
                )
                for name in r["rescued_by"]
            )
            for r in results
        ),

        "candidate_rescues": {
            name: sum(
                name in r["rescued_by"]
                for r in results
            )
            for name in OFFSETS
        },

        "scenes": [
            {
                "seed": r["seed"],
                "step": r["lift_step"],
                "rescued_by": r["rescued_by"],
            }
            for r in results
        ],
    }

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n========== PREGRASP SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
