"""Audited recovery-grasp counterfactual evaluation.

Separate physical, command, belief and RGB fingerprints.
Preserve all existing experimental evidence.
"""

import hashlib
import json
import contextlib
from pathlib import Path

import numpy as np

from assignment.training.planning import structured_agent as wm

from experiments.contactwm_mpc import recovery_grasp_options as exp
from experiments.contactwm_mpc import grasp_correction_eval as base

OLD = Path(
    "experiments/contactwm_mpc/runs/"
    "recovery_grasp_val24_v1"
)

OUT = Path(
    "experiments/contactwm_mpc/runs/"
    "recovery_grasp_val24_audited_v2"
)

OFFSET = 96
SCENES = 24


def digest(*values, canonical=True):

    h = hashlib.sha256()

    for value in values:

        a = np.array(value, copy=True, order="C")

        assert not a.dtype.hasobject

        if canonical and a.dtype.kind == "f":

            # Normalize signed zero only.
            # No rounding or tolerance.
            a[a == 0] = 0.

        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())

    return h.hexdigest()


def physical_digest(env):

    data = env.env.data

    values = [
        data.qpos,
        data.qvel,
        env.env.targets,
    ]

    for name in (
        "act",
        "ctrl",
        "time",
        "qacc_warmstart",
        "mocap_pos",
        "mocap_quat",
        "qfrc_applied",
        "xfrc_applied",
    ):

        if hasattr(data, name):
            values.append(getattr(data, name))

    return digest(*values)


def audited_run(seed, option):

    original_run = base.run_episode

    captured = None
    frames = []
    physics = []
    blocks = []
    raw_blocks = []
    actions = []
    raw_actions = []
    labels = []

    active_agent = None
    active_env = None

    def wrapped_run(seed_arg, variant):

        original_image = base.image
        original_step = wm.StructuredOfficialAgent.step
        original_action = wm.DeploymentPolicy.action
        original_select = wm.DeploymentPolicy.select

        def tapped_image(env):

            nonlocal active_env

            frame = original_image(env)

            active_env = env

            if captured is None:

                frames.append(
                    digest(frame, canonical=False)
                )

                physics.append(
                    physical_digest(env)
                )

            return frame

        def tapped_step(agent, frame, *args, **kwargs):

            nonlocal active_agent

            active_agent = agent

            result = original_step(
                agent, frame, *args, **kwargs
            )

            if captured is None:

                blocks.append(digest(result))

                raw_blocks.append(
                    digest(result, canonical=False)
                )

            return result

        def tapped_action(policy, detached, t):

            a, label = original_action(
                policy, detached, t
            )

            if captured is None:

                labels.append(str(label))

                actions.append(
                    digest(a) if a is not None else None
                )

                raw_actions.append(
                    digest(a, canonical=False)
                    if a is not None else None
                )

            return a, label

        def tapped_select(policy, detached):

            nonlocal captured

            result = original_select(
                policy, detached
            )

            if captured is not None or policy.done:
                return result

            step = int(detached.elapsed_steps)

            if policy.retries <= 0:
                return result

            if base.HORIZON - step < exp.MIN_REMAINING:
                return result

            assert isinstance(detached, wm.ImaginedEnv)
            assert active_agent is not None
            assert active_env is not None

            core = active_agent.core
            front = core.stream.filter

            belief = front.snapshot()

            belief_hashes = {
                k: digest(belief[k])
                for k in ("x", "p", "v", "size", "q")
            }

            belief_hashes.update({
                "history": digest(
                    np.stack(list(front.history))
                ),
                "ages": digest(front.ages),
                "visible": digest(front.visible),
                "core_state": digest(core.state),
                "core_q": digest(core.q),
            })

            captured = {
                "step": step,
                "object": int(policy.index),

                "frame_hashes": frames.copy(),

                "physics_hashes": physics.copy(),

                "physical_anchor": physical_digest(
                    active_env
                ),

                "command_blocks": blocks.copy(),

                "raw_command_blocks":
                    raw_blocks.copy(),

                "policy_actions": actions.copy(),

                "raw_policy_actions":
                    raw_actions.copy(),

                "policy_labels": labels.copy(),

                "belief_hashes": belief_hashes,
            }

            return result

        base.image = tapped_image
        wm.StructuredOfficialAgent.step = tapped_step
        wm.DeploymentPolicy.action = tapped_action
        wm.DeploymentPolicy.select = tapped_select

        try:

            return original_run(seed_arg, variant)

        finally:

            base.image = original_image

            wm.StructuredOfficialAgent.step = (
                original_step
            )

            wm.DeploymentPolicy.action = (
                original_action
            )

            wm.DeploymentPolicy.select = (
                original_select
            )

    base.run_episode = wrapped_run

    try:

        result = exp.run(seed, option)

        assert (
            (result["anchor"] is None)
            == (captured is None)
        ), "Instrumentation anchor mismatch"

        if captured is not None:

            assert (
                captured["step"]
                == result["anchor"]["step"]
            )

            assert (
                captured["object"]
                == result["anchor"]["object"]
            )

        result["audit"] = captured

        return result

    finally:

        base.run_episode = original_run


def compare(nominal, alternative):

    a = nominal["anchor"]
    b = alternative["anchor"]

    assert a is not None and b is not None

    # Original anchor fields must still match exactly.
    # The combined historical digest is replaced by
    # the independent checks below.
    aa = {
        k: v for k, v in a.items()
        if k != "prefix_sha256"
    }

    bb = {
        k: v for k, v in b.items()
        if k != "prefix_sha256"
    }

    assert aa == bb, "Original intervention state differs"

    x = nominal["audit"]
    y = alternative["audit"]

    strict_fields = (
        "step",
        "object",
        "physics_hashes",
        "physical_anchor",
        "command_blocks",
        "policy_actions",
        "policy_labels",
        "belief_hashes",
    )

    mismatches = []

    for field in strict_fields:

        equal = x[field] == y[field]

        print(
            "[MATCH]" if equal else "[MISMATCH]",
            field,
            flush=True,
        )

        if not equal:

            mismatches.append(field)

            if isinstance(x[field], list):

                print(
                    "  lengths:",
                    len(x[field]), len(y[field])
                )

                first = next(
                    (
                        i for i, (u, v) in enumerate(
                            zip(x[field], y[field])
                        )
                        if u != v
                    ),
                    None,
                )

                print("  first difference:", first)

            elif isinstance(x[field], dict):

                print(
                    "  differing keys:",
                    [
                        k for k in x[field]
                        if x[field][k] != y[field].get(k)
                    ]
                )

    assert len(x["frame_hashes"]) == len(y["frame_hashes"])

    different_frames = [
        i * 5
        for i, (u, v) in enumerate(
            zip(x["frame_hashes"], y["frame_hashes"])
        )
        if u != v
    ]

    report = {
        "strict_mismatches": mismatches,

        "different_rgb_frames":
            len(different_frames),

        "different_rgb_steps":
            different_frames,

        "raw_command_blocks_match": (
            x["raw_command_blocks"]
            == y["raw_command_blocks"]
        ),

        "raw_policy_actions_match": (
            x["raw_policy_actions"]
            == y["raw_policy_actions"]
        ),

        "original_combined_hash_match": (
            a["prefix_sha256"]
            == b["prefix_sha256"]
        ),
    }

    print("[AUDIT]", json.dumps(report), flush=True)

    assert not mismatches, (
        "Physical or belief matching failed",
        mismatches,
    )

    return report


def logged_run(seed, option):

    path = OUT / f"{seed}_{option}.json"

    if path.exists():

        result = base.read(path)

        assert result["seed"] == seed
        assert result["variant"] == option
        assert "audit" in result

        print("[RESUME]", seed, option)

        return result

    print("[RUN]", seed, option, flush=True)

    with (
        OUT / f"{seed}_{option}.log"
    ).open("w") as log:

        with contextlib.redirect_stdout(log):

            result = audited_run(seed, option)

    base.write(path, result)

    print(
        "[COMPLETE]", seed, option,
        "eligible", result["anchor"] is not None,
        "peak", result["max_placed"],
        "final", result["final_count"],
        flush=True,
    )

    return result


def check_nominal(row, expected):

    for k in base.REGRESSION_KEYS:

        assert row[k] == expected[k], (
            "Nominal regression mismatch",
            row["seed"], k,
            row[k], expected[k],
        )

    print("[PASS NOMINAL REGRESSION]", row["seed"])


def reuse_old(expected):

    seed = int(expected["scene_seed"])

    nominal_path = OLD / f"{seed}_nominal.json"

    if not nominal_path.exists():
        return None

    nominal = base.read(nominal_path)

    check_nominal(nominal, expected)

    row = {"nominal": nominal}

    for option in exp.OPTIONS:

        if option == "nominal":
            continue

        if nominal["anchor"] is None:

            row[option] = {
                **nominal,
                "variant": option,
                "fallback": True,
            }

            continue

        path = OLD / f"{seed}_{option}.json"

        if not path.exists():
            return None

        alternative = base.read(path)

        if alternative["anchor"] != nominal["anchor"]:
            return None

        row[option] = alternative

    row["matching_protocol"] = "original_exact"

    print("[REUSE VERIFIED SCENE]", seed)

    return row


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    wm.load_components()

    archive = base.read(base.ARCHIVE)

    assert archive["split"] == "val"
    assert archive["sample_seed"] == 0

    episodes = archive["episodes"][
        OFFSET:OFFSET + SCENES
    ]

    assert len(episodes) == SCENES

    protocol = {
        "offset": OFFSET,
        "scenes": SCENES,
        "seeds": [
            int(e["scene_seed"])
            for e in episodes
        ],
        "source": str(OLD),
        "normalization": "signed_zero_only",
        "original_script_sha256":
            hashlib.sha256(
                Path(exp.__file__).read_bytes()
            ).hexdigest(),
        "audit_script_sha256":
            hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
    }

    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():
        assert base.read(protocol_path) == protocol
    else:
        base.write(protocol_path, protocol)

    records = []

    for expected in episodes:

        seed = int(expected["scene_seed"])

        print("\n[SCENE]", seed, flush=True)

        old = reuse_old(expected)

        if old is not None:

            records.append(old)

        else:

            nominal = logged_run(seed, "nominal")

            check_nominal(nominal, expected)

            row = {
                "nominal": nominal,
                "matching_protocol":
                    "independent_physics_commands_belief",
            }

            for option in exp.OPTIONS:

                if option == "nominal":
                    continue

                if nominal["anchor"] is None:

                    row[option] = {
                        **nominal,
                        "variant": option,
                        "fallback": True,
                    }

                    continue

                alternative = logged_run(seed, option)

                report = compare(nominal, alternative)

                base.write(
                    OUT / f"{seed}_{option}_audit.json",
                    report,
                )

                print(
                    "[PASS MATCHED OPTION]",
                    seed, option, flush=True,
                )

                row[option] = alternative

            records.append(row)

        base.write(
            OUT / "records.json", records
        )

        base.write(
            OUT / "partial_summary.json",
            exp.summarize(records),
        )

    report = exp.summarize(records)

    report["matching_protocol_counts"] = {
        name: sum(
            r["matching_protocol"] == name
            for r in records
        )
        for name in (
            "original_exact",
            "independent_physics_commands_belief",
        )
    }

    base.write(OUT / "summary.json", report)

    print("\n========== AUDITED ORACLE SUMMARY ==========")

    print(json.dumps(report, indent=2))

    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
