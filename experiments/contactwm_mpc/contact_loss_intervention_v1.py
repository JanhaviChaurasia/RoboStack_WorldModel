"""Matched short-horizon contact-loss intervention.

Replay recorded training transport trajectories.
Branch before physical contact loss.
Change horizontal gain for exactly one five-tick block.

No learning.
No privileged information used by the policy.
No validation or reserved trajectory access.
"""

import contextlib
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.contactwm_mpc import (
    transport_block_exploration_v1 as collector,
    grasp_correction_eval as base,
)

wm = collector.wm

ROOT = Path("experiments/contactwm_mpc/runs")

SOURCE = ROOT / "transport_block_exploration32_v1"

OUT = ROOT / "contact_loss_intervention_v1"

PREFLIGHT = (
    ROOT / "transport_dynamics_preflight_v1"
    / "summary.json"
)

OPTIONS = {
    "reference": None,
    "slow": .70,
    "nominal_gain": 1.,
    "faster": 1.60,
}

SEED = 2026121004
CONTROL_SCENES = 6


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(data, indent=2)
    )

    temporary.replace(path)


def digest(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def contact(label, obj):

    return bool(np.any(
        np.asarray(
            label["object_hand_contacts"]
        )[obj] > 0
    ))


def get_boundaries(episode, entry):

    a = episode["boundaries"][
        entry["start_boundary_index"]
    ]

    b = episode["boundaries"][
        entry["end_boundary_index"]
    ]

    assert b["step"] == a["step"] + 5

    return a, b


def build_plan():

    index = read(
        SOURCE / "aligned_block_index.json"
    )

    preflight = read(PREFLIGHT)

    assert digest(
        SOURCE / "aligned_block_index.json"
    ) == preflight["index_sha256"]

    protocol = index["protocol"]

    train = set(protocol["training_seeds"])
    val = set(protocol["validation_seeds"])

    reserved = set(read(
        ROOT / "hierarchical_transitions96_v1"
        / "protocol.json"
    )["reserved_seeds"])

    assert len(train) == 24
    assert not train & val
    assert not train & reserved

    files = {}
    records = []

    for entry in index["transitions"]:

        if entry["partition"] != "train":
            continue

        seed = int(entry["seed"])

        assert seed in train

        filename = entry["file"]

        assert Path(filename).name == filename

        if filename not in files:

            path = SOURCE / filename

            assert digest(path) == (
                preflight[
                    "dataset_file_hashes"
                ][filename]
            )

            files[filename] = read(path)

        episode = files[filename][entry["option"]]

        a, b = get_boundaries(
            episode, entry
        )

        obj = int(entry["target"])

        records.append({
            **entry,

            "contact0":
                contact(a["physical_label"], obj),

            "contact1":
                contact(b["physical_label"], obj),
        })

    assert len(records) == 968

    lookup = {
        (
            r["seed"],
            r["option"],
            r["start_tick"],
        ): r
        for r in records
    }

    events = [
        r for r in records
        if r["contact0"] and not r["contact1"]
    ]

    assert len(events) == 6

    loss_seeds = {
        r["seed"] for r in events
    }

    selected = {}

    def add(row, reason):

        key = (
            row["seed"],
            row["option"],
            row["start_tick"],
        )

        if key not in selected:

            selected[key] = {
                **row,
                "reasons": [],
            }

        selected[key]["reasons"].append(reason)

    for row in events:

        add(row, "contact_loss_block")

        key = (
            row["seed"],
            row["option"],
            row["start_tick"] - 5,
        )

        previous = lookup.get(key)

        if (
            previous is not None

            and previous["contact0"]

            and previous["contact1"]

            and previous["target"] == row["target"]
        ):

            add(
                previous,
                "one_block_before_contact_loss"
            )

    # Controls are selected without looking at
    # the eventual full-episode stacking score.
    controls = defaultdict(list)

    for row in records:

        if (
            row["seed"] not in loss_seeds

            and row["option"] == "nominal"

            and row["contact0"]

            and row["contact1"]

            and not row["matched_first_block"]
        ):

            controls[row["seed"]].append(row)

    rng = np.random.default_rng(SEED)

    control_seeds = rng.choice(
        sorted(controls),
        size=min(CONTROL_SCENES, len(controls)),
        replace=False,
    )

    for seed in control_seeds:

        candidates = sorted(
            controls[int(seed)],
            key=lambda r: r["start_tick"],
        )

        row = candidates[
            int(rng.integers(len(candidates)))
        ]

        add(row, "retained_contact_control")

    plan = list(selected.values())

    # Determine whether contact was already
    # absent at the beginning of transport.
    entry_contact = defaultdict(Counter)

    for row in records:

        if row["matched_first_block"]:

            entry_contact[row["option"]][
                "contact_present"
                if row["contact0"]
                else "contact_absent"
            ] += 1

    print("\n========== TRANSPORT ENTRY AUDIT ==========")

    print(json.dumps({
        "entry_contact": {
            k: dict(v)
            for k, v in entry_contact.items()
        },

        "contact_loss_transitions":
            len(events),

        "independent_contact_loss_scenes":
            len(loss_seeds),

        "loss_scenes":
            sorted(loss_seeds),

        "planned_anchors":
            len(plan),

        "planned_full_episodes":
            len(plan) * len(OPTIONS),

        "anchor_reasons": dict(Counter(
            reason
            for r in plan
            for reason in r["reasons"]
        )),
    }, indent=2))

    return plan, files


def run_branch(entry, source_episode, option):

    seed = int(entry["seed"])

    target = int(entry["target"])

    anchor_tick = int(entry["start_tick"])

    assert anchor_tick % 5 == 0

    original_action = wm.DeploymentPolicy.action
    original_step = wm.StructuredOfficialAgent.step
    original_make_env = base.make_env

    source_actions = {
        int(r["step"]): r
        for r in source_episode["intervention"]
    }

    source_start, source_end = get_boundaries(
        source_episode, entry
    )

    assert anchor_tick in source_actions

    source_gain = float(
        source_actions[anchor_tick]["gain"]
    )

    pulse_gain = (
        source_gain
        if option == "reference"
        else OPTIONS[option]
    )

    active_env = None
    active_agent = None

    ticks = 0

    anchor_seen = False

    expected_actions = {}
    verified_actions = set()

    observations = {}

    modified_pulse_ticks = 0
    pulse_ticks = 0

    prefix_replayed = 0

    def snapshot():

        front = active_agent.core.stream.filter

        b = front.snapshot()

        return {
            **b,

            "history": np.stack(
                list(front.history)
            ),

            "ages": np.asarray(front.ages),

            "visible": np.asarray(front.visible),
        }

    def physical():

        label = collector.physical_labels(
            active_env
        )

        assert label is not None

        return label

    def record_physical(tick):

        label = physical()

        pose = np.asarray(
            label["object_pose"]
        )

        observations[int(tick)] = {
            "contact": contact(label, target),

            "xyz_m":
                pose[target, :3].tolist(),

            "physical_label": label,
        }

    def tapped_make_env(*args, **kwargs):

        nonlocal active_env

        env = original_make_env(
            *args, **kwargs
        )

        active_env = env

        original_env_step = env.step

        def tapped_env_step(action, *a, **kw):

            nonlocal ticks

            actual = np.asarray(action)

            assert actual.shape == (25,)
            assert np.isfinite(actual).all()

            if ticks in expected_actions:

                np.testing.assert_array_equal(
                    actual,
                    expected_actions[ticks],

                    err_msg=(
                        f"Executed action mismatch "
                        f"{seed} {option} {ticks}"
                    ),
                )

                verified_actions.add(ticks)

            result = original_env_step(
                action, *a, **kw
            )

            ticks += 1

            # Record every physical tick around
            # the intervention, including transient
            # contact loss within a five-tick block.
            if (
                anchor_seen

                and anchor_tick < ticks

                <= anchor_tick + 20
            ):

                record_physical(ticks)

            return result

        env.step = tapped_env_step

        return env

    def tapped_step(agent, *args, **kwargs):

        nonlocal active_agent

        active_agent = agent

        return original_step(
            agent, *args, **kwargs
        )

    def tapped_action(policy, detached, t):

        nonlocal anchor_seen
        nonlocal prefix_replayed
        nonlocal modified_pulse_ticks
        nonlocal pulse_ticks

        action, label = original_action(
            policy, detached, t
        )

        t = int(t)

        phase = collector.phase_of(label)

        same_transport = (
            phase == "transport"

            and action is not None

            and int(policy.index) == target
        )

        if t == anchor_tick:

            assert same_transport, (
                "Source transport phase not reproduced",
                seed, option, t, phase,
            )

            assert not anchor_seen

            assert t == ticks

            assert active_agent.core.t == t

            belief = snapshot()

            # Exact recorded observation-derived
            # belief and interaction history.
            for key, expected in (
                source_start["belief"].items()
            ):

                np.testing.assert_array_equal(
                    belief[key],
                    np.asarray(expected),

                    err_msg=(
                        f"Anchor belief mismatch "
                        f"{seed} {option} {key}"
                    ),
                )

            actual_physics = physical()

            expected_physics = (
                source_start["physical_label"]
            )

            assert set(actual_physics) == (
                set(expected_physics)
            )

            for key in actual_physics:

                np.testing.assert_array_equal(
                    actual_physics[key],
                    expected_physics[key],

                    err_msg=(
                        f"Physical anchor mismatch "
                        f"{seed} {option} {key}"
                    ),
                )

            assert contact(
                actual_physics, target
            )

            anchor_seen = True

            record_physical(t)

            print(
                "[PASS MATCHED ANCHOR]",
                seed, entry["option"],
                option, t,
                flush=True,
            )

        source_record = source_actions.get(t)

        # Reproduce the recorded actions for every
        # logged transport tick before branching.
        #
        # The reference branch reproduces the entire
        # source intervention schedule.
        replay = (
            source_record is not None

            and (
                t < anchor_tick
                or option == "reference"
            )
        )

        if replay:

            assert same_transport

            np.testing.assert_array_equal(
                action,
                source_record["nominal_action"],

                err_msg=(
                    f"Source nominal action mismatch "
                    f"{seed} {option} {t}"
                ),
            )

            gain = float(source_record["gain"])

            modified = (
                action if gain == 1.

                else collector.residual_action(
                    action, gain
                )
            )

            np.testing.assert_array_equal(
                modified,
                source_record["executed_candidate"],
            )

            if t < anchor_tick:
                prefix_replayed += 1

        elif (
            anchor_seen

            and same_transport

            and anchor_tick <= t < anchor_tick + 5
        ):

            # The only intentional difference
            # between matched branches.
            modified = (
                action if pulse_gain == 1.

                else collector.residual_action(
                    action, pulse_gain
                )
            )

        elif (
            anchor_seen

            and same_transport

            and source_record is not None

            and t >= anchor_tick + 5
        ):

            # Restore the original time-indexed
            # gain schedule, not the original
            # actions: retain closed-loop feedback.
            gain = float(source_record["gain"])

            modified = (
                action if gain == 1.

                else collector.residual_action(
                    action, gain
                )
            )

        else:

            return action, label

        np.testing.assert_array_equal(
            np.asarray(modified)[2:],
            np.asarray(action)[2:],
        )

        if anchor_tick <= t < anchor_tick + 5:

            pulse_ticks += 1

            modified_pulse_ticks += int(
                not np.array_equal(
                    modified, action
                )
            )

        assert t not in expected_actions

        expected_actions[t] = (
            np.asarray(modified).copy()
        )

        return modified, label

    wm.DeploymentPolicy.action = tapped_action
    wm.StructuredOfficialAgent.step = tapped_step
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

        base.make_env = original_make_env

    assert anchor_seen

    assert set(expected_actions) == verified_actions

    assert prefix_replayed == sum(
        tick < anchor_tick
        for tick in source_actions
    )

    assert anchor_tick + 5 in observations

    first = observations[anchor_tick]

    endpoint = observations[anchor_tick + 5]

    future = observations.get(anchor_tick + 20)

    if option == "reference":

        expected = source_end["physical_label"]

        # Check reproduction of the recorded
        # physical successor, not just its label.
        np.testing.assert_allclose(
            endpoint[
                "physical_label"
            ]["object_pose"],

            expected["object_pose"],

            atol=1e-8,
            rtol=0,
        )

        np.testing.assert_array_equal(
            endpoint[
                "physical_label"
            ]["object_hand_contacts"],

            expected["object_hand_contacts"],
        )

        for key in base.REGRESSION_KEYS:

            assert result[key] == (
                source_episode[key]
            ), (
                "Reference episode mismatch",
                seed, key,
                result[key],
                source_episode[key],
            )

        print(
            "[PASS SOURCE REPLAY]",
            seed,
            entry["option"],
            anchor_tick,
        )

    displacement = (
        np.asarray(endpoint["xyz_m"])
        - np.asarray(first["xyz_m"])
    )

    contact_trace = {
        str(t-anchor_tick): row["contact"]
        for t, row in observations.items()
    }

    output = {
        "option": option,

        "source_gain": source_gain,

        "pulse_gain": pulse_gain,

        "pulse_ticks": pulse_ticks,

        "modified_pulse_ticks":
            modified_pulse_ticks,

        "verified_actions":
            len(verified_actions),

        "prefix_replayed_actions":
            prefix_replayed,

        "contact_at_5":
            endpoint["contact"],

        "contact_at_20":
            None if future is None
            else future["contact"],

        "continuous_contact_first_5":
            all(
                row["contact"]
                for t, row in observations.items()
                if t <= anchor_tick+5
            ),

        "contact_trace": contact_trace,

        "object_displacement_mm":
            (1000.*displacement).tolist(),

        "max_placed":
            int(result["max_placed"]),

        "final_count":
            int(result["final_count"]),

        "steps":
            int(result["steps"]),

        "physical_observations":
            observations,
    }

    print(
        "[BRANCH]",
        seed,
        entry["option"],
        anchor_tick,
        option,
        "contact5", output["contact_at_5"],
        "contact20", output["contact_at_20"],
        "peak", output["max_placed"],
        "final", output["final_count"],
        flush=True,
    )

    return output


def summarize(groups):

    loss = []
    early = []
    controls = []

    for group in groups:

        entry = group["entry"]

        if "contact_loss_block" in entry["reasons"]:

            loss.append(group)

        if (
            "one_block_before_contact_loss"
            in entry["reasons"]
        ):

            early.append(group)

        if (
            "retained_contact_control"
            in entry["reasons"]
        ):

            controls.append(group)

    def report(subset):

        rescued5 = 0
        rescued20 = 0

        informative5 = 0

        harmful5 = 0

        rescued_seeds = set()

        for group in subset:

            branches = group["branches"]

            reference = branches["reference"]

            alternatives = [
                row
                for name, row in branches.items()
                if name != "reference"
            ]

            outcomes = [
                row["contact_at_5"]
                for row in branches.values()
            ]

            informative5 += int(
                len(set(outcomes)) > 1
            )

            rescue = (
                not reference["contact_at_5"]

                and any(
                    row["continuous_contact_first_5"]
                    for row in alternatives
                )
            )

            rescued5 += int(rescue)

            if rescue:

                rescued_seeds.add(
                    group["entry"]["seed"]
                )

            rescued20 += int(
                reference["contact_at_20"] is False

                and any(
                    row["contact_at_20"] is True
                    for row in alternatives
                )
            )

            harmful5 += int(
                reference["contact_at_5"]

                and any(
                    not row["contact_at_5"]
                    for row in alternatives
                )
            )

        methods = {}

        for name in OPTIONS:

            rows = [
                g["branches"][name]
                for g in subset
            ]

            if not rows:
                continue

            known20 = [
                r["contact_at_20"]
                for r in rows
                if r["contact_at_20"] is not None
            ]

            methods[name] = {
                "contact_at_5_rate":
                    float(np.mean([
                        r["contact_at_5"]
                        for r in rows
                    ])),

                "continuous_contact_first_5_rate":
                    float(np.mean([
                        r["continuous_contact_first_5"]
                        for r in rows
                    ])),

                "contact_at_20_rate":
                    float(np.mean(known20))
                    if known20 else None,

                "contact_at_20_available":
                    len(known20),

                "mean_peak":
                    float(np.mean([
                        r["max_placed"]
                        for r in rows
                    ])),

                "mean_final":
                    float(np.mean([
                        r["final_count"]
                        for r in rows
                    ])),
            }

        return {
            "anchors": len(subset),

            "independent_scenes":
                len({
                    g["entry"]["seed"]
                    for g in subset
                }),

            "informative_contact_outcomes_at_5":
                informative5,

            "contact_loss_rescued_at_5":
                rescued5,

            "independent_rescued_scenes":
                len(rescued_seeds),

            "contact_absence_avoided_at_20":
                rescued20,

            "harmful_alternatives_at_5":
                harmful5,

            "methods": methods,
        }

    return {
        "loss_blocks": report(loss),

        "earlier_blocks": report(early),

        "retained_contact_controls":
            report(controls),

        "policy_training_authorized": False,
    }


def main():

    plan, files = build_plan()

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    protocol = {
        "plan": plan,

        "options": OPTIONS,

        "seed": SEED,

        "pulse_ticks": 5,

        "observation_ticks": 20,

        "script_sha256": digest(__file__),

        "collector_sha256":
            digest(collector.__file__),

        "training_only": True,

        "validation_files_opened": 0,

        "reserved_files_opened": 0,
    }

    path = OUT / "protocol.json"

    if path.exists():

        assert read(path) == protocol

    else:

        write(path, protocol)

    wm.load_components()

    groups = []

    for i, entry in enumerate(plan):

        seed = entry["seed"]

        source_option = entry["option"]

        tick = entry["start_tick"]

        name = f"{seed}_{source_option}_{tick}"

        path = OUT / f"{name}.json"

        print(
            "\n[ANCHOR GROUP]",
            i+1, "/", len(plan),
            name,
            entry["reasons"],
            flush=True,
        )

        if path.exists():

            group = read(path)

            assert group["entry"] == entry

            assert set(group["branches"]) == (
                set(OPTIONS)
            )

            groups.append(group)

            print("[RESUME]", name)

            continue

        episode = files[
            entry["file"]
        ][source_option]

        group = {
            "entry": entry,
            "branches": {},
        }

        # Reference ALWAYS executes first.
        # A failed replay halts the whole run.
        for option in OPTIONS:

            log_path = OUT / (
                f"{name}_{option}.log"
            )

            with log_path.open("w") as log:

                with contextlib.redirect_stdout(log):

                    row = run_branch(
                        entry,
                        episode,
                        option,
                    )

            group["branches"][option] = row

            print(
                "[RESULT]",
                name,
                option,

                "gain", row["pulse_gain"],

                "contact5", row["contact_at_5"],

                "contact20", row["contact_at_20"],

                "peak", row["max_placed"],

                "final", row["final_count"],

                flush=True,
            )

        write(path, group)

        groups.append(group)

        write(
            OUT / "partial_summary.json",
            summarize(groups),
        )

    summary = summarize(groups)

    summary["completed_anchors"] = len(groups)

    summary["planned_anchors"] = len(plan)

    summary["validation_files_opened"] = 0

    summary["reserved_files_opened"] = 0

    print(
        "\n========== CONTACT LOSS CONTROLLABILITY =========="
    )

    print(json.dumps(
        summary, indent=2
    ))

    write(
        OUT / "summary.json",
        summary,
    )

    print("[PASS] All reference replays reproduced")
    print("[PASS] Matched physical and belief anchors")
    print("[PASS] Executed action verification")
    print("[PASS] Validation and reserved data unopened")
    print("[SAVED]", OUT)


if __name__ == "__main__":
    main()
