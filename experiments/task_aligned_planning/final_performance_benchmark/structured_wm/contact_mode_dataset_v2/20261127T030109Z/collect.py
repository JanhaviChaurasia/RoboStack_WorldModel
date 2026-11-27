import contextlib
import hashlib
import json
import traceback
from pathlib import Path
from collections import Counter

import numpy as np

from experiments.box_supervisor import physical_control as pc
from assignment.training.data.scripted import ScriptedStackPolicy

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REPO = Path.cwd()

OLD = ROOT / "full_stack_dataset_v1" / "20261127T003320Z"

STRIDE = 5
PILOT_SCENES = 8
TRAIN_SCENES = 24
VAL_SCENES = 8

VARIANTS = (
    "suppressed_closure",
    "lift_opening",
    "transport_opening",
    "lowering_perturbation",
)

PHYSICAL_KEYS = (
    "object_pose",
    "object_velocity",
    "object_bounds",
    "object_contacts",
    "object_table_contacts",
    "object_ground_contacts",
    "object_hand_contacts",
    "object_hand_normal_force",
    "object_support",
    "object_table_support",
)

PROTECTED = [
    OLD / "collect.py",
    OLD / "episodes.json",
    REPO / "assignment/training/data/scripted.py",
    REPO / "experiments/box_supervisor/physical_control.py",
    REPO / "checkpoints/jepa/smwm-c3/model.pt",
    REPO / "checkpoints/policy/df-smwm-c1-sigma04/policy.pt",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def save_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(
        data, indent=2, default=json_default
    ))
    temp.replace(path)


hashes = {p: sha(p) for p in PROTECTED}

assert pc.ScriptedStackPolicy is ScriptedStackPolicy

old_rows = json.loads(
    (OLD / "episodes.json").read_text()
)

old_scenes = {
    int(row["scene"]) for row in old_rows
}

# All repeatedly used structured-WM development scenes.
excluded = old_scenes | {
    77895, 76187, 70053, 78960,
    73032, 71226, 75053, 72514,
    72160, 71917, 71653, 73945,
}

rng = np.random.default_rng(628027)

pool = [
    s for s in range(80000, 90000)
    if s not in excluded
]

scenes = rng.choice(
    pool,
    size=TRAIN_SCENES + VAL_SCENES,
    replace=False,
).tolist()

train = scenes[:TRAIN_SCENES]
validation = scenes[TRAIN_SCENES:]

assert not set(train) & set(validation)
assert not set(scenes) & excluded
assert len(set(scenes)) == len(scenes)

save_json(OUT / "protocol.json", {
    "training_scenes": train,
    "validation_scenes": validation,
    "excluded_scenes": sorted(excluded),
    "variants": VARIANTS,
    "stride": STRIDE,
    "recovery": True,
    "time_limit_s": 180,
    "collection_controller": "physical_feedback_teacher",
    "physics_rate_labels": True,
    "rgb_stride": STRIDE,
    "privileged_labels_only_for_future_training": True,
    "models_retrained": False,
})

print("[TRAIN SCENES]", train, flush=True)
print("[VALIDATION SCENES]", validation, flush=True)


def physical_snapshot(env):
    physical = env.privileged()

    p = {
        key: np.asarray(physical[key]).copy()
        for key in PHYSICAL_KEYS
    }

    ground = p["object_ground_contacts"] > 0
    hand = p["object_hand_contacts"] > 0

    support = (
        ground
        | p["object_table_support"].astype(bool)
        | p["object_support"].astype(bool).any(axis=0)
    )

    held = hand & ~support

    # Mode 0 = supported
    # Mode 1 = held
    # Mode 2 = neither supported nor held
    mode = np.full(4, 2, dtype=np.int8)
    mode[support] = 0
    mode[held] = 1

    p["held"] = held
    p["supported"] = support
    p["contact_mode"] = mode

    return p


class Recorder:

    def __init__(self, scene, split, variant):
        self.scene = scene
        self.split = split
        self.variant = variant

        self.records = []
        self.frames = []
        self.actions = []
        self.interventions = []

        self.static = None
        self.previous_phase = None
        self.open_reference = None

        self.triggered = False
        self.intervention_start = None
        self.intervention_end = None

        self.max_command_error = 0.0
        self.first_modified_step = None

    def before_action(self, policy, env):

        step = int(env.elapsed_steps)
        phase = str(getattr(policy, "phase", ""))

        assert step == len(self.actions), (
            "Noncontiguous controller step",
            step,
            len(self.actions),
        )

        targets = np.asarray(
            env.targets, dtype=np.float64
        ).copy()

        if self.static is None:
            self.static = {
                "action_scale": np.asarray(
                    env.action_scale,
                    dtype=np.float64,
                ).copy(),
                "action_low": np.asarray(
                    env.low,
                    dtype=np.float64,
                ).copy(),
                "action_high": np.asarray(
                    env.high,
                    dtype=np.float64,
                ).copy(),
                "config_repr": repr(env.config),
            }

            assert targets.shape == (25,)
            assert self.static["action_scale"].shape == (25,)

        if self.actions:
            previous = self.records[-1]["commanded_targets"]
            previous_action = self.actions[-1]

            reconstructed = np.clip(
                previous
                + self.static["action_scale"]
                * np.clip(previous_action, -1, 1),
                self.static["action_low"],
                self.static["action_high"],
            )

            error = float(np.max(np.abs(
                reconstructed - targets
            )))

            self.max_command_error = max(
                self.max_command_error, error
            )

            assert error <= 1e-6, error

        physical = physical_snapshot(env)

        record = {
            **physical,
            "step": step,
            "phase": phase,
            "commanded_targets": targets,
        }

        self.records.append(record)

        if step % STRIDE == 0:
            rgb = np.asarray(
                env.render(),
                dtype=np.uint8,
            )

            assert rgb.shape == (2, 128, 128, 3)

            frame = np.concatenate(
                [rgb[0], rgb[1]],
                axis=1,
            )

            self.frames.append(frame.copy())

        if phase == "close" and self.previous_phase != "close":
            self.open_reference = targets.copy()

        self.previous_phase = phase

        return record

    def modify_action(self, record, original):

        a = np.asarray(original).copy()

        assert a.shape == (25,)
        assert np.isfinite(a).all()
        assert np.max(np.abs(a)) <= 1.00001

        if self.variant == "nominal":
            return original

        step = record["step"]
        phase = record["phase"]
        targets = record["commanded_targets"]
        held = record["held"]

        if not self.triggered:

            trigger = False
            duration = 0

            if self.variant == "suppressed_closure":
                trigger = phase == "close"
                duration = 30

            elif self.variant == "lift_opening":
                trigger = (
                    phase == "lift"
                    and held.any()
                    and self.open_reference is not None
                )
                duration = 12

            elif self.variant == "transport_opening":
                trigger = (
                    phase == "transport"
                    and held.any()
                    and self.open_reference is not None
                )
                duration = 12

            elif self.variant == "lowering_perturbation":
                trigger = phase == "lower"
                duration = 10

            if trigger:
                self.triggered = True
                self.intervention_start = step
                self.intervention_end = step + duration

                print("[TRIGGER]", json.dumps({
                    "scene": self.scene,
                    "variant": self.variant,
                    "step": step,
                    "phase": phase,
                    "held": held.tolist(),
                }), flush=True)

        active = (
            self.triggered
            and step < self.intervention_end
        )

        if not active:
            return original

        if self.variant == "suppressed_closure":

            if phase != "close":
                return original

            # Preserve wrist translation.
            # Suppress nontranslation joint increments.
            a[3:] = 0.0

        elif self.variant in (
            "lift_opening",
            "transport_opening",
        ):

            if phase not in ("lift", "transport"):
                return original

            # Command nontranslation joints toward
            # their pre-closure target configuration.
            scale = self.static["action_scale"][3:]

            valid = np.abs(scale) > 1e-12

            opening = np.zeros_like(scale)

            opening[valid] = (
                self.open_reference[3:][valid]
                - targets[3:][valid]
            ) / scale[valid]

            a[3:] = np.clip(opening, -1, 1)

        elif self.variant == "lowering_perturbation":

            if phase != "lower":
                return original

            # Deterministic, scene-dependent direction.
            sign = 1.0 if self.scene % 2 else -1.0

            a[0] = np.clip(
                a[0] + sign * 0.35,
                -1, 1,
            )

        a = np.clip(a, -1, 1)

        modification = float(np.max(np.abs(
            a - np.asarray(original)
        )))

        if modification > 1e-8:

            if self.first_modified_step is None:
                self.first_modified_step = step

            self.interventions.append({
                "step": step,
                "phase": phase,
                "max_action_difference": modification,
                "original_action": np.asarray(original).copy(),
                "executed_action": a.copy(),
            })

        return a

    def record_action(self, action):
        self.actions.append(
            np.asarray(action).copy()
        )

    def save(self, folder, result):

        folder = Path(folder)

        raw = {
            key: np.asarray([
                r[key] for r in self.records
            ])
            for key in self.records[0]
        }

        actions = np.asarray(self.actions)

        assert actions.ndim == 2
        assert actions.shape[1] == 25
        assert len(actions) <= 1800

        assert len(self.records) in (
            len(actions),
            len(actions) + 1,
        )

        # Retain only complete observation-to-observation
        # action blocks for supervised dynamics.
        n = min(
            len(self.frames),
            len(actions) // STRIDE + 1,
        )

        assert n >= 2

        indices = np.arange(n) * STRIDE

        blocks = actions[
            :(n - 1) * STRIDE
        ].reshape(
            n - 1, STRIDE, 25
        )

        sampled = {
            key: value[indices]
            for key, value in raw.items()
        }

        held = raw["held"].astype(bool)
        supported = raw["supported"].astype(bool)

        acquired = (~held[:-1]) & held[1:]
        lost = held[:-1] & (~held[1:])

        support_change = (
            supported[1:] != supported[:-1]
        )

        block_acquired = []
        block_lost = []
        block_support_change = []

        for k in range(n - 1):
            start = k * STRIDE
            end = start + STRIDE

            block_acquired.append(
                acquired[start:end].any(axis=0)
            )

            block_lost.append(
                lost[start:end].any(axis=0)
            )

            block_support_change.append(
                support_change[start:end].any(axis=0)
            )

        archive = folder / "full_stack_trajectory.npz"

        np.savez_compressed(
            archive,
            **sampled,

            frames=np.asarray(
                self.frames[:n],
                dtype=np.uint8,
            ),

            actions=blocks.astype(np.float32),

            block_held_acquired=np.asarray(
                block_acquired, dtype=bool
            ),

            block_held_lost=np.asarray(
                block_lost, dtype=bool
            ),

            block_support_changed=np.asarray(
                block_support_change, dtype=bool
            ),

            executed_actions=actions,

            **{
                "tick_" + key: value
                for key, value in raw.items()
            },
        )

        # Verify block-level command reconstruction.
        command_error = 0.0

        q = sampled["commanded_targets"]
        scale = self.static["action_scale"]

        for k, block in enumerate(
            blocks.astype(np.float32)
        ):
            target = q[k].copy()

            for a in block:
                target = np.clip(
                    target + scale * np.clip(a, -1, 1),
                    self.static["action_low"],
                    self.static["action_high"],
                )

            command_error = max(
                command_error,
                float(np.max(np.abs(
                    target - q[k + 1]
                )))
            )

        assert command_error <= 1e-6

        save_json(
            folder / "collection_metadata.json",
            {
                "scene": self.scene,
                "split": self.split,
                "variant": self.variant,
                "static": self.static,
                "interventions": self.interventions,
                "first_modified_step": self.first_modified_step,
                "command_reconstruction_error": command_error,
                "tick_command_error": self.max_command_error,
            },
        )

        save_json(folder / "result.json", result)

        phases = raw["phase"][:-1]

        unexpected_loss = lost & np.isin(
            phases,
            ["lift", "transport"],
        )[:, None]

        mode_transitions = Counter()

        for m0, m1 in zip(
            raw["contact_mode"][:-1],
            raw["contact_mode"][1:],
        ):
            for before, after in zip(m0, m1):
                if before != after:
                    mode_transitions[
                        f"{before}->{after}"
                    ] += 1

        local_loss = 0
        local_acquisition = 0
        local_support_change = 0

        if self.first_modified_step is not None:

            s = self.first_modified_step
            e = min(s + 30, len(lost))

            local_loss = int(lost[s:e].sum())
            local_acquisition = int(acquired[s:e].sum())

            local_support_change = int(
                support_change[s:e].sum()
            )

        outcome = result["outcome"]

        row = {
            "scene": self.scene,
            "split": self.split,
            "variant": self.variant,
            "status": "complete",

            "height_cm": 100 * float(
                outcome["final_stable_height_m"]
            ),

            "count": int(
                outcome["scored_object_count"]
            ),

            "park_reached": bool(
                outcome["park_reached"]
            ),

            "control_steps": int(
                result["control_steps"]
            ),

            "observations": n,
            "valid_transitions": n - 1,

            "held_acquisitions": int(acquired.sum()),
            "held_losses": int(lost.sum()),

            "unexpected_held_losses": int(
                unexpected_loss.sum()
            ),

            "support_changes": int(
                support_change.sum()
            ),

            "contact_mode_transitions": dict(
                mode_transitions
            ),

            "intervention_applied": bool(
                self.interventions
            ),

            "modified_actions": len(
                self.interventions
            ),

            "first_modified_step":
                self.first_modified_step,

            "local_held_losses": local_loss,
            "local_held_acquisitions": local_acquisition,
            "local_support_changes": local_support_change,

            "command_reconstruction_error": command_error,
            "trajectory_path": str(archive),
            "archive_bytes": archive.stat().st_size,
        }

        assert row["control_steps"] <= 1800

        return row


original_action = ScriptedStackPolicy.action
action_defined_locally = (
    "action" in ScriptedStackPolicy.__dict__
)


def collect(scene, split, variant):

    folder = OUT / split / str(scene) / variant
    folder.mkdir(parents=True, exist_ok=False)

    recorder = Recorder(scene, split, variant)

    def patched_action(policy, env, *args, **kwargs):

        record = recorder.before_action(
            policy, env
        )

        returned = original_action(
            policy, env, *args, **kwargs
        )

        assert isinstance(returned, tuple), (
            "Unexpected controller return type",
            type(returned),
        )

        assert len(returned) == 2

        original, label = returned

        if original is None:
            return None, label

        assert np.asarray(original).shape == (25,), (
            "Unexpected controller action shape",
            np.asarray(original).shape,
        )

        executed = recorder.modify_action(
            record, original
        )

        assert np.asarray(executed).shape == (25,)
        assert np.isfinite(executed).all()
        assert np.max(np.abs(executed)) <= 1.00001

        recorder.record_action(executed)

        return executed, label

    ScriptedStackPolicy.action = patched_action

    try:
        with (folder / "execution.log").open("w") as log:
            with contextlib.redirect_stdout(log):
                result = pc.run(
                    scene,
                    True,
                    180.0,
                )
    finally:
        if action_defined_locally:
            ScriptedStackPolicy.action = original_action
        else:
            delattr(ScriptedStackPolicy, "action")

    row = recorder.save(folder, result)

    return row


def audit_prefix(nominal, perturbed):

    with np.load(
        nominal["trajectory_path"],
        allow_pickle=False,
    ) as a, np.load(
        perturbed["trajectory_path"],
        allow_pickle=False,
    ) as b:

        assert np.array_equal(
            a["frames"][0],
            b["frames"][0],
        )

        assert np.array_equal(
            a["commanded_targets"][0],
            b["commanded_targets"][0],
        )

        first = perturbed["first_modified_step"]

        if first is None:
            first = min(
                len(a["executed_actions"]),
                len(b["executed_actions"]),
            )

        assert first <= len(a["executed_actions"])
        assert first <= len(b["executed_actions"])

        assert np.array_equal(
            a["executed_actions"][:first],
            b["executed_actions"][:first],
        ), "Action prefix mismatch"

        # Before the first intervention, both
        # physical trajectories must agree.
        n = min(
            first + 1,
            len(a["tick_object_pose"]),
            len(b["tick_object_pose"]),
        )

        error = float(np.max(np.abs(
            a["tick_object_pose"][:n]
            - b["tick_object_pose"][:n]
        )))

        assert error <= 1e-8, error

        assert np.array_equal(
            a["tick_held"][:n],
            b["tick_held"][:n],
        )

        return {
            "matched_prefix_steps": first,
            "max_pose_difference": error,
            "passed": True,
        }


rows = []


def run_scene(scene, split, index):

    variants = [
        "nominal",
        VARIANTS[index % 4],
        VARIANTS[(index + 1) % 4],
    ]

    nominal = None

    for variant in variants:

        print(
            "\n[RUN]", scene, split, variant,
            flush=True,
        )

        row = collect(scene, split, variant)

        if variant == "nominal":
            nominal = row
        else:
            row["prefix_audit"] = audit_prefix(
                nominal, row
            )

            row["height_difference_cm"] = (
                row["height_cm"]
                - nominal["height_cm"]
            )

        rows.append(row)

        save_json(OUT / "episodes.json", rows)

        print("[RESULT]", json.dumps({
            k: v for k, v in row.items()
            if k != "trajectory_path"
        }), flush=True)

        print(
            "[PROGRESS]", len(rows), "/ 96",
            flush=True,
        )


def summarize(rows):

    groups = {}

    for split in ("train", "validation"):

        groups[split] = {}

        for variant in ("nominal", *VARIANTS):

            r = [
                x for x in rows
                if x["split"] == split
                and x["variant"] == variant
            ]

            if not r:
                continue

            transitions = Counter()

            for x in r:
                transitions.update(
                    x["contact_mode_transitions"]
                )

            groups[split][variant] = {
                "episodes": len(r),

                "mean_height_cm": float(np.mean([
                    x["height_cm"] for x in r
                ])),

                "four_object_completions": sum(
                    x["count"] == 4 for x in r
                ),

                "interventions_applied": sum(
                    x["intervention_applied"] for x in r
                ),

                "valid_transitions": sum(
                    x["valid_transitions"] for x in r
                ),

                "held_acquisitions": sum(
                    x["held_acquisitions"] for x in r
                ),

                "held_losses": sum(
                    x["held_losses"] for x in r
                ),

                "unexpected_held_losses": sum(
                    x["unexpected_held_losses"] for x in r
                ),

                "local_held_losses": sum(
                    x["local_held_losses"] for x in r
                ),

                "support_changes": sum(
                    x["support_changes"] for x in r
                ),

                "contact_mode_transitions":
                    dict(transitions),
            }

    return {
        "episodes": len(rows),

        "observations": sum(
            r["observations"] for r in rows
        ),

        "valid_transitions": sum(
            r["valid_transitions"] for r in rows
        ),

        "archive_gib": sum(
            r["archive_bytes"] for r in rows
        ) / 1024**3,

        "groups": groups,
    }


def pilot_gate(rows):

    s = summarize(rows)["groups"]["train"]

    suppressed = [
        r for r in rows
        if r["variant"] == "suppressed_closure"
        and r["intervention_applied"]
    ]

    gate = {
        "all_pilot_episodes_complete":
            len(rows) == 24,

        "all_perturbations_exercised": all(
            s[v]["interventions_applied"] >= 2
            for v in VARIANTS
        ),

        "closure_failure_examples": any(
            r["local_held_acquisitions"] == 0
            for r in suppressed
        ),

        "lift_contact_loss_examples":
            s["lift_opening"]["local_held_losses"] >= 1,

        "transport_contact_loss_examples":
            s["transport_opening"]["local_held_losses"] >= 1,

        "all_command_recurrences_valid": all(
            r["command_reconstruction_error"] <= 1e-6
            for r in rows
        ),

        "all_counterfactual_prefixes_valid": all(
            r.get("prefix_audit", {}).get("passed", False)
            for r in rows
            if r["variant"] != "nominal"
        ),
    }

    gate["passed"] = all(gate.values())

    return gate


try:

    print("\n========== PILOT COLLECTION ==========")

    for i, scene in enumerate(train[:PILOT_SCENES]):
        run_scene(scene, "train", i)

    report = summarize(rows)
    gate = pilot_gate(rows)

    save_json(OUT / "pilot_summary.json", report)
    save_json(OUT / "pilot_gate.json", gate)

    print("\n========== PILOT SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("\n========== PILOT GATE ==========")
    print(json.dumps(gate, indent=2))

    if gate["passed"]:

        print("\n========== FULL TRAINING COLLECTION ==========")

        for i in range(PILOT_SCENES, len(train)):
            run_scene(train[i], "train", i)

        print("\n========== VALIDATION COLLECTION ==========")

        for i, scene in enumerate(validation):
            run_scene(scene, "validation", i)

    else:
        print(
            "[HOLD] Pilot coverage insufficient. "
            "Preserving all collected episodes."
        )

except Exception:

    traceback.print_exc()

    save_json(
        OUT / "collection_error.json",
        {
            "completed_episodes": len(rows),
            "traceback": traceback.format_exc(),
        },
    )

    raise

finally:

    integrity = {
        str(p): sha(p) == expected
        for p, expected in hashes.items()
    }

    save_json(
        OUT / "source_integrity.json",
        integrity,
    )

    print(
        "[ALL PROTECTED SOURCES UNCHANGED]",
        all(integrity.values()),
    )

    assert all(integrity.values())

    report = summarize(rows)

    save_json(OUT / "summary.json", report)

    print("\n========== FINAL DATASET SUMMARY ==========")
    print(json.dumps(report, indent=2))

    print("[NEW TRAINING RUNS] 0")
    print("[RESULTS]", OUT)

