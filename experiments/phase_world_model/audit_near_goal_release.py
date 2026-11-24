"""Matched near-goal release experiment, scene 100289.

Forks from the third-layer transport abort, before finalization.

Branch actions use RGB, proprioception, and known object dimensions.
Privileged poses are used for offline branch equality checks only.

Extended simulator time is diagnostic, not an official success claim.
"""

import json
from pathlib import Path

import numpy as np

from experiments.candidate_audit.two_phase import snapshot, restore
from experiments.object_recovery.run_integrated import RecoveryController
from experiments.phase_world_model import four_object_mpc as m

SEED = 100289
TARGET = 1
OFFICIAL_LIMIT = 1800

OUT = Path(
    "experiments/phase_world_model/learning_data/"
    "near_goal_release_audit"
)
OUT.mkdir(parents=True, exist_ok=True)

results = []
fork_seen = False

LAST_HELD = None
FORK_HELD = None

original_locate = RecoveryController.locate


def recording_locate(self, prior=None, mode="held"):
    global LAST_HELD

    result = original_locate(
        self, prior=prior, mode=mode
    )

    xyz, residual = result

    if (
        int(self.target) == TARGET
        and mode == "held"
        and xyz is not None
    ):
        LAST_HELD = {
            "xyz": np.asarray(
                xyz, dtype=float
            ).copy(),
            "wrist": self.sim.proprio()[:3].astype(float).copy(),
            "residual": float(residual),
            "step": int(self.sim.elapsed_steps),
        }

    return result


RecoveryController.locate = recording_locate


original_execute_layer = m.execute_layer
original_task_config = m.TaskConfig


def diagnostic_config(*args, **kwargs):
    kwargs["time_limit"] = 300.0
    return original_task_config(*args, **kwargs)


m.TaskConfig = diagnostic_config
m.MIN_PLACEMENT_BUDGET = 0


def extended_guard(sim):
    original_step = sim.step

    def checked_step(action):
        if int(sim.elapsed_steps) >= 3000:
            raise m.BudgetReached("diagnostic_limit_3000")
        return original_step(action)

    sim.step = checked_step


m.install_budget_guard = extended_guard


def physical_pose(sim):
    """Offline diagnostic only."""
    return np.asarray(
        sim.privileged()["object_pose"],
        dtype=float
    ).copy()


def observed_target(controller):
    """Recover the last accepted visual state at the fork.

    This is actual RGB evidence from the original rollout,
    not privileged simulator object position.
    """
    if FORK_HELD is None:
        raise RuntimeError("No captured RGB fork observation")

    wrist = controller.sim.proprio()[:3].astype(float)

    # Predict from the last observed center using actual
    # wrist displacement since the observation.
    prior = (
        FORK_HELD["xyz"]
        + wrist - FORK_HELD["wrist"]
    )

    xyz, residual = controller.locate(
        prior=prior,
        mode="held",
    )

    if xyz is not None and residual <= .018:
        return np.asarray(xyz, dtype=float), float(residual)

    # Only permit use of the cached position at the exact
    # original fork, without unobserved intervening motion.
    age = int(
        controller.sim.elapsed_steps - FORK_HELD["step"]
    )

    displacement = float(np.linalg.norm(
        wrist - FORK_HELD["wrist"]
    ))

    if (
        age == 0
        and displacement < .002
        and FORK_HELD["residual"] <= .018
    ):
        print(
            "[FORK RGB CACHE]",
            f"step={controller.sim.elapsed_steps}",
            f"xyz={np.round(prior, 4)}",
            f"residual_mm={1000*FORK_HELD['residual']:.2f}",
            flush=True,
        )
        return prior, FORK_HELD["residual"]

    raise RuntimeError(
        "No valid stereo observation after movement; "
        f"age={age}, wrist_displacement={displacement:.4f}"
    )


def release(controller):
    """Original 30-step finger opening + 5-step hold."""
    wrist = controller.sim.proprio()[:3].astype(float)

    for k in range(30):
        fraction = min(1.0, (k + 1) / 25.0)

        fingers = (
            controller.closed
            + fraction * (
                controller.opened - controller.closed
            )
        )

        if not controller.command(
            wrist, fingers, [.0015, .0015, .002]
        ):
            return False

    for _ in range(5):
        if not controller.command(
            wrist, controller.opened,
            [.0015, .0015, .002]
        ):
            return False

    return True


def early_release(sim):
    controller = RecoveryController(
        sim, target=TARGET, color="blue"
    )
    controller.transfer_clearance_z = .40

    xyz, residual = observed_target(controller)

    error = float(
        np.linalg.norm(xyz[:2] - controller.goal)
    )

    print(
        "[EARLY RELEASE]",
        f"xy_error_cm={100*error:.3f}",
        f"center_z_cm={100*xyz[2]:.3f}",
        f"residual_mm={1000*residual:.3f}",
        flush=True,
    )

    # Don't release an unaligned object.
    if error > .035:
        return False, "not_aligned"

    if not release(controller):
        return False, "release_failed"

    if not controller.nonterminal_withdraw():
        return False, "withdrawal_failed"

    return True, "released_and_withdrawn"


def controlled_continuation(sim):
    controller = RecoveryController(
        sim, target=TARGET, color="blue"
    )
    controller.transfer_clearance_z = .40

    xyz, residual = observed_target(controller)

    initial_error = float(
        np.linalg.norm(xyz[:2] - controller.goal)
    )

    print(
        "[CONTINUATION]",
        f"initial_xy_error_cm={100*initial_error:.3f}",
        f"center_z_cm={100*xyz[2]:.3f}",
        flush=True,
    )

    # Raise slightly before the final XY correction.
    # This is an experimental action, not a validated
    # collision-free maneuver.
    wrist = sim.proprio()[:3].astype(float)
    raised = wrist.copy()
    raised[2] += .025

    if not controller.move(
        "CONTINUATION_LIFT",
        raised,
        controller.closed,
        [.002, .002, .006],
        max_steps=60,
        tolerance=.006,
    ):
        return False, "lift_failed"

    xyz, _ = observed_target(controller)

    correction = controller.goal - xyz[:2]

    # Bound the horizontal correction.
    if np.linalg.norm(correction) > .05:
        return False, "alignment_too_far"

    wrist = sim.proprio()[:3].astype(float)
    desired = wrist.copy()
    desired[:2] += correction

    if not controller.move(
        "CONTINUATION_ALIGN",
        desired,
        controller.closed,
        [.002, .002, .003],
        max_steps=65,
        tolerance=.006,
    ):
        return False, "alignment_failed"

    xyz, _ = observed_target(controller)

    # Two 8.5 cm supported objects underneath blue.
    support_height = (
        float(sim.config.objects[0].size[2])
        + float(sim.config.objects[3].size[2])
    )
    object_height = float(sim.config.objects[TARGET].size[2])

    rest_z = support_height + object_height / 2

    placed, reason = controller.placement(xyz, rest_z)

    if not placed:
        return False, f"placement_failed:{reason}"

    withdrawn = controller.nonterminal_withdraw()

    if not withdrawn:
        return False, "withdrawal_failed"

    return True, "placed_and_withdrawn"


def run_branch(sim, fork, reference_pose, name, action):
    restore(sim, fork)

    step = int(sim.elapsed_steps)
    pose = physical_pose(sim)

    if step != 1300:
        raise RuntimeError(
            f"Fork restoration step mismatch: {step}"
        )

    max_pose_error = float(
        np.max(np.abs(
            pose - reference_pose
        ))
    )

    if max_pose_error > 1e-7:
        raise RuntimeError(
            "Fork restoration physical state mismatch: "
            f"{max_pose_error}"
        )

    print(
        "[FORK VERIFIED]",
        f"branch={name}",
        f"step={step}",
        f"max_pose_error={max_pose_error:.3e}",
        flush=True,
    )

    action_success = None
    reason = "no_actions"
    error = None

    try:
        if action is not None:
            action_success, reason = action(sim)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        reason = "branch_exception"

    action_end_step = int(sim.elapsed_steps)

    try:
        finalized = m.finalize(sim)
    except Exception as exc:
        finalized = None
        error = (
            (error + "; " if error else "")
            + f"finalize:{type(exc).__name__}:{exc}"
        )

    row = {
        "branch": name,
        "fork_step": step,
        "action_end_step": action_end_step,
        "action_steps": action_end_step - step,
        "within_official_budget": (
            action_end_step <= OFFICIAL_LIMIT
        ),
        "action_success": action_success,
        "valid_branch": error is None,
        "reason": reason,
        "error": error,
        "finalized_outcome": finalized,
    }

    results.append(row)

    print(
        "[BRANCH RESULT]",
        f"branch={name}",
        f"action_end_step={action_end_step}",
        f"action_steps={row['action_steps']}",
        f"success={action_success}",
        f"reason={reason}",
        f"outcome={finalized}",
        flush=True,
    )


def audited_execute_layer(sim, choice, layer, **kwargs):
    global fork_seen, FORK_HELD

    record = original_execute_layer(
        sim, choice, layer, **kwargs
    )

    if not (
        layer == 3
        and int(choice["object_id"]) == TARGET
        and "possible_slip" in str(record["failure"])
    ):
        return record

    if fork_seen:
        raise RuntimeError("Duplicate fork detected")

    fork_seen = True

    if int(sim.elapsed_steps) != 1300:
        raise RuntimeError(
            f"Unexpected branch point: {sim.elapsed_steps}"
        )

    fork = snapshot(sim)
    reference_pose = physical_pose(sim)

    if LAST_HELD is None:
        raise RuntimeError("No accepted held-object RGB history")

    FORK_HELD = {
        key: value.copy()
        if isinstance(value, np.ndarray) else value
        for key, value in LAST_HELD.items()
    }

    print(
        "[FORK VISUAL]",
        f"step={FORK_HELD['step']}",
        f"xyz={np.round(FORK_HELD['xyz'], 4)}",
        f"residual_mm={1000*FORK_HELD['residual']:.2f}",
        flush=True,
    )

    try:
        run_branch(
            sim, fork, reference_pose,
            "stop_and_finalize", None
        )
        run_branch(
            sim, fork, reference_pose,
            "early_release", early_release
        )
        run_branch(
            sim, fork, reference_pose,
            "controlled_continuation",
            controlled_continuation
        )
    finally:
        restore(sim, fork)

    return record


m.execute_layer = audited_execute_layer
m.OUT = OUT / "original_episode_rgb_fork"


try:
    m.run(SEED, m.training_examples())
finally:
    path = OUT / "branch_results.json"
    path.write_text(json.dumps(
        {
            "seed": SEED,
            "fork_seen": fork_seen,
            "branches": results,
        },
        indent=2,
        default=lambda obj: (
            obj.item()
            if isinstance(obj, np.generic)
            else str(obj)
        ),
    ))

    print("[SAVED]", path, flush=True)

if not fork_seen:
    raise RuntimeError(
        "Expected third-layer slip state was not reached"
    )
