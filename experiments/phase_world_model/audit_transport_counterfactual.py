"""Matched transport counterfactual audit.

Common state:
    Successful pickup, aligned to a JEPA action-block boundary.

Branches:
    Existing conservative and fast transport profiles.

Offline evaluation:
    - Record executed actions and physical object trajectories.
    - Locate first different action block.
    - Predict both futures with frozen JEPA.
    - Decode motion using the existing physical readout.
    - Compare predictions with actual simulator outcomes.

IMPORTANT: Branch actions are known only after executing the
simulator counterfactuals. This is an OFFLINE MODEL AUDIT,
not a deployable action generator or online MPC.
"""

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from assignment.training.data.cache import STRIDE
from assignment.training.training.jepa import load_model

from experiments.candidate_audit.two_phase import snapshot, restore
from experiments.world_model_transfer.prepare_two_box import (
    StackTaskEnv,
    TaskConfig,
    Trace,
    align_for_snapshot,
    find_target,
    clearance_transport,
)
from experiments.world_model_transfer.phase_recorder import (
    capture_physical_label,
)
from experiments.object_recovery.run_integrated import (
    RecoveryController,
)

READOUT = Path(
    "experiments/phase_world_model/learning_data/"
    "jepa_physical_readout/readout.npz"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LIMIT = 1800
MAX_HORIZON = 16

assert STRIDE == 5


def tiled(sim):
    return np.ascontiguousarray(
        np.concatenate(sim.render()[:2], axis=1),
        dtype=np.uint8,
    )


def xyz_from_label(label):
    return np.asarray(
        label["object_pose"],
        dtype=np.float64,
    )[:, :3]


class BranchRecorder:
    """Passive five-step action/RGB/physical recorder."""

    def __init__(self, sim):
        self.sim = sim
        self.actions = []
        self.frames = [tiled(sim)]
        self.labels = [capture_physical_label(sim)]
        self.start_step = int(sim.elapsed_steps)

        original = sim.step

        def recorded_step(action):
            if sim.elapsed_steps >= LIMIT:
                raise RuntimeError(
                    "Official-style 1800-step limit reached"
                )

            a = np.asarray(
                action, dtype=np.float32
            ).copy()

            result = original(action)
            self.actions.append(a)

            if len(self.actions) % STRIDE == 0:
                self.frames.append(tiled(sim))
                self.labels.append(
                    capture_physical_label(sim)
                )

            return result

        sim.step = recorded_step

    def blocks(self):
        n = len(self.actions) // STRIDE
        return np.asarray(
            self.actions[:n * STRIDE],
            dtype=np.float32,
        ).reshape(n, STRIDE, 25)


def make_common_state(seed, color):
    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=6000,
            terminate_on_ground=False,
        ),
        seed,
    )

    sim = env.env if False else None

    try:
        env.reset(("init", seed))
        sim = env.env
        sim.resolution = 128

        selection = find_target(
            sim, preferred=(color,)
        )

        if selection is None:
            raise RuntimeError(
                f"No initial {color} target in scene {seed}"
            )

        object_id, detected_color, xyz, residual = selection

        if detected_color != color:
            raise RuntimeError(
                "Unexpected detected target color"
            )

        trace = Trace(sim)

        controller = RecoveryController(
            sim,
            target=int(object_id),
            color=detected_color,
        )

        print(
            f"[PICKUP] scene={seed} "
            f"target={object_id} color={color}",
            flush=True,
        )

        if not controller.pickup(
            np.asarray(xyz, dtype=float)
        ):
            raise RuntimeError(
                "Common pickup failed; no matched fork available"
            )

        align_for_snapshot(
            sim, controller, trace, held=True
        )

        context = trace.context()

        assert context["context_frames"].shape == (
            3, 128, 256, 3
        )
        assert context["prior_actions"].shape == (
            2, STRIDE, 25
        )

        fork = copy.deepcopy(snapshot(sim))
        config = copy.deepcopy(sim.config)

        physical = capture_physical_label(sim)

        print(
            f"[FORK] step={sim.elapsed_steps} "
            f"target_xyz="
            f"{np.round(xyz_from_label(physical)[object_id], 4)}",
            flush=True,
        )

        return (
            config,
            fork,
            int(object_id),
            str(detected_color),
        )

    finally:
        if sim is not None:
            sim.close()


def run_branch(config, fork, object_id, color, profile):
    sim = VariedBoxEnv(
        config=copy.deepcopy(config),
        resolution=128,
    )

    previous_profile = os.environ.get(
        "ROBO_TRANSPORT_PROFILE"
    )

    try:
        restore(sim, copy.deepcopy(fork))

        recorder = BranchRecorder(sim)

        controller = RecoveryController(
            sim, target=object_id, color=color
        )

        os.environ["ROBO_TRANSPORT_PROFILE"] = profile

        error = None

        try:
            ok, reason, visual = clearance_transport(
                sim, controller
            )
        except Exception as exc:
            ok = False
            reason = f"{type(exc).__name__}:{exc}"
            visual = None
            error = str(exc)

        final_label = capture_physical_label(sim)

        row = {
            "profile": profile,
            "ok": bool(ok),
            "reason": str(reason),
            "error": error,
            "steps": len(recorder.actions),
            "actions": np.asarray(
                recorder.actions,
                dtype=np.float32,
            ),
            "blocks": recorder.blocks(),
            "frames": np.stack(recorder.frames),
            "labels": recorder.labels,
            "final_xyz": xyz_from_label(final_label)[
                object_id
            ].copy(),
        }

        print(
            f"[BRANCH] profile={profile} "
            f"success={ok} "
            f"steps={row['steps']} "
            f"blocks={len(row['blocks'])} "
            f"reason={reason}",
            flush=True,
        )

        return row

    finally:
        if previous_profile is None:
            os.environ.pop(
                "ROBO_TRANSPORT_PROFILE", None
            )
        else:
            os.environ[
                "ROBO_TRANSPORT_PROFILE"
            ] = previous_profile

        sim.close()


def find_divergence(a, b):
    n = min(len(a), len(b))

    for step in range(n):
        if not np.allclose(
            a[step],
            b[step],
            rtol=0,
            atol=1e-6,
        ):
            return step

    return None


def load_readout():
    with np.load(READOUT, allow_pickle=False) as data:
        return {
            key: data[key].copy()
            for key in data.files
        }


def decode(readout, latent_delta):
    x = (
        latent_delta - readout["jepa_mean"]
    ) / readout["jepa_scale"]

    return (
        x @ readout["jepa_weights"]
        + readout["jepa_target_mean"]
    ).reshape(-1, 4, 3)


def audit_jepa(
    branches, object_id, goal_xy,
):
    conservative = branches["conservative"]
    fast = branches["fast"]

    divergence_step = find_divergence(
        conservative["actions"],
        fast["actions"],
    )

    if divergence_step is None:
        print(
            "[INCONCLUSIVE] No different executed "
            "actions in overlapping transport",
            flush=True,
        )
        return

    # The divergence may occur inside a five-step block.
    # Begin at the preceding common block boundary.
    start_block = divergence_step // STRIDE

    print(
        f"[DIVERGENCE] action_step={divergence_step} "
        f"block={start_block}",
        flush=True,
    )

    if start_block < 2:
        print(
            "[INCONCLUSIVE] Divergence precedes two "
            "complete common history blocks",
            flush=True,
        )
        return

    n_available = min(
        len(row["blocks"]) - start_block
        for row in branches.values()
    )

    horizon = min(MAX_HORIZON, n_available)

    if horizon < 1:
        print(
            "[INCONCLUSIVE] No complete block "
            "after divergence",
            flush=True,
        )
        return

    # Verify that both branches share the same context
    # at the selected prediction boundary.
    frames_a = conservative["frames"][
        start_block - 2:start_block + 1
    ]
    frames_b = fast["frames"][
        start_block - 2:start_block + 1
    ]

    if not np.array_equal(frames_a, frames_b):
        print(
            "[INCONCLUSIVE] RGB contexts differ "
            "before selected divergence boundary",
            flush=True,
        )
        return

    history_a = conservative["blocks"][
        start_block - 2:start_block
    ]
    history_b = fast["blocks"][
        start_block - 2:start_block
    ]

    if not np.allclose(
        history_a, history_b, atol=1e-6, rtol=0
    ):
        print(
            "[INCONCLUSIVE] Action histories differ "
            "before selected boundary",
            flush=True,
        )
        return

    physical_a = xyz_from_label(
        conservative["labels"][start_block]
    )
    physical_b = xyz_from_label(
        fast["labels"][start_block]
    )

    if not np.allclose(
        physical_a, physical_b,
        atol=1e-5, rtol=0
    ):
        print(
            "[INCONCLUSIVE] Physical fork states "
            "are already different",
            flush=True,
        )
        return

    model, info = load_model(
        "checkpoints/jepa/smwm-c3/model.pt",
        DEVICE,
    )
    readout = load_readout()

    mean = np.tile(
        np.asarray(
            info["action_mean"], dtype=np.float32
        ), STRIDE
    )
    std = np.tile(
        np.asarray(
            info["action_std"], dtype=np.float32
        ), STRIDE
    )

    assert mean.shape == std.shape == (125,)
    assert np.all(std > 0)

    def tensor(x):
        return torch.from_numpy(
            np.ascontiguousarray(x)
        ).to(DEVICE)

    predictions = {}

    with torch.inference_mode():
        context_z = model.encode(
            tensor(frames_a)[None]
        ).float()

        for name, row in branches.items():
            raw = np.concatenate([
                history_a,
                row["blocks"][
                    start_block:start_block + horizon
                ],
            ], axis=0).reshape(-1, 125)

            normalized = (
                raw - mean
            ) / std

            embeddings = model.action_encoder(
                tensor(
                    normalized.astype(np.float32)
                )[None]
            )

            future_z = model.rollout(
                context_z,
                embeddings,
                horizon,
            ).float()[0].cpu().numpy()

            # Frozen-JEPA latent differences.
            # Recursive physical displacements use the
            # trained one-step readout at each block.
            previous = (
                context_z[0, -1].cpu().numpy()
            )

            latent_deltas = []

            for z in future_z:
                latent_deltas.append(z - previous)
                previous = z

            delta_xyz = decode(
                readout,
                np.stack(latent_deltas)
            )[:, object_id, :]

            predicted_xyz = (
                physical_a[object_id][None]
                + np.cumsum(delta_xyz, axis=0)
            )

            actual_xyz = np.asarray([
                xyz_from_label(
                    row["labels"][start_block + h]
                )[object_id]
                for h in range(1, horizon + 1)
            ])

            predictions[name] = {
                "predicted": predicted_xyz,
                "actual": actual_xyz,
            }

    print(
        f"[JEPA AUDIT] common_step="
        f"{conservative['labels'][start_block]['elapsed_steps']} "
        f"horizon_blocks={horizon} "
        f"target={object_id}",
        flush=True,
    )

    print(
        "[LABEL USE] Physical XYZ is offline "
        "evaluation state, not RGB-only inference",
        flush=True,
    )

    for h in (1, 4, 8, 16):
        if h > horizon:
            continue

        index = h - 1

        print(
            f"\n[HORIZON] blocks={h} "
            f"control_steps={h * STRIDE}",
            flush=True,
        )

        for name, row in predictions.items():
            predicted = row["predicted"][index]
            actual = row["actual"][index]

            position_error = (
                100 * np.linalg.norm(
                    predicted - actual
                )
            )

            predicted_goal = (
                100 * np.linalg.norm(
                    predicted[:2] - goal_xy
                )
            )

            actual_goal = (
                100 * np.linalg.norm(
                    actual[:2] - goal_xy
                )
            )

            print(
                f"[FORECAST] {name} "
                f"error_cm={position_error:.3f} "
                f"pred_goal_error_cm={predicted_goal:.3f} "
                f"actual_goal_error_cm={actual_goal:.3f}",
                flush=True,
            )

        names = ("conservative", "fast")

        pred_goal = [
            np.linalg.norm(
                predictions[n]["predicted"][index, :2]
                - goal_xy
            )
            for n in names
        ]

        actual_goal = [
            np.linalg.norm(
                predictions[n]["actual"][index, :2]
                - goal_xy
            )
            for n in names
        ]

        pred_diff_cm = 100 * (
            pred_goal[0] - pred_goal[1]
        )
        actual_diff_cm = 100 * (
            actual_goal[0] - actual_goal[1]
        )

        print(
            f"[RANKING] fast_advantage_pred_cm="
            f"{pred_diff_cm:+.4f} "
            f"fast_advantage_actual_cm="
            f"{actual_diff_cm:+.4f}",
            flush=True,
        )

    print(
        "\n[IMPORTANT] These forecasts use the executed "
        "counterfactual actions (offline oracle). "
        "They cannot yet be used as online proposed actions.",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=100276
    )
    parser.add_argument(
        "--color", default="orange"
    )
    args = parser.parse_args()

    torch.set_num_threads(1)

    config, fork, object_id, color = (
        make_common_state(
            args.seed, args.color
        )
    )

    branches = {}

    for profile in ("conservative", "fast"):
        branches[profile] = run_branch(
            config,
            fork,
            object_id,
            color,
            profile,
        )

    goal = np.asarray(
        [config.goal_x, config.goal_y],
        dtype=float,
    )

    audit_jepa(branches, object_id, goal)


if __name__ == "__main__":
    main()
