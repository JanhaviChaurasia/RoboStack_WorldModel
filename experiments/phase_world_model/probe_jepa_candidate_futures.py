"""Probe diffusion-generated actions using JEPA physical forecasts.

No simulator execution, no training, no changes to the MPC.

Physical XYZ is used offline for inspecting predictions.
The trained readout predicts target-object displacement from
JEPA-predicted latent changes.

This does NOT select a deployment action yet.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent

ROOT = Path(
    "experiments/phase_world_model/learning_data/two_layer_mpc"
)

READOUT = Path(
    "experiments/phase_world_model/learning_data/"
    "jepa_physical_readout/readout.npz"
)

POLICY = "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
WORLD_MODEL = "checkpoints/jepa/smwm-c3/model.pt"


def main(scene, frame_index):
    torch.set_num_threads(1)

    with np.load(
        ROOT / f"scene_{scene}_jepa_aligned.npz",
        allow_pickle=False,
    ) as data:
        frames = data["frames"].copy()
        actions = data["action_blocks"].copy()
        labels = [
            json.loads(str(v))
            for v in data["physical_labels"]
        ]

    episode = json.loads(
        (ROOT / f"scene_{scene}.json").read_text()
    )

    i = frame_index

    if not 2 <= i < len(actions):
        raise ValueError(
            f"Choose 2 <= frame_index < {len(actions)}"
        )

    current_step = i * 5

    layer = next(
        (
            layer for layer in episode["layers"]
            if layer["start_step"]
            <= current_step
            < layer["end_step"]
        ),
        None,
    )

    if layer is None:
        raise RuntimeError(
            "No manipulated-object annotation at this step"
        )

    target_id = int(layer["object_id"])

    xyz = np.asarray(
        labels[i]["object_pose"],
        dtype=np.float64,
    )[:, :3]

    actual_next_xyz = np.asarray(
        labels[i + 1]["object_pose"],
        dtype=np.float64,
    )[:, :3]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = GoalPlanningAgent(
        POLICY,
        device=device,
        world_model=WORLD_MODEL,
        candidates=8,
        generate=4,
        execute=1,
        tau=.25,
    )
    agent.reset(seed=scene)

    with np.load(READOUT) as data:
        readout = {
            key: data[key].copy()
            for key in data.files
        }

    def physical_readout(delta_z):
        normalized = (
            delta_z - readout["jepa_mean"]
        ) / readout["jepa_scale"]

        delta_xyz = (
            normalized @ readout["jepa_weights"]
            + readout["jepa_target_mean"]
        )

        return delta_xyz.reshape(-1, 4, 3)

    with torch.inference_mode():
        context_z = agent._encode(
            frames[i - 2:i + 1]
        ).float()

        assert context_z.shape == (3, 192)

        # Policy context contains normalized JEPA latents.
        history = (
            context_z - agent.z_mean
        ) / agent.z_std

        pctx = [history[0]] * max(
            0, agent.policy.cfg.context - len(history)
        ) + list(history)

        pctx = torch.stack(
            pctx[-agent.policy.cfg.context:]
        )

        n = 8
        horizon = 4

        with agent._autocast():
            proposed = agent.policy.sample(
                pctx[None].expand(n, -1, -1),
                horizon,
                agent.n_steps,
                agent.lag,
                agent.generator,
            )

        # The diffusion policy returns normalized
        # five-step action blocks, like the original agent.
        assert proposed.shape == (n, horizon, 125), (
            proposed.shape
        )

        prior = actions[i-2:i].reshape(2, 125)

        prior_normalized = (
            prior - np.asarray(agent.a_mean)
        ) / np.asarray(agent.a_std)

        past = torch.as_tensor(
            prior_normalized,
            device=device,
            dtype=proposed.dtype,
        )

        candidate_actions = torch.cat(
            [
                past[None].expand(n, -1, -1),
                proposed,
            ],
            dim=1,
        )

        with agent._autocast():
            future_z = agent.encoder.rollout(
                context_z[None].expand(n, -1, -1),
                agent.encoder.action_encoder(
                    candidate_actions
                ),
                horizon,
            ).float()

        assert future_z.shape == (n, horizon, 192)

        # The physical readout was trained for ONE
        # five-step transition, not arbitrary long rollouts.
        first_delta_z = (
            future_z[:, 0]
            - context_z[-1][None]
        ).cpu().numpy()

        delta_xyz = physical_readout(first_delta_z)

    # Only the actively manipulated object is allowed
    # to move under the current structural approximation.
    target_delta = delta_xyz[:, target_id, :]

    predicted_xyz = (
        xyz[target_id][None]
        + target_delta
    )

    predicted_motion_cm = (
        100 * np.linalg.norm(target_delta, axis=-1)
    )

    actual_delta_cm = 100 * (
        actual_next_xyz[target_id]
        - xyz[target_id]
    )

    print("========== JEPA PHYSICAL CANDIDATE PROBE ==========")
    print("[SCENE]", scene)
    print("[STEP]", current_step)
    print("[TARGET]", target_id, layer["color"])
    print("[CURRENT XYZ]", np.round(xyz[target_id], 4))
    print("[ACTUAL NEXT DELTA CM]",
          np.round(actual_delta_cm, 3))
    print("[CANDIDATES]", n)
    print("[HORIZON BLOCKS]", horizon)
    print()

    for j in range(n):
        print(
            f"[CANDIDATE {j:02d}] "
            f"delta_cm="
            f"{np.round(100*target_delta[j], 3).tolist()} "
            f"predicted_xyz="
            f"{np.round(predicted_xyz[j], 4).tolist()} "
            f"motion_cm={predicted_motion_cm[j]:.3f}"
        )

    spread_cm = 100 * np.linalg.norm(
        target_delta - target_delta.mean(axis=0),
        axis=-1,
    ).mean()

    print()
    print(
        "[CANDIDATE PHYSICAL SPREAD CM]",
        round(float(spread_cm), 5),
    )

    print(
        "[PREDICTED MOTION RANGE CM]",
        round(float(predicted_motion_cm.min()), 5),
        round(float(predicted_motion_cm.max()), 5),
    )

    # Action-sensitivity diagnosis at the SAME observation.
    # Compare recorded action, zero action, and diffusion proposals.
    with torch.inference_mode():
        probe_raw = np.stack([
            actions[i].reshape(125),
            np.zeros(125, dtype=np.float32),
        ]).astype(np.float32)

        probe_normalized = (
            probe_raw
            - np.asarray(agent.a_mean)[None]
        ) / np.asarray(agent.a_std)[None]

        probe_future = torch.as_tensor(
            probe_normalized,
            device=device,
            dtype=past.dtype,
        )

        probe_actions = torch.cat([
            past[None].expand(2, -1, -1),
            probe_future[:, None, :],
        ], dim=1)

        with agent._autocast():
            probe_z = agent.encoder.rollout(
                context_z[None].expand(2, -1, -1),
                agent.encoder.action_encoder(probe_actions),
                1,
            ).float()[:, 0]

        probe_dz = (
            probe_z - context_z[-1][None]
        ).cpu().numpy()

        probe_physical = physical_readout(
            probe_dz
        )[:, target_id, :]

    print("\n========== ACTION SENSITIVITY ==========")

    for name, physical in zip(
        ("RECORDED", "ZERO_ACTION"),
        probe_physical,
    ):
        print(
            f"[INTERVENTION] {name} "
            f"predicted_delta_cm="
            f"{np.round(100*physical, 4).tolist()}"
        )

    print(
        "[RECORDED PREDICTION ERROR CM]",
        round(float(
            100 * np.linalg.norm(
                probe_physical[0]
                - (actual_next_xyz[target_id] - xyz[target_id])
            )
        ), 4),
    )

    print(
        "[RECORDED VS ZERO PHYSICAL DIFFERENCE CM]",
        round(float(
            100 * np.linalg.norm(
                probe_physical[0] - probe_physical[1]
            )
        ), 5),
    )

    print(
        "[RECORDED VS ZERO LATENT DIFFERENCE]",
        round(float(
            np.linalg.norm(probe_dz[0] - probe_dz[1])
        ), 5),
    )

    print(
        "[DIFFUSION FIRST-BLOCK ACTION SPREAD]",
        round(float(
            torch.linalg.vector_norm(
                proposed[:, 0].float()
                - proposed[:, 0].float().mean(0),
                dim=-1,
            ).mean().item()
        ), 5),
    )

    print(
        "[DIFFUSION FIRST-BLOCK LATENT SPREAD]",
        round(float(
            np.linalg.norm(
                first_delta_z - first_delta_z.mean(0),
                axis=-1,
            ).mean()
        ), 5),
    )

    print(
        "[STATUS] Diagnostic only; no candidate ranking "
        "validated or executed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=int, default=100284)
    parser.add_argument("--frame-index", type=int, default=100)
    args = parser.parse_args()

    main(args.scene, args.frame_index)
