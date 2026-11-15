"""Evaluate a frozen visual critic on real counterfactual endpoints.

This is an offline oracle-style ranking analysis, NOT a deployed
world-model MPC evaluation.
"""
import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import (
    create_agent, reconstruct, restore, image, count,
)
from experiments.visual_critic.train_probes import Critic


ROOT = Path("experiments/visual_critic")
SNAPS = Path(
    "experiments/candidate_audit/two_phase_results/snapshots"
)
BRANCHES = Path(
    "experiments/candidate_audit/two_phase_results/branches"
)
OUT = ROOT / "counterfactual_critic.json"


def load_critic(device):
    ckpt = torch.load(
        ROOT / "probes/mlp.pt",
        map_location="cpu",
        weights_only=False,
    )
    model = Critic("mlp").to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    mu = torch.as_tensor(
        ckpt["feature_mean"],
        dtype=torch.float32, device=device,
    )
    std = torch.as_tensor(
        ckpt["feature_std"],
        dtype=torch.float32, device=device,
    )
    return model, mu, std


@torch.no_grad()
def predict(model, mu, std, latents):
    x = (latents.to(mu.device) - mu) / std
    logits, normalized_height = model(x)

    probabilities = logits.softmax(dim=-1)
    classes = torch.arange(
        5, device=mu.device, dtype=torch.float32
    )

    expected_count = (
        probabilities * classes[None]
    ).sum(dim=-1)

    height = normalized_height * 0.28

    return (
        expected_count.cpu().numpy(),
        height.cpu().numpy(),
    )


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = create_agent()
    critic, mu, std = load_critic(device)

    results = []

    for path in sorted(SNAPS.glob("*.pt")):
        record = torch.load(
            path, map_location="cpu", weights_only=False
        )

        blocks, _, chosen, error = reconstruct(
            agent, record
        )

        if error > 2e-5:
            raise RuntimeError("Candidate reconstruction failed")

        original_report = json.loads(
            (
                BRANCHES /
                f"scene{record['scene']}_step{record['step']}.json"
            ).read_text()
        )

        sim = VariedBoxEnv(
            config=record["config"], resolution=128
        )

        final_frames = []
        physical = []

        try:
            for actions in blocks:
                restore(sim, record["sim"])

                for action_block in actions:
                    for action in action_block:
                        sim.step(action)

                final_frames.append(image(sim))

                stable = sim.score(window=31)
                physical.append({
                    "height": float(stable["height_m"]),
                    "count": int(stable["object_count"]),
                })

        finally:
            sim.close()

        latent_chunks = []

        for start in range(0, len(final_frames), 4):
            frames = np.stack(
                final_frames[start:start + 4]
            )
            latent_chunks.append(
                agent._encode(frames).detach()
            )

        latents = torch.cat(latent_chunks)
        predicted_count, predicted_height = predict(
            critic, mu, std, latents
        )

        actual_height = np.array([
            x["height"] for x in physical
        ])
        actual_count = np.array([
            x["count"] for x in physical
        ])

        critic_choice = int(np.argmax(predicted_height))
        critic_count_choice = int(np.argmax(predicted_count))
        oracle = int(np.argmax(actual_height))

        item = {
            "scene": int(record["scene"]),
            "step": int(record["step"]),
            "baseline_choice": int(chosen),
            "critic_height_choice": critic_choice,
            "critic_count_choice": critic_count_choice,
            "oracle_height_choice": oracle,
            "baseline_actual_height": float(
                actual_height[chosen]
            ),
            "critic_actual_height": float(
                actual_height[critic_choice]
            ),
            "oracle_actual_height": float(
                actual_height[oracle]
            ),
            "baseline_actual_count": int(
                actual_count[chosen]
            ),
            "critic_actual_count": int(
                actual_count[critic_choice]
            ),
            "height_mae_m": float(np.mean(
                np.abs(predicted_height - actual_height)
            )),
            "count_mae": float(np.mean(
                np.abs(predicted_count - actual_count)
            )),
            "predicted_heights": predicted_height.tolist(),
            "actual_heights": actual_height.tolist(),
            "predicted_counts": predicted_count.tolist(),
            "actual_counts": actual_count.tolist(),
        }

        results.append(item)

        print(
            f"scene={item['scene']} step={item['step']} "
            f"WM={item['baseline_actual_height']:.3f} "
            f"critic={item['critic_actual_height']:.3f} "
            f"oracle={item['oracle_actual_height']:.3f} "
            f"height_MAE={item['height_mae_m']:.3f}",
            flush=True,
        )

    OUT.write_text(json.dumps(results, indent=2))

    print("\n===== RESULTS =====")
    print("Decision states:", len(results))
    for key in (
        "baseline_actual_height",
        "critic_actual_height",
        "oracle_actual_height",
        "height_mae_m",
        "count_mae",
    ):
        print(
            key,
            round(float(np.mean([
                r[key] for r in results
            ])), 5),
        )

    improvements = sum(
        r["critic_actual_height"] >
        r["baseline_actual_height"] + 1e-5
        for r in results
    )

    regressions = sum(
        r["critic_actual_height"] <
        r["baseline_actual_height"] - 1e-5
        for r in results
    )

    print("Critic improved decisions:", improvements)
    print("Critic regressed decisions:", regressions)
    print("Output:", OUT)


if __name__ == "__main__":
    main()
