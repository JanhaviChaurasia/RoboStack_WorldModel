"""Evaluate single-frame and temporal task critics on MPC candidate branches."""
import json
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import (
    create_agent, reconstruct, restore, image,
)
from experiments.visual_critic.train_temporal import StabilityCritic

ROOT = Path("experiments/visual_critic")
SNAPS = Path(
    "experiments/candidate_audit/two_phase_results/snapshots"
)
OUTPUT = ROOT / "mpc_critic_adaptation_comparison.json"


def load_critic(name, device):
    ckpt = torch.load(
        (ROOT / "adapted/single.pt" if name == "adapted"
         else ROOT / "temporal" / f"{name}.pt"),
        map_location="cpu",
        weights_only=True,
    )
    model = StabilityCritic(ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = ckpt["feature_mean"].to(device)
    std = ckpt["feature_std"].to(device)
    return model, mean, std


@torch.no_grad()
def predict(model_info, features):
    model, mean, std = model_info
    x = (features.to(mean.device) - mean) / std
    logits, presence, _, height = model(x)
    return {
        "height": height.cpu().numpy(),
        "presence": torch.sigmoid(presence).cpu().numpy(),
        "count": logits.softmax(-1).cpu().numpy()
        @ np.arange(5, dtype=np.float32),
    }


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = create_agent()
    single = load_critic("single", device)
    temporal = load_critic("temporal", device)
    adapted = load_critic("adapted", device)

    results = []

    for path in sorted(SNAPS.glob("*.pt")):
        rec = torch.load(
            path, map_location="cpu", weights_only=False
        )
        actions, _, selected, error = reconstruct(agent, rec)
        assert error < 2e-5

        sim = VariedBoxEnv(
            config=rec["config"], resolution=128
        )
        sequences = []
        actual_height = []
        actual_count = []

        try:
            for candidate in actions:
                restore(sim, rec["sim"])

                # Real images sampled at five-control-step intervals.
                frames = [image(sim)]

                for block in candidate:
                    for action in block:
                        sim.step(action)
                    frames.append(image(sim))

                sequences.append(frames[-7:])

                score = sim.score(window=31)
                actual_height.append(float(score["height_m"]))
                actual_count.append(int(score["object_count"]))
        finally:
            sim.close()

        # Shape: 16 candidates x 7 frames x (128,256,3).
        flat_frames = np.stack(sequences).reshape(
            -1, 128, 256, 3
        )

        latent_batches = []
        for start in range(0, len(flat_frames), 16):
            latent_batches.append(
                agent._encode(flat_frames[start:start + 16])
                .detach()
            )
        z = torch.cat(latent_batches).reshape(
            len(actions), 7, 192
        )

        predictions = {
            "single": predict(single, z[:, -1]),
            "temporal": predict(temporal, z.flatten(1)),
            "adapted": predict(adapted, z[:, -1]),
        }

        heights = np.asarray(actual_height)
        counts = np.asarray(actual_count)

        item = {
            "scene": int(rec["scene"]),
            "step": int(rec["step"]),
            "baseline_choice": int(selected),
            "actual_height": heights.tolist(),
            "actual_count": counts.tolist(),
            "models": {},
        }

        for name, p in predictions.items():
            chosen = int(np.argmax(p["height"]))
            item["models"][name] = {
                "height": p["height"].tolist(),
                "presence": p["presence"].tolist(),
                "count": p["count"].tolist(),
                "chosen": chosen,
                "chosen_actual_height": float(heights[chosen]),
                "mae_m": float(
                    np.mean(np.abs(p["height"] - heights))
                ),
            }

        results.append(item)

        print(
            f"scene={rec['scene']} step={rec['step']} "
            f"baseline={heights[selected]:.3f} "
            f"single={item['models']['single']['chosen_actual_height']:.3f} "
            f"temporal={item['models']['temporal']['chosen_actual_height']:.3f} "
            f"oracle={heights.max():.3f}",
            flush=True,
        )

    OUTPUT.write_text(json.dumps(results, indent=2))

    print("\n===== MPC CRITIC COMPARISON =====")

    for name in ("single", "temporal", "adapted"):
        pred = np.concatenate([
            r["models"][name]["height"] for r in results
        ])
        actual = np.concatenate([
            r["actual_height"] for r in results
        ])
        presence = np.concatenate([
            r["models"][name]["presence"] for r in results
        ])

        zero = actual < 1e-5

        selected_heights = np.asarray([
            r["models"][name]["chosen_actual_height"]
            for r in results
        ])
        baseline_heights = np.asarray([
            r["actual_height"][r["baseline_choice"]]
            for r in results
        ])

        # Exact-zero detection is meaningful for this label,
        # but presence probability threshold is not calibrated.
        false_presence = int(
            ((presence >= 0.5) & zero).sum()
        )

        print(f"\n{name.upper()}")
        print("Overall MAE cm:",
              round(100*np.abs(pred-actual).mean(), 3))
        print("Zero MAE cm:",
              round(100*np.abs(pred[zero]-actual[zero]).mean(), 3))
        print("Positive MAE cm:",
              round(100*np.abs(pred[~zero]-actual[~zero]).mean(), 3))
        print("False stable-presence detections:",
              false_presence, "/", int(zero.sum()))
        print("Baseline selected mean cm:",
              round(100*baseline_heights.mean(), 3))
        print("Critic selected mean cm:",
              round(100*selected_heights.mean(), 3))
        print("Improved decisions:",
              int((selected_heights > baseline_heights + 1e-5).sum()))
        print("Regressed decisions:",
              int((selected_heights < baseline_heights - 1e-5).sum()))

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
