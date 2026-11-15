from pathlib import Path
import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent

ROOT = Path("experiments/visual_critic")
SOURCE = ROOT / "onpolicy"
DEST = ROOT / "onpolicy_features.npz"

torch.set_num_threads(1)

agent = GoalPlanningAgent(
    "checkpoints/policy/df-smwm-c1-sigma04/policy.pt",
    device="cuda",
    world_model="checkpoints/jepa/smwm-c3/model.pt",
)

all_z, all_h, all_y, all_scenes = [], [], [], []

for path in sorted(SOURCE.glob("scene*.npz")):
    with np.load(path) as d:
        rgb = d["rgb"]
        height = d["height"].astype(np.float32)
        count = d["count"].astype(np.int64)
        scene = int(d["scene"])

    assert rgb.ndim == 5
    assert rgb.shape[1:] == (2, 128, 128, 3)
    assert len(rgb) == len(height) == len(count)

    frames = np.ascontiguousarray(
        np.concatenate([rgb[:, 0], rgb[:, 1]], axis=2)
    )

    chunks = []

    with torch.inference_mode():
        for start in range(0, len(frames), 32):
            z = agent._encode(frames[start:start + 32])
            chunks.append(z.cpu().numpy())

    z = np.concatenate(chunks).astype(np.float32)

    assert z.shape == (len(rgb), 192)

    all_z.append(z)
    all_h.append(height)
    all_y.append(count)
    all_scenes.extend([scene] * len(z))

    print(
        f"scene={scene} frames={len(z)} "
        f"max_count={count.max()} "
        f"zero_fraction={np.mean(height == 0):.3f}",
        flush=True,
    )

assert len(all_z) == 30, f"Expected 30 episodes, found {len(all_z)}"

np.savez_compressed(
    DEST,
    z=np.concatenate(all_z),
    height=np.concatenate(all_h),
    count=np.concatenate(all_y),
    scene=np.asarray(all_scenes, np.int32),
)

print("\nSaved:", DEST)
print("Total embeddings:", sum(len(x) for x in all_z))
