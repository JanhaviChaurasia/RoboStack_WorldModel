from pathlib import Path
from collections import Counter
import numpy as np
import sys

root = Path(
    sys.argv[1] if len(sys.argv) > 1
    else "experiments/visual_critic/scripted_pilot"
)

episodes = sorted(root.glob("episodes/*"))

assert episodes, f"No episodes under {root}"

all_counts = []
all_heights = []
all_stages = []

for folder in episodes:
    obs_file = folder / "observations.npz"
    priv_file = folder / "privileged.npz"

    if not (obs_file.exists() and priv_file.exists()):
        continue

    with np.load(obs_file) as obs, np.load(priv_file) as priv:
        steps = obs["rgb_steps"].astype(int)
        rgb = obs["rgb"]

        assert len(steps) == len(rgb)
        assert steps.min() >= 0
        assert steps.max() < len(priv["stable_height_m"])

        # Crucial: align privileged labels to actual RGB timestamps.
        stable_count = (
            priv["stable_component_mask"][steps]
            .sum(axis=1)
        )
        stable_height = priv["stable_height_m"][steps]
        instant_height = priv["instant_height_m"][steps]
        stage = priv["stage"][steps]

        all_counts.extend(stable_count.tolist())
        all_heights.extend(stable_height.tolist())
        all_stages.extend(stage.tolist())

        print(f"\nEpisode: {folder.name}")
        print("  RGB pairs:", len(rgb))
        print("  Stable count distribution:",
              dict(sorted(Counter(stable_count.tolist()).items())))
        print("  Stage distribution:",
              dict(sorted(Counter(stage.tolist()).items())))
        print("  Max stable height:",
              round(float(stable_height.max()), 4))
        print("  Max instantaneous height:",
              round(float(instant_height.max()), 4))
        print("  Nonzero stable-height fraction:",
              round(float(np.mean(stable_height > 0)), 3))

print("\n========== TOTAL ==========")
print("Episodes:", len(episodes))
print("RGB samples:", len(all_counts))
print("Stable counts:", dict(sorted(Counter(all_counts).items())))
print("Stages:", dict(sorted(Counter(all_stages).items())))
print("Nonzero stable-height fraction:",
      round(float(np.mean(np.array(all_heights) > 0)), 3))
