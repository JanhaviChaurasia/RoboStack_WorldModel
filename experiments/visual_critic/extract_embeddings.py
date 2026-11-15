import argparse
import re
from pathlib import Path

import numpy as np
import torch

from assignment.training.planning.agent import GoalPlanningAgent


def split_for_scene(scene):
    if 3100 <= scene <= 3115:
        return "train"
    if 3116 <= scene <= 3119:
        return "val"
    if 3120 <= scene <= 3123:
        return "test"
    raise ValueError(f"Unexpected scene: {scene}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path,
        default=Path(
            "experiments/visual_critic/scripted_train24"
        ),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path(
            "experiments/visual_critic/features.npz"
        ),
    )
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    torch.set_num_threads(1)

    agent = GoalPlanningAgent(
        "checkpoints/policy/df-smwm-c1-sigma04/policy.pt",
        device="cuda",
        world_model="checkpoints/jepa/smwm-c3/model.pt",
    )

    features = []
    counts = []
    heights = []
    instant_heights = []
    scenes = []
    splits = []
    conditions = []

    folders = sorted(
        (args.root / "episodes").glob("*")
    )

    for folder in folders:
        match = re.search(r"-s(\d+)-", folder.name)
        if match is None:
            continue

        scene = int(match.group(1))
        split = split_for_scene(scene)
        condition = (
            "noisy" if "-iid-" in folder.name
            else "nominal"
        )

        with np.load(
            folder / "observations.npz"
        ) as obs, np.load(
            folder / "privileged.npz"
        ) as priv:

            steps = obs["rgb_steps"].astype(np.int64)
            rgb = obs["rgb"]

            assert rgb.ndim == 5
            assert rgb.shape[1:] == (2, 128, 128, 3)
            assert len(rgb) == len(steps)
            assert steps.max() < len(
                priv["stable_height_m"]
            )

            # Same tiled (128,256,3) input as GoalPlanningAgent.
            frames = np.concatenate(
                [rgb[:, 0], rgb[:, 1]], axis=2
            )

            encoded = []

            for start in range(0, len(frames), args.batch):
                chunk = frames[start:start + args.batch]

                with torch.no_grad():
                    z = agent._encode(chunk)

                encoded.append(
                    z.detach().cpu().numpy()
                )

            z = np.concatenate(encoded).astype(np.float32)
            assert z.shape == (len(frames), 192)

            y_count = (
                priv["stable_component_mask"][steps]
                .sum(axis=1)
                .astype(np.int64)
            )
            y_height = (
                priv["stable_height_m"][steps]
                .astype(np.float32)
            )
            y_instant = (
                priv["instant_height_m"][steps]
                .astype(np.float32)
            )

        n = len(z)

        features.append(z)
        counts.append(y_count)
        heights.append(y_height)
        instant_heights.append(y_instant)
        scenes.extend([scene] * n)
        splits.extend([split] * n)
        conditions.extend([condition] * n)

        print(
            f"{folder.name}: {n} images "
            f"split={split} "
            f"count_range={y_count.min()}-{y_count.max()}",
            flush=True,
        )

    assert len(features) == 48, (
        f"Expected 48 episodes, found {len(features)}"
    )

    result = {
        "z": np.concatenate(features),
        "count": np.concatenate(counts),
        "height": np.concatenate(heights),
        "instant_height": np.concatenate(instant_heights),
        "scene": np.asarray(scenes, dtype=np.int32),
        "split": np.asarray(splits),
        "condition": np.asarray(conditions),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **result)

    print("\n===== FEATURE DATASET =====")
    for split in ("train", "val", "test"):
        mask = result["split"] == split
        print(
            split,
            "samples:", int(mask.sum()),
            "scenes:", len(set(result["scene"][mask])),
            "stable_count:",
            np.bincount(result["count"][mask], minlength=5),
        )

    print("Saved:", args.out)


if __name__ == "__main__":
    main()
