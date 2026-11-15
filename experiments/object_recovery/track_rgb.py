from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

try:
    from scipy import ndimage
except ImportError:
    raise SystemExit("scipy is required for connected components")

ROOT = Path("experiments")
INPUT = ROOT / "visual_critic/onpolicy"
OUTPUT = ROOT / "object_recovery"
OUTPUT.mkdir(parents=True, exist_ok=True)

SCENES = [100164, 100175]
STEPS = [100, 120, 125, 130, 135, 140, 150, 160, 180]

# Approximate color relationships, not exact rendered RGB values.
# These thresholds are intentionally provisional.
def color_masks(rgb):
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    blue = (
        (b > 0.20) &
        (b > 1.25 * r) &
        (b > 1.06 * g)
    )

    orange = (
        (r > 0.30) &
        (r > 1.20 * g) &
        (g > 1.25 * b)
    )

    purple = (
        (r > 0.18) &
        (b > 0.22) &
        (r > 1.20 * g) &
        (b > 1.20 * g) &
        (b < 1.9 * r)
    )

    return {
        "blue": blue,
        "orange": orange,
        "purple": purple,
    }


def components(mask, min_area=8):
    # Remove isolated noise but preserve small objects.
    mask = ndimage.binary_opening(
        mask, structure=np.ones((2, 2), dtype=bool)
    )

    labels, count = ndimage.label(mask)
    found = []

    for idx in range(1, count + 1):
        yy, xx = np.nonzero(labels == idx)

        if len(xx) < min_area:
            continue

        x0, x1 = int(xx.min()), int(xx.max())
        y0, y1 = int(yy.min()), int(yy.max())

        found.append({
            "cx": float(xx.mean()),
            "cy": float(yy.mean()),
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "area": int(len(xx)),
        })

    return sorted(found, key=lambda d: d["area"], reverse=True)


COLORS = {
    "blue": "cyan",
    "orange": "yellow",
    "purple": "magenta",
}


def main():
    rows = []

    fig, axes = plt.subplots(
        len(STEPS), 4, figsize=(17, 3.1 * len(STEPS))
    )

    for scene_col, scene in enumerate(SCENES):
        file = INPUT / f"scene{scene}.npz"

        with np.load(file) as data:
            rgb = data["rgb"]
            steps = (
                data["steps"]
                if "steps" in data.files
                else np.arange(len(rgb)) * 5
            )

        print(f"[DATA] scene={scene} rgb={rgb.shape} steps={steps.shape}")

        assert rgb.ndim == 5 and rgb.shape[1] == 2
        assert rgb.shape[2:] == (128, 128, 3)

        for i in range(len(rgb)):
            step = int(steps[i])

            for camera in range(2):
                masks = color_masks(rgb[i, camera])

                for color, mask in masks.items():
                    detections = components(mask)

                    for component_id, d in enumerate(detections):
                        rows.append({
                            "scene": scene,
                            "step": step,
                            "camera": camera,
                            "color": color,
                            "component": component_id,
                            **d,
                        })

        for row_idx, requested_step in enumerate(STEPS):
            frame_idx = int(np.argmin(np.abs(steps - requested_step)))
            actual_step = int(steps[frame_idx])

            for camera in range(2):
                ax = axes[row_idx, scene_col * 2 + camera]
                frame = rgb[frame_idx, camera]
                ax.imshow(frame)
                ax.set_axis_off()

                masks = color_masks(frame)

                for color, mask in masks.items():
                    for d in components(mask):
                        rect = Rectangle(
                            (d["x0"], d["y0"]),
                            d["x1"] - d["x0"] + 1,
                            d["y1"] - d["y0"] + 1,
                            fill=False,
                            edgecolor=COLORS[color],
                            linewidth=1.4,
                        )
                        ax.add_patch(rect)
                        ax.plot(
                            d["cx"], d["cy"], ".",
                            color=COLORS[color], markersize=4
                        )

                ax.set_title(
                    f"Scene {scene} | camera {camera} | step {actual_step}",
                    fontsize=9,
                )

    output_csv = OUTPUT / "rgb_detections.csv"

    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scene", "step", "camera", "color",
                "component", "cx", "cy",
                "x0", "y0", "x1", "y1", "area",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    fig.tight_layout()
    output_image = OUTPUT / "color_tracking_montage.png"
    fig.savefig(output_image, dpi=140)
    plt.close(fig)

    print(f"[SAVED] {output_csv}")
    print(f"[SAVED] {output_image}")

    for scene in SCENES:
        for camera in range(2):
            for color in COLORS:
                subset = [
                    r for r in rows
                    if r["scene"] == scene
                    and r["camera"] == camera
                    and r["color"] == color
                ]

                unique_steps = len(set(r["step"] for r in subset))

                print(
                    f"[DETECT] scene={scene} camera={camera} "
                    f"color={color} "
                    f"frames={unique_steps}/359 "
                    f"components={len(subset)}"
                )


if __name__ == "__main__":
    main()
