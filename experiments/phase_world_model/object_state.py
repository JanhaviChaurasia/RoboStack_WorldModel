"""Object-centric RGB state for offline world-model experiments.

Input: 128x256 RGB frame containing two 128x128 camera views.
Output: fixed-size object detections and visibility features.

No simulator access, no privileged object state, no camera-pose
assumptions. Coordinates here are normalized IMAGE coordinates.
"""

import cv2
import numpy as np


COLORS = ("blue", "purple", "orange")

# OpenCV HSV ranges. These are initial segmentation thresholds,
# not a calibrated 3D estimator.
HSV_RANGES = {
    "blue": ((90, 65, 35), (130, 255, 255)),
    "purple": ((125, 55, 30), (170, 255, 255)),
    "orange": ((3, 85, 45), (27, 255, 255)),
}

MIN_AREA = 12
MAX_OBJECTS_PER_COLOR = 3


def detect_view(image):
    image = np.asarray(image, dtype=np.uint8)
    assert image.shape == (128, 128, 3)

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    output = {}

    for color in COLORS:
        lower, upper = HSV_RANGES[color]

        mask = cv2.inRange(
            hsv,
            np.asarray(lower, dtype=np.uint8),
            np.asarray(upper, dtype=np.uint8),
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
        )

        detections = []

        for idx in range(1, count):
            x, y, w, h, area = stats[idx]

            if area < MIN_AREA:
                continue

            cx, cy = centroids[idx]

            # Component compactness is a segmentation-quality
            # descriptor, not a calibrated probability.
            occupancy = float(area / max(1, w * h))

            detections.append({
                "cx": float(cx / 128.0),
                "cy": float(cy / 128.0),
                "width": float(w / 128.0),
                "height": float(h / 128.0),
                "area": float(area / (128 * 128)),
                "occupancy": occupancy,
                "visible": 1.0,
            })

        detections.sort(
            key=lambda d: d["area"],
            reverse=True,
        )

        output[color] = detections[
            :MAX_OBJECTS_PER_COLOR
        ]

    return output


def extract_object_state(rgb):
    rgb = np.asarray(rgb, dtype=np.uint8)

    if rgb.shape != (128, 256, 3):
        raise ValueError(
            f"Expected (128,256,3), got {rgb.shape}"
        )

    return {
        "camera_0": detect_view(rgb[:, :128]),
        "camera_1": detect_view(rgb[:, 128:]),
    }


def vectorize_state(state):
    """Fixed-size object-centric feature vector.

    Each camera/color has up to 3 object slots.
    Missing slots are zeros with visibility=0.
    """
    features = []

    for camera in ("camera_0", "camera_1"):
        for color in COLORS:
            detections = state[camera][color]

            features.append(
                min(len(detections), 3) / 3.0
            )

            for slot in range(MAX_OBJECTS_PER_COLOR):
                if slot < len(detections):
                    d = detections[slot]

                    features.extend([
                        d["cx"],
                        d["cy"],
                        d["width"],
                        d["height"],
                        d["area"],
                        d["occupancy"],
                        1.0,
                    ])
                else:
                    features.extend([0.0] * 7)

    return np.asarray(features, dtype=np.float64)


def state_summary(state):
    return {
        camera: {
            color: len(state[camera][color])
            for color in COLORS
        }
        for camera in ("camera_0", "camera_1")
    }
