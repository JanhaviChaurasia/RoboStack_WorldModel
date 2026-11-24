"""Passive pre-action RGB recorder for four-object MPC.

Enabled only when ROBO_DECISION_RGB_DIR is set.

Records the exact observation at the planning boundary.
Never advances simulation or changes controller actions.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


def normalize_rgb(rendered):
    """Accept either tiled RGB or a two-camera image array."""
    rgb = np.asarray(rendered)

    if rgb.shape == (2, 128, 128, 3):
        rgb = np.concatenate([rgb[0], rgb[1]], axis=1)

    if rgb.shape != (128, 256, 3):
        raise ValueError(
            f"Unexpected RGB observation shape: {rgb.shape}"
        )

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def record_decision_rgb(sim, result, decision):
    directory = os.environ.get("ROBO_DECISION_RGB_DIR")

    if not directory:
        return None

    scene = int(result["scene"])
    step = int(decision["step"])
    layer = len(result["decisions"])
    object_id = int(decision["chosen_id"])

    # Caller must provide a distinct directory for each
    # independently executed episode/forced-choice branch.
    folder = Path(directory) / f"scene_{scene}"

    path = folder / (
        f"decision_layer{layer}_"
        f"step{step}_object{object_id}.npz"
    )

    if path.exists():
        raise RuntimeError(
            f"Refusing to overwrite RGB observation: {path}"
        )

    rgb = normalize_rgb(sim.render())

    metadata = {
        "scene": scene,
        "layer": layer,
        "decision_index": layer - 1,
        "step": step,
        "chosen_id": object_id,
        "forced_first_object":
            decision.get("forced_first_object"),
        "planner_mode": decision.get("planner_mode"),
        "provisional_stack":
            decision["provisional_stack"],
        "candidate_observations":
            decision["candidate_observations"],
        "support_height_m":
            decision["support_height_m"],
        "remaining_steps": decision["remaining"],
        "rgb_sha256":
            hashlib.sha256(rgb.tobytes()).hexdigest(),
        "observation_semantics":
            "pre_action_decision_rgb",
    }

    folder.mkdir(parents=True, exist_ok=True)

    # Exclusive creation prevents accidental overwrites.
    with path.open("xb") as file:
        np.savez_compressed(
            file,
            rgb=rgb,
            metadata=np.asarray(
                json.dumps(metadata, sort_keys=True)
            ),
        )

    print(
        f"[DECISION RGB] scene={scene} "
        f"layer={layer} object={object_id} "
        f"step={step} shape={rgb.shape}",
        flush=True,
    )

    return path
