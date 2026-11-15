"""Online RGB drop detection during original frozen JEPA MPC.

Targeted integration test:
  scene 100164
  blue-object transport failure

No privileged physical labels enter the detector.
Stores an exact simulator and planner checkpoint at detection.
"""

from collections import defaultdict
from pathlib import Path
import copy
import hashlib

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.task import StackTaskEnv, TaskConfig
from assignment.training.planning.evaluate import scene_goal_frames

from experiments.candidate_audit.two_phase import (
    create_agent,
    image,
    snapshot,
    GOALS,
)
from experiments.object_recovery.track_rgb import (
    color_masks,
    components,
)
from experiments.object_recovery.detect_drops import (
    build_tracks,
    detect_events,
)

SCENE = 100164
MAX_TEST_STEPS = 210

OUT = Path("experiments/object_recovery")
OUT.mkdir(parents=True, exist_ok=True)


class OnlineDropObserver:
    def __init__(self):
        self.grouped = defaultdict(list)
        self.last_step = -1
        self.reported = set()

    def update(self, step, tiled_rgb):
        """Consume one new two-camera observation.

        The current implementation reconstructs short tracks
        from accumulated observations for simplicity.
        It never inspects future frames.
        """

        if step <= self.last_step:
            raise ValueError("RGB observations must be chronological")

        self.last_step = step

        # Two horizontally tiled 128x128 RGB views.
        assert tiled_rgb.shape == (128, 256, 3)

        for camera in (0, 1):
            frame = tiled_rgb[
                :, camera * 128:(camera + 1) * 128
            ]

            blue_mask = color_masks(frame)["blue"]

            for d in components(blue_mask):
                self.grouped[
                    (SCENE, camera, "blue", step)
                ].append({
                    "step": step,
                    "x": float(d["cx"]),
                    "y": float(d["cy"]),
                    "area": int(d["area"]),
                })

        camera_events = {}
        camera_tracks = {}

        for camera in (0, 1):
            tracks = build_tracks(
                self.grouped, SCENE, camera, "blue"
            )

            camera_tracks[camera] = {
                track["id"]: track
                for track in tracks
            }

            events = []

            for track in tracks:
                events.extend(detect_events(track))

            # An event can only be confirmed after all
            # settling observations have arrived.
            camera_events[camera] = [
                e for e in events
                if e["confirmed_step"] <= step
            ]

        for a in camera_events[0]:
            for b in camera_events[1]:

                if abs(
                    a["fall_end"] - b["fall_end"]
                ) > STRIDE:
                    continue

                key = (
                    a["fall_end"],
                    b["fall_end"],
                )

                if key in self.reported:
                    continue

                self.reported.add(key)

                # Retrieve the latest observation of
                # each associated tracked component.
                pixels = []

                for camera, event in (
                    (0, a),
                    (1, b),
                ):
                    track = camera_tracks[camera][
                        event["track"]
                    ]

                    point = track["points"][-1]

                    pixels.append([
                        point["x"],
                        point["y"],
                    ])

                return {
                    "detected_step": int(step),
                    "fall_start": int(
                        min(a["fall_start"], b["fall_start"])
                    ),
                    "fall_end": int(
                        max(a["fall_end"], b["fall_end"])
                    ),
                    "color": "blue",
                    "pixels": pixels,
                    "camera_events": [a, b],
                }

        return None


def planner_state(agent):
    """Save the planner state before processing the
    observation that triggered recovery.
    """

    def cpu_list(values):
        return [
            x.detach().cpu().clone()
            for x in values
        ]

    return {
        "index": int(agent.index),
        "generator_state":
            agent.generator.get_state().clone(),
        "frames": cpu_list(agent.frames),
        "history": cpu_list(agent.history),
        "executed": cpu_list(agent.executed),
        "queue": [
            np.asarray(x).copy()
            for x in agent.queue
        ],
        "last_distance": (
            None if agent.last_distance is None
            else agent.last_distance.detach().cpu().clone()
        ),
    }


def main():
    torch.set_num_threads(1)

    agent = create_agent()

    goals, init_frame = scene_goal_frames(
        GOALS, SCENE
    )

    agent.reset(
        goal_frames=goals,
        init_frame=init_frame,
        seed=SCENE,
    )

    env = StackTaskEnv(
        TaskConfig(
            target_count=4,
            horizon=1800,
            terminate_on_ground=False,
        ),
        SCENE,
    )

    env.reset(("init", SCENE))
    env.env.resolution = 128

    observer = OnlineDropObserver()

    detected = None
    block = None

    try:
        for step in range(MAX_TEST_STEPS):

            if step % STRIDE == 0:
                frame = image(env.env)

                detected = observer.update(
                    step, frame
                )

                if detected is not None:
                    # This snapshot is taken BEFORE calling
                    # agent.step(frame), so agent history
                    # remains aligned with the preceding
                    # executed actuator block.
                    record = {
                        "scene": SCENE,
                        "step": step,
                        "config": copy.deepcopy(
                            env.env.config
                        ),
                        "sim": snapshot(env.env),
                        "planner": planner_state(agent),
                        "detector": detected,
                        "frame": frame.copy(),
                        "frame_sha256":
                            hashlib.sha256(
                                frame.tobytes()
                            ).hexdigest(),
                    }

                    output = (
                        OUT /
                        "online_drop_snapshot.pt"
                    )

                    torch.save(record, output)

                    print(
                        "\n========== ONLINE DROP DETECTED ==========",
                        flush=True,
                    )
                    print(
                        "Current step:",
                        step,
                        flush=True,
                    )
                    print(
                        "Fall interval:",
                        detected["fall_start"],
                        "->",
                        detected["fall_end"],
                        flush=True,
                    )
                    print(
                        "Color:",
                        detected["color"],
                        flush=True,
                    )
                    print(
                        "Camera pixels:",
                        np.round(
                            detected["pixels"], 2
                        ),
                        flush=True,
                    )
                    print(
                        "Planner goal index:",
                        agent.index,
                        flush=True,
                    )
                    print(
                        "[SAVED]",
                        output,
                        flush=True,
                    )

                    break

                block = agent.step(frame)

                if step % 25 == 0:
                    print(
                        f"[JEPA] step={step:3d} "
                        f"goal={agent.index}",
                        flush=True,
                    )

            _, _, terminated, truncated, info = (
                env.step(block[step % STRIDE])
            )

            if terminated or truncated:
                print(
                    "[STOP] Original episode terminated",
                    step,
                )
                break

        if detected is None:
            print(
                "[RESULT] No confirmed stereo drop "
                f"within {MAX_TEST_STEPS} steps"
            )

    finally:
        env.close()


if __name__ == "__main__":
    main()
