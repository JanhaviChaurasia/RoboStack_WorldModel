"""Record JEPA-aligned RGB/action/physical-label trajectories.

Observations are captured every STRIDE executed control steps.
Physical labels are OFFLINE supervision only.

The recorder is passive: it never selects or modifies actions.
"""

import json
from pathlib import Path

import numpy as np

from assignment.training.data.cache import STRIDE
from experiments.world_model_transfer.phase_recorder import (
    capture_physical_label,
)


class JEPAAlignedRecorder:
    def __init__(self, sim):
        self.sim = sim
        self.stride = int(STRIDE)

        assert self.stride == 5, self.stride
        assert int(sim.elapsed_steps) == 0

        self.start_step = int(sim.elapsed_steps)

        self.actions = []
        self.frames = [self.render()]
        self.physical = [self.label()]
        self.steps = [self.start_step]

        self.original_step = sim.step
        sim.step = self.recorded_step

    def render(self):
        frames = self.sim.render()

        return np.ascontiguousarray(
            np.concatenate(frames[:2], axis=1),
            dtype=np.uint8,
        )

    def label(self):
        return json.dumps(
            capture_physical_label(self.sim),
            sort_keys=True,
        )

    def recorded_step(self, action):
        a = np.asarray(
            action, dtype=np.float32
        ).copy()

        result = self.original_step(action)

        self.actions.append(a)

        if len(self.actions) % self.stride == 0:
            self.frames.append(self.render())
            self.physical.append(self.label())
            self.steps.append(
                int(self.sim.elapsed_steps)
            )

        return result

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        complete_blocks = (
            len(self.actions) // self.stride
        )

        assert len(self.frames) == complete_blocks + 1
        assert len(self.physical) == complete_blocks + 1
        assert len(self.steps) == complete_blocks + 1

        blocks = np.asarray(
            self.actions[:complete_blocks * self.stride],
            dtype=np.float32,
        ).reshape(
            complete_blocks, self.stride, 25
        )

        frames = np.stack(self.frames)
        steps = np.asarray(self.steps, dtype=np.int64)

        assert frames.shape[1:] == (128, 256, 3)
        assert blocks.shape[1:] == (5, 25)
        assert np.all(np.diff(steps) == 5)

        np.savez_compressed(
            path,
            frames=frames,
            action_blocks=blocks,
            physical_labels=np.asarray(self.physical),
            steps=steps,
            metadata=np.asarray(
                json.dumps({
                    "stride": self.stride,
                    "recorded_steps": int(
                        complete_blocks * self.stride
                    ),
                    "discarded_tail_steps": int(
                        len(self.actions) % self.stride
                    ),
                    "recording_start_step": self.start_step,
                    "label_usage": "offline_only",
                })
            ),
        )

        print(
            "[JEPA RECORD]",
            f"blocks={complete_blocks}",
            f"frames={len(frames)}",
            f"physical_labels={len(self.physical)}",
            f"path={path}",
            flush=True,
        )
