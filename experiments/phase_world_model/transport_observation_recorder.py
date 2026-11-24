"""Passive observation recorder for existing transport localization calls.

No sim.step calls, motion commands, or controller parameter changes.

RGB/proprio are decision-time observations.
Privileged labels are recorded for offline supervision only.
"""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from experiments.phase_world_model.physical_labels import (
    capture_physical_label,
)


class TransportObservationRecorder:
    def __init__(self, sim, controller, directory):
        self.sim = sim
        self.controller = controller
        self.directory = Path(directory)
        self.start_step = int(sim.elapsed_steps)
        self.held_checks = 0
        self.events = []
        self.images = []
        self.physical = []

    def capture(self, event, mode=None, result=None, error=None):
        # Rendering and reading state do not advance simulation.
        rgb = np.ascontiguousarray(
            np.concatenate(
                self.sim.render()[:2], axis=1
            ),
            dtype=np.uint8,
        )

        wrist = np.asarray(
            self.sim.proprio(), dtype=float
        ).reshape(-1)[:3].copy()

        physical = capture_physical_label(self.sim)

        self.images.append(rgb)
        self.physical.append(physical)

        xyz = None
        residual_mm = None

        if result is not None:
            position, residual = result

            if position is not None:
                xyz = np.asarray(
                    position, dtype=float
                ).tolist()

            if residual is not None:
                residual_mm = 1000 * float(residual)

        self.events.append({
            "event": event,
            "mode": mode,
            "step": int(self.sim.elapsed_steps),
            "relative_step": (
                int(self.sim.elapsed_steps)
                - self.start_step
            ),
            "wrist_xyz": wrist.tolist(),
            "selected_xyz": xyz,
            "selected_residual_mm": residual_mm,
            "localization_available": xyz is not None,
            "error": error,
            "image_index": len(self.images) - 1,
            "physical_label_index": len(self.physical) - 1,
        })

    def save(self, result=None, error=None):
        self.directory.mkdir(
            parents=True, exist_ok=True
        )

        target = int(self.controller.target)
        start = self.start_step
        name = f"transport_target{target}_start{start}.npz"
        path = self.directory / name

        if path.exists():
            raise RuntimeError(
                f"Refusing to overwrite observation: {path}"
            )

        success = (
            bool(result[0])
            if isinstance(result, tuple) and result
            else False
        )

        reason = (
            result[1]
            if isinstance(result, tuple) and len(result) > 1
            else error
        )

        metadata = {
            "target": target,
            "color": str(self.controller.color),
            "start_step": start,
            "end_step": int(self.sim.elapsed_steps),
            "duration_steps": (
                int(self.sim.elapsed_steps) - start
            ),
            "controller_success": success,
            "controller_reason": reason,
            "recording_method": "passive_locate_wrapper",
            "offline_physical_supervision": True,
            "check_count": self.held_checks,
        }

        np.savez_compressed(
            path,
            metadata=np.asarray(
                json.dumps(metadata, sort_keys=True)
            ),
            events=np.asarray(
                json.dumps(self.events, sort_keys=True)
            ),
            rgb=np.stack(self.images),
            physical_labels=np.asarray(
                json.dumps(self.physical, sort_keys=True)
            ),
        )

        print(
            f"[TRANSPORT OBS] {path} "
            f"checks={self.held_checks} "
            f"events={len(self.events)} "
            f"success={success} reason={reason}",
            flush=True,
        )

        return path


@contextmanager
def observe_transport(sim, controller, directory):
    """Instrument only the lifetime of an existing transport call."""
    recorder = TransportObservationRecorder(
        sim, controller, directory
    )

    original_locate = controller.locate
    recorder.capture("before_clearance")

    def observed_locate(*args, **kwargs):
        mode = kwargs.get("mode", "held")

        if mode == "held":
            recorder.held_checks += 1

            if recorder.held_checks == 1:
                event = "clearance_check"
            elif recorder.held_checks == 2:
                event = "post_prefix_reference"
            else:
                event = "transport_tracking"
        else:
            event = "ground_diagnostic"

        try:
            result = original_locate(*args, **kwargs)
        except BaseException as exc:
            recorder.capture(
                event, mode=mode,
                error=f"{type(exc).__name__}: {exc}"
            )
            raise

        recorder.capture(
            event, mode=mode, result=result
        )

        return result

    controller.locate = observed_locate

    try:
        yield recorder
    finally:
        controller.locate = original_locate


def run_observed_clearance_transport(
    sim, controller, existing_fn
):
    """Opt-in wrapper preserving existing_fn exactly."""
    directory = os.environ.get(
        "ROBO_TRANSPORT_OBS_DIR"
    )

    if not directory:
        return existing_fn(sim, controller)

    with observe_transport(
        sim, controller, directory
    ) as recorder:
        result = None
        error = None

        try:
            result = existing_fn(sim, controller)
            return result
        except BaseException as exc:
            error = (
                f"{type(exc).__name__}: {exc}"
            )
            raise
        finally:
            recorder.capture("terminal")
            recorder.save(
                result=result, error=error
            )
