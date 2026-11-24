"""Passive recorder for observed manipulation-phase transitions.

All motion belongs to the existing controller. The recorder only
observes simulator images, proprioception and the existing Trace.
"""
import json
import hashlib
from pathlib import Path

import numpy as np
from experiments.phase_world_model.physical_labels import capture_physical_label


class PhaseRecorder:
    def __init__(self, sim, trace, directory, enabled=False, label_physics=False):
        self.sim = sim
        self.trace = trace
        self.directory = Path(directory)
        self.enabled = enabled
        self.label_physics = bool(enabled and label_physics)
        self.index = 0

        if enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def run(self, name, fn, success, params=None):
        if not self.enabled:
            return fn()

        start_step = int(self.sim.elapsed_steps)
        action_start = len(self.trace.actions)
        rgb_before = self.trace.tiled(self.sim)
        proprio_before = np.asarray(
            self.sim.proprio(), dtype=np.float32
        ).copy()

        physical_before = (
            capture_physical_label(self.sim)
            if self.label_physics else None
        )

        result = None
        error = None

        try:
            result = fn()
            return result
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            end_step = int(self.sim.elapsed_steps)
            actions = np.asarray(
                self.trace.actions[action_start:],
                dtype=np.float32,
            ).reshape(-1, 25)

            rgb_after = self.trace.tiled(self.sim)
            proprio_after = np.asarray(
                self.sim.proprio(), dtype=np.float32
            ).copy()

            physical_after = (
                capture_physical_label(self.sim)
                if self.label_physics else None
            )

            passed = (
                bool(success(result))
                if error is None else False
            )

            reason = error
            if reason is None and not passed:
                if isinstance(result, tuple) and len(result) > 1:
                    reason = str(result[1])
                else:
                    reason = "unsuccessful"

            metadata = {
                "phase": name,
                "start_step": start_step,
                "end_step": end_step,
                "duration_steps": end_step - start_step,
                "success": passed,
                "reason": reason,
                "params": params or {},
                "sim_status": str(self.sim.status),
            }

            if len(actions) != end_step - start_step:
                raise RuntimeError(
                    f"Trace mismatch in {name}: "
                    f"{len(actions)} actions but "
                    f"{end_step-start_step} elapsed steps"
                )

            path = self.directory / (
                f"{self.index:03d}_{name}.npz"
            )
            self.index += 1

            payload = {
                "metadata": np.asarray(
                    json.dumps(metadata, sort_keys=True)
                ),
                "rgb_before": rgb_before,
                "rgb_after": rgb_after,
                "proprio_before": proprio_before,
                "proprio_after": proprio_after,
                "actions": actions,
            }

            if self.label_physics:
                payload["physical_before"] = np.asarray(
                    json.dumps(physical_before, sort_keys=True)
                )
                payload["physical_after"] = np.asarray(
                    json.dumps(physical_after, sort_keys=True)
                )

            np.savez_compressed(path, **payload)

            print(
                f"[PHASE] {name} "
                f"success={passed} "
                f"steps={end_step-start_step} "
                f"reason={reason}",
                flush=True,
            )


def save_execution_audit(sim, trace, path):
    """Comparable trace fingerprint with recorder enabled/disabled."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    actions = np.asarray(
        trace.actions, dtype=np.float32
    ).reshape(-1, 25)

    data = {
        "elapsed_steps": int(sim.elapsed_steps),
        "recorded_actions": len(actions),
        "action_sha256": hashlib.sha256(
            np.ascontiguousarray(actions).tobytes()
        ).hexdigest(),
        "last_proprio": np.asarray(
            sim.proprio(), dtype=float
        ).tolist(),
        "status": str(sim.status),
    }

    path.write_text(json.dumps(data, indent=2))
    print("[EXECUTION AUDIT]", path, flush=True)
