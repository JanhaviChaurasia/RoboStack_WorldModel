"""Matched second-layer release experiment on an independently prepared scene.

Uses RGB and wrist proprioception for control.
Uses privileged score only after completing each branch.
Does not modify the original aligned snapshot.
"""
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore, snapshot
from experiments.object_recovery.run_integrated import RecoveryController

STRIDE = 5
RGB_BIAS = -0.0075


def tiled(sim):
    return np.ascontiguousarray(
        np.concatenate(sim.render()[:2], axis=1),
        dtype=np.uint8,
    )


class Trace:
    def __init__(self, sim, context=None, prior=None):
        self.sim = sim
        self.actions = []
        self.future_frames = []
        self.frames = deque(maxlen=3)
        self.blocks = deque(maxlen=2)

        if context is None:
            self.frames.append(tiled(sim))
        else:
            for frame in context:
                self.frames.append(frame.copy())
            for block in prior:
                self.blocks.append(block.copy())

        original_step = sim.step

        def traced_step(action):
            action = np.asarray(
                action, dtype=np.float32
            ).copy()

            result = original_step(action)
            self.actions.append(action)

            if len(self.actions) % STRIDE == 0:
                block = np.stack(
                    self.actions[-STRIDE:]
                )
                self.blocks.append(block)
                frame = tiled(sim)
                self.frames.append(frame)
                self.future_frames.append(frame)

            return result

        sim.step = traced_step

    def context(self):
        assert len(self.actions) % STRIDE == 0
        assert len(self.frames) == 3
        assert len(self.blocks) == 2
        return {
            "context_frames": np.stack(self.frames),
            "prior_actions": np.stack(self.blocks),
        }

    def future(self):
        assert len(self.actions) % STRIDE == 0
        return {
            "future_actions": np.asarray(
                self.actions, dtype=np.float32
            ).reshape(-1, STRIDE, 25),
            "future_frames": np.asarray(
                self.future_frames, dtype=np.uint8
            ),
        }


def prepare(folder):
    source = folder / "second_aligned.pt"
    output = folder / "release_ready.pt"

    if output.exists():
        print("[REUSE]", output, flush=True)
        return torch.load(
            output, map_location="cpu", weights_only=False
        )

    rec = torch.load(
        source, map_location="cpu", weights_only=False
    )

    sim = VariedBoxEnv(
        config=rec["config"], resolution=128
    )

    try:
        restore(sim, rec["sim"])
        assert sim.status == "running"

        trace = Trace(
            sim,
            context=rec["context_frames"],
            prior=rec["prior_actions"],
        )

        target = int(rec["target_object"])
        base = int(rec["base_id"])

        controller = RecoveryController(
            sim, target=target, color=rec["color"]
        )

        base_height = float(
            sim.config.objects[base].size[2]
        )
        target_height = float(
            sim.config.objects[target].size[2]
        )

        # The first box rests on the table (Z=0).
        # Its top surface is estimated from known dimensions.
        base_top_z = base_height

        visual_release_z = (
            base_top_z
            + target_height / 2
            + RGB_BIAS
        )

        current = np.asarray(
            rec["visual_object_xyz"], dtype=float
        ).copy()

        print("\n========== SECOND-LAYER LOWERING ==========")
        print("Scene:", rec["seed"])
        print("Base:", base, rec["base_color"])
        print("Target:", target, rec["color"])
        print("Base height:", base_height)
        print("Target height:", target_height)
        print("Initial RGB XYZ:", current.round(5))
        print("Visual release Z:", visual_release_z)
        print("Initial sim step:", sim.elapsed_steps)

        ready = False
        reason = "lowering_limit"

        for i in range(35):
            error_z = float(
                current[2] - visual_release_z
            )

            if error_z <= .004:
                ready = True
                reason = "release_height_reached"
                break

            before = sim.proprio()[:3].astype(float)
            desired = before.copy()
            desired[2] -= min(.005, error_z)

            for _ in range(STRIDE):
                if not controller.command(
                    desired,
                    controller.closed,
                    [.0015, .0015, .002],
                ):
                    reason = "episode_ended"
                    break

            if sim.status != "running":
                break

            after = sim.proprio()[:3].astype(float)
            prior_xyz = current + after - before

            updated, residual = controller.locate(
                prior=prior_xyz, mode="held"
            )

            if updated is None:
                reason = "tracking_lost"
                break

            current = np.asarray(updated, dtype=float)

            xy_error = float(np.linalg.norm(
                current[:2] - controller.goal
            ))

            print(
                f"[LOWER {i:02d}] "
                f"step={sim.elapsed_steps} "
                f"xyz={current.round(4)} "
                f"xy_cm={100*xy_error:.2f} "
                f"ray_mm={1000*residual:.2f}",
                flush=True,
            )

            if xy_error > .025:
                reason = "alignment_lost"
                break

        print("\n[READY]", ready, reason)
        print("Final RGB XYZ:", current.round(5))

        if not ready or sim.status != "running":
            print("[STOP] No release branches attempted")
            return None

        # Lowering uses exactly five commands per iteration.
        # The source snapshot is already stride aligned.
        assert len(trace.actions) % STRIDE == 0

        prepared = {
            **rec,
            "sim": snapshot(sim),
            "visual_object_xyz": current,
            "release_target_z": visual_release_z,
            "rgb_bias": RGB_BIAS,
            **trace.context(),
        }

        torch.save(prepared, output)
        print("[SAVED]", output, flush=True)
        print("[READY STEP]", sim.elapsed_steps, flush=True)

        return prepared

    finally:
        sim.close()


def branch(folder, prepared, name):
    output = folder / f"{name}.npz"

    if output.exists():
        print("[REUSE]", output, flush=True)
        return

    sim = VariedBoxEnv(
        config=prepared["config"], resolution=128
    )

    try:
        restore(sim, prepared["sim"])
        assert sim.status == "running"

        controller = RecoveryController(
            sim,
            target=int(prepared["target_object"]),
            color=prepared["color"],
        )

        trace = Trace(sim)

        print(f"\n========== BRANCH {name} ==========")
        print("Starting step:", sim.elapsed_steps)

        if name == "immediate_withdraw":
            success = bool(
                controller.nonterminal_withdraw()
            )

        elif name == "stationary_release":
            wrist = sim.proprio()[:3].astype(float)
            success = True

            for k in range(40):
                fraction = min(1.0, (k + 1) / 30.0)
                fingers = (
                    controller.closed
                    + fraction * (
                        controller.opened - controller.closed
                    )
                )
                if not controller.command(
                    wrist, fingers,
                    [.0015, .0015, .002],
                ):
                    success = False
                    break

            if success:
                for _ in range(15):
                    if not controller.command(
                        wrist, controller.opened,
                        [.0015, .0015, .002],
                    ):
                        success = False
                        break

            if success:
                success = bool(
                    controller.nonterminal_withdraw()
                )
        else:
            raise ValueError(name)

        if not success:
            print("[WARNING] Controller did not complete")

        # Save the visual/action trajectory before terminal
        # evaluation. Terminal physics is never used for control.
        n = len(trace.actions) // STRIDE

        actions = np.asarray(
            trace.actions[:n*STRIDE],
            dtype=np.float32,
        ).reshape(n, STRIDE, 25)

        frames = np.asarray(
            trace.future_frames[:n],
            dtype=np.uint8,
        )

        if sim.status == "running":
            sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        if sim.status != "done":
            raise RuntimeError(
                f"Could not finalize branch: {sim.status}"
            )

        outcome = sim.outcome()

        height = float(
            outcome["final_stable_height_m"]
        )
        count = int(
            outcome["scored_object_count"]
        )

        np.savez_compressed(
            output,
            context_frames=prepared["context_frames"],
            prior_actions=prepared["prior_actions"],
            future_actions=actions,
            future_frames=frames,
            height_m=np.float64(height),
            scored_count=np.int64(count),
            completed=np.int64(success),
            start_step=np.int64(
                prepared["sim"]["elapsed"]
            ),
            end_step=np.int64(sim.elapsed_steps),
        )

        print("[CONTROLLER COMPLETE]", success)
        print("[OFFICIAL HEIGHT]", height)
        print("[SCORED OBJECTS]", outcome["scored_objects"])
        print("[ACTION BLOCKS]", n)
        print("[SAVED]", output, flush=True)

    finally:
        sim.close()


def main(seed):
    torch.set_num_threads(1)

    folder = Path(
        f"experiments/world_model_transfer/scenes/{seed}"
    )

    if not (folder / "second_aligned.pt").exists():
        raise FileNotFoundError(
            folder / "second_aligned.pt"
        )

    prepared = prepare(folder)

    if prepared is None:
        return

    for name in (
        "immediate_withdraw",
        "stationary_release",
    ):
        branch(folder, prepared, name)

    print("\n========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100221)
    args = parser.parse_args()
    main(args.seed)
