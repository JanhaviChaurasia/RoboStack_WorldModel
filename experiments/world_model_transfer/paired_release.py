"""Matched release trajectories for action-conditioned JEPA evaluation.

Control: RGB + proprioception.
Privileged information: outcome evaluation only.
"""
from pathlib import Path

import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore, snapshot
from experiments.object_recovery.run_integrated import RecoveryController

ROOT = Path("experiments/world_model_transfer")
SOURCE = Path(
    "experiments/object_recovery/second_box_aligned_snapshot.pt"
)
rec = torch.load(SOURCE, map_location="cpu", weights_only=False)


def tiled(sim):
    return np.ascontiguousarray(
        np.concatenate(sim.render(), axis=1),
        dtype=np.uint8,
    )


class Trace:
    def __init__(self, sim):
        self.sim = sim
        self.frames = [tiled(sim)]
        self.actions = []
        original = sim.step

        def traced(action):
            a = np.asarray(action, np.float32).copy()
            result = original(action)
            self.actions.append(a)
            if len(self.actions) % 5 == 0:
                self.frames.append(tiled(sim))
            return result

        sim.step = traced

    def blocks(self):
        n = len(self.actions) // 5
        return np.asarray(
            self.actions[:n * 5], dtype=np.float32
        ).reshape(n, 5, 25)


# Prepare one shared release-ready state.
sim = VariedBoxEnv(config=rec["config"], resolution=128)

try:
    restore(sim, rec["sim"])
    controller = RecoveryController(
        sim,
        target=int(rec["target_object"]),
        color=rec["color"],
    )

    trace = Trace(sim)
    current = np.asarray(
        rec["visual_object_xyz"], dtype=float
    ).copy()

    # Exact target from the successful stationary-release experiment.
    release_z = 0.095
    ready = False

    for i in range(35):
        error = float(current[2] - release_z)
        if error <= .004:
            ready = True
            break

        before = sim.proprio()[:3].astype(float)
        desired = before.copy()
        desired[2] -= min(.005, error)

        for _ in range(5):
            if not controller.command(
                desired,
                controller.closed,
                [.0015, .0015, .002],
            ):
                raise RuntimeError("Lowering ended unexpectedly")

        after = sim.proprio()[:3].astype(float)
        prior = current + after - before
        updated, residual = controller.locate(
            prior=prior, mode="held"
        )

        if updated is None:
            raise RuntimeError("Lost RGB during preparation")

        current = updated

        if np.linalg.norm(current[:2] - controller.goal) > .025:
            raise RuntimeError("Lost horizontal alignment")

    if not ready:
        raise RuntimeError("Release-ready state not reached")

    if len(trace.frames) < 3:
        raise RuntimeError("Insufficient JEPA context")

    print("========== SHARED START ==========")
    print("Release step:", sim.elapsed_steps)
    print("RGB center:", current.round(5))
    print("Context frames:", len(trace.frames))
    print("Prior action blocks:", len(trace.blocks()))

    ready_state = snapshot(sim)
    context_frames = np.stack(trace.frames[-3:])
    prior_actions = trace.blocks()[-2:].copy()

finally:
    sim.close()


def run_branch(name):
    env = VariedBoxEnv(config=rec["config"], resolution=128)

    try:
        restore(env, ready_state)
        controller = RecoveryController(
            env,
            target=int(rec["target_object"]),
            color=rec["color"],
        )
        trace = Trace(env)

        print(f"\n========== BRANCH {name} ==========")

        if name == "immediate_withdraw":
            success = controller.nonterminal_withdraw()

        elif name == "stationary_release":
            wrist = env.proprio()[:3].astype(float)

            for k in range(40):
                alpha = min(1.0, (k + 1) / 30.0)
                fingers = (
                    controller.closed
                    + alpha *
                    (controller.opened - controller.closed)
                )
                if not controller.command(
                    wrist, fingers, [.0015, .0015, .002]
                ):
                    raise RuntimeError("Finger opening failed")

            for _ in range(15):
                if not controller.command(
                    wrist,
                    controller.opened,
                    [.0015, .0015, .002],
                ):
                    raise RuntimeError("Settling failed")

            success = controller.nonterminal_withdraw()

        else:
            raise ValueError(name)

        if not success:
            raise RuntimeError("Withdrawal failed")

        blocks = trace.blocks()
        future_frames = np.stack(
            trace.frames[1:len(blocks)+1]
        )

        if env.status == "running":
            env.stop("agent_stop")
        while env.status == "finalizing":
            env.finalize_step()

        outcome = env.outcome()

        result = ROOT / f"{name}.npz"
        np.savez_compressed(
            result,
            context_frames=context_frames,
            prior_actions=prior_actions,
            future_actions=blocks,
            future_frames=future_frames,
            height_m=np.float64(
                outcome["final_stable_height_m"]
            ),
            scored_count=np.int64(
                outcome["scored_object_count"]
            ),
        )

        print("Actions recorded:", len(trace.actions))
        print("Complete action blocks:", len(blocks))
        print("Future RGB frames:", len(future_frames))
        print(
            "Final stable height:",
            outcome["final_stable_height_m"]
        )
        print("Scored objects:", outcome["scored_objects"])
        print("[SAVED]", result)

    finally:
        env.close()


run_branch("immediate_withdraw")
run_branch("stationary_release")
