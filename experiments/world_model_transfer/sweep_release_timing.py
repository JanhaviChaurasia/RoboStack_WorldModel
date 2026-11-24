"""Matched release-timing sweep from an existing release-ready state.

No privileged observations enter the controller.
Each candidate is evaluated from the identical simulator snapshot.
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore
from experiments.object_recovery.run_integrated import RecoveryController

STRIDE = 5


def tiled(sim):
    return np.ascontiguousarray(
        np.concatenate(sim.render()[:2], axis=1),
        dtype=np.uint8,
    )


def run_candidate(rec, folder, opening_steps):
    sim = VariedBoxEnv(config=rec["config"], resolution=128)
    actions = []
    frames = []
    diagnostics = []

    try:
        restore(sim, rec["sim"])
        assert sim.status == "running"

        controller = RecoveryController(
            sim,
            target=int(rec["target_object"]),
            color=rec["color"],
        )

        base = int(rec["base_id"])
        target = int(rec["target_object"])

        original_step = sim.step

        def traced_step(action):
            a = np.asarray(action, dtype=np.float32).copy()
            result = original_step(a)
            actions.append(a)

            # Physics diagnostics are recorded, never fed
            # into controller decisions.
            if sim.history:
                row = sim.history[-1]
                pose = np.asarray(
                    sim.privileged()["object_pose"],
                    dtype=float,
                )[:, :3]

                diagnostics.append([
                    len(actions),
                    np.linalg.norm(
                        pose[target, :2] - pose[base, :2]
                    ),
                    float(
                        np.asarray(
                            row["object_hand_contacts"]
                        )[target].sum()
                    ),
                    float(
                        np.asarray(
                            row["object_support"]
                        )[base, target]
                    ),
                ])

            if len(actions) % STRIDE == 0:
                frames.append(tiled(sim))

            return result

        sim.step = traced_step

        print(
            f"\n========== OPENING STEPS {opening_steps} ==========",
            flush=True,
        )

        wrist = sim.proprio()[:3].astype(float)
        success = True

        # Gradually open while holding the wrist stationary.
        # k=0 leaves release entirely to nonterminal_withdraw().
        for k in range(opening_steps):
            fraction = (k + 1) / opening_steps
            fingers = (
                controller.closed
                + fraction *
                (controller.opened - controller.closed)
            )

            if not controller.command(
                wrist,
                fingers,
                [.0015, .0015, .002],
            ):
                success = False
                break

        if success:
            success = bool(controller.nonterminal_withdraw())

        usable = len(actions) // STRIDE
        action_blocks = np.asarray(
            actions[:usable * STRIDE],
            dtype=np.float32,
        ).reshape(usable, STRIDE, 25)

        future_frames = np.asarray(
            frames[:usable], dtype=np.uint8
        )

        # Official evaluation is terminal and offline.
        if sim.status == "running":
            sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        if sim.status != "done":
            raise RuntimeError(
                f"Finalization failed: {sim.status}"
            )

        outcome = sim.outcome()
        height = float(outcome["final_stable_height_m"])
        scored = list(outcome["scored_objects"])

        path = folder / f"opening_{opening_steps:02d}.npz"

        np.savez_compressed(
            path,
            context_frames=rec["context_frames"],
            prior_actions=rec["prior_actions"],
            future_actions=action_blocks,
            future_frames=future_frames,
            diagnostics=np.asarray(
                diagnostics, dtype=np.float32
            ).reshape(-1, 4),
            opening_steps=np.int64(opening_steps),
            height_m=np.float64(height),
            scored_count=np.int64(len(scored)),
            scored_ids=np.asarray(scored, dtype=np.int64),
            completed=np.int64(success),
        )

        diag = np.asarray(diagnostics)
        contact_at_open = (
            diag[opening_steps - 1, 2]
            if opening_steps and len(diag) >= opening_steps
            else float("nan")
        )

        print("[RESULT] opening_steps:", opening_steps)
        print("[RESULT] completed:", success)
        print("[RESULT] height_m:", height)
        print("[RESULT] scored_ids:", scored)
        print("[RESULT] contacts_after_open:", contact_at_open)
        print("[RESULT] action_blocks:", usable)
        print("[SAVED]", path, flush=True)

        return height

    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=100221)
    args = parser.parse_args()

    torch.set_num_threads(1)

    folder = Path(
        f"experiments/world_model_transfer/scenes/{args.seed}"
    )
    rec = torch.load(
        folder / "release_ready.pt",
        map_location="cpu",
        weights_only=False,
    )

    results = {}

    for steps in (5, 15, 30):
        results[steps] = run_candidate(
            rec, folder, steps
        )

    print("\n========== RELEASE TIMING SUMMARY ==========")
    for steps, height in results.items():
        print(
            f"opening_steps={steps:2d} "
            f"height_cm={100*height:.3f}"
        )


if __name__ == "__main__":
    main()
