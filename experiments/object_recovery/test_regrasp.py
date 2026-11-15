"""Targeted frozen-policy recovery feasibility audit.

Scene 100164, step 150:
- Reproduce original JEPA MPC.
- Save a snapshot at the known post-drop state.
- Reconstruct the exact 16 diffusion proposals.
- Evaluate each proposal from an identical MuJoCo state.
- Use privileged physics only for offline measurement.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.data.cache import STRIDE
from assignment.training.data.signals import (
    row_hand_parts,
    row_lifted,
)
from cube_pick.varied_boxes import VariedBoxEnv

from experiments.candidate_audit.two_phase import (
    create_agent,
    image,
    record_scene,
    reconstruct,
    restore,
)

SCENE = 100164
SNAPSHOT_STEP = 150
TARGET_OBJECT = 1

OUT = Path("experiments/object_recovery/regrasp_audit")
SNAPSHOTS = OUT / "snapshots"
SNAPSHOTS.mkdir(parents=True, exist_ok=True)


def object_contact(row, target):
    """Match the contact criterion used by baseline evaluation."""
    hand = np.asarray(row_hand_parts(row)[0])
    return bool((hand[target] >= 2).any())


def object_lifted(row, target):
    lifted = np.asarray(row_lifted(row))
    return bool(lifted[target])


def object_position(sim, target):
    """Offline physics measurement, never fed to the policy."""
    pose = np.asarray(
        sim.privileged()["object_pose"]
    )
    return pose[target, :3].copy()


def evaluate_candidate(sim, record, actions, index):
    restore(sim, record["sim"])

    start_position = object_position(
        sim, TARGET_OBJECT
    )

    contact_steps = 0
    lifted_steps = 0
    first_contact = None
    first_lift = None

    max_rise = 0.0
    max_xy_displacement = 0.0
    error = None
    executed = 0

    for block in actions:
        for action in block:
            try:
                sim.step(action)
            except Exception as exc:
                error = str(exc)
                break

            executed += 1

            row = sim.history[-1]

            contact = object_contact(
                row, TARGET_OBJECT
            )
            lifted = object_lifted(
                row, TARGET_OBJECT
            )

            if contact:
                contact_steps += 1
                if first_contact is None:
                    first_contact = (
                        SNAPSHOT_STEP + executed
                    )

            if lifted:
                lifted_steps += 1
                if first_lift is None:
                    first_lift = (
                        SNAPSHOT_STEP + executed
                    )

            position = object_position(
                sim, TARGET_OBJECT
            )

            max_rise = max(
                max_rise,
                float(
                    position[2] - start_position[2]
                ),
            )

            max_xy_displacement = max(
                max_xy_displacement,
                float(np.linalg.norm(
                    position[:2]
                    - start_position[:2]
                )),
            )

            if sim.status != "running":
                break

        if error or sim.status != "running":
            break

    final_position = object_position(
        sim, TARGET_OBJECT
    )

    return {
        "candidate": index,
        "executed_steps": executed,
        "contact_steps": contact_steps,
        "lifted_steps": lifted_steps,
        "first_contact": first_contact,
        "first_lift": first_lift,
        "max_rise_cm": round(
            max_rise * 100, 3
        ),
        "max_xy_displacement_cm": round(
            max_xy_displacement * 100, 3
        ),
        "final_xy_displacement_cm": round(
            float(np.linalg.norm(
                final_position[:2]
                - start_position[:2]
            )) * 100, 3
        ),
        "error": error,
    }


def main():
    torch.set_num_threads(1)

    agent = create_agent()

    path = SNAPSHOTS / (
        f"scene{SCENE}_step{SNAPSHOT_STEP}.pt"
    )

    if not path.exists():
        print(
            "[RECORD] Reproducing original trajectory "
            f"to step {SNAPSHOT_STEP}",
            flush=True,
        )

        record_scene(
            agent=agent,
            scene=SCENE,
            selected_steps={SNAPSHOT_STEP},
            out=SNAPSHOTS,
            horizon=SNAPSHOT_STEP + STRIDE,
        )

    assert path.exists(), (
        f"Snapshot was not created: {path}"
    )

    rec = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert rec["scene"] == SCENE
    assert rec["step"] == SNAPSHOT_STEP

    print(
        f"\n[SNAPSHOT] scene={SCENE} "
        f"step={SNAPSHOT_STEP} "
        f"goal_index={rec['goal_index']}",
        flush=True,
    )

    # Create the proposal-generating agent if needed.
    # Reconstruct() uses the saved generator state,
    # so a fresh agent is sufficient.
    raw, clipping, selected, error = reconstruct(
        agent, rec
    )

    print(
        f"[RECONSTRUCTION] candidates={len(raw)} "
        f"selected={selected} "
        f"max_action_error={error:.8f}",
        flush=True,
    )

    sim = VariedBoxEnv(
        config=rec["config"],
        resolution=128,
    )

    try:
        restore(sim, rec["sim"])

        frame = image(sim)

        actual_hash = hashlib.sha256(
            frame.tobytes()
        ).hexdigest()

        expected_hash = rec["frame_sha256"]

        print(
            "[SNAPSHOT] RGB hash match:",
            actual_hash == expected_hash,
            flush=True,
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                "Restored frame does not match recording."
            )

        start = object_position(
            sim, TARGET_OBJECT
        )

        print(
            "[TARGET] object=1 "
            f"post-drop position={start.round(4)}",
            flush=True,
        )

        results = []

        for index, actions in enumerate(raw):
            result = evaluate_candidate(
                sim, rec, actions, index
            )

            result["predicted_cost"] = float(
                rec["predicted_costs"][index]
            )

            result["selected_by_jepa"] = (
                index == selected
            )

            result["clipping_fraction"] = float(
                clipping[index]
            )

            results.append(result)

            print(
                f"[BRANCH {index:02d}] "
                f"JEPA={'YES' if index == selected else ' no'} "
                f"contact={result['contact_steps']:3d} "
                f"lifted={result['lifted_steps']:3d} "
                f"rise={result['max_rise_cm']:6.2f}cm "
                f"xy={result['max_xy_displacement_cm']:6.2f}cm "
                f"first_contact={result['first_contact']} "
                f"error={result['error']}",
                flush=True,
            )

        # Report objective-relevant measurements.
        contact_candidates = [
            r for r in results
            if r["contact_steps"] > 0
        ]

        lifted_candidates = [
            r for r in results
            if r["lifted_steps"] > 0
        ]

        best_contact = max(
            results,
            key=lambda r: r["contact_steps"]
        )

        best_rise = max(
            results,
            key=lambda r: r["max_rise_cm"]
        )

        print("\n========== SUMMARY ==========")

        print(
            "Candidates with renewed contact:",
            len(contact_candidates),
            "/",
            len(results),
        )

        print(
            "Candidates with renewed lifting:",
            len(lifted_candidates),
            "/",
            len(results),
        )

        print(
            "JEPA-selected candidate:",
            selected,
        )

        print(
            "Highest-contact candidate:",
            best_contact["candidate"],
            "steps:",
            best_contact["contact_steps"],
        )

        print(
            "Highest-rise candidate:",
            best_rise["candidate"],
            "rise_cm:",
            best_rise["max_rise_cm"],
        )

        summary = {
            "scene": SCENE,
            "snapshot_step": SNAPSHOT_STEP,
            "target_object": TARGET_OBJECT,
            "selected_candidate": selected,
            "reconstruction_error": error,
            "contact_candidates": len(
                contact_candidates
            ),
            "lifted_candidates": len(
                lifted_candidates
            ),
            "results": results,
        }

        output = OUT / "results.json"

        output.write_text(
            json.dumps(summary, indent=2)
        )

        print("[SAVED]", output)

    finally:
        sim.close()


if __name__ == "__main__":
    main()
