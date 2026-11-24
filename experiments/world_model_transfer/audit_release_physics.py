"""Offline replay and physical diagnostics for matched release branches.

Uses saved executed actions, not new controller decisions.
Privileged physics is used only for diagnosis.
"""
import numpy as np
import torch
from pathlib import Path

from cube_pick.varied_boxes import VariedBoxEnv
from experiments.candidate_audit.two_phase import restore

ROOT = Path("experiments/world_model_transfer/scenes/100221")

rec = torch.load(
    ROOT / "release_ready.pt",
    map_location="cpu",
    weights_only=False,
)

base = int(rec["base_id"])
target = int(rec["target_object"])

print("========== SCENE GEOMETRY ==========")
print("Base ID:", base)
print("Target ID:", target)
print("Base size:", rec["config"].objects[base].size)
print("Target size:", rec["config"].objects[target].size)


def inspect(sim, name, step):
    pose = np.asarray(
        sim.privileged()["object_pose"],
        dtype=float,
    )[:, :3]

    base_xyz = pose[base]
    target_xyz = pose[target]

    base_h = float(sim.config.objects[base].size[2])
    target_h = float(sim.config.objects[target].size[2])

    base_top = base_xyz[2] + base_h / 2
    target_bottom = target_xyz[2] - target_h / 2

    vertical_gap = target_bottom - base_top
    xy = np.linalg.norm(target_xyz[:2] - base_xyz[:2])

    history = sim.history[-1]
    support = np.asarray(history["object_support"])

    supported = bool(support[base, target])

    hand_contact = np.asarray(
        history["object_hand_contacts"]
    )[target]

    print(
        f"{name:>12} step={step:>3} "
        f"xy_cm={100*xy:>6.2f} "
        f"vertical_gap_mm={1000*vertical_gap:>7.2f} "
        f"supported={str(supported):>5} "
        f"hand_contacts={hand_contact}",
        flush=True,
    )


for name in ("immediate_withdraw", "stationary_release"):
    path = ROOT / f"{name}.npz"

    with np.load(path) as data:
        actions = data["future_actions"].copy()
        expected_height = float(data["height_m"])
        expected_count = int(data["scored_count"])

    sim = VariedBoxEnv(config=rec["config"], resolution=128)

    try:
        restore(sim, rec["sim"])

        print(f"\n========== {name.upper()} ==========")
        print(
            "Previously recorded final height:",
            expected_height,
        )
        print("Previously scored boxes:", expected_count)

        inspect(sim, name, 0)

        raw_actions = actions.reshape(-1, 25)
        checkpoints = {
            5, 10, 15, 20, 30, 40, 55,
            70, 80, 100, 115, 140, 170,
        }

        for i, action in enumerate(raw_actions, 1):
            if sim.status != "running":
                print("[STOP] Episode ended during replay")
                break

            sim.step(action)

            if i in checkpoints or i == len(raw_actions):
                inspect(sim, name, i)

        if sim.status == "running":
            sim.stop("agent_stop")

        while sim.status == "finalizing":
            sim.finalize_step()

        if sim.status == "done":
            outcome = sim.outcome()
            print(
                "[REPLAY SCORE]",
                outcome["final_stable_height_m"],
                outcome["scored_objects"],
            )
            print(
                "[REPLAY DIFFERENCE]",
                float(outcome["final_stable_height_m"])
                - expected_height,
            )

    finally:
        sim.close()
