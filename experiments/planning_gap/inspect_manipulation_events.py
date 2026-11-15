"""Inspect manipulation events from matched MPC RGB/physics replays."""

from pathlib import Path
import numpy as np

PHYSICS = Path("experiments/planning_gap/onpolicy_physics")
ONPOLICY = Path("experiments/visual_critic/onpolicy")


def segments(mask):
    mask = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts, ends))


def inspect(scene):
    with np.load(PHYSICS / f"scene{scene}.npz") as d:
        physics = {k: d[k].copy() for k in d.files}

    with np.load(ONPOLICY / f"scene{scene}.npz") as d:
        goal_indices = d["goal_index"].copy()

    z = physics["object_z"]
    contacts = physics["hand_contacts"] > 0
    lifted = physics["lifted"] > 0
    counts = physics["stable_count"]

    print(f"\n{'=' * 60}")
    print(f"SCENE {scene}")
    print(f"{'=' * 60}")
    print("Control steps:", len(z))
    print("Maximum stable boxes:", int(counts.max()))

    print("\n===== OBJECT EVENTS =====")

    for i in range(z.shape[1]):
        contact_segments = segments(contacts[:, i])
        lift_segments = segments(lifted[:, i])

        print(f"\nObject {i}")
        print(
            "  Maximum rise:",
            round(100 * float((z[:, i] - z[0, i]).max()), 2),
            "cm"
        )
        print(
            "  Hand-contact intervals:",
            contact_segments
        )
        print(
            "  Lift intervals:",
            lift_segments
        )

        for start, end in lift_segments:
            print(
                f"    Lift {start:4d}-{end:4d}, "
                f"duration={end-start:3d}, "
                f"z_start={z[start,i]:.3f}, "
                f"z_end={z[end-1,i]:.3f}, "
                f"goal_index={goal_indices[min(start//5, len(goal_indices)-1)]}"
            )

    print("\n===== STABLE TOWER CHANGES =====")

    changes = np.flatnonzero(
        np.diff(counts, prepend=counts[0]) != 0
    )

    if not len(changes):
        print("  No stable tower changes")

    for k in changes:
        print(
            f"  step={k+1:4d} "
            f"stable_boxes={int(counts[k]):d} "
            f"goal={int(goal_indices[min(k//5, len(goal_indices)-1)])}"
        )

    print("\n===== GOAL INDEX CHANGES =====")

    previous = None

    for block, goal in enumerate(goal_indices):
        if previous != int(goal):
            step = block * 5
            index = min(max(step-1, 0), len(counts)-1)

            print(
                f"  step={step:4d} "
                f"goal={int(goal):2d} "
                f"stable_boxes={int(counts[index])}"
            )

            previous = int(goal)


for scene in [100164, 100175]:
    inspect(scene)
