"""Offline physical transition labels.

Never use outputs from this module as online planner inputs.
"""

import numpy as np


def capture_physical_label(sim):
    truth = sim.privileged()
    score = sim.score(window=31)

    object_pose = np.asarray(
        truth["object_pose"], dtype=np.float64
    )

    return {
        "elapsed_steps": int(sim.elapsed_steps),
        "status": str(sim.status),
        "object_pose": object_pose.tolist(),
        "supported_object_ids": [
            int(i) for i in score["object_indices"]
        ],
        "supported_count": int(score["object_count"]),
        "supported_height_m": float(score["height_m"]),
    }
