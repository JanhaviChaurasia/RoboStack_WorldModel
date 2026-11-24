"""Track visual support evidence without claiming physical verification.

No MuJoCo object poses or privileged scoring information are used.
"""

def update_support_belief(previous, attempted_id, failure, observation):
    previous = {
        int(idx): dict(value)
        for idx, value in previous.items()
    }

    evidence = {
        int(idx): value
        for idx, value in observation.get("evidence", {}).items()
    }

    for idx, item in evidence.items():
        status = item.get("status", "unknown")

        if idx not in previous and idx != attempted_id:
            continue

        belief = previous.setdefault(
            idx,
            {
                "procedure": "not_attempted",
                "physical_evidence": "uncertain",
            }
        )

        if status == "ground_displacement_observed":
            belief["physical_evidence"] = "displaced"
        elif status == "goal_position_observed":
            belief["physical_evidence"] = "goal_observed"
        else:
            # Never erase displacement evidence merely
            # because an object becomes invisible.
            if belief["physical_evidence"] != "displaced":
                belief["physical_evidence"] = "uncertain"

    attempted = previous.setdefault(
        int(attempted_id),
        {
            "procedure": "not_attempted",
            "physical_evidence": "uncertain",
        }
    )

    attempted["procedure"] = (
        "failed" if failure else "completed"
    )

    return previous


def summarize_support_belief(belief):
    return {
        "goal_observed": sorted(
            idx for idx, item in belief.items()
            if item["physical_evidence"] == "goal_observed"
        ),
        "displaced": sorted(
            idx for idx, item in belief.items()
            if item["physical_evidence"] == "displaced"
        ),
        "uncertain": sorted(
            idx for idx, item in belief.items()
            if item["physical_evidence"] == "uncertain"
        ),
    }
