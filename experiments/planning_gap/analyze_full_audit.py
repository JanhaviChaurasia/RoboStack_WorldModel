"""Analyze the complete two-phase counterfactual candidate audits.

No simulation or model inference. Read-only analysis of saved JSON.
Each decision state is the unit of analysis.
"""

import json
from pathlib import Path
from statistics import mean

SOURCES = {
    "original_two_phase": Path(
        "experiments/candidate_audit/two_phase_results/branches"
    ),
    "expanded_training": Path(
        "experiments/visual_critic/candidate_training/branches"
    ),
}

OUT = Path("experiments/planning_gap/full_audit_analysis.json")

HEIGHT_TOL = 1e-4


def analyze(path, dataset):
    data = json.loads(path.read_text())

    candidates = [
        c for c in data["candidates"]
        if c.get("error") is None
        and c.get("actual_cost") is not None
    ]

    if not candidates:
        return None

    by_id = {int(c["id"]): c for c in candidates}
    selected_id = int(data["selected"])

    if selected_id not in by_id:
        raise ValueError(
            f"Selected candidate {selected_id} missing: {path}"
        )

    selected = by_id[selected_id]

    heights = {
        i: float(c["stable_height_m"])
        for i, c in by_id.items()
    }
    lifts = {
        i: int(c["lifted_steps"])
        for i, c in by_id.items()
    }
    peaks = {
        i: int(c["peak"])
        for i, c in by_id.items()
    }
    costs = {
        i: float(c["predicted_cost"])
        for i, c in by_id.items()
    }

    best_height = max(heights.values())
    best_lift = max(lifts.values())
    best_peak = max(peaks.values())

    height_varies = (
        max(heights.values()) - min(heights.values())
        > HEIGHT_TOL
    )
    lift_varies = max(lifts.values()) > min(lifts.values())
    peak_varies = max(peaks.values()) > min(peaks.values())

    comparable_pairs = 0
    agreeing_pairs = 0

    ids = list(by_id)

    for pos, i in enumerate(ids):
        for j in ids[pos + 1:]:
            physical_difference = heights[i] - heights[j]
            predicted_preference = costs[j] - costs[i]

            if (
                abs(physical_difference) <= HEIGHT_TOL
                or abs(predicted_preference) <= 1e-8
            ):
                continue

            comparable_pairs += 1
            if physical_difference * predicted_preference > 0:
                agreeing_pairs += 1

    return {
        "dataset": dataset,
        "scene": int(data["scene"]),
        "step": int(data["step"]),
        "source": str(path),
        "num_candidates": len(candidates),
        "selected": selected_id,
        "frame_restore_match": data.get(
            "frame_restore_match"
        ),
        "reconstruction_error": data.get(
            "reconstruction_error"
        ),
        "height_varies": height_varies,
        "lift_varies": lift_varies,
        "peak_varies": peak_varies,
        "selected_height_cm": 100 * heights[selected_id],
        "best_height_cm": 100 * best_height,
        "height_regret_cm": max(
            0.0, 100 * (best_height - heights[selected_id])
        ),
        "selected_lift": lifts[selected_id],
        "best_lift": best_lift,
        "lift_regret": best_lift - lifts[selected_id],
        "selected_peak": peaks[selected_id],
        "best_peak": best_peak,
        "peak_regret": best_peak - peaks[selected_id],
        "height_comparable_pairs": comparable_pairs,
        "height_agreeing_pairs": agreeing_pairs,
    }


def summarize(rows, name):
    print(f"\n===== {name} =====")
    print("Decision states:", len(rows))
    print("Candidate evaluations:", sum(
        r["num_candidates"] for r in rows
    ))

    if not rows:
        return

    for metric in ("height", "lift", "peak"):
        informative = [
            r for r in rows if r[f"{metric}_varies"]
        ]
        best_selected = sum(
            r[f"{metric}_regret"
              + ("_cm" if metric == "height" else "")] <=
            (0.01 if metric == "height" else 0)
            for r in informative
        )

        print(
            f"\n{metric.upper()}: "
            f"{len(informative)}/{len(rows)} "
            "states with candidate variation"
        )

        if informative:
            regrets = [
                r[f"{metric}_regret"
                  + ("_cm" if metric == "height" else "")]
                for r in informative
            ]
            print(
                "  JEPA selected physical maximum:",
                f"{best_selected}/{len(informative)}"
            )
            print(
                "  Mean oracle advantage:",
                round(mean(regrets), 4),
                "cm" if metric == "height" else
                ("steps" if metric == "lift" else "boxes")
            )

    pairs = sum(r["height_comparable_pairs"] for r in rows)
    agreements = sum(r["height_agreeing_pairs"] for r in rows)

    if pairs:
        print(
            "\nHeight pairwise agreement:",
            round(agreements / pairs, 4),
            f"({agreements}/{pairs} pairs)"
        )
        print(
            "Informative height-ranking states:",
            sum(r["height_comparable_pairs"] > 0 for r in rows)
        )

    print("\nSTATES WITH PHYSICAL VARIATION")
    for r in rows:
        if not (
            r["height_varies"]
            or r["lift_varies"]
            or r["peak_varies"]
        ):
            continue

        print(
            f"scene={r['scene']} step={r['step']} "
            f"height={r['selected_height_cm']:.2f}/"
            f"{r['best_height_cm']:.2f}cm "
            f"lift={r['selected_lift']}/{r['best_lift']} "
            f"peak={r['selected_peak']}/{r['best_peak']}"
        )


def main():
    rows = []
    seen = set()

    for dataset, folder in SOURCES.items():
        if not folder.exists():
            print("Missing:", folder)
            continue

        for path in sorted(folder.glob("scene*_step*.json")):
            result = analyze(path, dataset)
            if result is None:
                continue

            key = (result["scene"], result["step"])
            if key in seen:
                print(
                    "[SKIP OVERLAP]",
                    dataset, key
                )
                continue

            seen.add(key)
            rows.append(result)

    for dataset in SOURCES:
        subset = [
            r for r in rows if r["dataset"] == dataset
        ]
        summarize(subset, dataset)

    summarize(rows, "COMBINED TWO-PHASE AUDIT")

    invalid = [
        r for r in rows
        if r["frame_restore_match"] is False
        or (
            r["reconstruction_error"] is not None
            and r["reconstruction_error"] > 1e-4
        )
    ]

    print("\nSnapshot/reconstruction warnings:", len(invalid))
    for r in invalid:
        print(r["scene"], r["step"], r["source"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2))
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
