"""Analyze existing JEPA MPC counterfactual physical outcomes."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("experiments/candidate_audit")
OUT = Path("experiments/planning_gap/counterfactual_analysis.json")


def load_results():
    # Use the original 16-candidate audit. Avoid mixing in
    # proposal-comparison pools with different generation methods.
    folders = [
        ROOT / "results",
        ROOT / "isolated_results",
    ]

    cases = {}

    for folder in folders:
        if not folder.exists():
            continue

        for path in sorted(folder.glob("scene*_step*.json")):
            data = json.loads(path.read_text())

            if not isinstance(data, dict):
                continue

            if "candidates" not in data:
                continue

            key = (int(data["scene"]), int(data["step"]))

            # Prefer the more recent two-phase result when both exist.
            if key in cases and folder.name == "isolated_results":
                continue

            cases[key] = (path, data)

    return cases


def candidate_id(c):
    return int(c.get("id", c.get("candidate")))


def metric(c, *keys, default=None):
    for key in keys:
        if key in c:
            return c[key]
    return default


def analyze(path, data):
    candidates = [
        c for c in data["candidates"]
        if c.get("error") is None
        and c.get("actual_cost") is not None
    ]

    if not candidates:
        return None

    by_id = {candidate_id(c): c for c in candidates}
    selected = int(data["selected"])

    if selected not in by_id:
        return None

    chosen = by_id[selected]

    heights = np.array([
        float(metric(c, "stable_height_m", default=0))
        for c in candidates
    ])

    lifts = np.array([
        int(metric(c, "lifted_steps", default=0))
        for c in candidates
    ])

    peaks = np.array([
        int(metric(c, "peak", "peak_count", default=0))
        for c in candidates
    ])

    predicted = np.array([
        float(c["predicted_cost"]) for c in candidates
    ])

    actual = np.array([
        float(c["actual_cost"]) for c in candidates
    ])

    chosen_height = float(chosen["stable_height_m"])
    chosen_lift = int(chosen["lifted_steps"])
    chosen_peak = int(
        metric(chosen, "peak", "peak_count", default=0)
    )

    best_height = float(heights.max())
    best_lift = int(lifts.max())
    best_peak = int(peaks.max())

    height_variation = bool(np.ptp(heights) > 1e-4)
    lift_variation = bool(np.ptp(lifts) > 0)
    peak_variation = bool(np.ptp(peaks) > 0)

    # Pairwise concordance only among physically distinguishable
    # candidates. A lower predicted cost should correspond to
    # greater physical progress.
    pairs = 0
    agrees = 0

    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            physical = heights[i] - heights[j]
            ranking = predicted[j] - predicted[i]

            if abs(physical) <= 1e-4 or abs(ranking) <= 1e-8:
                continue

            pairs += 1
            agrees += int(physical * ranking > 0)

    # Compare JEPA's predicted ranking to the ranking obtained
    # from actual counterfactual RGB endpoints.
    predicted_best = int(np.argmin(predicted))
    actual_best = int(np.argmin(actual))

    return {
        "scene": int(data["scene"]),
        "step": int(data["step"]),
        "source": str(path),
        "candidates": len(candidates),
        "selected": selected,
        "height_varies": height_variation,
        "lift_varies": lift_variation,
        "peak_varies": peak_variation,
        "selected_height_m": chosen_height,
        "best_height_m": best_height,
        "height_regret_m": best_height - chosen_height,
        "selected_lifted_steps": chosen_lift,
        "best_lifted_steps": best_lift,
        "lift_regret_steps": best_lift - chosen_lift,
        "selected_peak": chosen_peak,
        "best_peak": best_peak,
        "height_pairwise_agreement": (
            agrees / pairs if pairs else None
        ),
        "height_comparable_pairs": pairs,
        "predicted_actual_best_match": (
            candidate_id(candidates[predicted_best])
            == candidate_id(candidates[actual_best])
        ),
        "predicted_goal_costs": predicted.tolist(),
        "actual_goal_costs": actual.tolist(),
    }


def main():
    cases = load_results()
    results = []

    for _, (path, data) in sorted(cases.items()):
        result = analyze(path, data)
        if result:
            results.append(result)

    if not results:
        raise RuntimeError("No valid candidate audits found")

    print("\n===== COUNTERFACTUAL CANDIDATE ANALYSIS =====")
    print("States:", len(results))
    print("Candidates:", sum(r["candidates"] for r in results))

    for key in ("height_varies", "lift_varies", "peak_varies"):
        print(
            f"States where {key}: "
            f"{sum(r[key] for r in results)}/{len(results)}"
        )

    informative = [
        r for r in results if r["height_varies"]
    ]

    lift_informative = [
        r for r in results if r["lift_varies"]
    ]

    print("\n===== HEIGHT SELECTION =====")
    print("Informative states:", len(informative))

    if informative:
        print(
            "JEPA selected maximum-height candidate:",
            sum(r["height_regret_m"] <= 1e-4 for r in informative),
            "/", len(informative)
        )
        print(
            "Mean height regret (cm):",
            round(
                100 * np.mean([
                    r["height_regret_m"] for r in informative
                ]), 3
            )
        )

    print("\n===== LIFT SELECTION =====")
    print("Informative states:", len(lift_informative))

    if lift_informative:
        print(
            "Selected maximum-lift candidate:",
            sum(r["lift_regret_steps"] == 0
                for r in lift_informative),
            "/", len(lift_informative)
        )
        print(
            "Mean missed lifted steps:",
            round(np.mean([
                r["lift_regret_steps"]
                for r in lift_informative
            ]), 2)
        )

    comparable = [
        r for r in results
        if r["height_pairwise_agreement"] is not None
    ]

    if comparable:
        total_pairs = sum(
            r["height_comparable_pairs"]
            for r in comparable
        )
        agreement = sum(
            r["height_pairwise_agreement"]
            * r["height_comparable_pairs"]
            for r in comparable
        ) / total_pairs

        print("\nHeight pairwise ranking agreement:",
              round(agreement, 3))
        print("Comparable candidate pairs:", total_pairs)

    print("\n===== INDIVIDUAL INFORMATIVE STATES =====")

    for r in results:
        if not (
            r["height_varies"]
            or r["lift_varies"]
            or r["peak_varies"]
        ):
            continue

        print(
            f"scene={r['scene']} step={r['step']} "
            f"height={100*r['selected_height_m']:.2f}/"
            f"{100*r['best_height_m']:.2f}cm "
            f"lift={r['selected_lifted_steps']}/"
            f"{r['best_lifted_steps']} "
            f"peak={r['selected_peak']}/{r['best_peak']}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
