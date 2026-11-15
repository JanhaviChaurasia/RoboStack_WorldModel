import json
from pathlib import Path
import numpy as np

root = Path(
    "experiments/candidate_audit/two_phase_results/branches"
)

reports = [
    json.loads(p.read_text())
    for p in sorted(root.glob("*.json"))
]

assert reports, f"No reports in {root}"

metrics = [
    "peak",
    "final",
    "stable_count",
    "stable_height_m",
    "lifted_steps",
]

print("===== CANDIDATE OUTCOME DIVERSITY =====")
print("Audited states:", len(reports))
print("Candidates:", sum(len(r["candidates"]) for r in reports))

for metric in metrics:
    variable = 0
    chosen_values = []
    oracle_values = []
    random_values = []

    for r in reports:
        cs = r["candidates"]
        values = np.array(
            [float(c[metric]) for c in cs]
        )

        variable += np.ptp(values) > 1e-8

        chosen_values.append(values[r["selected"]])
        oracle_values.append(values.max())
        random_values.append(values.mean())

    chosen = np.array(chosen_values)
    oracle = np.array(oracle_values)
    random = np.array(random_values)

    print(f"\n{metric}")
    print("  States with candidate variation:", variable)
    print("  WM selected mean:", round(chosen.mean(), 4))
    print("  Oracle mean:", round(oracle.mean(), 4))
    print("  Uniform-random expected mean:", round(random.mean(), 4))
    print("  Oracle - WM:", round((oracle-chosen).mean(), 4))

print("\n===== STATE-BY-STATE =====")
for r in reports:
    cs = r["candidates"]
    chosen = cs[r["selected"]]

    print(
        f"scene={r['scene']} step={r['step']} "
        f"goal={r['goal_index']} "
        f"initial={r['initial_count']} "
        f"chosen_peak={chosen['peak']} "
        f"oracle_peak={max(c['peak'] for c in cs)} "
        f"chosen_stable={chosen['stable_height_m']:.3f} "
        f"oracle_stable={max(c['stable_height_m'] for c in cs):.3f} "
        f"chosen_lift={chosen['lifted_steps']} "
        f"oracle_lift={max(c['lifted_steps'] for c in cs)}"
    )

print("\n===== RANKING DIAGNOSTICS =====")

for metric in ("peak", "stable_height_m", "lifted_steps"):
    correlations = []

    for r in reports:
        cs = r["candidates"]
        costs = np.array([
            c["predicted_cost"] for c in cs
        ])
        outcome = np.array([
            c[metric] for c in cs
        ], dtype=float)

        if np.std(costs) < 1e-8 or np.std(outcome) < 1e-8:
            continue

        # Lower predicted distance should imply better outcome.
        correlation = np.corrcoef(
            -costs, outcome
        )[0, 1]

        correlations.append(correlation)

    if correlations:
        print(
            metric,
            "informative states:", len(correlations),
            "mean correlation:", round(
                np.mean(correlations), 3
            ),
        )
    else:
        print(metric, "no informative states")
