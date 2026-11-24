"""Sequential, eligibility-filtered held-out collection.

Frozen evaluation rule:
- Start at scene 100242.
- Accept a scene only if BOTH candidate actions were evaluated.
- Screen increasing scene IDs without selecting by reward.
- Stop at four eligible pairs, or scene 100265.
- Preserve all exclusions and collection logs.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(
    "experiments/phase_world_model/learning_data/object_choice"
)
MANIFEST = ROOT / "holdout_eligibility_manifest.json"

FIRST = 100242
LAST = 100265
TARGET = 4

def pair_exists(seed):
    p = ROOT / str(seed) / "matched_object_choice.json"
    if not p.exists():
        return False
    data = json.loads(p.read_text())
    actions = {a["action"] for a in data["actions"]}
    if actions != {"ORANGE_FIRST", "PURPLE_FIRST"}:
        raise RuntimeError(f"Incomplete comparison: {p}")
    return True

def main():
    if MANIFEST.exists():
        raise RuntimeError(f"Manifest already exists: {MANIFEST}")

    eligible = []
    screened = []

    for seed in range(FIRST, LAST + 1):
        path = ROOT / str(seed) / "matched_object_choice.json"
        status = "existing_pair" if pair_exists(seed) else None
        logpath = None

        if status is None and seed <= 100245:
            # These three exclusions were already observed.
            status = "previously_screened_ineligible"

        if status is None:
            logpath = Path(f"/tmp/robostack_object_choice_{seed}.log")
            with logpath.open("w") as log:
                process = subprocess.run(
                    [
                        sys.executable, "-m",
                        "experiments.phase_world_model.collect_object_choice",
                        "--seeds", str(seed),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )

            if process.returncode != 0:
                raise RuntimeError(
                    f"Collector failed for {seed}. "
                    f"Inspect {logpath}"
                )

            status = (
                "new_pair"
                if pair_exists(seed)
                else "screened_ineligible"
            )

        screened.append({
            "scene": seed,
            "status": status,
            "log": str(logpath) if logpath else None,
        })

        if pair_exists(seed):
            eligible.append(seed)

        print(
            f"scene={seed} status={status} "
            f"eligible_pairs={len(eligible)}/{TARGET}",
            flush=True,
        )

        if len(eligible) == TARGET:
            break

    result = {
        "protocol": "sequential_eligibility_screen",
        "first_scene": FIRST,
        "last_allowed_scene": LAST,
        "target_pairs": TARGET,
        "eligible_scenes": eligible,
        "screened_scenes": screened,
        "screened_count": len(screened),
        "eligible_count": len(eligible),
        "complete": len(eligible) == TARGET,
        "eligibility_rule": (
            "Both frozen controller actions must have finalized results"
        ),
    }

    MANIFEST.write_text(json.dumps(result, indent=2))

    print("\n========== SCREENING SUMMARY ==========")
    print("Eligible:", eligible)
    print("Screened:", len(screened))
    print("Eligibility rate:", f"{len(eligible)}/{len(screened)}")
    print("[SAVED]", MANIFEST)

    if len(eligible) != TARGET:
        raise RuntimeError(
            "Insufficient eligible scenes within fixed screening range"
        )

if __name__ == "__main__":
    main()
