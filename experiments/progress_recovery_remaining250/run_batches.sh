#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/cis6280-final-project
source .venv/bin/activate
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

# Determine actual scene IDs from the baseline evaluation.
mapfile -t STARTS < <(python - <<'PY'
import json
from pathlib import Path

for p in Path("experiments/overnight_baseline_300").glob("*.json"):
    d = json.loads(p.read_text())
    if d.get("sample_seed") == 0:
        seeds = sorted(e["scene_seed"] for e in d["episodes"])
        assert len(seeds) >= 300
        for offset in range(50, 300, 50):
            print(seeds[offset])
        break
else:
    raise RuntimeError("Seed-0 baseline report missing")
PY
)

for i in 0 1 2 3 4; do
    OUT="experiments/progress_recovery_remaining250/batch_${i}"
    mkdir -p "$OUT"

    # Avoid rerunning a batch with a complete saved report.
    if python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
for p in Path(sys.argv[1]).glob("*.json"):
    try:
        d = json.loads(p.read_text())
        if d.get("sample_seed") == 0 and len(d.get("episodes", [])) == 50:
            raise SystemExit(0)
    except (ValueError, OSError):
        pass
raise SystemExit(1)
PY
    then
        echo "Batch $i already complete; skipping."
        continue
    fi

    echo "STARTING BATCH $i at scene ${STARTS[$i]}"

    python -m assignment.training.planning.evaluate \
      checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
      --world-model checkpoints/jepa/smwm-c3/model.pt \
      --kind goal \
      --goals dataset/goals/scripted-val300-every80/goals.npz \
      --start-seed "${STARTS[$i]}" \
      --scenes 50 \
      --target-count 4 \
      --horizon 1795 \
      --sample-seeds 0 \
      --gpus 0 \
      --workers 1 \
      --videos 0 \
      --out-dir "$OUT" \
      --configs '{"planner":"progress","candidates":16,"generate":16,"execute":1,"tau":0.25}'

    echo "COMPLETED BATCH $i"
done
