#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

export PYTHONPATH="$PWD"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-2}"
OUT="${OUT:-experiments/official_structured_frozen/$(date -u +%Y%m%dT%H%M%SZ)}"

test ! -e "$OUT"

.venv/bin/python -m assignment.training.planning.evaluate \
    checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt \
    --kind df \
    --configs '{"planner":"structured_frozen"}' \
    --scenes 300 \
    --sample-seeds 0 2 3 \
    --target-count 4 \
    --horizon 1795 \
    --gpus "$GPU" \
    --workers "$WORKERS" \
    --out-dir "$OUT"

.venv/bin/python releases/structured-wm-2.82/summarize_official.py \
    "$OUT" experiments/overnight_baseline_300 \
    --archived-baseline | tee "$OUT/official_summary.txt"
