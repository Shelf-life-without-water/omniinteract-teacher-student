#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/preflight.sh"
bash "$HERE/run_stage_a.sh"
if [[ -n "${S2_CALIBRATION_ROOT:-}" || -f "$ARTIFACTS/s2/perception_vector.safetensors" || "${ALLOW_EVAL_CALIBRATION:-0}" == 1 ]]; then
  bash "$HERE/calibrate_s2.sh"
else
  echo "[skip] S2: provide S2_CALIBRATION_ROOT from a disjoint calibration set."
fi
bash "$HERE/run_stage_b.sh"
bash "$HERE/run_stage_c_probes.sh"
if [[ "${RUN_TRAINING:-0}" == 1 ]]; then
  : "${TRAIN_MANIFEST:?RUN_TRAINING=1 requires TRAIN_MANIFEST}"
  : "${TRAIN_CACHE_ROOT:?RUN_TRAINING=1 requires TRAIN_CACHE_ROOT}"
  bash "$HERE/run_stage_c_training.sh"
else
  echo "Training stage skipped. See docs/TRAINING_AND_CACHES.md and scripts/collect_training_caches.sh."
fi
if [[ "${RUN_C7:-0}" == 1 ]]; then
  bash "$HERE/run_stage_d.sh"
else
  echo "C7 skipped. Set RUN_C7=1 and provide two GPUs to run it."
fi
bash "$HERE/evaluate_all.sh"
