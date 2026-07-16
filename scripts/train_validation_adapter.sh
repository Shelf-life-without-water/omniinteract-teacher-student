#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -ge 1 ]] || die "Usage: TRAIN_MANIFEST=... DEV_MANIFEST=... TRAIN_CACHE_ROOT=... bash scripts/train_validation_adapter.sh <experiment>"
exp="$1"
: "${TRAIN_MANIFEST:?Set external TRAIN_MANIFEST}"
: "${DEV_MANIFEST:?Set external DEV_MANIFEST}"
: "${TRAIN_CACHE_ROOT:?Set family pilot/full cache root}"
require_file "$TRAIN_MANIFEST"; require_file "$DEV_MANIFEST"; require_dir "$TRAIN_CACHE_ROOT"; require_file "$MANIFEST_ALL250"
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$TRAIN_MANIFEST" --heldout-manifest "$MANIFEST_ALL250"
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$DEV_MANIFEST" --heldout-manifest "$MANIFEST_ALL250"
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$TRAIN_MANIFEST" --heldout-manifest "$DEV_MANIFEST"

exp_file="$(experiment_file "$exp")"
exp_id="$(experiment_id "$exp_file")"
model_path="$(run_train - "$PATHS_FILE" <<'PY'
from minicpmo_validation.config import load_paths
import sys
print(load_paths(sys.argv[1]).resolve_model())
PY
)"
out="${TRAIN_OUTPUT_ROOT:-$ARTIFACTS/trained}/$exp_id"
mkdir -p "$out"
args=(-m minicpmo_validation.cli train-adapter
  --experiment "$exp_file"
  --base-inference "$REPO_ROOT/configs/experiments/b0_lr1000_v1_reduced.yaml"
  --teacher-root "$TRAIN_CACHE_ROOT/t0_hr250_v4_full"
  --student-root "$TRAIN_CACHE_ROOT/b0_lr1000_v1_reduced"
  --model-path "$model_path"
  --output-dir "$out"
  --train-manifest "$TRAIN_MANIFEST"
  --eval-manifest "$DEV_MANIFEST"
  --epochs "${EPOCHS:-5}"
  --learning-rate "${LEARNING_RATE:-0.0002}"
  --bottleneck-dim "${BOTTLENECK_DIM:-256}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-32}"
  --early-stopping-patience "${EARLY_STOPPING_PATIENCE:-2}"
  --device "${TRAIN_DEVICE:-cuda:0}")
[[ -n "${MAX_SAMPLES:-}" ]] && args+=(--max-samples "$MAX_SAMPLES")
if [[ "$exp_id" == c1_* ]]; then
  args+=(--student-partition-fine-root "$TRAIN_CACHE_ROOT/b0_lr500_v1_reduced")
fi
if [[ "$exp_id" == c2_* ]]; then
  args+=(
    --teacher-a-root "$TRAIN_CACHE_ROOT/t0_hr250_v4_full_a_only"
    --teacher-v-root "$TRAIN_CACHE_ROOT/t0_hr250_v4_full_v_only"
    --student-a-root "$TRAIN_CACHE_ROOT/b0_lr1000_v1_reduced_a_only"
    --student-v-root "$TRAIN_CACHE_ROOT/b0_lr1000_v1_reduced_v_only")
fi
run_train "${args[@]}"
require_file "$out/${exp_id}.safetensors"
require_file "$out/${exp_id}.json"

# Smoke is optional and never used for model selection.
if [[ "${RUN_SMOKE_AFTER_TRAIN:-0}" == 1 ]]; then
  generated="$out/${exp_id}_trained.yaml"
  require_file "$generated"
  run_args=(-m minicpmo_validation.cli run --protocol "$PROTOCOL_FILE" --experiment "$generated" --paths "$PATHS_FILE")
  [[ "${OVERWRITE:-0}" == 1 ]] && run_args+=(--overwrite)
  run_infer "${run_args[@]}"
fi
