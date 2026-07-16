#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -eq 1 ]] || die "Usage: bash scripts/run_pilot_family.sh <b1|c1|c2|c5|c6>"
family="$1"
MANIFEST_DIR="$WORKSPACE/manifests/component_training_v2/$family"
LOCK="$MANIFEST_DIR/${family}_lock.json"
TRAIN_MANIFEST="$MANIFEST_DIR/${family}_pilot_train.jsonl"
DEV_MANIFEST="$MANIFEST_DIR/${family}_dev.jsonl"
TRAIN_CACHE_ROOT="$CACHE/component_training_v2/$family/pilot"
require_file "$LOCK"; require_file "$TRAIN_MANIFEST"; require_file "$DEV_MANIFEST"; require_dir "$TRAIN_CACHE_ROOT"
mapfile -t variants < <(python - "$LOCK" <<'PY'
import json,sys
for x in json.load(open(sys.argv[1]))['variants']: print(x)
PY
)
IFS=',' read -r -a GPUs <<< "${GPU_IDS:-0,1,2,3}"
(( ${#variants[@]} <= ${#GPUs[@]} )) || die "Need at least ${#variants[@]} GPU IDs for family $family"
OUT_ROOT="$ARTIFACTS/pilot/$family"
mkdir -p "$OUT_ROOT/logs"
pids=()
for index in "${!variants[@]}"; do
  variant="${variants[$index]}"; gpu="${GPUs[$index]}"
  (
    TRAIN_MANIFEST="$TRAIN_MANIFEST" DEV_MANIFEST="$DEV_MANIFEST" \
    TRAIN_CACHE_ROOT="$TRAIN_CACHE_ROOT" TRAIN_OUTPUT_ROOT="$OUT_ROOT" \
    TRAIN_DEVICE=cuda:0 EPOCHS="${PILOT_EPOCHS:-3}" \
    GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-32}" \
    CUDA_VISIBLE_DEVICES="$gpu" \
      bash "$REPO_ROOT/scripts/train_validation_adapter.sh" "$variant"
  ) > "$OUT_ROOT/logs/${variant}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || die "Pilot family $family failed. Check $OUT_ROOT/logs"
run_train "$REPO_ROOT/tools/select_family_winner.py" \
  --family-lock "$LOCK" --artifacts-root "$OUT_ROOT" \
  --output "$OUT_ROOT/${family}_pilot_winner.json"
log "Pilot winner: $OUT_ROOT/${family}_pilot_winner.json"
