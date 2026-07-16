#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

[[ $# -eq 2 ]] || die "Usage: bash scripts/collect_family_caches.sh <b1|c1|c2|c5|c6> <pilot|full>"
family="$1"
scale="$2"
[[ "$family" =~ ^(b1|c1|c2|c5|c6)$ ]] || die "Unknown family: $family"
[[ "$scale" =~ ^(pilot|full)$ ]] || die "Scale must be pilot or full"

MANIFEST_DIR="$WORKSPACE/manifests/component_training_v2/$family"
LOCK="$MANIFEST_DIR/${family}_lock.json"
TRAIN_MANIFEST="$MANIFEST_DIR/${family}_${scale}_train.jsonl"
DEV_MANIFEST="$MANIFEST_DIR/${family}_dev.jsonl"
POOL_ROOT="${TRAIN_DATASET_ROOT:-$WORKSPACE/datasets/OmniTS-Open}"
require_file "$LOCK"; require_file "$TRAIN_MANIFEST"; require_file "$DEV_MANIFEST"; require_dir "$POOL_ROOT"
require_file "$MANIFEST_ALL250"

# Both external train and dev are checked against all OmniInteract-250 samples.
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$TRAIN_MANIFEST" --heldout-manifest "$MANIFEST_ALL250"
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$DEV_MANIFEST" --heldout-manifest "$MANIFEST_ALL250"
run_train -m minicpmo_validation.cli check-overlap --train-manifest "$TRAIN_MANIFEST" --heldout-manifest "$DEV_MANIFEST"

ROOT="$CACHE/component_training_v2/$family/$scale"
COMBINED="$ROOT/${family}_${scale}_cache_manifest.jsonl"
SHARD_DIR="$ROOT/manifests"
mkdir -p "$ROOT" "$SHARD_DIR"
run_train "$REPO_ROOT/tools/merge_training_manifests.py" \
  --inputs "$TRAIN_MANIFEST" "$DEV_MANIFEST" --output "$COMBINED"

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS:-0,1,2,3}"
NUM_SHARDS="${#GPU_ARRAY[@]}"
run_train "$REPO_ROOT/tools/shard_manifest.py" \
  --input "$COMBINED" --output-dir "$SHARD_DIR" --num-shards "$NUM_SHARDS" --seed 42

case "$family" in
  b1|c5|c6)
    experiments=(t0_hr250_v4_full b0_lr1000_v1_reduced)
    ;;
  c1)
    experiments=(t0_hr250_v4_full b0_lr500_v1_reduced b0_lr1000_v1_reduced)
    ;;
  c2)
    experiments=(
      t0_hr250_v4_full t0_hr250_v4_full_a_only t0_hr250_v4_full_v_only
      b0_lr1000_v1_reduced b0_lr1000_v1_reduced_a_only b0_lr1000_v1_reduced_v_only
    )
    ;;
esac

for exp in "${experiments[@]}"; do
  exp_file="$(experiment_file "$exp")"
  log "Collect $family/$scale cache for $exp on $NUM_SHARDS GPU shard(s)"
  pids=()
  shard_roots=()
  for index in "${!GPU_ARRAY[@]}"; do
    gpu="${GPU_ARRAY[$index]}"
    shard_manifest="$SHARD_DIR/shard_$(printf '%02d' "$index").jsonl"
    shard_output="$ROOT/shards/shard_$(printf '%02d' "$index")"
    shard_roots+=("$shard_output/$exp")
    mkdir -p "$shard_output"
    (
      args=(
        -m minicpmo_validation.cli run
        --protocol "$PROTOCOL_FILE" --experiment "$exp_file" --paths "$PATHS_FILE"
        --manifest "$shard_manifest" --dataset-root "$POOL_ROOT"
        --output-root "$shard_output" --allow-nonprimary-manifest
      )
      [[ "${OVERWRITE:-0}" == 1 ]] && args+=(--overwrite)
      CUDA_VISIBLE_DEVICES="$gpu" conda run --no-capture-output -n "$INFER_ENV" python "${args[@]}"
    ) > "$ROOT/${exp}.shard_${index}.log" 2>&1 &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  (( failed == 0 )) || die "At least one cache shard failed for $exp. Check $ROOT/${exp}.shard_*.log"
  run_train "$REPO_ROOT/tools/merge_cache_shards.py" \
    --inputs "${shard_roots[@]}" --output "$ROOT/$exp" --manifest "$COMBINED"
done

python - "$LOCK" "$TRAIN_MANIFEST" "$DEV_MANIFEST" "$COMBINED" "$ROOT/cache_lock.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
lock,train,dev,combined,out=map(Path,sys.argv[1:])
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
payload={
  'family_lock': str(lock.resolve()),
  'family_lock_sha256': h(lock),
  'train_manifest': str(train.resolve()), 'train_manifest_sha256': h(train),
  'dev_manifest': str(dev.resolve()), 'dev_manifest_sha256': h(dev),
  'cache_manifest': str(combined.resolve()), 'cache_manifest_sha256': h(combined),
}
out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(out)
PY
log "Family caches ready: $ROOT"
