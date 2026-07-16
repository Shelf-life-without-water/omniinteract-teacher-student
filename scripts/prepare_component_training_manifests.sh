#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

SOURCE_DIR="$WORKSPACE/manifests/external_training"
OUTPUT_DIR="$WORKSPACE/manifests/component_training_v2"
POOL_ROOT="${TRAIN_DATASET_ROOT:-$WORKSPACE/datasets/OmniTS-Open}"
require_dir "$SOURCE_DIR"
require_dir "$POOL_ROOT"

args=("$REPO_ROOT/tools/build_component_manifests.py"
  --config "$REPO_ROOT/configs/training/component_data.yaml"
  --source-dir "$SOURCE_DIR"
  --pool-root "$POOL_ROOT"
  --output-dir "$OUTPUT_DIR"
  --families "${COMPONENT_FAMILIES:-b1,c1,c2,c5,c6}")
[[ "${ALLOW_SMALL_C6:-0}" == 1 ]] && args+=(--allow-small-c6)
run_train "${args[@]}"

log "Frozen component manifests: $OUTPUT_DIR"
log "All variants inside a component family must use the same lock JSON and manifest hashes."
