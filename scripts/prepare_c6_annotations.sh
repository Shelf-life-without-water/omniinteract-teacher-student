#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POOL_ROOT="${TRAIN_DATASET_ROOT:-$WORKSPACE/datasets/OmniTS-Open}"
CANDIDATES="$WORKSPACE/manifests/component_training_v1/c6/c6_candidates.jsonl"
PROMPTS="$WORKSPACE/manifests/component_training_v1/c6/c6_annotation_prompts.jsonl"
require_file "$CANDIDATES"
require_dir "$POOL_ROOT"

run_train "$REPO_ROOT/tools/export_c6_annotation_prompts.py" \
  --candidate-manifest "$CANDIDATES" \
  --pool-root "$POOL_ROOT" \
  --output "$PROMPTS"

log "C6 annotation prompts: $PROMPTS"
log "Run an external teacher on the prompts and save strict JSONL responses."
log "Then set C6_ANNOTATION_RESPONSES and run scripts/import_c6_annotations.sh."
