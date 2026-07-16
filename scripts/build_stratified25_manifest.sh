#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require_file "$PATHS_FILE"
HASH_MODE="${HASH_MODE:-full}"
SELECTION_SEED=42
run_infer -m minicpmo_validation.cli make-manifest \
  --paths "$PATHS_FILE" \
  --quota-1q1a 15 \
  --quota-1q1a-math 6 \
  --quota-1qna 4 \
  --selection-seed "$SELECTION_SEED" \
  --hash-mode "$HASH_MODE"
run_infer -m minicpmo_validation.cli verify-manifest \
  --paths "$PATHS_FILE" \
  --manifest-key omniinteract_stratified25
log "Locked stratified-25 manifest (15/6/4, seed=$SELECTION_SEED): $MANIFEST_STRATIFIED25"
