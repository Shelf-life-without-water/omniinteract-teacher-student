#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

POOL_ROOT="${TRAIN_POOL_ROOT:-$WORKSPACE/datasets/OmniTS-Open}"
MANIFEST_DIR="$WORKSPACE/manifests/external_training"
mkdir -p "$POOL_ROOT" "$MANIFEST_DIR"

prepare() {
  local source="$1" root="$2" max_samples="$3" input="${4:-}"
  [[ -d "$root" ]] || { log "Skip $source: missing $root"; return 0; }
  local output="$MANIFEST_DIR/${source}.jsonl"
  local args=("$REPO_ROOT/tools/prepare_training_manifest.py"
    --source "$source" --source-root "$root" --pool-root "$POOL_ROOT"
    --output "$output" --max-samples "$max_samples" --seed "${TRAIN_SELECTION_SEED:-42}")
  [[ -n "$input" ]] && args+=(--input "$input")
  [[ "${HASH_TRAIN_MEDIA:-0}" == 1 ]] && args+=(--hash-media)
  run_train "${args[@]}"
}

# Build full source manifests once; component-specific deterministic caps are applied later.
prepare instructs2s "$WORKSPACE/datasets/InstructS2S-200K" "${INSTRUCTS2S_MAX_SAMPLES:-200000}" "${INSTRUCTS2S_INPUT:-}"
prepare relays2s "$WORKSPACE/datasets/RelayS2S" "${RELAYS2S_MAX_SAMPLES:-104478}"
prepare omnivideo "$WORKSPACE/datasets/OmniVideo-100K" "${OMNIVIDEO_MAX_SAMPLES:-100000}"
prepare futureomni "$WORKSPACE/datasets/FutureOmni-OFF" "${FUTUREOMNI_MAX_SAMPLES:-7000}"
if [[ "${INCLUDE_HUMDIAL_TRAIN:-1}" == 1 ]]; then
  prepare humdial "$WORKSPACE/datasets/HumDial-FDBench" "${HUMDIAL_MAX_SAMPLES:-8898}" "${HUMDIAL_INPUT:-}"
fi

mapfile -t manifests < <(find "$MANIFEST_DIR" -maxdepth 1 -type f -name '*.jsonl' | sort)
(( ${#manifests[@]} > 0 )) || die "No source manifests were created"
run_train "$REPO_ROOT/tools/merge_training_manifests.py" \
  --inputs "${manifests[@]}" \
  --output "$WORKSPACE/manifests/external_train_master.jsonl"

log "External training pool root: $POOL_ROOT"
log "Merged manifest: $WORKSPACE/manifests/external_train_master.jsonl"
