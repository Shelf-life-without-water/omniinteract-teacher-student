#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

MODELS="${MODELS:-minicpmo,qwen25_omni,qwen3_asr,qwen3_aligner}"
want() { [[ ",$MODELS," == *",$1,"* ]]; }

if want minicpmo; then
  target="$WORKSPACE/models/openbmb/MiniCPM-o-4_5"
  hf_download openbmb/MiniCPM-o-4_5 model "$target" main
  record_sha256_tree "$target" "$WORKSPACE/provenance/minicpmo_45.sha256.json"
fi

# Previously used external-model baseline. It is not used as the KD teacher.
if want qwen25_omni; then
  hf_download Qwen/Qwen2.5-Omni-7B-GPTQ-Int4 model \
    "$WORKSPACE/models/Qwen/Qwen2.5-Omni-7B-GPTQ-Int4" main
fi

# Exact models expected by the upstream OmniInteract data-preparation pipeline.
if want qwen3_asr; then
  hf_download Qwen/Qwen3-ASR-1.7B model "$WORKSPACE/models/Qwen/Qwen3-ASR-1.7B" main
fi
if want qwen3_aligner; then
  hf_download Qwen/Qwen3-ForcedAligner-0.6B model \
    "$WORKSPACE/models/Qwen/Qwen3-ForcedAligner-0.6B" main
fi

log "Requested model downloads finished."
