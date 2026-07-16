#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

DATASETS="${DATASETS:-omniinteract,jointavbench,full_duplex_bench,humdial,instructs2s_eval,dave,videofdb,daily_omni}"
want() { [[ ",$DATASETS," == *",$1,"* ]]; }

require_cmd tar
require_cmd unzip
require_cmd gdown

if want omniinteract; then
  tmp="$WORKSPACE/cache/downloads/OmniInteract"
  mkdir -p "$tmp"
  hf_download lucky-lance/OmniInteract dataset "$tmp" e195f75
  archive="$tmp/data.tar.gz"
  [[ -f "$archive" ]] || die "OmniInteract data.tar.gz was not downloaded"
  target="$WORKSPACE/datasets/OmniInteract"
  mkdir -p "$target"
  tar -xzf "$archive" -C "$target"
  # Upstream archive creates data/. Keep that canonical level if present.
  if [[ -d "$target/data" ]]; then log "OmniInteract data root: $target/data"; fi
  record_sha256_tree "$target" "$WORKSPACE/provenance/omniinteract.sha256.json"
fi

if want jointavbench; then
  hf_download WayneZENG/JointAVBench dataset "$WORKSPACE/datasets/JointAVBench" main
  if [[ "${DOWNLOAD_AUDITED_JOINTAV:-0}" == 1 ]]; then
    hf_download roverx12345/jointavbench dataset "$WORKSPACE/datasets/JointAVBench-audited" main
  fi
fi

if want full_duplex_bench; then
  repo="$WORKSPACE/repos/Full-Duplex-Bench"
  [[ -d "$repo" ]] || clone_or_update full_duplex_bench https://github.com/DanielLin94144/Full-Duplex-Bench.git main "$repo"
  mkdir -p "$WORKSPACE/datasets/Full-Duplex-Bench"
  ln -sfn "$repo/v1_v1.5" "$WORKSPACE/datasets/Full-Duplex-Bench/v1_v1.5"
  zip="$WORKSPACE/cache/downloads/fdb_v3_data_released.zip"
  mkdir -p "$(dirname "$zip")"
  # Official v3 Google Drive file published by the benchmark repository.
  gdown --fuzzy "${FDB_V3_GDRIVE_URL:-https://drive.google.com/file/d/1SO_4MTazWQ_jvCx0dtmpQ-t40bdd07yz/view?usp=sharing}" -O "$zip"
  target="$WORKSPACE/datasets/Full-Duplex-Bench/v3.0"
  rm -rf "$target.tmp"
  mkdir -p "$target.tmp"
  unzip -q -o "$zip" -d "$target.tmp"
  rm -rf "$target"
  mv "$target.tmp" "$target"
fi

if want humdial; then
  hf_download ASLP-lab/HumDial-FDBench dataset "$WORKSPACE/datasets/HumDial-FDBench" main
fi

if want instructs2s_eval; then
  hf_download ICTNLP/InstructS2S-Eval dataset "$WORKSPACE/datasets/InstructS2S-Eval" main
fi

if want instructs2s_200k; then
  [[ "${DOWNLOAD_LARGE_TRAINING_DATA:-0}" == 1 ]] || die "InstructS2S-200K is hundreds of GB. Set DOWNLOAD_LARGE_TRAINING_DATA=1 explicitly."
  hf_download ICTNLP/InstructS2S-200K dataset "$WORKSPACE/datasets/InstructS2S-200K" main
fi

if want dave; then
  hf_download gorjanradevski/dave dataset "$WORKSPACE/datasets/DAVE" main
fi

if want videofdb; then
  if [[ -z "${HF_TOKEN:-}" ]]; then
    log "VideoFDB is gated. Set HF_TOKEN after accepting its dataset terms; skipping."
  else
    hf_download nvidia/video-full-duplex-benchmark dataset "$WORKSPACE/datasets/VideoFDB" main
  fi
fi

if want daily_omni; then
  hf_download liarliar/Daily-Omni dataset "$WORKSPACE/datasets/Daily-Omni" main
fi

log "Requested dataset downloads finished."
