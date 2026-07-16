#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

TRAIN_DATASETS="${TRAIN_DATASETS:-instructs2s_200k,relays2s,omnivideo_100k,futureomni_off,humdial}"
want() { [[ ",$TRAIN_DATASETS," == *",$1,"* ]]; }
large_ok() {
  [[ "${DOWNLOAD_LARGE_TRAINING_DATA:-0}" == 1 ]] || die \
    "$1 is a large training corpus. Set DOWNLOAD_LARGE_TRAINING_DATA=1 explicitly."
}

require_cmd hf
require_cmd tar
require_cmd unzip
require_cmd gdown

adopt_legacy_dir() {
  local legacy="$1" canonical="$2"
  if [[ -d "$legacy" && ! -e "$canonical" ]]; then
    mkdir -p "$(dirname "$canonical")"
    ln -s "$legacy" "$canonical"
    log "Adopted existing dataset: $canonical -> $legacy"
  fi
}

record_training_provenance() {
  local name="$1" root="$2"
  if [[ "${HASH_LARGE_DATASETS:-0}" == 1 ]]; then
    record_sha256_tree "$root" "$WORKSPACE/provenance/${name}.sha256.json"
  else
    python - "$name" "$root" "$WORKSPACE/provenance/${name}.inventory.json" <<'INNER_PY'
import json, sys
from pathlib import Path
name, raw_root, raw_out = sys.argv[1:]
root=Path(raw_root); out=Path(raw_out)
files=[p for p in root.rglob('*') if p.is_file()]
payload={
  'dataset': name, 'root': str(root.resolve()), 'file_count': len(files),
  'total_bytes': sum(p.stat().st_size for p in files),
  'note': 'Set HASH_LARGE_DATASETS=1 to produce a full per-file SHA-256 tree.'
}
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(out)
INNER_PY
  fi
}

if want instructs2s_200k; then
  adopt_legacy_dir "$WORKSPACE/datasets/ICTNLP/InstructS2S-200K" "$WORKSPACE/datasets/InstructS2S-200K"
  large_ok "InstructS2S-200K (~345 GB hosted)"
  root="$WORKSPACE/datasets/InstructS2S-200K"
  raw="$root/raw_hf"
  mkdir -p "$raw" "$root/data"
  hf_download ICTNLP/InstructS2S-200K dataset "$raw" main
  mapfile -t parts < <(find "$raw" -maxdepth 1 -type f -name 'en_part_*' -print | sort -V)
  (( ${#parts[@]} > 0 )) || die "No en_part_* files found under $raw"
  archive="$root/instructs2s_200k.tar.gz"
  if [[ ! -f "$root/.extracted.ok" ]]; then
    log "Reconstructing InstructS2S-200K from ${#parts[@]} parts"
    cat "${parts[@]}" > "$archive.tmp"
    mv "$archive.tmp" "$archive"
    tar -xzf "$archive" -C "$root/data"
    touch "$root/.extracted.ok"
  fi
  record_training_provenance instructs2s_200k "$root"
fi

if want relays2s; then
  large_ok "RelayS2S speech_to_speech (~227 GB hosted; 195 GB archive)"
  root="$WORKSPACE/datasets/RelayS2S"
  raw="$root/raw_hf"
  mkdir -p "$raw" "$root/data"
  args=(download mailong225/speech_to_speech --repo-type dataset --revision main \
        --local-dir "$raw" --include s2s_data.zip README.md metadata.csv)
  [[ -n "${HF_TOKEN:-}" ]] && args+=(--token "$HF_TOKEN")
  log "hf ${args[*]}"
  hf "${args[@]}"
  archive="$raw/s2s_data.zip"
  [[ -f "$archive" ]] || die "RelayS2S s2s_data.zip was not downloaded"
  if [[ ! -f "$root/.extracted.ok" ]]; then
    unzip -q -o "$archive" -d "$root/data"
    touch "$root/.extracted.ok"
  fi
  record_training_provenance relays2s "$root"
fi

if want omnivideo_100k; then
  large_ok "OmniVideo-100K (~52.9 GB hosted)"
  root="$WORKSPACE/datasets/OmniVideo-100K"
  raw="$root/raw_hf"
  mkdir -p "$raw" "$root/data"
  hf_download MiG-NJU/OmniVideo-100K dataset "$raw" main
  mapfile -t parts < <(find "$raw" -maxdepth 1 -type f -name 'videos.tar.part_*' -print | sort -V)
  if (( ${#parts[@]} > 0 )) && [[ ! -f "$root/.videos_extracted.ok" ]]; then
    log "Reconstructing OmniVideo-100K videos from ${#parts[@]} parts"
    cat "${parts[@]}" > "$root/videos.tar.tmp"
    mv "$root/videos.tar.tmp" "$root/videos.tar"
    tar -xf "$root/videos.tar" -C "$root/data"
    touch "$root/.videos_extracted.ok"
  fi
  for name in train_oe_70k.jsonl train_mcq_30k.jsonl \
              train_oe_70k_formatted.jsonl train_mcq_30k_formatted.jsonl scripts.jsonl; do
    [[ -f "$raw/$name" ]] && ln -sfn "$raw/$name" "$root/data/$name"
  done
  [[ -d "$raw/videos" && ! -e "$root/data/videos" ]] && ln -sfn "$raw/videos" "$root/data/videos"
  record_training_provenance omnivideo_100k "$root"
fi

if want futureomni_off; then
  root="$WORKSPACE/datasets/FutureOmni-OFF"
  raw="$root/raw_hf"
  mkdir -p "$raw" "$root/data/videos"
  hf_download OpenMOSS-Team/FutureOmni dataset "$raw" main
  [[ -f "$raw/futureomni-7k.json" ]] && ln -sfn "$raw/futureomni-7k.json" "$root/data/futureomni-7k.json"
  if [[ "${DOWNLOAD_FUTUREOMNI_TRAIN_VIDEOS:-1}" == 1 ]]; then
    folder_url="${FUTUREOMNI_TRAIN_GDRIVE_URL:-https://drive.google.com/drive/folders/1Ao7_nkRZCiwCxnE4bW72c9da-undpcaX?usp=sharing}"
    if [[ ! -f "$root/.videos_downloaded.ok" ]]; then
      log "Downloading official FutureOmni training videos from Google Drive"
      gdown --folder --remaining-ok "$folder_url" -O "$root/data/videos"
      touch "$root/.videos_downloaded.ok"
    fi
  else
    log "Skipping FutureOmni train videos because DOWNLOAD_FUTUREOMNI_TRAIN_VIDEOS=0"
  fi
  record_training_provenance futureomni_off "$root"
fi

if want humdial; then
  adopt_legacy_dir "$WORKSPACE/datasets/ASLP-lab/HumDial-FDBench" "$WORKSPACE/datasets/HumDial-FDBench"
  root="$WORKSPACE/datasets/HumDial-FDBench"
  mkdir -p "$root"
  hf_download ASLP-lab/HumDial-FDBench dataset "$root/raw_hf" main
  shopt -s nullglob
  archives=("$root"/raw_hf/*.zip)
  if (( ${#archives[@]} > 0 )) && [[ ! -f "$root/.extracted.ok" ]]; then
    mkdir -p "$root/data"
    for archive in "${archives[@]}"; do
      unzip -q -o "$archive" -d "$root/data"
    done
    touch "$root/.extracted.ok"
  fi
  record_training_provenance humdial_fdbench "$root"
fi

log "Requested external training dataset downloads finished."
