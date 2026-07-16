#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/environment"

CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$CONDA_BIN" ]]; then
  echo "conda/mamba was not found. Install Miniforge, then rerun." >&2
  exit 2
fi

CREATE="conda env create"
if command -v mamba >/dev/null 2>&1; then CREATE="mamba env create"; fi

for spec in minicpmo-infer.yml minicpmo-train.yml omniinteract-eval.yml; do
  name="$(awk '/^name:/ {print $2; exit}' "$spec")"
  if conda env list | awk '{print $1}' | grep -qx "$name"; then
    echo "[update] $name"
    conda env update -n "$name" -f "$spec" --prune
  else
    echo "[create] $name"
    $CREATE -f "$spec"
  fi
done

# Install CUDA 12.8 PyTorch in the two model environments exactly once.
for env_name in minicpmo-infer minicpmo-train; do
  conda run -n "$env_name" python -m pip install \
    torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
  conda run -n "$env_name" python -m pip install -e "$ROOT_DIR"
done
conda run -n omniinteract-eval python -m pip install -e "$ROOT_DIR"

echo "Environment creation complete. Run: bash environment/verify_envs.sh"
