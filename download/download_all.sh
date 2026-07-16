#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/download_repos.sh"
bash "$HERE/download_models.sh"
bash "$HERE/download_datasets.sh"

if [[ "${DOWNLOAD_EXTERNAL_TRAINING_DATA:-0}" == 1 ]]; then
  bash "$HERE/download_training_datasets.sh"
fi
