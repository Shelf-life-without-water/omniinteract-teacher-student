#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
run_train "$REPO_ROOT/tools/training_data_inventory.py" \
  --workspace "$WORKSPACE" \
  --output "$WORKSPACE/provenance/training_data_inventory.json" \
  --strict "${STRICT_TRAINING_DATA:-0}"
