#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
python "$REPO_ROOT/tools/preflight.py" --paths "$REPO_ROOT/configs/paths.local.yaml" --strict-downloads
