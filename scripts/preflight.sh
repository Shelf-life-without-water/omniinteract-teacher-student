#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
require_file "$PATHS_FILE"
mkdir -p "$WORKSPACE/provenance"
run_infer "$REPO_ROOT/tools/preflight.py" --paths "$PATHS_FILE" \
  --output "$WORKSPACE/provenance/preflight.json" "$@"
run_infer "$REPO_ROOT/tools/inspect_upstream.py" --paths "$PATHS_FILE" \
  --output "$WORKSPACE/provenance/upstream_api.json"
