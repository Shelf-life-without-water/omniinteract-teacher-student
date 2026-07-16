#!/usr/bin/env bash
set -Eeuo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then set -a; source "$REPO_ROOT/.env"; set +a; fi
: "${FD_ROOT:?FD_ROOT is unset}"
export OUTPUTS="${FULL250_OUTPUTS:-$FD_ROOT/fd_omni/outputs/component_validation_full250}"
bash "$REPO_ROOT/scripts/evaluate_all.sh"
