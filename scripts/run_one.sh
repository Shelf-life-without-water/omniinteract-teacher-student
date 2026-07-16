#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -ge 1 ]] || die "Usage: bash scripts/run_one.sh <experiment-name-or-yaml> [extra CLI arguments]"
exp="$1"; shift
if [[ -n "${GPU_ID:-}" ]]; then export CUDA_VISIBLE_DEVICES="$GPU_ID"; fi
run_one_config "$exp" "$@"
