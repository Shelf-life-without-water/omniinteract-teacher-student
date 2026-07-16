#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
for family in ${FAMILIES:-b1 c1 c2 c5 c6}; do
  log "Pilot cache: $family"
  bash "$REPO_ROOT/scripts/collect_family_caches.sh" "$family" pilot
  log "Pilot variants: $family"
  bash "$REPO_ROOT/scripts/run_pilot_family.sh" "$family"
done
