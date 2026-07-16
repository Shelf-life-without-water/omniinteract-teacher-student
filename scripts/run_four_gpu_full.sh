#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
# Cache generation is family-specific and uses all four cards per family.
for family in ${FAMILIES:-b1 c1 c2 c5 c6}; do
  log "Full cache: $family"
  bash "$REPO_ROOT/scripts/collect_family_caches.sh" "$family" full
done
# Full winners are independent validation adapters and can occupy one card each.
# Run four families concurrently, then the fifth. Override GROUP1/GROUP2 if desired.
GROUP1=(${GROUP1:-b1 c1 c2 c5})
GROUP2=(${GROUP2:-c6})
IFS=',' read -r -a GPUs <<< "${FULL_GPU_IDS:-0,1,2,3}"
mkdir -p "$ARTIFACTS/full"
pids=()
for index in "${!GROUP1[@]}"; do
  family="${GROUP1[$index]}"; gpu="${GPUs[$index]}"
  (CUDA_VISIBLE_DEVICES="$gpu" bash "$REPO_ROOT/scripts/run_full_family.sh" "$family") \
    > "$ARTIFACTS/full/${family}.launcher.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || die "At least one full family in GROUP1 failed"
for family in "${GROUP2[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUs[0]}" bash "$REPO_ROOT/scripts/run_full_family.sh" "$family"
done
