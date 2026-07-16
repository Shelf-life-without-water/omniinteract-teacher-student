#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ -f "$OUTPUTS/t0_hr250_v4_full/batch_summary.json" ]] || bash "$REPO_ROOT/scripts/run_stage_b.sh"
bash "$REPO_ROOT/scripts/run_c2_modes.sh"
mkdir -p "$ARTIFACTS/probes"
run_infer -m minicpmo_validation.cli probe-partition \
  --teacher-root "$OUTPUTS/t0_hr250_v4_full" \
  --fine-student-root "$OUTPUTS/b0_lr500_v1_reduced" \
  --coarse-student-root "$OUTPUTS/b0_lr1000_v1_reduced" \
  --output "$ARTIFACTS/probes/c1_partition_untrained.json"
run_infer -m minicpmo_validation.cli probe-plan \
  --teacher-root "$OUTPUTS/t0_hr250_v4_full" \
  --student-root "$OUTPUTS/b0_lr1000_v1_reduced" \
  --output "$ARTIFACTS/probes/c5_plan_proxy_untrained.json"
# The canonical stratified 25 may contain no annotated interruption. Keep the failure visible
# without blocking unrelated probes.
if ! run_infer -m minicpmo_validation.cli probe-continuation \
  --cache-root "$OUTPUTS/b0_lr1000_v1_reduced" \
  --output "$ARTIFACTS/probes/c6_continuation_proxy_untrained.json"; then
  log "C6 proxy unavailable on canonical stratified25; this is expected when no interruption appears."
fi
