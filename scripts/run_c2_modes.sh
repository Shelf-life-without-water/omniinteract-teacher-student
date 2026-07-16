#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
for exp in \
  t0_hr250_v4_full t0_hr250_v4_full_a_only t0_hr250_v4_full_v_only \
  b0_lr1000_v1_reduced b0_lr1000_v1_reduced_a_only b0_lr1000_v1_reduced_v_only; do
  run_one_config "$exp"
done
mkdir -p "$ARTIFACTS/probes"
run_infer -m minicpmo_validation.cli probe-balanced-av \
  --teacher-av "$OUTPUTS/t0_hr250_v4_full" \
  --teacher-a "$OUTPUTS/t0_hr250_v4_full_a_only" \
  --teacher-v "$OUTPUTS/t0_hr250_v4_full_v_only" \
  --student-av "$OUTPUTS/b0_lr1000_v1_reduced" \
  --student-a "$OUTPUTS/b0_lr1000_v1_reduced_a_only" \
  --student-v "$OUTPUTS/b0_lr1000_v1_reduced_v_only" \
  --output "$ARTIFACTS/probes/c2_balanced_av_untrained.json"
