#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
run_one_config t0_hr250_v4_full
run_one_config b0_lr1000_v1_reduced
run_one_config b0_lr500_v1_reduced
mkdir -p "$ARTIFACTS/probes"
run_infer -m minicpmo_validation.cli probe-pair \
  --teacher-root "$OUTPUTS/t0_hr250_v4_full" \
  --student-root "$OUTPUTS/b0_lr1000_v1_reduced" \
  --output "$ARTIFACTS/probes/t0_vs_b0.json"
bash "$REPO_ROOT/scripts/evaluate_one.sh" t0_hr250_v4_full
bash "$REPO_ROOT/scripts/evaluate_one.sh" b0_lr1000_v1_reduced
bash "$REPO_ROOT/scripts/evaluate_one.sh" b0_lr500_v1_reduced
