#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for exp in baseline c4_visual c4_av c3_fixedk_k2 c3_fixedk_k4 c3_fixedk_k8 c3_fixedk_k16 s1_prefix_reuse; do
  bash "$HERE/run_one.sh" "$exp"
  bash "$HERE/evaluate_one.sh" "$exp"
done
echo "S2 is calibrated separately: bash scripts/calibrate_s2.sh"
