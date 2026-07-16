#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
while IFS= read -r batch; do
  root="$(dirname "$batch")"
  log "Local evaluation: $root"
  run_infer -m minicpmo_validation.cli evaluate-local --experiment-root "$root" --output "$root/eval/local_eval.json"
done < <(find "$OUTPUTS" -mindepth 2 -maxdepth 3 -name batch_summary.json -type f | sort)
mkdir -p "$OUTPUTS/tables"
run_infer "$REPO_ROOT/tools/result_table.py" "$OUTPUTS" \
  --csv "$OUTPUTS/tables/local_metrics.csv" \
  --markdown "$OUTPUTS/tables/local_metrics.md"
log "Summary: $OUTPUTS/tables/local_metrics.md"
