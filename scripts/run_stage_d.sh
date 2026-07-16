#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
run_one_config c7_fast_only
run_one_config c7_slow_only
parallel_args=(-m minicpmo_validation.cli run-parallel
  --repo-root "$REPO_ROOT" --protocol "$PROTOCOL_FILE" --paths "$PATHS_FILE"
  --fast-experiment "$REPO_ROOT/configs/experiments/c7_fast_only.yaml"
  --slow-experiment "$REPO_ROOT/configs/experiments/c7_slow_only.yaml"
  --parallel-id c7_parallel --output-root "$OUTPUTS"
  --fast-gpu "${FAST_GPU:-0}" --slow-gpu "${SLOW_GPU:-1}")
[[ "${OVERWRITE:-0}" == 1 ]] && parallel_args+=(--overwrite)
run_infer "${parallel_args[@]}"
bash "$REPO_ROOT/scripts/evaluate_one.sh" c7_fast_only
bash "$REPO_ROOT/scripts/evaluate_one.sh" c7_slow_only
bash "$REPO_ROOT/scripts/evaluate_one.sh" "$OUTPUTS/c7_parallel"
