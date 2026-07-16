#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -ge 1 ]] || die "Usage: bash scripts/evaluate_one.sh <experiment-name-or-output-root> [--official|--official-dry-run]"
item="$1"; shift
if [[ -d "$item" ]]; then
  root="$(cd "$item" && pwd)"
elif [[ -d "$OUTPUTS/$item" ]]; then
  root="$OUTPUTS/$item"
else
  root="$(experiment_root "$item")"
fi
require_file "$root/batch_summary.json"
mkdir -p "$root/eval"
run_infer -m minicpmo_validation.cli evaluate-local --experiment-root "$root" --output "$root/eval/local_eval.json"
mode="${1:-}"
if [[ "$mode" == "--official" || "$mode" == "--official-dry-run" ]]; then
  repo="$WORKSPACE/repos/OmniInteract"
  data="$WORKSPACE/datasets/OmniInteract"
  asr="$WORKSPACE/models/Qwen/Qwen3-ASR-1.7B"
  align="$WORKSPACE/models/Qwen/Qwen3-ForcedAligner-0.6B"
  require_dir "$repo"; require_dir "$data"; require_dir "$asr"; require_dir "$align"
  args=(-m minicpmo_validation.cli evaluate-official
    --experiment-root "$root"
    --omniinteract-repo "$repo"
    --dataset-root "$data"
    --asr-model "$asr"
    --align-model "$align"
    --gpu-ids "${EVAL_GPU_IDS:-0}"
    --num-workers "${EVAL_WORKERS:-1}")
  [[ -n "${JUDGE_API_URL:-}" ]] && args+=(--judge-api-url "$JUDGE_API_URL")
  [[ -n "${JUDGE_API_MODEL:-}" ]] && args+=(--judge-api-model "$JUDGE_API_MODEL")
  [[ "$mode" == "--official-dry-run" ]] && args+=(--dry-run)
  run_eval "${args[@]}"
fi
