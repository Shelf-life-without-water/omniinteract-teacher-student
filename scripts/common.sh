#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi
: "${FD_ROOT:?FD_ROOT is unset. Run: bash scripts/configure_prefix.sh --prefix /absolute/storage/path}"
FD_ROOT="$(python -c 'import os; print(os.path.realpath(os.environ["FD_ROOT"]))')"
WORKSPACE="$FD_ROOT/fd_omni"
PATHS_FILE="${PATHS_FILE:-$REPO_ROOT/configs/paths.local.yaml}"
PROTOCOL_FILE="${PROTOCOL_FILE:-$REPO_ROOT/configs/protocol.yaml}"
INFER_ENV="${INFER_ENV:-minicpmo-infer}"
TRAIN_ENV="${TRAIN_ENV:-minicpmo-train}"
EVAL_ENV="${EVAL_ENV:-omniinteract-eval}"
OUTPUTS="${OUTPUTS:-$WORKSPACE/outputs/component_validation_v1}"
ARTIFACTS="${ARTIFACTS:-$WORKSPACE/artifacts/component_validation_v1}"
CACHE="${CACHE:-$WORKSPACE/cache/component_validation_v1}"
MANIFEST_STRATIFIED25="$WORKSPACE/manifests/omniinteract_stratified25.jsonl"
MANIFEST_ALL250="$WORKSPACE/manifests/omniinteract_all250.jsonl"
export FD_ROOT WORKSPACE PATHS_FILE PROTOCOL_FILE OUTPUTS ARTIFACTS CACHE MANIFEST_STRATIFIED25 MANIFEST_ALL250
mkdir -p "$OUTPUTS" "$ARTIFACTS" "$CACHE" "$WORKSPACE/manifests"

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { log "ERROR: $*" >&2; exit 2; }
require_file() { [[ -f "$1" ]] || die "Missing file: $1"; }
require_dir() { [[ -d "$1" ]] || die "Missing directory: $1"; }
require_cmd() { command -v "$1" >/dev/null 2>&1 || die "Missing command: $1"; }

conda_python() {
  local env_name="$1"; shift
  require_cmd conda
  conda run --no-capture-output -n "$env_name" python "$@"
}
run_infer() { conda_python "$INFER_ENV" "$@"; }
run_train() { conda_python "$TRAIN_ENV" "$@"; }
run_eval() { conda_python "$EVAL_ENV" "$@"; }

experiment_file() {
  local name="$1"
  if [[ -f "$name" ]]; then
    python - "$name" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve())
PY
  elif [[ -f "$REPO_ROOT/configs/experiments/$name" ]]; then
    printf '%s\n' "$REPO_ROOT/configs/experiments/$name"
  elif [[ -f "$REPO_ROOT/configs/experiments/$name.yaml" ]]; then
    printf '%s\n' "$REPO_ROOT/configs/experiments/$name.yaml"
  else
    die "Unknown experiment config: $name"
  fi
}

experiment_id() {
  local file value
  file="$(experiment_file "$1")"
  value="$(awk -F': *' '/^experiment_id:/ {print $2; exit}' "$file")"
  [[ -n "$value" ]] || die "experiment_id missing in $file"
  printf '%s\n' "$value"
}

experiment_root() {
  printf '%s/%s\n' "$OUTPUTS" "$(experiment_id "$1")"
}

run_one_config() {
  local exp="$1"; shift
  local file
  file="$(experiment_file "$exp")"
  require_file "$PATHS_FILE"
  require_file "$MANIFEST_STRATIFIED25"
  local args=(
    -m minicpmo_validation.cli run
    --protocol "$PROTOCOL_FILE"
    --experiment "$file"
    --paths "$PATHS_FILE"
  )
  if [[ "${OVERWRITE:-0}" == 1 ]]; then args+=(--overwrite); fi
  if [[ -n "${LIMIT:-}" ]]; then args+=(--limit "$LIMIT"); fi
  args+=("$@")
  log "Run $(experiment_id "$file")"
  run_infer "${args[@]}"
}
