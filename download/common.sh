#!/usr/bin/env bash
set -Eeuo pipefail

DOWNLOAD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DOWNLOAD_DIR/.." && pwd)"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

: "${FD_ROOT:?FD_ROOT is required. Run scripts/configure_prefix.sh --prefix /absolute/storage/path}"
FD_ROOT="$(python -c 'import os; print(os.path.realpath(os.environ["FD_ROOT"]))')"
WORKSPACE="$FD_ROOT/fd_omni"
export FD_ROOT WORKSPACE

mkdir -p "$WORKSPACE"/{models,datasets,repos,manifests,outputs,artifacts,cache,provenance}

log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
die() { log "ERROR: $*" >&2; exit 2; }
require_cmd() { command -v "$1" >/dev/null 2>&1 || die "Missing command: $1"; }

hf_download() {
  local repo_id="$1" repo_type="$2" local_dir="$3" revision="${4:-main}"
  require_cmd hf
  mkdir -p "$local_dir"
  local args=(download "$repo_id" --repo-type "$repo_type" --revision "$revision" --local-dir "$local_dir")
  if [[ -n "${HF_TOKEN:-}" ]]; then args+=(--token "$HF_TOKEN"); fi
  log "hf ${args[*]}"
  hf "${args[@]}"
}

clone_or_update() {
  local name="$1" url="$2" revision="$3" target="$4" optional="${5:-false}"
  require_cmd git
  mkdir -p "$(dirname "$target")"
  if [[ ! -d "$target/.git" ]]; then
    log "Cloning $name from $url"
    if ! git clone --filter=blob:none "$url" "$target"; then
      [[ "$optional" == true ]] && { log "Optional repository unavailable: $name"; return 0; }
      return 1
    fi
  fi
  git -C "$target" remote set-url origin "$url"
  if [[ "$revision" == refs/pull/* ]]; then
    git -C "$target" fetch --depth 1 origin "$revision"
    git -C "$target" checkout --detach FETCH_HEAD
  else
    git -C "$target" fetch --tags --prune origin "$revision"
    git -C "$target" checkout --detach FETCH_HEAD
  fi
  git -C "$target" submodule update --init --recursive
  if command -v git-lfs >/dev/null 2>&1; then
    git -C "$target" lfs install --local || true
    git -C "$target" lfs pull || true
  fi
  log "$name resolved to $(git -C "$target" rev-parse HEAD)"
}

record_sha256_tree() {
  local root="$1" out="$2"
  python "$REPO_ROOT/tools/hash_tree.py" "$root" --output "$out"
}
