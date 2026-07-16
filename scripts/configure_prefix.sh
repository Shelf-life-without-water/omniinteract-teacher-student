#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="${2:-}"; shift 2 ;;
    -h|--help)
      echo "Usage: bash scripts/configure_prefix.sh --prefix /absolute/storage/path"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$PREFIX" ]] || { echo "--prefix is required" >&2; exit 2; }
mkdir -p "$PREFIX"
PREFIX="$(python - "$PREFIX" <<'PY'
from pathlib import Path
import sys
print(Path(sys.argv[1]).expanduser().resolve())
PY
)"
printf 'FD_ROOT=%q\n' "$PREFIX" > "$ROOT/.env"
cp "$ROOT/configs/paths.example.yaml" "$ROOT/configs/paths.local.yaml"
mkdir -p "$PREFIX/fd_omni"/{models,datasets,repos,manifests,outputs,artifacts,cache,provenance}
echo "Configured FD_ROOT=$PREFIX"
echo "Workspace=$PREFIX/fd_omni"
echo "Local paths=$ROOT/configs/paths.local.yaml"
