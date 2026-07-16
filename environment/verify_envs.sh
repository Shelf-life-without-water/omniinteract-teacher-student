#!/usr/bin/env bash
set -Eeuo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for env_name in minicpmo-infer minicpmo-train omniinteract-eval; do
  echo "===== $env_name ====="
  conda run -n "$env_name" python "$ROOT_DIR/environment/verify_env.py" --env "$env_name"
done
