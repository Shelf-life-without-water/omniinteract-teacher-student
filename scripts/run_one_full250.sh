#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -ge 1 ]] || die "Usage: bash scripts/run_one_full250.sh <experiment-name-or-yaml>"
exp="$1"; shift
[[ -n "${GPU_ID:-}" ]] && export CUDA_VISIBLE_DEVICES="$GPU_ID"
require_file "$MANIFEST_ALL250"
run_infer - "$MANIFEST_ALL250" <<'INNER_PY'
from collections import Counter
from minicpmo_validation.manifest import load_manifest
import sys
rows=load_manifest(sys.argv[1]); counts=Counter(r.subset for r in rows)
expected={"1q1a":150,"1q1a_math":60,"1qna":40}
if len(rows)!=250 or dict(counts)!=expected:
    raise SystemExit(f"Formal manifest must be all 250 samples with {expected}; got n={len(rows)}, counts={dict(counts)}")
INNER_PY
file="$(experiment_file "$exp")"
full_outputs="${FULL250_OUTPUTS:-$WORKSPACE/outputs/component_validation_full250}"
mkdir -p "$full_outputs"
args=(-m minicpmo_validation.cli run --protocol "$PROTOCOL_FILE" --experiment "$file" --paths "$PATHS_FILE" --manifest "$MANIFEST_ALL250" --output-root "$full_outputs" --allow-nonprimary-manifest)
[[ "${OVERWRITE:-0}" == 1 ]] && args+=(--overwrite)
log "Formal full-250 run: $(experiment_id "$file")"
run_infer "${args[@]}"
