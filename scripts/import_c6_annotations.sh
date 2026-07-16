#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
: "${C6_ANNOTATION_RESPONSES:?Set C6_ANNOTATION_RESPONSES to the external teacher JSONL}"
POOL_ROOT="${TRAIN_DATASET_ROOT:-$WORKSPACE/datasets/OmniTS-Open}"
CANDIDATES="$WORKSPACE/manifests/component_training_v1/c6/c6_candidates.jsonl"
ANNOTATED="$WORKSPACE/manifests/component_training_v1/c6/c6_annotated_source.jsonl"
require_file "$CANDIDATES"
require_file "$C6_ANNOTATION_RESPONSES"
run_train "$REPO_ROOT/tools/import_c6_annotations.py" \
  --candidate-manifest "$CANDIDATES" \
  --annotations "$C6_ANNOTATION_RESPONSES" \
  --pool-root "$POOL_ROOT" \
  --output-manifest "$ANNOTATED"

# Replace only the C6 source universe with the annotated rows, then rebuild C6 train/dev locks.
TMP_SOURCE="$WORKSPACE/manifests/external_training_c6_annotated"
rm -rf "$TMP_SOURCE"
mkdir -p "$TMP_SOURCE"
run_train - "$ANNOTATED" "$TMP_SOURCE" <<'PY'
import json, sys
from pathlib import Path
src=Path(sys.argv[1]); out=Path(sys.argv[2])
rows=[json.loads(x) for x in src.read_text().splitlines() if x.strip()]
by={}
for row in rows:
    by.setdefault(row['source_dataset'], []).append(row)
mapping={'relays2s':'relays2s','humdial':'humdial','instructs2s':'instructs2s'}
for key in mapping:
    path=out/f'{key}.jsonl'
    with path.open('w') as f:
        for row in by.get(key, []): f.write(json.dumps(row,sort_keys=True)+'\n')
PY
run_train "$REPO_ROOT/tools/build_component_manifests.py" \
  --config "$REPO_ROOT/configs/training/component_data.yaml" \
  --source-dir "$TMP_SOURCE" \
  --pool-root "$POOL_ROOT" \
  --output-dir "$WORKSPACE/manifests/component_training_v1" \
  --families c6
log "C6 frozen manifests rebuilt from externally annotated data."
