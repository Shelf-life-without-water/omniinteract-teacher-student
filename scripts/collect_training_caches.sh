#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
: "${TRAIN_MANIFEST:?Set TRAIN_MANIFEST to an EXTERNAL training manifest; OmniInteract is forbidden}"
: "${TRAIN_DATASET_ROOT:?Set TRAIN_DATASET_ROOT to the root used by paths inside TRAIN_MANIFEST}"
require_file "$TRAIN_MANIFEST"; require_dir "$TRAIN_DATASET_ROOT"; require_file "$MANIFEST_ALL250"
OMNI_ROOT="$(run_train - "$PATHS_FILE" <<'INNER_PY1'
from minicpmo_validation.config import load_paths
from pathlib import Path
import sys
print(Path(load_paths(sys.argv[1]).datasets["omniinteract"]).expanduser().resolve())
INNER_PY1
)"
run_train - "$TRAIN_DATASET_ROOT" "$OMNI_ROOT" <<'INNER_PY2'
from pathlib import Path
import sys
train=Path(sys.argv[1]).expanduser().resolve()
omni=Path(sys.argv[2]).expanduser().resolve()
def inside(a: Path, b: Path) -> bool:
    try:
        a.relative_to(b); return True
    except ValueError:
        return False
if train == omni or inside(train, omni) or inside(omni, train):
    raise SystemExit(f"TRAIN_DATASET_ROOT must be external to OmniInteract: train={train}, omni={omni}")
INNER_PY2
run_train -m minicpmo_validation.cli check-overlap \
  --train-manifest "$TRAIN_MANIFEST" \
  --heldout-manifest "$MANIFEST_ALL250"
TAG="${TRAIN_TAG:-external_kd_train_v1}"
ROOT="$CACHE/training/$TAG"
mkdir -p "$ROOT"
for exp in \
  t0_hr250_v4_full t0_hr250_v4_full_a_only t0_hr250_v4_full_v_only \
  b0_lr500_v1_reduced \
  b0_lr1000_v1_reduced b0_lr1000_v1_reduced_a_only b0_lr1000_v1_reduced_v_only; do
  file="$(experiment_file "$exp")"
  log "Collect training cache: $exp"
  args=(-m minicpmo_validation.cli run
    --protocol "$PROTOCOL_FILE" --experiment "$file" --paths "$PATHS_FILE"
    --manifest "$TRAIN_MANIFEST" --dataset-root "$TRAIN_DATASET_ROOT"
    --output-root "$ROOT" --allow-nonprimary-manifest)
  [[ "${OVERWRITE:-0}" == 1 ]] && args+=(--overwrite)
  run_infer "${args[@]}"
done
cat > "$ROOT/cache_manifest.json" <<JSON
{"train_manifest":"$TRAIN_MANIFEST","train_dataset_root":"$TRAIN_DATASET_ROOT","tag":"$TAG"}
JSON
log "Training caches: $ROOT"
