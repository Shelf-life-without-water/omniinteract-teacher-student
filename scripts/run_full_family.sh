#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
[[ $# -eq 1 ]] || die "Usage: bash scripts/run_full_family.sh <b1|c1|c2|c5|c6>"
family="$1"
MANIFEST_DIR="$WORKSPACE/manifests/component_training_v2/$family"
LOCK="$MANIFEST_DIR/${family}_lock.json"
TRAIN_MANIFEST="$MANIFEST_DIR/${family}_full_train.jsonl"
DEV_MANIFEST="$MANIFEST_DIR/${family}_dev.jsonl"
TRAIN_CACHE_ROOT="$CACHE/component_training_v2/$family/full"
WINNER_JSON="${WINNER_JSON:-$ARTIFACTS/pilot/$family/${family}_pilot_winner.json}"
require_file "$LOCK"; require_file "$TRAIN_MANIFEST"; require_file "$DEV_MANIFEST"; require_dir "$TRAIN_CACHE_ROOT"
require_file "$WINNER_JSON"
winner="${WINNER:-$(python - "$WINNER_JSON" <<'PY'
import json,sys
print(json.load(open(sys.argv[1]))['winner'])
PY
)}"
python - "$LOCK" "$winner" <<'PY'
import json,sys
lock=json.load(open(sys.argv[1])); winner=sys.argv[2]
if winner not in lock['variants']:
    raise SystemExit(f'{winner} is not a locked variant for {lock["family"]}')
PY
OUT_ROOT="$ARTIFACTS/full/$family"
mkdir -p "$OUT_ROOT/logs"
log "Full training $family winner=$winner"
TRAIN_MANIFEST="$TRAIN_MANIFEST" DEV_MANIFEST="$DEV_MANIFEST" \
TRAIN_CACHE_ROOT="$TRAIN_CACHE_ROOT" TRAIN_OUTPUT_ROOT="$OUT_ROOT" \
TRAIN_DEVICE=cuda:0 EPOCHS="${FULL_EPOCHS:-5}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-32}" \
  bash "$REPO_ROOT/scripts/train_validation_adapter.sh" "$winner" \
  2>&1 | tee "$OUT_ROOT/logs/${winner}.log"
python - "$LOCK" "$WINNER_JSON" "$OUT_ROOT/${family}_full_lock.json" "$winner" <<'PY'
import hashlib,json,sys
from pathlib import Path
lock, winner_json, out = map(Path, sys.argv[1:4])
winner = sys.argv[4]
payload={
 'family': json.loads(lock.read_text())['family'], 'winner': winner,
 'family_lock_sha256': hashlib.sha256(lock.read_bytes()).hexdigest(),
 'pilot_winner_sha256': hashlib.sha256(winner_json.read_bytes()).hexdigest(),
}
out.write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(out)
PY
