#!/usr/bin/env bash
set -Eeuo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
artifact="$ARTIFACTS/s2/perception_vector.safetensors"
: "${S2_CALIBRATION_ROOT:?Set S2_CALIBRATION_ROOT to baseline traces from an external calibration/dev set. OmniInteract is forbidden.}"
calibration_root="$S2_CALIBRATION_ROOT"
[[ -f "$calibration_root/batch_summary.json" ]] || { echo "Missing external calibration batch summary: $calibration_root/batch_summary.json" >&2; exit 2; }
mkdir -p "$ARTIFACTS/s2"
run_infer -m minicpmo_validation.cli calibrate-s2 \
  --baseline-root "$calibration_root" \
  --output "$artifact" \
  --post-interrupt-steps "${S2_POST_INTERRUPT_STEPS:-2}"
python - "$ARTIFACTS/s2/perception_vector.json" <<'INNER_PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1]); data=json.loads(p.read_text(encoding='utf-8'))
data['calibration_scope']='external_calibration_or_dev_set'
data['reportable_primary_result']=True
p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
INNER_PY
run_one_config s2_state_switch
bash "$REPO_ROOT/scripts/evaluate_one.sh" s2_state_switch
