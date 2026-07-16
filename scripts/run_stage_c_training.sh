#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cat <<'EOF'
Stage-C training now uses a two-stage protocol:

1. Prepare frozen family manifests:
   bash scripts/prepare_component_training_manifests.sh

2. Small same-data comparison inside each family:
   GPU_IDS=0,1,2,3 bash scripts/collect_family_caches.sh <family> pilot
   GPU_IDS=0,1,2,3 bash scripts/run_pilot_family.sh <family>

3. Generate full caches and train only the pilot winner:
   GPU_IDS=0,1,2,3 bash scripts/collect_family_caches.sh <family> full
   CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_family.sh <family>

Or run all families:
   GPU_IDS=0,1,2,3 bash scripts/run_four_gpu_pilot.sh
   GPU_IDS=0,1,2,3 bash scripts/run_four_gpu_full.sh

OmniInteract-25/250 are forbidden for training, validation and winner selection.
EOF
