# Manifests

Actual media manifests are generated after dataset download and are intentionally not bundled.

Run:

```bash
bash scripts/build_stratified25_manifest.sh
```

The locked primary manifest contains exactly 25 records sampled without replacement with seed 42:

- `1q1a`: 15
- `1q1a_math`: 6
- `1qna`: 4

Selection uses SHA-256 ranking of sample IDs within each subset. The JSONL, selection metadata and SHA-256 are written under `${FD_ROOT}/fd_omni/manifests/`. Every primary experiment uses this same manifest.

The 25-sample manifest is smoke-only. The all-250 manifest is the formal held-out test set. No manifest derived from OmniInteract may be used as TRAIN_MANIFEST.
