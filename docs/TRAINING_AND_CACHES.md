# Distillation training and caches

## Holdout rule

OmniInteract-25 and OmniInteract-250 are evaluation-only. Both external train and
external dev manifests are checked against all 250 samples by sample ID, media SHA-256
and annotation SHA-256. Train and dev are also checked against each other.

## Two-stage training

1. Pilot: train every variant in one family on the same pilot manifest and dev manifest.
2. Select: use the predeclared external-dev objective; verify train/dev hashes across variants.
3. Full: train only the pilot winner on the family full-train manifest and the same dev.

## Cache generation

`collect_family_caches.sh <family> <pilot|full>` merges train+dev solely for inference
cache collection, deterministically shards the combined manifest across four GPUs, and
merges shard batch summaries after exact sample coverage checks. The trainer still uses
explicit train and dev IDs from their separate manifests.

Family cache requirements:

- B1/C5/C6: T0 AV and B0-1000 AV;
- C1: T0 AV, B0-500 AV and B0-1000 AV;
- C2: T0/B0 AV, A-only and V-only.

Only decision-boundary hidden states and sparse top-k logits are retained by default.

## Trainer correctness

The cached validation trainer:

- freezes the MiniCPM-o checkpoint;
- trains a residual adapter or four-slot module;
- selects IDs from explicit external train/dev manifests, not an internal random split;
- uses sequence-level microbatch 1 and true gradient accumulation (default 32);
- supports gradient clipping and external-dev early stopping;
- records manifest hashes, cache config hashes, row counts and the best validation score;
- does not automatically run OmniInteract after training unless smoke is explicitly requested.

This is signal-validation training. A final paper may port the winning objective into the
upstream LoRA/full trainer, but must preserve the same data locks and holdout rules.
