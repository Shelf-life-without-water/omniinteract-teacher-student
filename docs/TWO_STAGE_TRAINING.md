# Two-stage, same-data component training

## Core rule

Different component families may use different task-appropriate sources. Every method
inside one component family uses the exact same pilot-train manifest, full-train
manifest, dev manifest, cache roots, seed, optimizer schedule and model initialization.
The lock JSON records all hashes and the winner selector rejects mismatches.

OmniInteract-25 and OmniInteract-250 are evaluation-only. They are never used for
training, calibration, early stopping, threshold tuning or winner selection.

## Frozen family pools

| Family | Full candidate pool before dev | Pilot train | External dev |
|---|---:|---:|---:|
| B1 | up to 420,376 | 50,000 | 8,000 |
| C1 | up to 370,376 | 50,000 | 8,000 |
| C2 | up to 107,000 real AV only | 20,000 | 4,000 |
| C5 | up to 257,000 | 30,000 | 6,000 |
| C6 | all explicitly continuation-annotated rows | 10,000 | 5,000 |

C6 requires at least 55,000 valid annotated samples; 100,000 is recommended for the
full run. Pilot rows are a deterministic subset of full-train rows. Dev is disjoint.

## Stage 1: pilot comparison

Train every variant in one family for three epochs on the same pilot manifest and
select using the predeclared external-dev objective. Four-variant families C1/C2 use
one GPU per variant. Two-variant families B1/C5/C6 use two GPUs.

## Stage 2: full training

Freeze the pilot winner, then train only that variant on the family full-train
manifest for five epochs with early stopping on the same external dev. No losing
variant is promoted to full training unless it is required later as an ablation.

## Four-GPU use

- Cache generation: deterministic manifest shards, one shard per GPU, then merged with
  exact coverage checks.
- Pilot: variants run concurrently on separate GPUs.
- Full: up to four family winners run concurrently after their family caches exist.

The validation trainer uses sequence-level microbatch 1 and true gradient accumulation
(default 32), because each sample contains a variable-length causal prefix trajectory.
