# Release 1.3.0

- Keeps all 250 OmniInteract samples frozen for evaluation.
- Adds official external-training download support for InstructS2S-200K, RelayS2S, OmniVideo-100K, FutureOmni OFF 7K, and HumDial-FDBench.
- Reconstructs split archives and multipart video tarballs automatically.
- Adds external-training inventory and strict readiness checks.
- Adds deterministic source-specific manifest preparation and a merged OmniTS-Open pool.
- Adds audio-only causal streaming with deterministic null visual frames for speech corpora.
- Explicitly excludes speech-only corpora from C2 balanced AV training.
- Preserves C6 fail-closed behavior when unfinished-continuation masks are absent.

# Release 1.2.0

- Treats all 250 OmniInteract samples as a frozen test benchmark.
- Removes the invalid OmniInteract-210 training split from run instructions.
- Checks external training manifests against all 250 samples by ID, video hash, and annotation hash.
- Rejects an OmniInteract training root.
- Requires external S2 calibration traces.
- Adds formal full-250 run and evaluation scripts.
- Keeps the deterministic 15/6/4 subset only for smoke/debug comparisons.

## 1.5.0

- Adds official external training-data download, reconstruction and inventory checks.
- Adds frozen family-specific pilot/full/dev manifests.
- Enforces identical data and cache hashes for every method inside one component.
- Adds deterministic pilot-then-full training: compare all variants on a small subset,
  then train only the selected winner on the full family pool.
- Adds four-GPU cache sharding and parallel variant launchers.
- Removes OmniInteract from adapter validation and checkpoint selection.
- Uses explicit external dev IDs, true gradient accumulation and early stopping.
