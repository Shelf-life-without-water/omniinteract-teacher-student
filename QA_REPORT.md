# QA report — v1.5.0

Validated in the packaging environment:

- Python compileall for `src/`, `tools/`, and `tests/`;
- Bash syntax for all scripts under `scripts/`, `download/`, and `environment/`;
- Pytest: 15 tests passed;
- deterministic pilot/full/dev manifest construction;
- pilot is a strict subset of full train and dev is disjoint;
- family winner selection rejects manifest-hash mismatches;
- external train/dev overlap guards against the complete OmniInteract-250 manifest;
- true gradient accumulation and external-dev early stopping are wired into the trainer;
- public-package scan found no machine-specific private path prefixes;
- Word technical report rendered to 13 pages and visually inspected.

Not executed in this packaging environment:

- downloading hundreds of gigabytes of external data;
- real four-GPU MiniCPM-o cache generation;
- real adapter training;
- external judge/API-based official scoring.

Those checks must be rerun on the target GPU server with `verify_training_datasets.sh`,
`preflight.sh`, the pilot protocol, and the full protocol.
