# External training datasets

OmniInteract is held out in full. None of its 250 samples may be used for training,
validation, steering calibration, checkpoint selection, threshold tuning or early stopping.
The locked stratified-25 view is smoke/debug only.

## Supported official sources

| Source | Official host | Approximate hosted size | Intended families |
|---|---|---:|---|
| InstructS2S-200K | `ICTNLP/InstructS2S-200K` | 345 GB | B1, C1, C5 |
| RelayS2S speech-to-speech | `mailong225/speech_to_speech` | 227 GB | B1, C1, C6, C7 |
| OmniVideo-100K | `MiG-NJU/OmniVideo-100K` | 52.9 GB | B1, C1, C2, C5 |
| FutureOmni OFF 7K | `OpenMOSS-Team/FutureOmni` + official Drive videos | metadata + videos | B1, C1, C2, C5 |
| HumDial-FDBench train | `ASLP-lab/HumDial-FDBench` | release-dependent | B1, C1, C6, S2 |

`InstructS2S-Eval` is evaluation-only and is rejected as a training source.

## Inventory before download

```bash
bash download/verify_training_datasets.sh
cat "${FD_ROOT}/fd_omni/provenance/training_data_inventory.json"
```

A directory existing is not sufficient: the inventory checks extraction markers,
annotation files and media counts.

## Download all missing training sources

```bash
export DOWNLOAD_LARGE_TRAINING_DATA=1
export TRAIN_DATASETS=instructs2s_200k,relays2s,omnivideo_100k,futureomni_off,humdial
bash download/download_training_datasets.sh
bash download/verify_training_datasets.sh
```

The scripts reconstruct multipart releases, extract official archives, download the
FutureOmni training-video Drive folder, and record dataset inventory/provenance.
They do not use proxies or region-specific mirrors.

## Portable pool and source manifests

```bash
export TRAIN_DATASET_ROOT="${FD_ROOT}/fd_omni/datasets/OmniTS-Open"
bash scripts/prepare_external_training_pool.sh
```

Speech-only corpora remain audio files. The causal runtime generates deterministic
black null frames to preserve the configured visual timeline. Such rows are forbidden
from C2, which samples only real AV sources.

## Family-specific frozen manifests

```bash
bash scripts/prepare_component_training_manifests.sh
```

The output contains, for every family:

```text
<family>_pilot_train.jsonl
<family>_full_train.jsonl
<family>_dev.jsonl
<family>_lock.json
```

Pilot is a deterministic subset of full train. Every method inside the family must use
the exact same hashes. See `docs/TWO_STAGE_TRAINING.md`.

## C6 restriction

C6 requires explicit four-entry `unfinished_mask` or `continuation_mask` labels. Raw
interruption timestamps are not treated as continuation supervision. The full protocol
requires at least 55K valid rows and recommends 100K.
