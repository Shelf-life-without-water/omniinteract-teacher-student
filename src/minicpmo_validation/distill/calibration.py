from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import save_file

from .cache import load_experiment_cache


def _hidden(step: Any) -> Any:
    value = step.hidden.float()
    while value.ndim > 1 and value.shape[0] == 1:
        value = value.squeeze(0)
    return value


def calibrate_perception_vector(
    baseline_root: str | Path,
    output_path: str | Path,
    post_interrupt_steps: int = 2,
) -> dict[str, Any]:
    import torch

    cache = load_experiment_cache(baseline_root)
    differences = []
    provenance = []
    for sample in cache.samples.values():
        onsets = [float(x) for x in sample.metadata.get("interrupt_onsets", [])]
        for onset in onsets:
            before_candidates = [
                step for step in sample.steps if step.prefix_start_s <= onset and not step.is_listen
            ]
            after_candidates = [
                step for step in sample.steps if step.prefix_end_s > onset and step.is_listen
            ]
            if not before_candidates or not after_candidates:
                continue
            before = before_candidates[-1]
            after = after_candidates[min(post_interrupt_steps - 1, len(after_candidates) - 1)]
            differences.append(_hidden(after) - _hidden(before))
            provenance.append(
                {
                    "sample_id": sample.sample_id,
                    "onset_s": onset,
                    "before_prefix_ms": before.prefix_ms,
                    "after_prefix_ms": after.prefix_ms,
                }
            )
    fallback = False
    if not differences:
        listen, speak = [], []
        for sample in cache.samples.values():
            for step in sample.steps:
                (listen if step.is_listen else speak).append(_hidden(step))
        if not listen or not speak:
            raise ValueError("Calibration requires both listening and speaking decision states")
        differences = [torch.stack(listen).mean(0) - torch.stack(speak).mean(0)]
        fallback = True
    vector = torch.stack(differences).mean(0)
    vector = vector / vector.norm().clamp_min(1e-8)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file({"perception_vector": vector.cpu()}, str(output))
    metadata = {
        "source_experiment": cache.experiment_id,
        "source_config_hash": cache.config_hash,
        "num_pairs": len(differences),
        "fallback_global_listen_minus_speak": fallback,
        "post_interrupt_steps": post_interrupt_steps,
        "pairs": provenance,
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata
