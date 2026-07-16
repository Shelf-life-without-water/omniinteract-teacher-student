from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .c5_plan import PlanSlotModule


class ContinuationSlotModule:
    def __new__(cls, hidden_dim: int, num_slots: int = 4, bottleneck_dim: int = 256) -> Any:
        # Same stable recurrent primitive, with distinct parameters/artifact semantics.
        return PlanSlotModule(hidden_dim=hidden_dim, num_slots=num_slots, bottleneck_dim=bottleneck_dim)


def continuation_conservation_loss(before: Any, after: Any, unfinished_mask: Any) -> Any:

    mask = unfinished_mask.to(dtype=before.dtype).unsqueeze(-1)
    denominator = mask.sum().clamp_min(1.0)
    return ((before - after).pow(2) * mask).sum() / denominator


@dataclass
class ContinuationState:
    before_inner: Any | None = None
    after_inner: Any | None = None


def load_continuation_module(path: Path) -> Any:
    import json

    from safetensors.torch import load_file

    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    architecture = metadata.get("architecture", metadata)
    module = ContinuationSlotModule(**architecture)
    module.load_state_dict(load_file(str(path)), strict=True)
    return module
