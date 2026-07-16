from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def PlanSlotModule(
    hidden_dim: int,
    num_slots: int = 4,
    bottleneck_dim: int = 256,
    dropout: float = 0.0,
) -> Any:
    """Build a recurrent fixed-budget latent-plan adapter.

    The factory keeps importing :mod:`torch` lazy so manifest/evaluation utilities can
    run in the lightweight evaluation environment. The residual gate is initialized at
    zero; therefore an untrained module is an exact no-op at insertion time.
    """
    import torch
    import torch.nn as nn

    class _Impl(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.num_slots = int(num_slots)
            self.bottleneck_dim = int(bottleneck_dim)
            self.input_norm = nn.LayerNorm(self.hidden_dim)
            self.input_proj = nn.Linear(self.hidden_dim, self.bottleneck_dim)
            self.slot_init = nn.Parameter(torch.empty(self.num_slots, self.bottleneck_dim))
            nn.init.normal_(self.slot_init, std=0.02)
            self.cells = nn.ModuleList(
                [nn.GRUCell(self.bottleneck_dim, self.bottleneck_dim) for _ in range(self.num_slots)]
            )
            self.output_proj = nn.Linear(self.bottleneck_dim, self.hidden_dim, bias=False)
            self.dropout = nn.Dropout(float(dropout))
            self.gate = nn.Parameter(torch.zeros(()))
            self.register_buffer(
                "slots",
                torch.zeros(0, self.num_slots, self.bottleneck_dim),
                persistent=False,
            )

        def reset_state(
            self,
            batch_size: int = 1,
            device: Any | None = None,
            dtype: Any | None = None,
        ) -> None:
            slots = self.slot_init.unsqueeze(0).expand(int(batch_size), -1, -1)
            self.slots = slots.to(device=device, dtype=dtype).clone()

        def forward(
            self, hidden: Any, update: bool = True, detach_state: bool = True
        ) -> tuple[Any, Any]:
            x = self.input_proj(self.input_norm(hidden))
            if (
                self.slots.shape[0] != x.shape[0]
                or self.slots.device != x.device
                or self.slots.dtype != x.dtype
            ):
                self.reset_state(x.shape[0], x.device, x.dtype)
            new_slots = [cell(x, self.slots[:, i, :]) for i, cell in enumerate(self.cells)]
            slots = torch.stack(new_slots, dim=1)
            if update:
                # Runtime state is deliberately detached across streaming decisions.
                # Cached-adapter training explicitly carries state in its own loop.
                self.slots = slots.detach() if detach_state else slots
            residual = self.output_proj(self.dropout(slots.mean(dim=1))) * torch.tanh(self.gate)
            return hidden + residual, slots

    return _Impl()


@dataclass
class SlotHookState:
    latest_slots: Any | None = None
    calls: int = 0


class PlanSlotHook:
    def __init__(self, module: Any, component_name: str = "c5_plan") -> None:
        self.module = module
        self.component_name = component_name
        self.handle: Any | None = None
        self.state = SlotHookState()
        self.module_name: str | None = None

    def install(self, model: Any, layer_path: str = "llm.model.layers.-1") -> None:
        import torch

        from ..hooks.module_resolver import resolve_module

        name, layer = resolve_module(model, [layer_path, "llm.model.layers.-1", "model.layers.-1"])
        self.module_name = name
        parameter = next(layer.parameters())
        self.module.to(device=parameter.device, dtype=parameter.dtype).eval()

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            tensor = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tensor) or tensor.ndim != 3:
                return output
            last = tensor[:, -1, :]
            corrected, slots = self.module(last)
            tensor = tensor.clone()
            tensor[:, -1, :] = corrected
            self.state.latest_slots = slots.detach().float().cpu()
            self.state.calls += 1
            if isinstance(output, tuple):
                return (tensor, *output[1:])
            return tensor

        self.handle = layer.register_forward_hook(hook)

    def event(self) -> dict[str, Any]:
        return {
            "component": self.component_name,
            "calls": self.state.calls,
            "module": self.module_name,
            "slot_shape": (
                list(self.state.latest_slots.shape) if self.state.latest_slots is not None else None
            ),
        }

    def reset(self) -> None:
        with contextlib.suppress(Exception):
            self.module.reset_state()
        self.state = SlotHookState()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def load_plan_module(path: Path) -> Any:
    import json

    from safetensors.torch import load_file

    meta_path = path.with_suffix(".json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Plan artifact missing: {path} / {meta_path}")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    architecture = metadata.get("architecture", metadata)
    module = PlanSlotModule(**architecture)
    module.load_state_dict(load_file(str(path)), strict=True)
    return module
