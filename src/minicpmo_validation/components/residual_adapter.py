from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ResidualAdapter:
    def __new__(
        cls,
        hidden_dim: int,
        bottleneck_dim: int = 256,
        dropout: float = 0.0,
    ) -> Any:
        import torch
        import torch.nn as nn

        class _Impl(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = nn.LayerNorm(hidden_dim)
                self.down = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
                self.act = nn.GELU()
                self.dropout = nn.Dropout(dropout)
                self.up = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
                self.scale = nn.Parameter(torch.zeros(()))
                nn.init.normal_(self.down.weight, std=0.02)
                nn.init.zeros_(self.up.weight)

            def forward(self, hidden: Any) -> Any:
                residual = self.up(self.dropout(self.act(self.down(self.norm(hidden)))))
                return hidden + torch.tanh(self.scale) * residual

        return _Impl()


class ResidualAdapterHook:
    def __init__(self, artifact: Path) -> None:
        self.artifact = artifact
        self.module: Any | None = None
        self.handle: Any | None = None
        self.module_name: str | None = None

    def install(self, model: Any) -> None:
        import torch
        from safetensors.torch import load_file

        from ..hooks.module_resolver import resolve_module

        meta_path = self.artifact.with_suffix(".json")
        if not self.artifact.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Residual adapter artifact missing: {self.artifact} / {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.module = ResidualAdapter(**metadata["architecture"])
        self.module.load_state_dict(load_file(str(self.artifact)), strict=True)
        name, layer = resolve_module(model, ["llm.model.layers.-1", "model.layers.-1"])
        self.module_name = name
        param = next(layer.parameters())
        self.module.to(device=param.device, dtype=param.dtype).eval()

        def hook(_layer: Any, _inputs: Any, output: Any) -> Any:
            tensor = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tensor):
                return output
            corrected = tensor.clone()
            corrected[:, -1, :] = self.module(tensor[:, -1, :])
            if isinstance(output, tuple):
                return (corrected, *output[1:])
            return corrected

        self.handle = layer.register_forward_hook(hook)

    def event(self) -> dict[str, Any]:
        return {
            "component": "residual_adapter",
            "artifact": str(self.artifact),
            "module": self.module_name,
        }

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
