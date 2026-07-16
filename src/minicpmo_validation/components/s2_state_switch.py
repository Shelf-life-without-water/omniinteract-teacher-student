from __future__ import annotations

from pathlib import Path
from typing import Any


class StateSwitchHook:
    def __init__(self, vector_path: Path, scale: float = 1.0, steps_after_interrupt: int = 2) -> None:
        self.vector_path = vector_path
        self.scale = scale
        self.steps_after_interrupt = steps_after_interrupt
        self.remaining = 0
        self.handle: Any | None = None
        self.vector: Any | None = None
        self.applied_steps = 0

    def trigger(self) -> None:
        self.remaining = max(self.remaining, self.steps_after_interrupt)

    def install(self, model: Any, layer_path: str = "llm.model.layers.-1") -> None:
        import torch
        from safetensors.torch import load_file

        from ..hooks.module_resolver import resolve_module

        if not self.vector_path.is_file():
            raise FileNotFoundError(
                f"S2 perception vector not found: {self.vector_path}. Run scripts/calibrate_s2.sh first."
            )
        tensors = load_file(str(self.vector_path))
        if "perception_vector" not in tensors:
            raise KeyError("S2 artifact must contain perception_vector")
        _name, layer = resolve_module(model, [layer_path, "llm.model.layers.-1", "model.layers.-1"])
        param = next(layer.parameters())
        self.vector = tensors["perception_vector"].to(device=param.device, dtype=param.dtype)

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if self.remaining <= 0:
                return output
            tensor = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tensor):
                return output
            vector = self.vector
            while vector.ndim < tensor.ndim:
                vector = vector.unsqueeze(0)
            corrected = tensor.clone()
            corrected[..., -1, :] = corrected[..., -1, :] + self.scale * vector.reshape(-1, vector.shape[-1])[0]
            self.remaining -= 1
            self.applied_steps += 1
            if isinstance(output, tuple):
                return (corrected, *output[1:])
            return corrected

        self.handle = layer.register_forward_hook(hook)

    def event(self) -> dict[str, Any]:
        return {
            "component": "s2_state_switch",
            "remaining": self.remaining,
            "applied_steps": self.applied_steps,
            "scale": self.scale,
        }

    def reset(self) -> None:
        self.remaining = 0

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
