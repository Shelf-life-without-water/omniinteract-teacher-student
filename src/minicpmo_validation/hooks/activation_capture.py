from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .module_resolver import resolve_module


@dataclass
class CaptureSnapshot:
    hidden_state: Any | None = None
    logits_topk_indices: Any | None = None
    logits_topk_values: Any | None = None
    av_token_count: int | None = None


class ActivationCapture:
    """Capture only decision-boundary tensors; never retain the full graph."""

    def __init__(self, topk: int = 256, enabled: bool = True) -> None:
        self.topk = topk
        self.enabled = enabled
        self.handles: list[Any] = []
        self.snapshot = CaptureSnapshot()
        self.resolved_modules: dict[str, str] = {}

    @staticmethod
    def _tensor_from_output(output: Any) -> Any | None:
        try:
            import torch
        except ImportError:
            return None
        if torch.is_tensor(output):
            return output
        if isinstance(output, tuple | list):
            for item in output:
                if torch.is_tensor(item):
                    return item
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        return None

    def install(self, model: Any, fail_on_missing: bool = True) -> None:
        if not self.enabled:
            return
        try:
            hidden_name, hidden_module = resolve_module(
                model,
                [
                    "llm.model.layers.-1",
                    "model.layers.-1",
                    "llm.model.model.layers.-1",
                ],
                suffixes=["layers"],
            )
            self.resolved_modules["hidden"] = hidden_name

            def hidden_hook(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = self._tensor_from_output(output)
                if tensor is None:
                    return
                if tensor.ndim >= 3:
                    tensor = tensor[:, -1, :]
                self.snapshot.hidden_state = tensor.detach().float().cpu()

            self.handles.append(hidden_module.register_forward_hook(hidden_hook))
        except Exception:
            if fail_on_missing:
                raise

        try:
            logits_name, logits_module = resolve_module(
                model,
                ["llm.lm_head", "lm_head", "llm.model.lm_head"],
                suffixes=["lm_head"],
            )
            self.resolved_modules["logits"] = logits_name

            def logits_hook(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = self._tensor_from_output(output)
                if tensor is None:
                    return
                if tensor.ndim >= 3:
                    tensor = tensor[:, -1, :]
                k = min(self.topk, tensor.shape[-1])
                values, indices = tensor.detach().float().topk(k, dim=-1)
                self.snapshot.logits_topk_indices = indices.cpu()
                self.snapshot.logits_topk_values = values.cpu()

            self.handles.append(logits_module.register_forward_hook(logits_hook))
        except Exception:
            if fail_on_missing:
                raise

        # AV resampler hook is optional and used only for token accounting.
        try:
            av_name, av_module = resolve_module(
                model,
                ["resampler", "vision_resampler", "llm.resampler"],
                suffixes=["resampler"],
            )
            self.resolved_modules["av"] = av_name

            def av_hook(_module: Any, _inputs: Any, output: Any) -> None:
                tensor = self._tensor_from_output(output)
                if tensor is not None and tensor.ndim >= 2:
                    self.snapshot.av_token_count = int(tensor.shape[-2])

            self.handles.append(av_module.register_forward_hook(av_hook))
        except Exception:
            pass

    def pop(self) -> CaptureSnapshot:
        snapshot = self.snapshot
        self.snapshot = CaptureSnapshot()
        return snapshot

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def save(self, path: Path, metadata: dict[str, str] | None = None) -> None:
        tensors = {}
        if self.snapshot.hidden_state is not None:
            tensors["hidden_state"] = self.snapshot.hidden_state
        if self.snapshot.logits_topk_indices is not None:
            tensors["logits_topk_indices"] = self.snapshot.logits_topk_indices
        if self.snapshot.logits_topk_values is not None:
            tensors["logits_topk_values"] = self.snapshot.logits_topk_values
        if not tensors:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from safetensors.torch import save_file

            save_file(tensors, str(path), metadata=metadata or {})
        except ImportError:
            import torch

            torch.save({"tensors": tensors, "metadata": metadata or {}}, path.with_suffix(".pt"))
