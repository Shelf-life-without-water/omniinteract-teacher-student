from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any


def fixed_k_merge(tokens: Any, k: int, method: str = "uniform_merge") -> Any:
    import torch

    if not torch.is_tensor(tokens):
        raise TypeError("fixed_k_merge expects a torch.Tensor")
    if tokens.ndim < 2:
        raise ValueError(f"Expected token dimension, got shape={tuple(tokens.shape)}")
    n = int(tokens.shape[-2])
    if n <= 0:
        raise ValueError("Token dimension must be non-empty")
    if n == k:
        return tokens
    if n < k:
        indices = torch.arange(k, device=tokens.device) % n
        return tokens.index_select(-2, indices)
    if method == "uniform_select":
        positions = torch.linspace(0, n - 1, steps=k, device=tokens.device).round().long()
        return tokens.index_select(-2, positions)
    if method not in {"uniform_merge", "change_saliency_merge"}:
        raise ValueError(f"Unknown fixed-K method: {method}")

    # Contiguous bins preserve temporal/spatial order and consume every source token once.
    boundaries = torch.linspace(0, n, steps=k + 1, device=tokens.device).round().long()
    merged = []
    for i in range(k):
        lo, hi = int(boundaries[i]), int(boundaries[i + 1])
        hi = max(lo + 1, hi)
        chunk = tokens[..., lo:hi, :]
        if method == "change_saliency_merge" and chunk.shape[-2] > 1:
            delta = torch.zeros_like(chunk[..., :1, 0])
            delta = torch.cat(
                [delta, (chunk[..., 1:, :] - chunk[..., :-1, :]).pow(2).mean(dim=-1)],
                dim=-1,
            )
            weights = (delta + 1e-6) / (delta.sum(dim=-1, keepdim=True) + 1e-6)
            merged.append((chunk * weights.unsqueeze(-1)).sum(dim=-2, keepdim=True))
        else:
            merged.append(chunk.mean(dim=-2, keepdim=True))
    return torch.cat(merged, dim=-2)


@dataclass
class FixedKStats:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class FixedKHook:
    """Connector-level fixed-K compression with processor-placeholder alignment.

    MiniCPM-o's image processor inserts ``image_feature_size`` placeholder tokens and
    ``get_vllm_embedding`` scatters the resampler output into exactly those positions.
    Reducing only the resampler output is therefore invalid. This hook updates both the
    connector output and every reachable image processor's placeholder budget, failing
    closed if alignment cannot be established. Vision-encoder and 64-query resampler
    compute are unchanged; the measured saving is LLM prefill/KV cost.
    """

    def __init__(self, k: int, method: str = "uniform_merge") -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = int(k)
        self.method = method
        self.handle: Any | None = None
        self.stats = FixedKStats()
        self.module_name: str | None = None
        self.model: Any | None = None
        self._original_values: list[tuple[Any, str, Any]] = []
        self.placeholder_targets: list[str] = []

    @staticmethod
    def _replace(output: Any, transformed: Any) -> Any:
        if isinstance(output, tuple):
            return (transformed, *output[1:])
        if isinstance(output, list):
            return [transformed, *output[1:]]
        return transformed

    def _set_tracked(self, obj: Any, name: str, value: Any, label: str) -> bool:
        if obj is None or not hasattr(obj, name):
            return False
        if not any(existing is obj and attr == name for existing, attr, _ in self._original_values):
            self._original_values.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)
        if label not in self.placeholder_targets:
            self.placeholder_targets.append(label)
        return True

    def configure_processor(self, model: Any | None = None) -> None:
        model = model or self.model
        if model is None:
            raise RuntimeError("C3 model is unavailable")
        configured = False
        configured |= self._set_tracked(getattr(model, "config", None), "query_num", self.k, "model.config.query_num")
        config = getattr(model, "config", None)
        vision_config = getattr(config, "vision_config", None)
        configured |= self._set_tracked(vision_config, "query_num", self.k, "model.config.vision_config.query_num")
        processor_candidates = [
            ("model.processor", getattr(model, "processor", None)),
            ("model.processing", getattr(model, "processing", None)),
            ("model.image_processor", getattr(model, "image_processor", None)),
        ]
        for label, processor in processor_candidates:
            image_processor = getattr(processor, "image_processor", None)
            configured |= self._set_tracked(
                image_processor, "image_feature_size", self.k, f"{label}.image_processor.image_feature_size"
            )
        if not configured:
            raise RuntimeError(
                "C3 could not align MiniCPM-o image placeholders with fixed-K output. "
                "The upstream processor revision is unsupported; do not report this run."
            )

    def install(self, model: Any) -> None:
        import torch

        from ..hooks.module_resolver import resolve_module

        self.model = model
        name, module = resolve_module(
            model,
            ["resampler", "vision_resampler", "llm.resampler"],
            suffixes=["resampler"],
        )
        self.module_name = name
        # UnifiedProcessor normally initializes model.processor during model load. A second
        # call at session start catches revisions that initialize it lazily.
        with contextlib.suppress(RuntimeError):
            self.configure_processor(model)

        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            tensor = output[0] if isinstance(output, tuple | list) else output
            if not torch.is_tensor(tensor):
                raise TypeError(f"C3 hook at {name} received non-tensor output")
            self.stats.calls += 1
            self.stats.input_tokens += int(tensor.shape[-2])
            transformed = fixed_k_merge(tensor, self.k, self.method)
            self.stats.output_tokens += int(transformed.shape[-2])
            return self._replace(output, transformed)

        self.handle = module.register_forward_hook(hook)

    def event(self) -> dict[str, Any]:
        return {
            "component": "c3_fixed_k",
            "k": self.k,
            "method": self.method,
            "calls": self.stats.calls,
            "input_tokens": self.stats.input_tokens,
            "output_tokens": self.stats.output_tokens,
            "module": self.module_name,
            "placeholder_targets": list(self.placeholder_targets),
            "scope": "connector_output_and_llm_placeholders",
        }

    def reset(self) -> None:
        self.stats = FixedKStats()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        for obj, name, value in reversed(self._original_values):
            with contextlib.suppress(Exception):
                setattr(obj, name, value)
        self._original_values.clear()
