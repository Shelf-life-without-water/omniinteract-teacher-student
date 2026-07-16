from __future__ import annotations

import math
from dataclasses import dataclass
from types import MethodType
from typing import Any

import numpy as np
from PIL import Image


def visual_signature(frames: list[Image.Image], size: int = 32) -> np.ndarray:
    if not frames:
        return np.zeros(size * size, dtype=np.float32)
    vectors = []
    for frame in frames:
        arr = np.asarray(frame.convert("L").resize((size, size)), dtype=np.float32).reshape(-1)
        arr -= arr.mean()
        norm = np.linalg.norm(arr)
        vectors.append(arr / norm if norm > 1e-8 else arr)
    signature = np.mean(vectors, axis=0)
    norm = np.linalg.norm(signature)
    return signature / norm if norm > 1e-8 else signature


def audio_signature(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    if len(audio) == 0:
        return np.zeros(6, dtype=np.float32)
    x = audio.astype(np.float32)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x))).astype(np.float32)))
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sample_rate)
    total = float(spectrum.sum() + 1e-12)
    centroid = float((spectrum * freqs).sum() / total / (sample_rate / 2))
    cumulative = np.cumsum(spectrum) / total
    rolloff = float(freqs[min(len(freqs) - 1, int(np.searchsorted(cumulative, 0.85)))] / (sample_rate / 2))
    peak = float(np.max(np.abs(x)))
    mean = float(np.mean(x))
    return np.asarray([rms, zcr, centroid, rolloff, peak, mean], dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 and norm_b <= 1e-12:
        return 1.0
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


@dataclass
class ReuseDecision:
    reuse: bool
    visual_similarity: float
    audio_change: float
    reason: str


class FeatureReuseController:
    def __init__(
        self,
        gate: str,
        visual_similarity_threshold: float,
        audio_change_threshold: float = 0.08,
        max_consecutive_reuse: int = 3,
        sample_rate: int = 16000,
    ) -> None:
        if gate not in {"visual", "av"}:
            raise ValueError("gate must be visual or av")
        self.gate = gate
        self.visual_threshold = visual_similarity_threshold
        self.audio_threshold = audio_change_threshold
        self.max_consecutive = max_consecutive_reuse
        self.sample_rate = sample_rate
        self.previous_visual: np.ndarray | None = None
        self.previous_audio: np.ndarray | None = None
        self.consecutive = 0
        self.pending = ReuseDecision(False, 0.0, math.inf, "cold_start")
        self.cached_output: Any | None = None
        self.original_method: Any | None = None
        self.model: Any | None = None
        self.calls = 0
        self.reuses = 0

    def before_step(self, frames: list[Image.Image], audio: np.ndarray) -> ReuseDecision:
        current_visual = visual_signature(frames)
        current_audio = audio_signature(audio, self.sample_rate)
        if not frames:
            decision = ReuseDecision(False, 0.0, math.inf, "no_visual_input")
        elif self.previous_visual is None:
            decision = ReuseDecision(False, 0.0, math.inf, "cold_start")
        else:
            sim = cosine_similarity(current_visual, self.previous_visual)
            audio_change = (
                float(np.linalg.norm(current_audio - self.previous_audio))
                if self.previous_audio is not None
                else math.inf
            )
            allowed = sim >= self.visual_threshold
            if self.gate == "av":
                allowed = allowed and audio_change <= self.audio_threshold
            if self.consecutive >= self.max_consecutive:
                decision = ReuseDecision(False, sim, audio_change, "max_consecutive_guard")
            elif allowed and self.cached_output is not None:
                decision = ReuseDecision(True, sim, audio_change, "threshold_pass")
            else:
                decision = ReuseDecision(False, sim, audio_change, "threshold_fail")
        self.previous_visual = current_visual
        self.previous_audio = current_audio
        self.pending = decision
        self.consecutive = self.consecutive + 1 if decision.reuse else 0
        return decision

    def install(self, model: Any) -> None:
        method_name = None
        for candidate in ["get_vision_embedding", "get_vision_embeddings", "encode_vision"]:
            if hasattr(model, candidate):
                method_name = candidate
                break
        if method_name is None:
            raise AttributeError("No supported vision embedding method found")
        original = getattr(model, method_name)
        self.original_method = original
        self.model = model
        controller = self

        def wrapped(_self: Any, *args: Any, **kwargs: Any) -> Any:
            controller.calls += 1
            if controller.pending.reuse and controller.cached_output is not None:
                controller.reuses += 1
                return controller.cached_output
            output = original(*args, **kwargs)
            # Cache detached tensors to prevent retaining a training graph in inference mode.
            try:
                import torch

                if torch.is_tensor(output):
                    controller.cached_output = output.detach()
                elif isinstance(output, tuple):
                    controller.cached_output = tuple(
                        item.detach() if torch.is_tensor(item) else item for item in output
                    )
                else:
                    controller.cached_output = output
            except ImportError:
                controller.cached_output = output
            return output

        setattr(model, method_name, MethodType(wrapped, model))
        self.method_name = method_name

    def event(self) -> dict[str, Any]:
        return {
            "component": "c4_feature_reuse",
            "gate": self.gate,
            "reuse": self.pending.reuse,
            "visual_similarity": self.pending.visual_similarity,
            "audio_change": self.pending.audio_change,
            "reason": self.pending.reason,
            "calls": self.calls,
            "reuses": self.reuses,
        }

    def reset(self) -> None:
        self.previous_visual = None
        self.previous_audio = None
        self.consecutive = 0
        self.cached_output = None
        self.pending = ReuseDecision(False, 0.0, math.inf, "cold_start")
        self.calls = 0
        self.reuses = 0

    def close(self) -> None:
        if self.model is not None and self.original_method is not None:
            setattr(self.model, self.method_name, self.original_method)
        self.model = None
        self.original_method = None
